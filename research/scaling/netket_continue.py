"""Replay a Marshall-initialized NetKet run, then continue training its RBM."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from flax import serialization

from tensor_network import Heisenberg2D, solve_netket
from tensor_network.comparison import _marshall_visible_bias, _netket, _netket_hamiltonian


TRAINING_SAMPLES = 512
VALIDATION_SAMPLES = 4096
BLOCK = 40


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=10, help="row count and default column count")
    parser.add_argument("--cols", type=int, help="column count for a rectangular lattice")
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--resume", type=Path, help="saved variational and sampler state for this lattice")
    parser.add_argument("--completed-iterations", type=int, help="update count of the saved state")
    args = parser.parse_args()
    cols = args.size if args.cols is None else args.cols
    if min(args.size, cols) < 2:
        parser.error("both lattice dimensions must be at least 2")
    if args.iterations < BLOCK:
        parser.error(f"--iterations must be at least {BLOCK}")
    if (args.resume is None) != (args.completed_iterations is None):
        parser.error("--resume and --completed-iterations must be supplied together")
    if args.completed_iterations is not None and not BLOCK <= args.completed_iterations < args.iterations:
        parser.error("the completed update count must be at least 40 and below the target")

    model = Heisenberg2D(args.size, cols, j2=0.5)
    nk = _netket()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "iterations", "phase", "samples", "energy_per_spin", "energy_se_per_spin",
            "solver_seconds", "measurement_seconds", "checkpoint", "rows", "cols",
        ))
        stream.flush()

        def record(phase, samples, energy, error, seconds, checkpoint):
            writer.writerow((
                updates, phase, samples, energy, error, solver_seconds, seconds, checkpoint.name,
                model.rows, model.cols,
            ))
            stream.flush()
            print(f"{updates} updates, {phase}: E/N={energy:.8f}, SE={error:.8f}", flush=True)

        def checkpoint_state(energy, error):
            if not np.isfinite(energy):
                raise FloatingPointError("NetKet returned a non-finite energy")
            checkpoint = args.output.with_name(f"{args.output.stem}-{updates:03d}.mpack")
            payload = serialization.to_bytes(state)
            with checkpoint.open("xb") as output:
                output.write(payload)
            record("training", TRAINING_SAMPLES, energy, error, "", checkpoint)
            if updates in (BLOCK, args.iterations):
                start = perf_counter()
                frozen = nk.vqs.MCState(
                    state.sampler, state.model, variables=state.variables,
                    n_samples=VALIDATION_SAMPLES, chunk_size=128,
                    n_discard_per_chain=64, sampler_seed=1,
                )
                stats = frozen.expect(hamiltonian)
                record(
                    "frozen", VALIDATION_SAMPLES, float(np.real(stats.mean)) / model.n_sites,
                    float(stats.error_of_mean) / model.n_sites, perf_counter() - start, checkpoint,
                )

        if args.resume is None:
            result = solve_netket(
                model, iterations=BLOCK, n_samples=TRAINING_SAMPLES,
                initialization="marshall", seed=0,
            )
            state = result.state
            updates = BLOCK
            solver_seconds = result.elapsed_seconds
        else:
            hilbert = nk.hilbert.Spin(
                s=0.5, N=model.n_sites, total_sz=0.5 * (model.n_sites % 2), inverted_ordering=False,
            )
            graph = nk.graph.Grid([model.rows, model.cols], pbc=False)
            sampler = nk.sampler.MetropolisExchange(hilbert, graph=graph, n_chains=16)
            ansatz = nk.models.RBM(
                alpha=1, param_dtype=np.complex128, visible_bias_init=_marshall_visible_bias(nk, model),
            )
            template = nk.vqs.MCState(sampler, ansatz, n_samples=TRAINING_SAMPLES, seed=0)
            state = serialization.from_bytes(template, args.resume.read_bytes())
            updates = args.completed_iterations
            solver_seconds = 0.0
        hamiltonian = _netket_hamiltonian(nk, model, state.hilbert)
        if args.resume is None:
            error = result.energy_standard_error
            checkpoint_state(result.energy_per_site, float("nan") if error is None else error / model.n_sites)

        driver = nk.driver.VMC_SR(
            hamiltonian, nk.optimizer.Sgd(learning_rate=0.05), variational_state=state,
            diag_shift=0.01, mode="complex", use_ntk=True, on_the_fly=False,
        )
        while updates < args.iterations:
            steps = min(BLOCK, args.iterations - updates)
            start = perf_counter()
            driver.run(n_iter=steps, show_progress=False)
            stats = state.expect(hamiltonian)
            solver_seconds += perf_counter() - start
            updates += steps
            checkpoint_state(
                float(np.real(stats.mean)) / model.n_sites, float(stats.error_of_mean) / model.n_sites,
            )


if __name__ == "__main__":
    main()
