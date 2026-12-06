"""Profile a short CUDA Full Update run from a reproducible SU checkpoint."""

import argparse
import csv
from contextlib import ExitStack, contextmanager, nullcontext
from math import isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from autoray import get_lib_fn, register_function
from cotengra.presets import get_auto_hq_optimizer, get_auto_optimizer
from quimb import __version__ as quimb_version
from quimb.tensor import PEPS, TensorNetwork

from tensor_network import Heisenberg2D
from tensor_network.peps import _DEFAULT_TAUS, _evolve_peps_simple
from tensor_network.peps_full import _full_update_optimizer, _make_full_update
from tensor_network.peps_measurement import _boundary_expectation


FIELDS = (
    "phase", "sweep", "gate", "seconds", "status", "allocated_mib", "reserved_mib",
    "peak_mib", "energy_per_spin", "detail",
)


@contextmanager
def time_fit_operations(timed, selected, optimize):
    dense = TensorNetwork.to_dense
    lstsq = get_lib_fn("torch", "linalg.lstsq")

    def contract(*values, **options):
        if selected():
            with timed("fit_contraction"):
                return dense(*values, **options)
        return dense(*values, **options)

    def solve(*values, **options):
        if selected():
            with timed("fit_lstsq"):
                return lstsq(*values, **options)
        return lstsq(*values, **options)

    register_function("torch", "linalg.lstsq", solve)
    try:
        with ExitStack() as patches:
            patches.enter_context(patch.object(TensorNetwork, "to_dense", contract))
            optimizers = {"auto": get_auto_optimizer, "auto-hq": get_auto_hq_optimizer}
            optimizer = optimizers[optimize]() if isinstance(optimize, str) and optimize in optimizers else optimize
            if hasattr(optimizer, "search"):
                search = optimizer.search

                def plan(*values, **options):
                    if selected():
                        with timed("fit_path_search", synchronize=False):
                            return search(*values, **options)
                    return search(*values, **options)

                patches.enter_context(patch.object(optimizer, "search", plan))
            yield
    finally:
        register_function("torch", "linalg.lstsq", lstsq)


def profile(args):
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_mib * 2**20 / props.total_memory), device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream, torch.no_grad():
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        sweep = gate = 0

        def emit(phase, **fields):
            writer.writerow(dict(
                phase=phase, sweep=sweep, gate=gate,
                allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                reserved_mib=torch.cuda.memory_reserved(device) / 2**20,
                peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                **fields,
            ))
            stream.flush()

        @contextmanager
        def timed(phase, *, synchronize=True):
            if synchronize:
                torch.cuda.synchronize(device)
            started = perf_counter()
            try:
                yield
                if synchronize:
                    torch.cuda.synchronize(device)
            except Exception as error:
                emit(phase, seconds=perf_counter() - started, status="error", detail=str(error))
                raise
            emit(phase, seconds=perf_counter() - started, status="ok")

        settings = vars(args) | {"output": str(args.output)}
        info = f"{props.name}, Torch {torch.__version__}, Quimb {quimb_version}, {settings}"
        print(info, flush=True)
        emit("settings", status="ok", detail=info)
        model = Heisenberg2D(args.rows, args.cols, j2=0.5)
        ham = model.peps_hamiltonian()
        with timed("su_warmup"):
            state = _evolve_peps_simple(
                PEPS.rand(args.rows, args.cols, bond_dim=args.bond_dim, seed=args.seed),
                ham, bond_dim=args.bond_dim, steps_per_tau=args.warmup_sweeps_per_tau, taus=_DEFAULT_TAUS,
            )
        with timed("cuda_transfer"):
            def to_device(array):
                return torch.as_tensor(array, dtype=getattr(torch, args.dtype), device=device)

            state.apply_to_arrays(to_device)
            ham.apply_to_arrays(to_device)
        solver = _make_full_update(
            state, ham, bond_dim=args.bond_dim, environment_bond_dim=args.chi,
            environment_refresh=args.refresh,
            fit_steps=args.fit_steps,
            contract_optimize=args.optimizer if args.serial_path_search else "greedy",
        )
        if not args.serial_path_search:
            solver.contract_optimize = args.optimizer
        torch.cuda.reset_peak_memory_stats(device)
        compute = solver._maybe_compute_plaquette_envs
        fit = solver._gate_fit_fn
        apply_gate = solver.gate
        fitting = False

        def environments(force=False):
            if not force and not solver._need_to_recompute_envs():
                return compute(force=force)
            with timed("environments"):
                return compute(force=force)

        def fit_gate(**options):
            nonlocal fitting
            fitting = True
            with timed("fit"):
                try:
                    return fit(**options)
                finally:
                    fitting = False

        def gate_with_count(*values, **options):
            nonlocal gate
            gate += 1
            return apply_gate(*values, **options)

        if not args.wall_only:
            solver._maybe_compute_plaquette_envs = environments
            solver._gate_fit_fn = fit_gate
        solver.gate = gate_with_count

        def measure_energy():
            with timed("energy"):
                measured_state = solver.state.copy()
                measurement_ham = ham
                if args.energy_dtype is not None and args.energy_dtype != args.dtype:
                    measurement_ham = model.peps_hamiltonian()

                    def cast_for_measurement(array):
                        return torch.as_tensor(array, dtype=getattr(torch, args.energy_dtype), device=device)

                    measured_state.apply_to_arrays(cast_for_measurement)
                    measurement_ham.apply_to_arrays(cast_for_measurement)
                energy_optimizer = args.energy_optimizer
                if args.serial_path_search:
                    energy_optimizer = (solver.contract_optimize if args.energy_optimizer == args.optimizer
                                        else _full_update_optimizer(args.energy_optimizer))
                energy = float(_boundary_expectation(
                    measured_state, measurement_ham.terms, args.energy_chi, optimize=energy_optimizer,
                )) / model.n_sites
                if not isfinite(energy):
                    raise FloatingPointError("Full Update returned a non-finite energy")
            emit("result", status="ok", energy_per_spin=energy)
            peak = torch.cuda.max_memory_allocated(device) / 2**20
            print(f"E/N={energy:.10f}, peak CUDA allocation {peak:.1f} MiB", flush=True)

        details = time_fit_operations(timed, lambda: fitting and gate <= args.detail_gates, solver.contract_optimize)
        with details if args.detail_gates else nullcontext():
            for sweep in range(1, args.sweeps + 1):
                gate = 0
                print(f"Starting FU sweep {sweep}", flush=True)
                with timed("fu_sweep"):
                    solver.evolve(1, tau=args.tau)
                    if solver._n != sweep or gate != len(ham.terms):
                        raise RuntimeError("Full Update did not complete the requested sweep")
                print(f"Finished FU sweep {sweep} at gate {gate}", flush=True)
                if args.measure_each_sweep:
                    measure_energy()
        if not args.measure_each_sweep:
            measure_energy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--bond-dim", type=int, default=4)
    parser.add_argument("--warmup-sweeps-per-tau", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--chi", type=int, default=16)
    parser.add_argument("--energy-chi", type=int, default=16)
    parser.add_argument("--refresh", choices=("group", "term"), default="group")
    parser.add_argument("--fit-steps", type=int, default=2)
    parser.add_argument("--optimizer", choices=("greedy", "auto", "auto-hq"), default="greedy")
    parser.add_argument("--energy-optimizer", choices=("greedy", "auto", "auto-hq"), default="greedy")
    parser.add_argument("--serial-path-search", action="store_true", help="use the package's in-process path search")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--energy-dtype", choices=("float64", "float32"), help="evaluate the final energy at this precision")
    parser.add_argument("--measure-each-sweep", action="store_true", help="evaluate energy after every full sweep")
    parser.add_argument("--memory-mib", type=int, default=8704)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--detail-gates", type=int, default=0, help="separately time contractions and linear solves in the first N fits per sweep")
    parser.add_argument("--wall-only", action="store_true", help="measure sweep times with phase instrumentation disabled")
    args = parser.parse_args()
    counts = (args.bond_dim, args.warmup_sweeps_per_tau, args.sweeps, args.chi, args.energy_chi,
              args.memory_mib, args.fit_steps)
    if min(counts) < 1 or min(args.rows, args.cols) < 2 or not isfinite(args.tau) or args.tau <= 0:
        parser.error("use a lattice of at least 2x2, positive counts, and a finite positive time step")
    if args.detail_gates < 0 or (args.wall_only and args.detail_gates):
        parser.error("--detail-gates must be nonnegative and requires phase timings")
    profile(args)


if __name__ == "__main__":
    main()
