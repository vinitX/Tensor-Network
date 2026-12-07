"""Profile short Quimb PEPS runs, with an SU warm-up for Full Update."""

import argparse
import csv
from contextlib import ExitStack, contextmanager, nullcontext
from math import isfinite
from pathlib import Path
from platform import processor
from time import perf_counter
from unittest.mock import patch

import numpy as np
from autoray import get_lib_fn, register_function
from cotengra.presets import get_auto_hq_optimizer, get_auto_optimizer
from quimb import __version__ as quimb_version
from quimb.tensor import PEPS, TensorNetwork

from tensor_network import Heisenberg2D
from tensor_network.peps import _DEFAULT_TAUS, _evolve_peps_simple, _make_simple_update
from tensor_network.peps_full import _full_update_optimizer, _make_full_update
from tensor_network.peps_measurement import _boundary_expectation


FIELDS = (
    "phase", "sweep", "gate", "seconds", "status", "allocated_mib", "reserved_mib",
    "peak_mib", "energy_per_spin", "detail",
)


@contextmanager
def truncate_fit_metric(backend, threshold):
    lstsq = get_lib_fn(backend, "linalg.lstsq")
    where = get_lib_fn(backend, "where")
    if backend == "numpy":
        from scipy.linalg import eigh
    else:
        eigh = get_lib_fn(backend, "linalg.eigh")

    def solve(metric, rhs, rcond):
        symmetric_metric = (metric + metric.T.conj()) / 2
        values, vectors = eigh(symmetric_metric)
        keep = abs(values) > max(rcond, threshold) * abs(values).max()
        denominator = where(keep, values, 1)
        projected = (vectors.T.conj() @ rhs) / denominator[:, None]
        return (vectors @ where(keep[:, None], projected, 0),)

    register_function(backend, "linalg.lstsq", solve)
    try:
        yield
    finally:
        register_function(backend, "linalg.lstsq", lstsq)


@contextmanager
def time_fit_operations(timed, selected, optimize, backend):
    dense = TensorNetwork.to_dense
    lstsq = get_lib_fn(backend, "linalg.lstsq")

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

    register_function(backend, "linalg.lstsq", solve)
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
        register_function(backend, "linalg.lstsq", lstsq)


def profile(args):
    use_cuda = args.device == "cuda"
    if use_cuda:
        import torch

        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_mib * 2**20 / props.total_memory), device)
        backend = "torch"
        hardware = f"{props.name}, Torch {torch.__version__}"
        gradients = torch.no_grad()

        def cast(array, dtype):
            return torch.as_tensor(array, dtype=getattr(torch, dtype), device=device)

    else:
        backend = "numpy"
        hardware = f"{processor()}, NumPy {np.__version__}"
        gradients = nullcontext()

        def cast(array, dtype):
            return np.asarray(array, dtype=dtype)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream, gradients:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        sweep = gate = 0

        def emit(phase, **fields):
            if use_cuda:
                fields.update(
                    allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                    reserved_mib=torch.cuda.memory_reserved(device) / 2**20,
                    peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                )
            writer.writerow(dict(phase=phase, sweep=sweep, gate=gate, **fields))
            stream.flush()

        @contextmanager
        def timed(phase, *, synchronize=True):
            if synchronize and use_cuda:
                torch.cuda.synchronize(device)
            started = perf_counter()
            try:
                yield
                if synchronize and use_cuda:
                    torch.cuda.synchronize(device)
            except Exception as error:
                emit(phase, seconds=perf_counter() - started, status="error", detail=str(error))
                raise
            emit(phase, seconds=perf_counter() - started, status="ok")

        settings = vars(args) | {"output": str(args.output)}
        info = f"{hardware}, Quimb {quimb_version}, {settings}"
        print(info, flush=True)
        emit("settings", status="ok", detail=info)
        model = Heisenberg2D(args.rows, args.cols, j2=0.5)
        ham = model.peps_hamiltonian()
        if args.simple_update:
            state = PEPS.rand(args.rows, args.cols, bond_dim=args.bond_dim, seed=args.seed)
        else:
            with timed("su_warmup"):
                state = _evolve_peps_simple(
                    PEPS.rand(args.rows, args.cols, bond_dim=args.bond_dim, seed=args.seed),
                    ham, bond_dim=args.bond_dim, steps_per_tau=args.warmup_sweeps_per_tau, taus=_DEFAULT_TAUS,
                )
        with timed("cuda_transfer" if use_cuda else "cpu_cast"):
            state.apply_to_arrays(lambda array: cast(array, args.dtype))
            ham.apply_to_arrays(lambda array: cast(array, args.dtype))
        if args.simple_update:
            solver = _make_simple_update(state, ham, bond_dim=args.bond_dim)
            for sweep in range(1, args.sweeps + 1):
                with timed("su_sweep"):
                    solver.evolve(1, tau=args.tau)
                    if solver._n != sweep:
                        raise RuntimeError("Simple Update did not complete the requested sweep")
            emit("result", status="ok")
            return

        solver = _make_full_update(
            state, ham, bond_dim=args.bond_dim, environment_bond_dim=args.chi,
            environment_refresh=args.refresh,
            fit_steps=args.fit_steps,
            contract_optimize=args.optimizer if args.serial_path_search else "greedy",
        )
        if not args.serial_path_search:
            solver.contract_optimize = args.optimizer
        if use_cuda:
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

                    measured_state.apply_to_arrays(lambda array: cast(array, args.energy_dtype))
                    measurement_ham.apply_to_arrays(lambda array: cast(array, args.energy_dtype))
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
            summary = f"E/N={energy:.10f}"
            if use_cuda:
                summary += f", peak CUDA allocation {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB"
            print(summary, flush=True)

        with ExitStack() as instrumentation:
            if args.fit_rcond is not None:
                instrumentation.enter_context(truncate_fit_metric(backend, args.fit_rcond))
            if args.detail_gates:
                instrumentation.enter_context(time_fit_operations(
                    timed, lambda: fitting and gate <= args.detail_gates, solver.contract_optimize, backend,
                ))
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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--simple-update", action="store_true", help="time Simple Update sweeps from a seeded PEPS")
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
    parser.add_argument("--fit-rcond", type=float, help="use a Hermitian pseudoinverse with this relative cutoff in local fits")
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
    if args.fit_rcond is not None and not 0 < args.fit_rcond < 1:
        parser.error("--fit-rcond must be between zero and one")
    profile(args)


if __name__ == "__main__":
    main()
