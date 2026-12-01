"""Run one scaling case in a fresh process and emit its phase results."""

import json
from dataclasses import asdict
from math import isfinite
import sys
from time import perf_counter
from traceback import print_exc

from .comparison import solve_netket
from .external_tn import solve_tenpy, solve_yastn
from .models import Heisenberg2D
from .observables import magnetic_order_squared
from .peps import solve_peps
from .solvers import solve_exact, solve_mps


_SOLVERS = {
    "exact": solve_exact,
    "mps": solve_mps,
    "tenpy": solve_tenpy,
    "peps": solve_peps,
    "peps-full": solve_peps,
    "peps-simple-full": solve_peps,
    "yastn": solve_yastn,
    "netket-mc": solve_netket,
}


def _emit(phase, **values):
    print(json.dumps({"phase": phase, **values}, allow_nan=False), flush=True)


def _configure_cuda(memory_mib):
    import torch

    cuda = torch.cuda
    if not cuda.is_available():
        raise ImportError("CUDA-enabled PyTorch and an available NVIDIA GPU are required")
    if memory_mib is not None and memory_mib > 0:
        total_bytes = cuda.get_device_properties(0).total_memory
        cuda.set_per_process_memory_fraction(min(memory_mib * 2**20 / total_bytes, 1.0))
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    return cuda


def _solve(case, method, options):
    base = method.removesuffix("-cuda")
    if base in ("peps", "peps-full", "peps-simple-full"):
        if method.endswith("-cuda"):
            options["device"] = "cuda"
            options["cuda_precision"] = options.pop("precision", "float64")
        if base != "peps":
            options["update"] = base.removeprefix("peps-")
    if method == "yastn-cuda":
        options["device"] = "cuda"
    if method == "netket-mc" and options.get("n_samples") is None:
        raise ValueError("netket-mc requires n_samples")

    solver = _SOLVERS.get(base)
    if solver is None:
        raise ValueError(f"unknown scaling method {method!r}")
    if case.get("time_steps") and base != "exact":
        def record_step(phase, seconds):
            _emit("step", step_phase=phase, step_seconds=seconds)

        options["step_observer"] = record_step
    model = Heisenberg2D(case["rows"], case["cols"], j1=case["j1"], j2=case["j2"])
    return solver(model, seed=case["seed"], **options)


def _state_metrics(method, state):
    if method.removesuffix("-cuda") in ("mps", "peps", "peps-full", "peps-simple-full"):
        return {"actual_bond_dim": int(state.max_bond())}
    if method == "tenpy":
        return {"actual_bond_dim": int(max(state.chi))}
    if method in ("yastn", "yastn-cuda"):
        return {"actual_bond_dim": int(max(state.get_bond_dimensions().values()))}
    if method == "netket-mc":
        return {"parameters": int(state.n_parameters)}
    return {}


def _failure_status(error):
    message = str(error).lower()
    if isinstance(error, MemoryError) or any(
        fragment in message
        for fragment in ("out of memory", "resource_exhausted", "cublas_status_alloc_failed")
    ):
        return "out_of_memory"
    if isinstance(error, ImportError) or any(
        fragment in message
        for fragment in ("cuda is unavailable", "cuda is not available", "no cuda device")
    ):
        return "unavailable"
    return "error"


def main():
    phase = "solve"
    try:
        case = json.loads(sys.argv[1])
        method = case["method"]
        options = dict(case["options"])
        cuda = _configure_cuda(case.get("device_memory_mib")) if method.endswith("-cuda") else None
        started = perf_counter()
        result = _solve(case, method, options)
        if cuda is not None:
            cuda.synchronize()
        elapsed = perf_counter() - started
        standard_error = result.energy_standard_error
        if not isfinite(result.energy_per_site):
            raise FloatingPointError("solver returned a non-finite energy")
        metrics = _state_metrics(method, result.state)
        if result.retained_sweeps is not None:
            metrics["retained_sweeps"] = json.dumps(result.retained_sweeps)
        if result.energy_checkpoints:
            metrics["energy_checkpoints"] = json.dumps([asdict(point) for point in result.energy_checkpoints])
        if cuda is not None:
            metrics["peak_device_memory_mib"] = cuda.max_memory_allocated() / 2**20
        _emit(
            "solve",
            energy_per_site=float(result.energy_per_site),
            solver_seconds=float(result.elapsed_seconds),
            solve_wall_seconds=elapsed,
            converged=None if result.converged is None else bool(result.converged),
            energy_se_per_site=None if standard_error is None else float(standard_error / result.n_sites),
            **metrics,
        )
        if case["measure_order"]:
            phase = "order"
            started = perf_counter()
            neel = magnetic_order_squared(result, boundary_bond_dim=options.get("boundary_bond_dim", 16))
            if cuda is not None:
                cuda.synchronize()
            if not isfinite(neel):
                raise FloatingPointError("measurement returned a non-finite squared Néel order")
            metrics = {} if cuda is None else {"peak_device_memory_mib": cuda.max_memory_allocated() / 2**20}
            _emit("order", neel_m2=neel, order_seconds=perf_counter() - started, **metrics)
    except Exception as error:
        status = _failure_status(error)
        _emit(
            "error", status=status, failed_phase=phase,
            detail=f"{type(error).__name__}: {error}",
        )
        if status == "error":
            print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
