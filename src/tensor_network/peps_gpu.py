"""CUDA evaluation of Quimb's finite-PEPS simple-update solver."""

from math import isfinite
from time import perf_counter
from typing import Literal

from quimb.tensor import PEPS

from .models import Heisenberg2D
from .peps import _evolve_peps_simple, _validate_peps_inputs
from .peps_measurement import _boundary_expectation
from .result import GroundStateResult


def _require_torch_cuda():
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "CUDA solvers require a CUDA-enabled PyTorch installation. "
            "See https://pytorch.org/get-started/locally/."
        ) from error
    if not torch.cuda.is_available():
        raise ImportError(
            "PyTorch cannot access a CUDA device. Check the PyTorch build and NVIDIA driver."
        )
    return torch


def solve_peps_cuda(
    model: Heisenberg2D,
    *,
    bond_dim: int = 2,
    boundary_bond_dim: int = 16,
    steps_per_tau: int = 20,
    taus: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01),
    seed: int = 0,
    precision: Literal["float64", "float32"] = "float64",
) -> GroundStateResult:
    """Evolve and measure an open PEPS using Torch CUDA.

    Float64 and the seeded initial NumPy state match the CPU solver's
    defaults. The returned PEPS uses NumPy for shared measurements.
    Elapsed time includes both transfers and synchronized CUDA execution.
    """
    _validate_peps_inputs(model, bond_dim, boundary_bond_dim, steps_per_tau, taus)
    if precision not in ("float64", "float32"):
        raise ValueError("precision must be 'float64' or 'float32'")
    torch = _require_torch_cuda()
    dtype = getattr(torch, precision)
    device = torch.device("cuda")

    def to_cuda(array):
        return torch.as_tensor(array, dtype=dtype, device=device)

    torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.no_grad():
        state = PEPS.rand(model.rows, model.cols, bond_dim=int(bond_dim), seed=seed)
        hamiltonian = model.peps_hamiltonian()
        state.apply_to_arrays(to_cuda)
        hamiltonian.apply_to_arrays(to_cuda)
        state = _evolve_peps_simple(
            state, hamiltonian, bond_dim=bond_dim, steps_per_tau=steps_per_tau, taus=taus,
        )
        energy = float(_boundary_expectation(state, hamiltonian.terms, boundary_bond_dim))
        state.apply_to_arrays(lambda tensor: tensor.cpu().numpy())
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    if not isfinite(energy):
        raise FloatingPointError("CUDA PEPS returned a non-finite energy.")

    return GroundStateResult(
        method="peps-cuda",
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=elapsed,
        state=state,
        site_order=model.sites,
    )
