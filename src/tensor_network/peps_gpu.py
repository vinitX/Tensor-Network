"""CUDA availability and the Simple Update compatibility entry point."""

from typing import Literal

from .models import Heisenberg2D
from .peps import _DEFAULT_TAUS, solve_peps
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
    taus: tuple[float, ...] = _DEFAULT_TAUS,
    seed: int = 0,
    precision: Literal["float64", "float32"] = "float64",
) -> GroundStateResult:
    """Evolve and measure an open PEPS using Torch CUDA.

    Float64 and the seeded initial NumPy state match the CPU solver's
    defaults. The returned PEPS uses NumPy for shared measurements.
    Elapsed time includes both transfers and synchronized CUDA execution.
    """
    return solve_peps(
        model, bond_dim=bond_dim, boundary_bond_dim=boundary_bond_dim,
        steps_per_tau=steps_per_tau, taus=taus, seed=seed,
        device="cuda", cuda_precision=precision,
    )
