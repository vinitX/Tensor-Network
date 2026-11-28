"""Finite-lattice ground-state benchmarks for quantum spin models."""

from .models import Heisenberg2D
from .observables import magnetic_order_squared
from .peps import solve_peps
from .result import GroundStateResult
from .solvers import solve_exact, solve_mps

__all__ = [
    "GroundStateResult",
    "Heisenberg2D",
    "magnetic_order_squared",
    "solve_exact",
    "solve_mps",
    "solve_peps",
]
