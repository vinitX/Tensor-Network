"""Finite-lattice ground-state benchmarks for quantum spin models."""

from .comparison import solve_netket, solve_qiskit
from .external_tn import solve_tenpy, solve_yastn
from .models import Heisenberg2D, SpinHamiltonian
from .observables import magnetic_order_squared, magnetic_orders_squared, spin_correlations
from .peps import solve_peps
from .peps_gpu import solve_peps_cuda
from .peps_measurement import PEPSEnergyMeasurement, measure_peps_energy
from .result import GroundStateResult
from .solvers import solve_exact, solve_mps
from .toric import ToricCode2D, ToricCodeReference

__all__ = [
    "GroundStateResult",
    "Heisenberg2D",
    "PEPSEnergyMeasurement",
    "SpinHamiltonian",
    "ToricCode2D",
    "ToricCodeReference",
    "magnetic_order_squared",
    "magnetic_orders_squared",
    "measure_peps_energy",
    "solve_exact",
    "solve_mps",
    "solve_netket",
    "solve_peps",
    "solve_peps_cuda",
    "solve_qiskit",
    "solve_tenpy",
    "solve_yastn",
    "spin_correlations",
]
