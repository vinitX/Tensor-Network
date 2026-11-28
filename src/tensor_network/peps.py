"""Finite PEPS ground-state solver using Quimb's simple update."""

from math import isfinite
from numbers import Integral
from time import perf_counter

from quimb.tensor import PEPS, SimpleUpdate

from .models import Heisenberg2D
from .result import GroundStateResult


def solve_peps(
    model: Heisenberg2D,
    *,
    bond_dim: int = 2,
    boundary_bond_dim: int = 16,
    steps_per_tau: int = 20,
    taus: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01),
    seed: int = 0,
) -> GroundStateResult:
    """Evolve a finite open PEPS on a rectangle of at least 2 × 2 sites.

    ``bond_dim`` controls the PEPS during imaginary-time evolution.
    ``boundary_bond_dim`` controls the approximate contraction used to
    estimate total energy on the final state. Each time step in ``taus``
    is used for ``steps_per_tau`` sweeps.
    """
    if model.rows < 2 or model.cols < 2:
        raise ValueError("PEPS requires at least two rows and two columns.")
    for name, value in (
        ("bond_dim", bond_dim),
        ("boundary_bond_dim", boundary_bond_dim),
        ("steps_per_tau", steps_per_tau),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not taus or any(not isfinite(tau) or tau <= 0 for tau in taus):
        raise ValueError("taus must contain finite positive time steps.")

    start = perf_counter()
    hamiltonian = model.peps_hamiltonian()
    initial_state = PEPS.rand(model.rows, model.cols, bond_dim=int(bond_dim), seed=seed)
    solver = SimpleUpdate(
        initial_state,
        hamiltonian,
        D=int(bond_dim),
        ordering="sort",
        compute_energy_final=False,
        progbar=False,
    )
    for tau in taus:
        solver.evolve(steps_per_tau, tau=tau)

    state = solver.state
    energy = float(
        state.compute_local_expectation(
            hamiltonian.terms,
            max_bond=int(boundary_bond_dim),
            cutoff=0.0,
            normalized=True,
            contract_optimize="greedy",
        )
    )
    if not isfinite(energy):
        raise FloatingPointError("PEPS returned a non-finite energy.")
    return GroundStateResult(
        method="peps",
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=state,
        site_order=model.sites,
    )
