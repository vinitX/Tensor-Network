"""Finite PEPS ground-state solver using Quimb's update algorithms."""

from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Literal

from quimb.tensor import LocalHam2D, PEPS, SimpleUpdate

from .models import Heisenberg2D
from .peps_measurement import _boundary_expectation
from .result import GroundStateResult


def _validate_peps_inputs(
    model: Heisenberg2D,
    bond_dim: int,
    boundary_bond_dim: int,
    steps_per_tau: int,
    taus: tuple[float, ...],
) -> None:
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


def _evolve_peps_simple(
    state: PEPS,
    hamiltonian: LocalHam2D,
    *,
    bond_dim: int,
    steps_per_tau: int,
    taus: tuple[float, ...],
) -> PEPS:
    solver = SimpleUpdate(
        state,
        hamiltonian,
        D=int(bond_dim),
        ordering="sort",
        compute_energy_final=False,
        progbar=False,
    )
    for tau in taus:
        solver.evolve(steps_per_tau, tau=tau)
    return solver.state


def solve_peps(
    model: Heisenberg2D,
    *,
    bond_dim: int = 2,
    boundary_bond_dim: int = 16,
    steps_per_tau: int | None = None,
    taus: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01),
    seed: int = 0,
    update: Literal["simple", "full"] = "simple",
    full_update_environment_bond_dim: int = 16,
    full_update_fit_steps: int = 4,
) -> GroundStateResult:
    """Evolve a finite open PEPS on a rectangle of at least 2 × 2 sites.

    ``bond_dim`` controls the PEPS during imaginary-time evolution.
    ``boundary_bond_dim`` controls the approximate contraction used to
    estimate total energy on the final state. Each time step in ``taus``
    is used for ``steps_per_tau`` sweeps (20 for simple update and 4 for
    full update by default). Full update uses a separate environment bond
    dimension and local fit budget during optimization.
    """
    if update not in ("simple", "full"):
        raise ValueError("update must be 'simple' or 'full'")
    if steps_per_tau is None:
        steps_per_tau = 20 if update == "simple" else 4
    _validate_peps_inputs(model, bond_dim, boundary_bond_dim, steps_per_tau, taus)

    start = perf_counter()
    hamiltonian = model.peps_hamiltonian()
    initial_state = PEPS.rand(model.rows, model.cols, bond_dim=int(bond_dim), seed=seed)
    if update == "simple":
        state = _evolve_peps_simple(
            initial_state, hamiltonian, bond_dim=bond_dim, steps_per_tau=steps_per_tau,
            taus=taus,
        )
    else:
        from .peps_full import evolve_peps_full

        state = evolve_peps_full(
            initial_state, hamiltonian, bond_dim=bond_dim,
            environment_bond_dim=full_update_environment_bond_dim,
            steps_per_tau=steps_per_tau, taus=taus, fit_steps=full_update_fit_steps,
        )

    energy = float(_boundary_expectation(state, hamiltonian.terms, boundary_bond_dim))
    if not isfinite(energy):
        raise FloatingPointError("PEPS returned a non-finite energy.")
    return GroundStateResult(
        method="peps" if update == "simple" else "peps-full",
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=state,
        site_order=model.sites,
    )
