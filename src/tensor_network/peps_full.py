"""Full-update evolution of finite PEPS using Quimb."""

from numbers import Integral
from typing import Literal

from quimb.tensor import FullUpdate, LocalHam2D, PEPS

from ._step_timing import StepObserver, time_step


def _full_update_optimizer(optimize):
    if not isinstance(optimize, str) or optimize not in ("auto", "auto-hq"):
        return optimize
    from cotengra.presets import AutoHQOptimizer, AutoOptimizer

    # Avoid spawning Windows workers from notebooks and inline Python sessions.
    return (AutoHQOptimizer if optimize == "auto-hq" else AutoOptimizer)(parallel=False)


def _make_full_update(
    state: PEPS,
    hamiltonian: LocalHam2D,
    *,
    bond_dim: int,
    environment_bond_dim: int = 16,
    environment_refresh: Literal["term", "group"] = "term",
    fit_steps: int = 4,
    contract_optimize="greedy",
    step_observer: StepObserver | None = None,
    synchronize=None,
) -> FullUpdate:
    for name, value in (("environment_bond_dim", environment_bond_dim), ("fit_steps", fit_steps)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if environment_refresh not in ("term", "group"):
        raise ValueError("environment_refresh must be 'term' or 'group'.")

    solver = FullUpdate(
        state,
        hamiltonian,
        D=int(bond_dim),
        chi=int(environment_bond_dim),
        compute_envs_every=environment_refresh,
        # A fitted plaquette can cover the whole grid, leaving an empty environment.
        pre_normalize=False,
        fit_opts={
            "steps": int(fit_steps),
            "als_solver": "lstsq",
            # The optional split initializer requires a bond between the gate sites.
            # Diagonal J2 gates are fit directly in the current PEPS instead.
            "init_simple_guess": False,
        },
        ordering="sort",
        contract_optimize="greedy",
        compute_energy_final=False,
        progbar=False,
    )
    solver.contract_optimize = _full_update_optimizer(contract_optimize)
    if step_observer is not None:
        solver.sweep = time_step(solver.sweep, "fu", step_observer, synchronize)
    return solver


def evolve_peps_full(
    state: PEPS,
    hamiltonian: LocalHam2D,
    *,
    bond_dim: int,
    steps_per_tau: int,
    taus: tuple[float, ...],
    environment_bond_dim: int = 16,
    environment_refresh: Literal["term", "group"] = "term",
    fit_steps: int = 4,
    contract_optimize="greedy",
    step_observer: StepObserver | None = None,
    synchronize=None,
) -> PEPS:
    """Evolve a copy using capped boundary environments for the local fits."""
    solver = _make_full_update(
        state, hamiltonian, bond_dim=bond_dim, environment_bond_dim=environment_bond_dim,
        environment_refresh=environment_refresh, fit_steps=fit_steps, contract_optimize=contract_optimize,
        step_observer=step_observer, synchronize=synchronize,
    )
    for tau in taus:
        solver.evolve(int(steps_per_tau), tau=tau)
    return solver.state
