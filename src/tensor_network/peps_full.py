"""Full-update evolution of finite PEPS using Quimb."""

from numbers import Integral

from quimb.tensor import FullUpdate, LocalHam2D, PEPS


def evolve_peps_full(
    state: PEPS,
    hamiltonian: LocalHam2D,
    *,
    bond_dim: int,
    steps_per_tau: int,
    taus: tuple[float, ...],
    environment_bond_dim: int = 16,
    fit_steps: int = 4,
) -> PEPS:
    """Evolve a copy with an independently capped environment at each gate."""
    for name, value in (("environment_bond_dim", environment_bond_dim), ("fit_steps", fit_steps)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    solver = FullUpdate(
        state,
        hamiltonian,
        D=int(bond_dim),
        chi=int(environment_bond_dim),
        compute_envs_every="term",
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
    for tau in taus:
        solver.evolve(int(steps_per_tau), tau=tau)
    return solver.state
