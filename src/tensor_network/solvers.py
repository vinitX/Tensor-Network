"""Exact and matrix-product-state ground-state solvers."""

from collections.abc import Sequence
from math import isfinite
from numbers import Integral
from time import perf_counter

import numpy as np
import quimb.tensor as qtn
from scipy.sparse.linalg import eigsh

from ._step_timing import StepObserver, time_step
from .models import SiteOrder, SpinHamiltonian
from .result import GroundStateResult


def solve_exact(
    model: SpinHamiltonian, *, max_sites: int = 16, seed: int = 0
) -> GroundStateResult:
    """Solve in the full spin basis in the model's row-major site order."""
    if isinstance(max_sites, bool) or not isinstance(max_sites, Integral) or max_sites < 2:
        raise ValueError("max_sites must be an integer of at least two")
    if model.n_sites > max_sites:
        raise ValueError(f"exact diagonalization is limited to {max_sites} sites for this run")

    start = perf_counter()
    hamiltonian = model.sparse_hamiltonian()
    initial = np.random.default_rng(seed).standard_normal(hamiltonian.shape[0])
    energies, states = eigsh(hamiltonian, k=1, which="SA", v0=initial)
    return GroundStateResult(
        method="exact",
        energy=float(energies[0]),
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=states[:, 0],
        site_order=model.sites,
        converged=True,
    )


def solve_mps(
    model: SpinHamiltonian,
    *,
    bond_dims: Sequence[int] = (8, 16, 32),
    cutoff: float = 1e-10,
    max_sweeps: int = 12,
    tolerance: float = 1e-8,
    order: SiteOrder = "snake",
    seed: int = 0,
    step_observer: StepObserver | None = None,
) -> GroundStateResult:
    """Run two-site DMRG on a lattice flattened in the chosen site order."""
    bond_dims = tuple(bond_dims)
    if not bond_dims or any(
        isinstance(dim, bool) or not isinstance(dim, Integral) or dim < 1 for dim in bond_dims
    ):
        raise ValueError("bond_dims must contain positive integers")
    if isinstance(max_sweeps, bool) or not isinstance(max_sweeps, Integral) or max_sweeps < 1:
        raise ValueError("max_sweeps must be a positive integer")
    if not isfinite(cutoff) or cutoff < 0 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("cutoff must be nonnegative and tolerance must be positive, both finite")

    start = perf_counter()
    mpo = model.mpo_hamiltonian(order)
    initial = qtn.MPS_rand_state(
        model.n_sites, bond_dim=bond_dims[0], phys_dim=2, seed=seed, dtype="float64"
    )
    dmrg = qtn.DMRG2(mpo, p0=initial, bond_dims=bond_dims, cutoffs=cutoff)
    if step_observer is not None:
        dmrg.sweep = time_step(dmrg.sweep, "dmrg", step_observer)
    converged = dmrg.solve(tol=tolerance, max_sweeps=max_sweeps, verbosity=0)
    return GroundStateResult(
        method="mps",
        energy=float(dmrg.energy.real),
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=dmrg.state,
        site_order=model.ordered_sites(order),
        converged=bool(converged),
    )
