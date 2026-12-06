"""Energy measurements on a fixed finite PEPS."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Literal

import numpy as np
from quimb.tensor import PEPS

from .models import Heisenberg2D

PEPSContraction = Literal["boundary-mps", "yastn-boundary-mps", "bp", "exact"]
PEPS_CONTRACTIONS = ("boundary-mps", "yastn-boundary-mps", "bp", "exact")


@dataclass(frozen=True)
class PEPSEnergyMeasurement:
    """Normalized energy, measurement time, and BP fixed-point diagnostics."""

    contraction: PEPSContraction
    energy: float
    n_sites: int
    elapsed_seconds: float
    bp_converged: bool | None = None
    bp_iterations: int | None = None
    bp_residual: float | None = None

    @property
    def energy_per_site(self) -> float:
        return self.energy / self.n_sites


def _boundary_expectation(state: PEPS, terms, boundary_bond_dim: int, *, return_all=False, optimize="greedy"):
    return state.compute_local_expectation(
        terms,
        max_bond=int(boundary_bond_dim),
        cutoff=0.0,
        normalized=True,
        return_all=return_all,
        contract_optimize=optimize,
    )


def measure_peps_energy(
    model: Heisenberg2D,
    state: PEPS,
    *,
    contraction: PEPSContraction = "boundary-mps",
    boundary_bond_dim: int = 16,
    exact_max_sites: int = 16,
    bp_max_iterations: int = 200,
    bp_tolerance: float = 1e-8,
    bp_damping: float = 0.1,
    bp_cluster_radius: int = 0,
) -> PEPSEnergyMeasurement:
    """Measure the same PEPS with boundary MPS, loopy BP, or exact contraction.

    BP diagnostics describe message convergence. The estimate can retain
    contraction error after the messages converge. Increasing the cluster
    radius includes more neighboring tensors in the exact local overlap.
    """
    if (state.Lx, state.Ly) != (model.rows, model.cols):
        raise ValueError("PEPS dimensions must match the model")
    if contraction not in PEPS_CONTRACTIONS:
        raise ValueError(f"unknown PEPS contraction {contraction!r}")
    if contraction in ("boundary-mps", "yastn-boundary-mps"):
        if min(model.rows, model.cols) < 2:
            raise ValueError("boundary-MPS measurement requires at least two rows and two columns")
        if (
            isinstance(boundary_bond_dim, bool)
            or not isinstance(boundary_bond_dim, Integral)
            or boundary_bond_dim < 1
        ):
            raise ValueError("boundary_bond_dim must be a positive integer")
    if contraction == "exact":
        if (
            isinstance(exact_max_sites, bool)
            or not isinstance(exact_max_sites, Integral)
            or exact_max_sites < 1
        ):
            raise ValueError("exact_max_sites must be a positive integer")
        if model.n_sites > exact_max_sites:
            raise ValueError(f"exact PEPS contraction is limited to {exact_max_sites} sites for this run")

    terms = model.peps_hamiltonian().terms
    start = perf_counter()
    bp = None
    if contraction == "boundary-mps":
        value = _boundary_expectation(state, terms, boundary_bond_dim)
    elif contraction == "yastn-boundary-mps":
        from .peps_yastn import measure_peps_yastn_boundary

        value = measure_peps_yastn_boundary(state, model, boundary_bond_dim=boundary_bond_dim)
    elif contraction == "bp":
        from .peps_bp import measure_peps_bp

        bp = measure_peps_bp(
            state, terms, max_iterations=bp_max_iterations, tolerance=bp_tolerance,
            damping=bp_damping, cluster_radius=bp_cluster_radius,
        )
        value = bp.total
    else:
        value = state.compute_local_expectation_exact(terms, optimize="greedy", normalized=True)

    energy = float(np.real_if_close(value))
    if not isfinite(energy):
        raise FloatingPointError(f"{contraction} returned a non-finite PEPS energy")
    return PEPSEnergyMeasurement(
        contraction=contraction,
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        bp_converged=bp.converged if bp is not None else None,
        bp_iterations=bp.iterations if bp is not None else None,
        bp_residual=bp.residual if bp is not None else None,
    )
