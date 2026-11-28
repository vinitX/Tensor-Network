"""Fixed-state PEPS measurements with Quimb's dense two-norm belief propagation."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from quimb.tensor import PEPS
from quimb.tensor.belief_propagation import D2BP

from .models import Site

LocalSupport = Site | tuple[Site, ...]


@dataclass(frozen=True)
class PEPSBPMeasurement:
    """Local expectation values and diagnostics for the shared BP messages."""

    expectations: dict[LocalSupport, float]
    converged: bool
    iterations: int
    residual: float

    @property
    def total(self) -> float:
        return sum(self.expectations.values(), 0.0)


def measure_peps_bp(
    state: PEPS,
    terms: Mapping[LocalSupport, ArrayLike],
    *,
    max_iterations: int = 200,
    tolerance: float = 1e-8,
    damping: float = 0.1,
    cluster_radius: int = 0,
) -> PEPSBPMeasurement:
    """Contract local Hermitian operators on a fixed open PEPS.

    Each operator's sites are connected by row-first paths. The paths and
    ``cluster_radius`` adjacent shells are contracted exactly, with BP messages
    supplying the environment on the boundary. The same messages are reused
    for all operators. ``residual`` measures the largest undamped message
    change during the final sweep. On loopy lattices it need not track the
    error in the expectation values.
    """
    if state.is_cyclic_x() or state.is_cyclic_y():
        raise ValueError("PEPS belief-propagation measurements require open boundaries")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, Integral)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if not isfinite(damping) or not 0 <= damping < 1:
        raise ValueError("damping must satisfy 0 <= damping < 1")
    if isinstance(cluster_radius, bool) or not isinstance(cluster_radius, Integral) or cluster_radius < 0:
        raise ValueError("cluster_radius must be a nonnegative integer")

    bp = D2BP(state, damping=damping, local_convergence=False, optimize="greedy")
    info = {}
    # With local stopping disabled, use the absolute distance criterion alone.
    # A slightly larger scheduling tolerance avoids Quimb's early stop when
    # the pending-message queue empties even though the residual is still large.
    bp.run(
        max_iterations=max_iterations,
        tol=float(np.nextafter(tolerance, np.inf)),
        tol_abs=tolerance,
        tol_rolling_diff=0.0,
        info=info,
    )

    site_tids = {site: next(iter(bp.tn.tag_map[bp.tn.site_tag(site)])) for site in state.sites}
    neighbors = bp.tn.get_tid_neighbor_map() if cluster_radius else {}
    expectations = {}
    for support, operator in terms.items():
        where = (support,) if support in site_tids else support
        if not where or any(site not in site_tids for site in where) or len(set(where)) != len(where):
            raise ValueError(f"invalid operator support {support!r}")
        first, *others = sorted(where)
        row0, col0 = first
        region = {site_tids[first]}
        for row, col in others:
            region.update(site_tids[r, col0] for r in range(min(row0, row), max(row0, row) + 1))
            region.update(site_tids[row, c] for c in range(min(col0, col), max(col0, col) + 1))
        for _ in range(cluster_radius):
            expanded = {neighbor for tid in region for neighbor in neighbors.get(tid, ())}
            if expanded <= region:
                break
            region.update(expanded)

        rho = bp.partial_trace(where, tids_region=sorted(region), optimize="greedy")
        value = np.real_if_close(np.trace(rho @ np.asarray(operator).reshape(rho.shape)))
        if not np.isfinite(value):
            raise FloatingPointError(f"non-finite belief-propagation expectation at {support!r}")
        if np.iscomplexobj(value):
            raise ValueError(f"expected a real expectation value at {support!r}")
        expectations[support] = float(value)

    return PEPSBPMeasurement(
        expectations=expectations,
        converged=bool(info["converged"]),
        iterations=int(info["iterations"]),
        residual=max(float(info["max_mdiff"]), 0.0),
    )
