"""Magnetic correlations of spin-1/2 ground states."""

from itertools import combinations
from math import cos, isfinite, pi

import numpy as np
import quimb as qu

from .result import GroundStateResult


def magnetic_order_squared(
    result: GroundStateResult,
    wavevector: tuple[float, float] = (pi, pi),
    *,
    boundary_bond_dim: int = 16,
) -> float:
    """Return S(q)/N using all spin-dot-spin correlations and self terms.

    Wavevector components follow the lattice's (row, column) convention.
    Use (pi, pi) for Néel order and (pi, 0) or (0, pi) for stripe order.
    The PEPS estimate uses a boundary contraction with the given bond cap.
    Measuring all pairs can be expensive on large lattices.
    """
    q_row, q_col = wavevector
    if not (isfinite(q_row) and isfinite(q_col)):
        raise ValueError("wavevector components must be finite")

    n = result.n_sites
    state = result.state
    exchange = qu.ham_heis(2, cyclic=False)
    weights = {}
    for i, j in combinations(range(n), 2):
        row_a, col_a = result.site_order[i]
        row_b, col_b = result.site_order[j]
        weights[i, j] = cos(q_row * (row_a - row_b) + q_col * (col_a - col_b))

    if result.method == "exact":
        total = sum(
            weight * np.trace(exchange @ qu.ptr(state, [2] * n, (i, j)))
            for (i, j), weight in weights.items()
        )
    elif result.method == "mps":
        terms = {pair: weight * exchange for pair, weight in weights.items()}
        total = state.compute_local_expectation(terms, normalized=True, optimize="greedy")
    elif result.method == "peps":
        terms = {
            (result.site_order[i], result.site_order[j]): weight * exchange
            for (i, j), weight in weights.items()
        }
        total = state.compute_local_expectation(
            terms,
            max_bond=boundary_bond_dim,
            cutoff=0.0,
            normalized=True,
            contract_optimize="greedy",
        )
    else:
        raise ValueError(f"unsupported ground-state method {result.method!r}")

    # S·S is 3/4 on one spin-1/2 site; distinct pairs occur twice in S(q).
    return float(np.real_if_close(0.75 * n + 2 * total)) / n**2
