"""Magnetic correlations of spin-1/2 ground states."""

from collections.abc import Sequence
from itertools import combinations
from math import pi

import numpy as np
import quimb as qu

from .peps_measurement import _boundary_expectation
from .result import GroundStateResult


def _product_peps_correlations(state, sites) -> np.ndarray:
    vectors = np.stack([np.asarray(state[site].data).reshape(2) for site in sites])
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("cannot measure a PEPS with a zero local state")
    vectors = vectors / norms[:, None]
    spin = np.stack([qu.spin_operator(axis, S=0.5) for axis in "xyz"])
    moments = np.einsum("ni,aij,nj->na", vectors.conj(), spin, vectors).real
    correlations = moments @ moments.T
    np.fill_diagonal(correlations, 0.75)
    return correlations


def spin_correlations(
    result: GroundStateResult,
    *,
    boundary_bond_dim: int = 16,
) -> np.ndarray:
    """Return the spin-dot-spin matrix in the result's 2D vertex order.

    The diagonal is 3/4 for spin 1/2. PEPS estimates use the specified
    boundary bond cap. All-pairs measurements can be expensive.
    """
    n = result.n_sites
    if np.shape(result.site_order) != (n, 2):
        raise ValueError("spin correlations require (row, column) vertex spins")

    state = result.state
    if result.method == "tenpy":
        from .external_tn import tenpy_spin_correlations

        return tenpy_spin_correlations(state)
    if result.method in ("yastn", "yastn-cuda"):
        from .external_tn import yastn_spin_correlations

        return yastn_spin_correlations(state, result.site_order, boundary_bond_dim)
    if result.method == "netket":
        from .comparison import netket_spin_correlations

        return netket_spin_correlations(state)

    exchange = qu.ham_heis(2, cyclic=False)
    pairs = tuple(combinations(range(n), 2))
    if result.method in ("exact", "qiskit"):
        dims = [2] * n
        values = {pair: np.trace(exchange @ qu.ptr(state, dims, pair)) for pair in pairs}
    elif result.method == "mps":
        terms = dict.fromkeys(pairs, exchange)
        values = state.compute_local_expectation(
            terms, normalized=True, return_all=True, optimize="greedy"
        )
    elif result.method.removesuffix("-cuda") in ("peps", "peps-full", "peps-simple-full"):
        sites = result.site_order
        if state.max_bond() == 1:
            return _product_peps_correlations(state, sites)
        coordinate_pairs = tuple((sites[i], sites[j]) for i, j in pairs)
        coordinate_values = _boundary_expectation(
            state,
            dict.fromkeys(coordinate_pairs, exchange),
            boundary_bond_dim,
            return_all=True,
        )
        values = {pair: coordinate_values[key] for pair, key in zip(pairs, coordinate_pairs)}
    else:
        raise ValueError(f"unsupported ground-state method {result.method!r}")

    correlations = 0.75 * np.eye(n)
    for (i, j), value in values.items():
        correlations[i, j] = correlations[j, i] = float(np.real_if_close(value))
    return correlations


def magnetic_orders_squared(
    result: GroundStateResult,
    wavevectors: Sequence[tuple[float, float]],
    *,
    boundary_bond_dim: int = 16,
) -> np.ndarray:
    """Return S(q)/N at each wavevector using a single correlation measurement."""
    momenta = np.asarray(wavevectors, dtype=float)
    if momenta.ndim != 2 or momenta.shape[1] != 2 or not np.isfinite(momenta).all():
        raise ValueError("wavevectors must be a sequence of finite (row, column) pairs")

    correlations = spin_correlations(result, boundary_bond_dim=boundary_bond_dim)
    sites = np.asarray(result.site_order, dtype=float)
    phases = np.exp(1j * (sites @ momenta.T))
    return np.einsum("im,ij,jm->m", phases.conj(), correlations, phases).real / result.n_sites**2


def magnetic_order_squared(
    result: GroundStateResult,
    wavevector: tuple[float, float] = (pi, pi),
    *,
    boundary_bond_dim: int = 16,
) -> float:
    """Return S(q)/N at (pi, pi) for Néel order or a supplied wavevector."""
    return float(magnetic_orders_squared(result, (wavevector,), boundary_bond_dim=boundary_bond_dim)[0])
