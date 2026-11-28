"""Measure a Quimb PEPS with YASTN's independent boundary-MPS contraction."""

from math import isfinite

import numpy as np
from quimb.tensor import PEPS

from .external_tn import _validate_positive_integers, _yastn_pair_correlations, _yastn_spin_api
from .models import Heisenberg2D


def measure_peps_yastn_boundary(
    state: PEPS, model: Heisenberg2D, *, boundary_bond_dim: int
) -> float:
    """Estimate the energy after re-expressing the same open PEPS in YASTN."""
    _validate_positive_integers(boundary_bond_dim=boundary_bond_dim)
    if (state.Lx, state.Ly) != (model.rows, model.cols):
        raise ValueError("the PEPS and model must use the same lattice dimensions")
    spin, fpeps = _yastn_spin_api()
    converted = _to_yastn_peps(state, spin.config, fpeps)
    pairs = [(a, b) for a, b, _ in model.bonds]
    correlations = _yastn_pair_correlations(converted, pairs, boundary_bond_dim, spin, fpeps)
    energy = sum(coupling * correlations[a, b] for a, b, coupling in model.bonds)
    if not isfinite(energy):
        raise FloatingPointError("YASTN boundary MPS returned a non-finite PEPS energy")
    return energy


def _to_yastn_peps(state: PEPS, config, fpeps):
    from yastn import Tensor

    geometry = fpeps.SquareLattice(dims=(state.Lx, state.Ly), boundary="obc")
    dtype = "complex128" if np.issubdtype(state.dtype, np.complexfloating) else "float64"
    tensors = {}
    for row, col in state.sites:
        site = row, col
        tensor = state[site]
        indices = []
        dimensions = []
        # YASTN orders the legs top, left, bottom, right, physical.
        for dr, dc in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            r, c = row + dr, col + dc
            if 0 <= r < state.Lx and 0 <= c < state.Ly:
                bonds = tensor.bonds(state[r, c])
                if len(bonds) != 1:
                    raise ValueError("YASTN boundary MPS requires one bond per open PEPS edge")
                bond, = bonds
                indices.append(bond)
                dimensions.append(tensor.ind_size(bond))
            else:
                dimensions.append(1)
        physical = state.site_ind(site)
        indices.append(physical)
        dimensions.append(tensor.ind_size(physical))
        if len(indices) != tensor.ndim or dimensions[-1] != 2:
            raise ValueError("YASTN boundary MPS requires an open spin-1/2 PEPS")
        array = np.asarray(tensor.transpose(*indices).data).reshape(dimensions)
        converted = Tensor(config=config, s=(-1, 1, 1, -1, 1), dtype=dtype)
        converted.set_block(Ds=dimensions, val=array)
        tensors[site] = converted
    return fpeps.Peps(geometry, tensors)
