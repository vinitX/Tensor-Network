import importlib.util
import unittest

import numpy as np
from quimb.tensor import PEPS

from tensor_network import Heisenberg2D
from tensor_network.external_tn import _yastn_spin_api
from tensor_network.peps_yastn import _to_yastn_peps, measure_peps_yastn_boundary


@unittest.skipUnless(importlib.util.find_spec("yastn"), "YASTN is an optional dependency")
class YastnBoundaryTests(unittest.TestCase):
    def test_same_complex_rectangular_state_and_energy(self):
        model = Heisenberg2D(3, 2, j2=0.5)
        state = PEPS.rand(3, 2, bond_dim=2, dtype="complex128", seed=42)
        dense = np.asarray(state.to_dense()).reshape(-1)
        spin, fpeps = _yastn_spin_api()
        converted = _to_yastn_peps(state, spin.config, fpeps)
        # YASTN's dense representation lists columns before rows.
        order = sorted(model.sites, key=lambda site: (site[1], site[0]))
        permutation = [order.index(site) for site in model.sites]
        actual = converted.to_tensor().to_numpy().transpose(permutation).reshape(-1)
        np.testing.assert_allclose(actual, dense, atol=1e-12)

        expected = np.vdot(dense, model.sparse_hamiltonian() @ dense) / np.vdot(dense, dense)
        energy = measure_peps_yastn_boundary(state, model, boundary_bond_dim=16)
        self.assertAlmostEqual(energy, expected.real, places=12)
