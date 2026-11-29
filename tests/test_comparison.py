import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from tensor_network import Heisenberg2D, solve_exact
from tensor_network.comparison import netket_spin_correlations, solve_netket, solve_qiskit


class OptionalComparisonTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("netket"), "requires the NetKet extra")
    def test_netket_sector_state_matches_common_hamiltonian(self):
        model = Heisenberg2D(2, 2, j2=0.4)
        result = solve_netket(model, iterations=3)

        sector = np.asarray(result.state.hilbert.all_states())
        basis_indices = (sector < 0) @ (2 ** np.arange(model.n_sites - 1, -1, -1))
        state = np.zeros(2**model.n_sites, dtype=complex)
        state[basis_indices] = result.state.to_array()
        energy = np.vdot(state, model.sparse_hamiltonian() @ state).real

        self.assertEqual(result.site_order, model.sites)
        self.assertIsNone(result.energy_standard_error)
        self.assertAlmostEqual(result.energy, energy)

        correlations = netket_spin_correlations(result.state)
        indices = {site: i for i, site in enumerate(model.sites)}
        self.assertAlmostEqual(
            result.energy,
            sum(coupling * correlations[indices[a], indices[b]] for a, b, coupling in model.bonds),
        )

    @unittest.skipUnless(importlib.util.find_spec("netket"), "requires the NetKet extra")
    def test_netket_sampled_chain_returns_finite_standard_error(self):
        result = solve_netket(
            Heisenberg2D(1, 3), iterations=3, n_samples=64, measurement_samples=256, chunk_size=32,
        )

        self.assertEqual(result.state.n_samples, 256)
        self.assertEqual(result.state.chunk_size, 32)
        self.assertTrue(np.isfinite(result.energy))
        self.assertIsNotNone(result.energy_standard_error)
        self.assertTrue(np.isfinite(result.energy_standard_error))
        self.assertGreaterEqual(result.energy_standard_error, 0.0)

    @unittest.skipUnless(importlib.util.find_spec("netket"), "requires the NetKet extra")
    def test_netket_marshall_initialization_applies_the_checkerboard_phase(self):
        import netket as nk

        model = Heisenberg2D(2, 3, j2=0.5)
        with patch.object(nk.driver.VMC, "run"):
            random = solve_netket(model, iterations=1)
            marshall = solve_netket(model, iterations=1, initialization="marshall")

        sector = np.asarray(random.state.hilbert.all_states())
        sublattice = [(row + col) % 2 == 0 for row, col in model.sites]
        phase = np.exp(-0.5j * np.pi * sector[:, sublattice].sum(axis=1))
        np.testing.assert_allclose(marshall.state.to_array(), phase * random.state.to_array(), atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("qiskit"), "requires the Qiskit extra")
    def test_qiskit_state_matches_common_hamiltonian(self):
        model = Heisenberg2D(2, 3, j2=0.4)
        result = solve_qiskit(model, reps=1, max_iterations=3)
        expected = np.vdot(result.state, model.sparse_hamiltonian() @ result.state).real

        self.assertEqual(result.site_order, model.sites)
        self.assertAlmostEqual(np.linalg.norm(result.state), 1.0)
        self.assertAlmostEqual(result.energy, expected)
        self.assertGreaterEqual(result.energy + 1e-10, solve_exact(model).energy)

    @unittest.skipUnless(importlib.util.find_spec("qiskit"), "requires the Qiskit extra")
    def test_qiskit_diagonal_only_odd_square_stays_in_minimum_sz_sector(self):
        model = Heisenberg2D(3, 3, j1=0.0, j2=1.0)
        result = solve_qiskit(model, reps=1, max_iterations=4)

        off_sector = [
            amplitude for index, amplitude in enumerate(result.state)
            if index.bit_count() != model.n_sites // 2
        ]
        self.assertLess(np.linalg.norm(off_sector), 1e-10)
        self.assertLess(result.energy, -1.5)
