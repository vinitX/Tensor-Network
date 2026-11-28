import unittest
from collections import Counter

import numpy as np

from tensor_network.solvers import solve_exact, solve_mps
from tensor_network.toric import ToricCode2D


class ToricCodeTests(unittest.TestCase):
    def test_periodic_edge_geometry(self):
        model = ToricCode2D(2, 3)
        self.assertEqual(model.n_sites, 12)
        self.assertEqual(len(set(model.sites)), model.n_sites)
        self.assertEqual(
            set(model.stars[0]), {(0, 0, "h"), (0, 0, "v"), (0, 2, "h"), (1, 0, "v")}
        )
        self.assertEqual(
            set(model.plaquettes[-1]), {(1, 2, "h"), (1, 0, "v"), (0, 2, "h"), (1, 2, "v")}
        )
        for supports in (model.stars, model.plaquettes):
            self.assertEqual(
                Counter(edge for support in supports for edge in support),
                Counter({site: 2 for site in model.sites}),
            )
            self.assertTrue(all(len(set(support)) == 4 for support in supports))
        for star in model.stars:
            self.assertTrue(all(len(set(star).intersection(p)) in (0, 2) for p in model.plaquettes))
        self.assertEqual(model.ordered_sites()[-2:], ((1, 0, "h"), (1, 0, "v")))

    def test_small_torus_stabilizer_spectrum_and_state(self):
        model = ToricCode2D(2, 2, j_star=0.75, j_plaquette=1.25)
        reference = model.stabilizer_reference()
        hamiltonian = model.sparse_hamiltonian()
        state = model.stabilizer_state()
        self.assertAlmostEqual(np.linalg.norm(state), 1.0)
        self.assertEqual(np.count_nonzero(state), 8)
        np.testing.assert_allclose(hamiltonian @ state, reference.ground_energy * state)

        energies = np.linalg.eigvalsh(hamiltonian.toarray())
        np.testing.assert_allclose(energies[:4], -8.0)
        self.assertEqual(reference.ground_energy, -8.0)
        self.assertEqual(reference.ground_degeneracy, 4)
        self.assertEqual(reference.independent_stabilizers, 6)
        self.assertAlmostEqual(energies[4] - energies[0], reference.gap)

    def test_snake_mpo_and_stabilizer_state_match_sparse_hamiltonian(self):
        model = ToricCode2D(2, 2)
        sparse = model.sparse_hamiltonian(order="snake")
        np.testing.assert_allclose(model.mpo_hamiltonian().to_dense(), sparse.toarray())
        state = model.stabilizer_state(order="snake")
        np.testing.assert_allclose(sparse @ state, -8.0 * state)

    def test_mps_and_lanczos_against_stabilizer_ground_energy(self):
        model = ToricCode2D(2, 2)
        reference = model.stabilizer_reference()
        exact = solve_exact(model)
        mps = solve_mps(model, bond_dims=(8, 16), max_sweeps=12)
        self.assertAlmostEqual(exact.energy, reference.ground_energy)
        self.assertAlmostEqual(mps.energy, reference.ground_energy)

    def test_rejects_invalid_dimensions_couplings_and_dense_limits(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            ToricCode2D(1, 3)
        with self.assertRaisesRegex(ValueError, "positive"):
            ToricCode2D(2, 3, j_plaquette=0)
        with self.assertRaisesRegex(ValueError, "limited to 8 sites"):
            ToricCode2D(2, 3).stabilizer_state(max_sites=8)
