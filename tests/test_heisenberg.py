import unittest

import numpy as np
from quimb.tensor import PEPS

from tensor_network import (
    GroundStateResult,
    Heisenberg2D,
    magnetic_order_squared,
    solve_exact,
    solve_mps,
    solve_peps,
)


class HeisenbergModelTests(unittest.TestCase):
    def test_rectangular_geometry_and_snake_order(self):
        model = Heisenberg2D(3, 2, j1=1.0, j2=0.3)

        self.assertEqual(model.n_sites, 6)
        self.assertEqual(model.sites, ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)))
        self.assertEqual(model.ordered_sites("row-major"), model.sites)
        self.assertEqual(
            model.ordered_sites(), ((0, 0), (0, 1), (1, 1), (1, 0), (2, 0), (2, 1))
        )

        actual = {(frozenset((a, b)), coupling) for a, b, coupling in model.bonds}
        nearest = [
            ((0, 0), (0, 1)), ((1, 0), (1, 1)), ((2, 0), (2, 1)),
            ((0, 0), (1, 0)), ((0, 1), (1, 1)), ((1, 0), (2, 0)), ((1, 1), (2, 1)),
        ]
        diagonal = [
            ((0, 0), (1, 1)), ((0, 1), (1, 0)), ((1, 0), (2, 1)), ((1, 1), (2, 0)),
        ]
        expected = {(frozenset(pair), 1.0) for pair in nearest}
        expected.update((frozenset(pair), 0.3) for pair in diagonal)
        self.assertEqual(actual, expected)
        self.assertEqual(len(model.bonds), len(expected))

    def test_open_square_exact_energy(self):
        result = solve_exact(Heisenberg2D(2, 2))

        self.assertEqual(result.n_sites, 4)
        self.assertAlmostEqual(result.energy, -2.0)
        self.assertAlmostEqual(result.energy_per_site, -0.5)
        self.assertAlmostEqual(magnetic_order_squared(result), 0.5)

    def test_dimer_singlet_and_triplets(self):
        hamiltonian = Heisenberg2D(1, 2, j1=2.0).sparse_hamiltonian()

        np.testing.assert_allclose(
            np.linalg.eigvalsh(hamiltonian.toarray()), [-1.5, 0.5, 0.5, 0.5]
        )

    def test_snake_hamiltonian_matches_row_major_spectrum(self):
        model = Heisenberg2D(3, 2, j2=0.3)
        row_major = model.sparse_hamiltonian(order="row-major").toarray()
        snake = model.sparse_hamiltonian(order="snake").toarray()

        self.assertFalse(np.array_equal(snake, row_major))
        np.testing.assert_allclose(
            np.linalg.eigvalsh(snake), np.linalg.eigvalsh(row_major), atol=1e-12
        )


class TensorNetworkSolverTests(unittest.TestCase):
    def test_large_product_peps_uses_exact_local_moments(self):
        model = Heisenberg2D(6, 6)
        vectors = {site: np.array([1, 1j * (-1) ** sum(site)]) for site in model.sites}
        state = PEPS.product_state(vectors)
        result = GroundStateResult("peps", 0.0, model.n_sites, 0.0, state, model.sites)

        self.assertAlmostEqual(magnetic_order_squared(result), 0.25 + 0.5 / model.n_sites)

    def test_snake_dmrg_matches_exact_on_frustrated_rectangle(self):
        model = Heisenberg2D(3, 2, j2=0.3)
        exact = solve_exact(model)
        mps = solve_mps(model, bond_dims=(4, 8), max_sweeps=8)

        self.assertAlmostEqual(mps.energy, exact.energy, places=7)
        self.assertAlmostEqual(magnetic_order_squared(mps), magnetic_order_squared(exact))

    def test_peps_simple_update_on_open_square(self):
        model = Heisenberg2D(2, 2, j2=0.5)
        peps = solve_peps(model, steps_per_tau=12, taus=(0.3, 0.1, 0.03))

        self.assertGreaterEqual(peps.energy, -1.75 - 1e-7)
        self.assertLess(peps.energy, -0.75)
        self.assertAlmostEqual(peps.energy_per_site, peps.energy / model.n_sites)
        self.assertGreater(magnetic_order_squared(peps), 0.0)
