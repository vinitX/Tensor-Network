import unittest

import numpy as np
import quimb as qu
from quimb.tensor import PEPS

from tensor_network.peps_bp import measure_peps_bp


class PEPSBeliefPropagationTests(unittest.TestCase):
    def test_connected_path_retains_distant_correlations_on_a_tree(self):
        state = PEPS.rand(1, 4, bond_dim=2, dtype="complex128", seed=0)
        terms = {
            (0, 1): qu.spin_operator("Z"),
            ((0, 0), (0, 3)): qu.ham_heis(2, cyclic=False),
        }
        result = measure_peps_bp(state, terms)
        exact = state.compute_local_expectation_exact(terms, optimize="greedy", return_all=True)

        self.assertTrue(result.converged)
        self.assertLess(result.residual, 1e-8)
        self.assertGreater(result.iterations, 1)
        np.testing.assert_allclose(list(result.expectations.values()), list(exact.values()), atol=1e-8)

    def test_cluster_enclosing_the_square_loop_matches_exact(self):
        state = PEPS.rand(2, 2, bond_dim=2, dtype="complex128", seed=0)
        terms = {((0, 0), (1, 1)): qu.ham_heis(2, cyclic=False)}
        local = measure_peps_bp(state, terms)
        expanded = measure_peps_bp(state, terms, cluster_radius=1)
        exact = state.compute_local_expectation_exact(terms, optimize="greedy")

        self.assertGreater(abs(local.total - exact), 1e-3)
        self.assertAlmostEqual(expanded.total, exact)
