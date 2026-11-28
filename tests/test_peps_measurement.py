import unittest

import numpy as np

from tensor_network import Heisenberg2D, measure_peps_energy, solve_peps


class FixedStatePEPSMeasurementTests(unittest.TestCase):
    def test_remeasuring_full_update_preserves_the_prepared_state_energy(self):
        model = Heisenberg2D(2, 2, j2=0.5)
        result = solve_peps(model, update="full", steps_per_tau=1, taus=(0.2,))
        self.assertEqual(result.method, "peps-full")

        state = np.asarray(result.state.to_dense(optimize="greedy")).ravel()
        dense_energy = np.vdot(state, model.sparse_hamiltonian() @ state) / np.vdot(state, state)
        exact = measure_peps_energy(model, result.state, contraction="exact")
        bp = measure_peps_energy(model, result.state, contraction="bp", bp_cluster_radius=1)

        self.assertAlmostEqual(exact.energy, dense_energy.real)
        self.assertAlmostEqual(result.energy, exact.energy)
        self.assertAlmostEqual(bp.energy, exact.energy)
        self.assertTrue(bp.bp_converged)
        self.assertIsNone(exact.bp_converged)
