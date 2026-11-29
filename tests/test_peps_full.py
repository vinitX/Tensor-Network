import unittest

import numpy as np
from quimb.tensor import PEPS

from tensor_network.models import Heisenberg2D
from tensor_network.observables import magnetic_order_squared
from tensor_network.peps import solve_peps
from tensor_network.peps_full import evolve_peps_full
from tensor_network.solvers import solve_exact


class FullUpdateTests(unittest.TestCase):
    def test_simple_update_warm_start_is_measurable_and_improves_a_short_full_run(self):
        model = Heisenberg2D(2, 2, j2=0.5)
        refine = {"steps_per_tau": 1, "taus": (0.03,)}
        cold = solve_peps(model, update="full", **refine)
        warm = solve_peps(
            model, update="simple-full", **refine,
            warmup_steps_per_tau=4, warmup_taus=(0.3, 0.1),
            full_update_environment_refresh="group",
        )
        self.assertEqual(warm.method, "peps-simple-full")
        self.assertLess(warm.energy, cold.energy)
        self.assertLessEqual(warm.state.max_bond(), 2)
        self.assertGreater(magnetic_order_squared(warm), 0.0)

    def test_full_update_fits_diagonal_gates_on_a_single_plaquette(self):
        model = Heisenberg2D(2, 2, j2=0.5)
        state = PEPS.rand(2, 2, bond_dim=2, seed=0)
        initial = np.asarray(state.to_dense()).ravel()
        hamiltonian = model.sparse_hamiltonian()

        evolved = evolve_peps_full(
            state, model.peps_hamiltonian(), bond_dim=2, steps_per_tau=4, taus=(0.3, 0.1)
        )
        np.testing.assert_allclose(np.asarray(state.to_dense()).ravel(), initial)

        final = np.asarray(evolved.to_dense()).ravel()
        final_energy = np.vdot(final, hamiltonian @ final).real / np.vdot(final, final).real
        initial_energy = np.vdot(initial, hamiltonian @ initial).real / np.vdot(initial, initial).real
        self.assertGreaterEqual(final_energy, solve_exact(model).energy - 1e-10)
        self.assertLess(final_energy, initial_energy - 0.5)
        self.assertLessEqual(evolved.max_bond(), 2)
