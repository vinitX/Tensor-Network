import importlib.util
import unittest

import numpy as np

from tensor_network.external_tn import (
    solve_tenpy,
    solve_yastn,
    tenpy_spin_correlations,
    yastn_spin_correlations,
)
from tensor_network.models import Heisenberg2D
from tensor_network.peps_gpu import _require_torch_cuda
from tensor_network.solvers import solve_exact


class ExternalTensorNetworkTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("tenpy"), "TeNPy is an optional dependency")
    def test_tenpy_retains_diagonal_bonds_and_sz_symmetry(self):
        model = Heisenberg2D(3, 2, j2=0.5)
        result = solve_tenpy(model)

        self.assertAlmostEqual(result.energy, solve_exact(model).energy, places=8)
        self.assertEqual(result.site_order, model.ordered_sites("snake"))
        correlations = tenpy_spin_correlations(result.state)
        np.testing.assert_allclose(correlations.sum(axis=0), 0.0, atol=1e-8)
        self.assertAlmostEqual(_exchange_energy(model, result.site_order, correlations), result.energy)

    @unittest.skipUnless(importlib.util.find_spec("yastn"), "YASTN is an optional dependency")
    def test_yastn_measures_the_frustrated_peps_energy(self):
        model = Heisenberg2D(2, 2, j2=0.5)
        result = solve_yastn(model, steps_per_tau=2, taus=(0.3,))
        correlations = yastn_spin_correlations(result.state, result.site_order, 16)

        self.assertGreaterEqual(result.energy, solve_exact(model).energy - 1e-9)
        self.assertLess(result.energy, -0.75)
        self.assertAlmostEqual(_exchange_energy(model, result.site_order, correlations), result.energy)

    @unittest.skipUnless(importlib.util.find_spec("yastn"), "YASTN is an optional dependency")
    def test_yastn_cuda_matches_cpu_energy_and_correlations(self):
        try:
            _require_torch_cuda()
        except ImportError as error:
            self.skipTest(str(error))

        model = Heisenberg2D(2, 2, j2=0.5)
        options = {"steps_per_tau": 1, "taus": (0.3,), "boundary_bond_dim": 4}
        cpu = solve_yastn(model, **options)
        cuda = solve_yastn(model, device="cuda", **options)
        self.assertEqual(cuda.method, "yastn-cuda")
        self.assertTrue(str(cuda.state[cuda.site_order[0]].device).startswith("cuda"))
        self.assertAlmostEqual(cuda.energy, cpu.energy, places=8)
        np.testing.assert_allclose(
            yastn_spin_correlations(cuda.state, cuda.site_order, 4),
            yastn_spin_correlations(cpu.state, cpu.site_order, 4),
            atol=1e-8,
        )


def _exchange_energy(model, site_order, correlations):
    indices = {site: i for i, site in enumerate(site_order)}
    return sum(coupling * correlations[indices[a], indices[b]] for a, b, coupling in model.bonds)
