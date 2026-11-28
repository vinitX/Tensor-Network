import unittest

from tensor_network import Heisenberg2D, magnetic_order_squared, solve_peps
from tensor_network.peps_gpu import _require_torch_cuda, solve_peps_cuda


class CudaPEPSTests(unittest.TestCase):
    def test_float64_matches_the_cpu_update_and_observables(self):
        try:
            _require_torch_cuda()
        except (ImportError, RuntimeError) as error:
            self.skipTest(str(error))

        model = Heisenberg2D(3, 2, j2=0.5)
        for bond_dim in (2, 3):
            with self.subTest(bond_dim=bond_dim):
                opts = dict(bond_dim=bond_dim, steps_per_tau=2, taus=(0.1,))
                cpu = solve_peps(model, **opts)
                cuda = solve_peps_cuda(model, **opts)

                self.assertEqual(cuda.method, "peps-cuda")
                self.assertEqual(cuda.state.backend, "numpy")
                self.assertEqual(cuda.site_order, cpu.site_order)
                self.assertAlmostEqual(cuda.energy, cpu.energy, places=8)
                self.assertAlmostEqual(
                    magnetic_order_squared(cuda), magnetic_order_squared(cpu), places=8
                )
