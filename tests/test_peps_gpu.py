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

    def test_full_update_float64_matches_cpu(self):
        try:
            _require_torch_cuda()
        except (ImportError, RuntimeError) as error:
            self.skipTest(str(error))

        model = Heisenberg2D(2, 2, j2=0.5)
        for update in ("full", "simple-full"):
            with self.subTest(update=update):
                opts = dict(
                    update=update, steps_per_tau=2, taus=(0.1,),
                    warmup_steps_per_tau=2, warmup_taus=(0.3,),
                    full_update_fit_steps=2, full_update_environment_refresh="group",
                )
                cpu = solve_peps(model, **opts)
                cuda = solve_peps(model, **opts, device="cuda")

                self.assertEqual(cuda.method, f"peps-{update}-cuda")
                self.assertEqual(cuda.state.backend, "numpy")
                self.assertAlmostEqual(cuda.energy, cpu.energy, places=8)
                self.assertAlmostEqual(
                    magnetic_order_squared(cuda), magnetic_order_squared(cpu), places=8
                )
