import csv
import tempfile
import unittest
from pathlib import Path

from tensor_network.scaling import main


class ScalingTests(unittest.TestCase):
    def test_csv_records_matching_exact_reference_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            self.assertEqual(main([
                "--output", str(path), "--stage", "size", "--sizes", "2x2",
                "--methods", "exact", "mps", "--timeout-seconds", "20",
            ]), 0)
            with path.open(encoding="utf-8", newline="") as stream:
                exact, mps = csv.DictReader(stream)

        self.assertEqual(exact["status"], "ok")
        self.assertEqual(mps["status"], "ok")
        self.assertEqual(mps["order_status"], "ok")
        self.assertAlmostEqual(float(mps["energy_error_per_site"]), 0.0)
        self.assertAlmostEqual(float(mps["neel_m2_error"]), 0.0)
        self.assertGreater(float(mps["peak_rss_mib"]), 0.0)

    def test_timeout_records_case_and_skips_larger_case(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            self.assertEqual(main([
                "--output", str(path), "--stage", "size", "--sizes", "2x2", "3x2",
                "--methods", "mps", "--timeout-seconds", "0.01",
            ]), 0)
            with path.open(encoding="utf-8", newline="") as stream:
                first, second = csv.DictReader(stream)

        self.assertEqual(first["status"], "timeout")
        self.assertEqual(first["failed_phase"], "solve")
        self.assertEqual(second["status"], "not_run")
