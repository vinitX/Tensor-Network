import csv
import json
import tempfile
import unittest
from pathlib import Path
from statistics import median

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

    def test_warm_start_timing_uses_a_median_for_each_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            self.assertEqual(main([
                "--output", str(path), "--stage", "size", "--sizes", "2x2",
                "--methods", "peps-simple-full", "--time-steps", "--order-max-sites", "0",
                "--peps-warmup-steps-per-tau", "2", "--peps-steps-per-tau", "3",
                "--peps-full-taus", "0.1", "--timeout-seconds", "20",
            ]), 0)
            with path.open(encoding="utf-8", newline="") as stream:
                row, = csv.DictReader(stream)

        self.assertEqual(row["status"], "ok")
        steps = json.loads(row["step_times"])
        self.assertEqual({phase: len(times) for phase, times in steps.items()}, {"su": 8, "fu": 3})
        self.assertGreater(min(steps["su"] + steps["fu"]), 0)
        estimate = 8 * median(steps["su"]) + 3 * median(steps["fu"])
        self.assertAlmostEqual(float(row["update_seconds_estimate"]), estimate)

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
