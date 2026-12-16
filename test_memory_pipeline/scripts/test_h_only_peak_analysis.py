"""Independent endpoint-count and aggregation tests; no numerical dependencies."""
import csv
import json
from math import isqrt
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from h_only_peak_analysis import aggregate, optimal_peak_record


def retained_counts(m, k):
    checkpoints = list(range(0, m + 1, k))
    if checkpoints[-1] != m:
        checkpoints.append(m)
    segments = [list(range(left, right)) for left, right in
                zip(checkpoints[:-1], checkpoints[1:])]
    segments[-1].append(m)
    return len(checkpoints), max(map(len, segments))


class OptimalPeakTests(unittest.TestCase):
    def test_initial_convergence(self):
        row = optimal_peak_record(1, 0)
        self.assertIsNone(row["optimal_k"])
        self.assertEqual(row["optimal_k_ranges"], [])
        self.assertEqual(row["checkpoint_count_K"], 1)
        self.assertEqual(row["max_single_segment_points"], 0)
        self.assertEqual(row["single_segment_peak_bytes"], 8)
        self.assertEqual(row["saving_pct"], 0)

    def test_one_interval(self):
        row = optimal_peak_record(4, 1)
        self.assertEqual(row["optimal_k"], 1)
        self.assertEqual(row["optimal_k_ranges"], [[1, 1]])
        self.assertEqual(row["checkpoint_count_K"], 2)
        self.assertEqual(row["max_single_segment_points"], 2)
        self.assertEqual(row["peak_snapshot_count"], 4)
        self.assertEqual(row["saving_pct"], -100)

    def test_all_small_m_against_explicit_endpoint_lists(self):
        for m in range(1, 301):
            costs = {k: sum(retained_counts(m, k)) for k in range(1, m + 1)}
            optimum = min(costs.values())
            all_best = [k for k, value in costs.items() if value == optimum]
            row = optimal_peak_record(9, m)
            self.assertEqual(row["peak_snapshot_count"], optimum, m)
            self.assertEqual(costs[row["optimal_k"]], optimum, m)
            reported = [k for lo, hi in row["optimal_k_ranges"] for k in range(lo, hi + 1)]
            self.assertEqual(reported, all_best, m)
            self.assertEqual(row["optimal_k_count"], len(all_best), m)
            self.assertEqual((row["checkpoint_count_K"], row["max_single_segment_points"]),
                             retained_counts(m, row["optimal_k"]), m)

    def test_square_Q_and_divisible_final_segment(self):
        for root in range(2, 100):
            square = optimal_peak_record(1, root * root - 1)
            self.assertEqual(square["optimal_k"], root)
            self.assertEqual(square["peak_snapshot_count"], 2 * root + 1)
            divisible = optimal_peak_record(1, root * root)
            self.assertEqual(divisible["max_single_segment_points"], root + 1)
        row = optimal_peak_record(36, 6320)
        self.assertEqual((row["optimal_k"], row["checkpoint_count_K"],
                          row["max_single_segment_points"]), (79, 81, 80))
        self.assertEqual(row["single_segment_peak_bytes"], 1082507328)

    def test_large_integer_input_needs_no_enumeration(self):
        m = 10 ** 80 + 1234567
        row = optimal_peak_record(49, m)
        self.assertEqual(row["optimal_k"], isqrt(m + 1))
        self.assertEqual(len(row["optimal_k_ranges"]), 1)
        self.assertEqual(row["single_segment_peak_bytes"],
                         row["checkpoint_dense_bytes"] + row["single_segment_dense_bytes"])

    def test_dtype_scales_bytes_only(self):
        fp32, fp64 = optimal_peak_record(16, 6057), optimal_peak_record(16, 6057, 8)
        self.assertEqual(fp64["single_segment_peak_bytes"], 2 * fp32["single_segment_peak_bytes"])
        self.assertEqual(fp64["optimal_k"], fp32["optimal_k"])
        self.assertEqual(fp64["saving_pct"], fp32["saving_pct"])

    def test_invalid_arguments(self):
        for args in [(0, 1), (1, -1), (True, 1), (1, 1.0), (1, 0, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                optimal_peak_record(*args)


class AggregateTests(unittest.TestCase):
    def test_only_valid_final_convergence_produces_model(self):
        documents = [
            {"n": 4, "state": "converged", "result": {"steps_evolved": 5314, "trajectory_points_Q": 5315}},
            {"n": 9, "state": "failed", "result": {"steps_evolved": 42, "trajectory_points_Q": 43}},
            {"n": 16, "state": "running"},
            {"n": 25, "state": "converged", "result": {"steps_evolved": 20, "trajectory_points_Q": 20}},
            {"n": 36, "state": "converged", "result": {"steps_evolved": 20, "trajectory_points_Q": 21, "h2_converged": False}},
        ]
        summary = aggregate(documents)
        self.assertEqual(summary["model_count"], 1)
        self.assertEqual(summary["state"], "incomplete")
        self.assertEqual(summary["rows"][0]["single_segment_peak_bytes"], 159936)
        for row in summary["rows"][1:]:
            self.assertFalse(row["model_available"])
            self.assertIsNone(row["single_segment_peak_bytes"])
        self.assertIsNotNone(summary["rows"][3]["validation_error"])
        self.assertEqual(documents[0]["result"]["steps_evolved"], 5314)

    def test_cli_retains_missing_and_broken_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for n in (1, 4, 9, 16, 25):
                (root / f"n{n}").mkdir()
            (root / "n1/result.json").write_text(json.dumps({
                "state": "converged", "result": {"steps_evolved": 0, "trajectory_points_Q": 1}}))
            (root / "n4/status.json").write_text('{"state":"failed","error":"nonfinite RHS"}')
            (root / "n16/status.json").write_text('{"state":"converged"}')
            (root / "n25/result.json").write_text('{invalid JSON')
            script = Path(__file__).with_name("h_only_peak_analysis.py")
            subprocess.run([sys.executable, str(script), str(root)], check=True, capture_output=True, text=True)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["model_count"], 1)
            self.assertEqual([r["state"] for r in summary["rows"]],
                             ["converged", "failed", "pending", "missing_result", "unreadable"])
            with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["single_segment_peak_bytes"], "8")
            self.assertEqual(rows[1]["single_segment_peak_bytes"], "")


if __name__ == "__main__":
    unittest.main()
