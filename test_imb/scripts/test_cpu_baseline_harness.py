#!/usr/bin/env python3
"""Standard-library tests for planning, estimates and model connectivity.

No NumPy/JAX import and no numerical solver execution are required. The model
connectivity test supplies a sparse recording stub for the NumPy API.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import run_cpu_baseline as harness


class SparseRecordingArray:
    def __init__(self, shape):
        self.shape = shape
        self.values = {}

    def __getitem__(self, indices):
        return self.values.get(indices, 0.0)

    def __setitem__(self, indices, value):
        self.values[indices] = value


class RecordingVector(list):
    def __mul__(self, scalar):
        return RecordingVector(value * scalar for value in self)


def recording_numpy():
    module = ModuleType("numpy")
    module.float32 = "float32"
    module.arange = lambda n, dtype=None: RecordingVector(range(n))
    module.zeros = lambda shape, dtype=None: SparseRecordingArray(shape)

    def diagonal(values):
        array = SparseRecordingArray((len(values), len(values)))
        for index, value in enumerate(values):
            array[index, index] = value
        return array

    module.diag = diagonal
    return module


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(harness.DEFAULT_CONFIG.read_text())

    def load(self, config):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config))
            return harness.load_config(path)

    def test_formal_config_matches_physical_request(self):
        config = self.load(self.config)
        self.assertEqual(config["L_values"], list(range(1, 8)))
        self.assertEqual((config["dim"], config["t_val"]), (2, 10))
        self.assertEqual((config["d"], config["J"], config["delta"]), (1, 1, 0.1))
        self.assertEqual(config["grid"], dict(
            points=10000, log10_min=-3, log10_max=3, initial_zero=True))
        self.assertEqual(config["physical_cores"], 64)
        self.assertEqual(config["memory_max_gib"], 350)
        self.assertEqual(config["full_timeout_s"], 18000)
        self.assertFalse(config.get("allow_predicted_sampling", False))

    def test_config_rejects_bad_seed_or_grid_before_launch(self):
        for update in (
            {"seed": -1}, {"seed": 2**32}, {"seed": 1.5},
            {"grid": {**self.config["grid"], "points": 3.5}},
            {"grid": {**self.config["grid"], "log10_min": float("nan")}},
            {"grid": {**self.config["grid"], "log10_max": float("inf")}},
        ):
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    self.load({**self.config, **update})

    def test_config_accepts_random_and_rejects_unsupported_potential(self):
        self.assertEqual(self.load({**self.config, "dis_type": "random"})["dis_type"],
                         "random")
        for update in ({"dis_type": "curved"}, {"dim": 1}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.load({**self.config, **update})

    def test_config_rejects_resource_and_optimization_changes(self):
        for update in (
            {"physical_cores": 0}, {"full_timeout_s": 0},
            {"memory_fraction": 1.0}, {"L_values": [2, 2]},
            {"optimizations": {**self.config["optimizations"], "pipeline": True}},
        ):
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    self.load({**self.config, **update})

    def test_memory_is_capacity_not_measured_rss(self):
        large = harness.memory_estimate(49, 10000)
        self.assertEqual(large["trajectory_capacity_bytes"], 230688080000)
        self.assertGreater(large["preflight_bytes"], large["trajectory_capacity_bytes"])
        self.assertNotIn("peak_rss_bytes", large)
        self.assertEqual(harness.memory_estimate(1, 10000)["trajectory_capacity_bytes"], 80000)

    def test_site_count_config_has_no_deadline_and_ten_complete_sites(self):
        config = self.load({**self.config, "L_values": [5, 6, 7],
                            "stop_policy": "site_count", "minimum_completed_sites": 10,
                            "full_timeout_s": None})
        for n in (25, 36, 49):
            mode, sites, timeout = harness.execution_selection(config, n)
            self.assertEqual(mode, "site_count")
            self.assertEqual(sites, list(range(10)))
            self.assertIsNone(timeout)
        for update in ({"minimum_completed_sites": 9},
                       {"minimum_completed_sites": True},
                       {"full_timeout_s": 18000},
                       {"allow_predicted_sampling": True}, {"L_values": [3]}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.load({**config, **update})

    def test_site_count_estimates_only_after_ten_complete_sites(self):
        rows = [dict(n=n, completed=True, converged=True, solver_s=t)
                for n, t in ((4, 16), (9, 81))]
        for count in (0, 1, 8, 9, 10):
            progress = dict(
                stage_times={"hamiltonian": 100},
                site_times=([10] + [2] * (count-1)) if count else [],
                sites_completed=list(range(count)),
                hamiltonian_complete={"converged": True})
            estimate = harness.estimate_after_incomplete(progress, rows, 25, 10)
            if count < 10:
                self.assertIsNone(estimate["full_total_s"])
                self.assertEqual(estimate["status"], "insufficient_completed_sites")
            else:
                self.assertEqual(estimate["full_total_s"], 158)
                self.assertEqual(len(estimate["sampled_sites"]), 10)

    def test_power_estimate_ignores_trivial_and_partial_runs(self):
        rows = [
            dict(n=1, completed=True, converged=True, solver_s=99999),
            dict(n=4, completed=True, converged=True, solver_s=16),
            dict(n=9, completed=False, converged=True, solver_s=99999),
            dict(n=16, completed=True, converged=False, solver_s=99999),
        ]
        self.assertEqual(harness.power_estimate(rows, 25)["status"], "insufficient_data")
        rows.append(dict(n=9, completed=True, converged=True, solver_s=81))
        estimate = harness.power_estimate(rows, 25)
        self.assertTrue(estimate["is_estimate"])
        self.assertEqual(estimate["status"], "low_confidence")
        self.assertAlmostEqual(estimate["exponent"], 2)
        self.assertAlmostEqual(estimate["full_total_s"], 625)
        self.assertEqual([row[0] for row in estimate["source_points"]], [4, 9])

    def test_power_estimate_refuses_decreasing_runtime_model(self):
        rows = [dict(n=n, completed=True, converged=True, solver_s=t)
                for n, t in ((4, 100), (9, 10))]
        estimate = harness.power_estimate(rows, 25)
        self.assertEqual(estimate["status"], "unstable_model")
        self.assertIsNone(estimate["full_total_s"])

    def test_site_estimate_needs_measured_h_and_completed_sites(self):
        self.assertIsNone(harness.site_estimate({}, 9))
        self.assertIsNone(harness.site_estimate(
            {"site_times": [2], "sites_completed": [0]}, 9))
        progress = dict(
            stage_times={"hamiltonian": 10}, site_times=[2, 4],
            sites_completed=[0, 4], hamiltonian_complete={"converged": True})
        before = copy.deepcopy(progress)
        estimate = harness.site_estimate(progress, 9)
        # Count the first site's cold compilation only once, then extrapolate
        # the later complete sites. Never substitute a partial forward time.
        self.assertEqual(estimate["full_total_s"], 44)
        self.assertNotIn("imbalance", estimate)
        self.assertEqual(progress, before)

    def test_site_estimate_counts_first_compilation_once(self):
        progress = dict(
            stage_times={"hamiltonian": 100}, site_times=[10, 2, 4, 6],
            sites_completed=[0, 1, 2, 3], hamiltonian_complete={"converged": True})
        estimate = harness.site_estimate(progress, 9)
        self.assertEqual(estimate["full_total_s"], 142)
        self.assertEqual(estimate["sensitivity_range_s"], [126, 158])
        self.assertEqual(estimate["confidence"], "conditional_multiple_sites")
        self.assertFalse(estimate["cold_single_site"])

    def test_single_complete_site_keeps_cold_cost_visible(self):
        progress = dict(
            stage_times={"hamiltonian": 10}, site_times=[2],
            sites_completed=[0], hamiltonian_complete={"converged": True})
        estimate = harness.site_estimate(progress, 9)
        self.assertEqual(estimate["full_total_s"], 28)
        self.assertTrue(estimate["cold_single_site"])
        self.assertEqual(estimate["confidence"], "low")
        self.assertIsNone(estimate["sensitivity_range_s"])
        self.assertNotIn("imbalance", estimate)

    def test_site_estimate_rejects_incomplete_or_invalid_evidence(self):
        valid = dict(
            stage_times={"hamiltonian": 10}, site_times=[2, 4],
            sites_completed=[0, 1], hamiltonian_complete={"converged": True})
        changes = (
            {"hamiltonian_complete": {"converged": False}},
            {"hamiltonian_complete": {}},
            {"site_times": []}, {"site_times": [2]},
            {"sites_completed": [0, 0]}, {"sites_completed": [0, 9]},
            {"sites_completed": [0, 1.0]}, {"site_times": [2, float("nan")]},
            {"site_times": [2, float("inf")]}, {"site_times": [2, 0]},
            {"stage_times": {"hamiltonian": float("nan")}},
        )
        for update in changes:
            with self.subTest(update=update):
                self.assertIsNone(harness.site_estimate({**valid, **update}, 9))

    def test_partial_backward_cannot_be_used_as_complete_site_sample(self):
        progress = dict(
            stage_times={"hamiltonian": 10, "operator_forward": 20},
            phase="operator_backward", sites_completed=[], site_times=[],
            hamiltonian_complete={"converged": True})
        rows = [dict(n=n, completed=True, converged=True, solver_s=t)
                for n, t in ((4, 16), (9, 81))]
        estimate = harness.estimate_after_incomplete(progress, rows, 25)
        self.assertEqual(estimate["confidence"], "very_low")
        self.assertFalse(estimate["has_complete_site"])
        self.assertFalse(estimate["backward_cost_assumed_equal_to_forward"])
        self.assertFalse(estimate["suitable_for_speedup_claim"])
        self.assertNotIn("imbalance", estimate)

    def test_two_dimensional_builder_has_no_row_wrap_and_uses_half_delta(self):
        with patch.dict(sys.modules, {"numpy": recording_numpy()}):
            model = harness.build_model(self.config, 3)
        h2, h4 = model.H2_spinless, model.H4_spinless
        self.assertEqual(h2.shape, (9, 9))
        self.assertEqual([h2[i, i] for i in range(9)], list(range(9)))
        self.assertEqual(h2[2, 3], 0)
        self.assertEqual(h2[5, 6], 0)
        directed_edges = [(i, j) for i in range(9) for j in range(9)
                          if i != j and h2[i, j] != 0]
        self.assertEqual(len(directed_edges), 24)
        self.assertEqual(len(h4.values), 24)
        for i, j in directed_edges:
            self.assertEqual(h2[i, j], h2[j, i])
            self.assertEqual(h4[i, i, j, j], 0.05)
            self.assertEqual(h4[j, j, i, i], 0.05)

    def test_single_site_builder_is_trivial(self):
        with patch.dict(sys.modules, {"numpy": recording_numpy()}):
            model = harness.build_model(self.config, 1)
        self.assertEqual(model.H2_spinless[0, 0], 0)
        self.assertEqual(model.H4_spinless.values, {})

    def test_random_builder_uses_explicit_seed_and_float64_then_float32(self):
        numpy = recording_numpy()
        calls = []

        class Samples(list):
            def astype(self, dtype):
                calls.append(("astype", dtype))
                return self

        class RandomState:
            def __init__(self, seed):
                calls.append(("seed", seed))

            def uniform(self, low, high, size):
                calls.append(("uniform", low, high, size))
                return Samples((index + 1) / 10 for index in range(size))

        numpy.random = type("Random", (), {"RandomState": RandomState})()
        config = {**self.config, "dis_type": "random", "seed": 123, "d": 2.0}
        with patch.dict(sys.modules, {"numpy": numpy}):
            first = harness.build_model(config, 2)
            second = harness.build_model(config, 2)
        self.assertEqual(calls, [("seed", 123), ("uniform", -2.0, 2.0, 4),
                                 ("astype", "float32")] * 2)
        self.assertEqual([first.H2_spinless[i, i] for i in range(4)],
                         [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(first.H2_spinless.values, second.H2_spinless.values)
        self.assertEqual(len(first.H4_spinless.values), 8)

    def test_builder_rejects_unsupported_potential(self):
        with patch.dict(sys.modules, {"numpy": recording_numpy()}):
            with self.assertRaises(ValueError):
                harness.build_model({**self.config, "dis_type": "curved"}, 2)

    def test_environment_fixes_jit_and_library_threads(self):
        with patch.dict(os.environ, {"JAX_DISABLE_JIT": "true", "PYFLOW_OLD": "1"}):
            env = harness.environment(64)
        self.assertEqual(env["JAX_DISABLE_JIT"], "false")
        self.assertEqual(env["OMP_NUM_THREADS"], "64")
        self.assertEqual(env["JAX_PLATFORM_NAME"], "cpu")
        self.assertNotIn("PYFLOW_OLD", env)

    def test_default_plan_loads_no_scientific_libraries_or_output(self):
        source = """
import builtins, runpy, sys
original = builtins.__import__
def reject_scientific(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy', 'jax', 'scipy', 'numba', 'psutil', 'torch'}:
        raise AssertionError('plan imported scientific library: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = reject_scientific
sys.argv = [sys.argv[1], '--output', sys.argv[2]]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "must_not_exist"
            completed = subprocess.run(
                [sys.executable, "-B", "-c", source, str(Path(harness.__file__)), str(output)],
                check=True, capture_output=True, text=True,
            )
            plan = json.loads(completed.stdout)
            self.assertEqual(plan["mode"], "plan_only")
            self.assertEqual([case["n"] for case in plan["cases"]], [1, 4, 9, 16, 25, 36, 49])
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
