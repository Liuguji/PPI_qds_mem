#!/usr/bin/env python3
"""Controlled endpoint tests for CPU timing mode; no JAX or integration runs."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cpu_paper_core import np
if np is not None:
    from test_cpu_paper_core import ToyRuntime, cpu
    from types import SimpleNamespace


if np is not None:
    class InjectedRuntime(ToyRuntime):
        def __init__(self, faults=None, physical_faults=None, raise_on=None):
            super().__init__()
            self.faults = faults or {}
            self.physical_faults = physical_faults or {}
            self.raise_on = raise_on
            self.counts = {}
            self.physical_calls = 0

        def odeint(self, kind, state, times, *args, **kwargs):
            self.counts[kind] = self.counts.get(kind, 0) + 1
            key = (kind, self.counts[kind])
            if key == self.raise_on:
                raise RuntimeError("injected solver failure")
            result = super().odeint(kind, state, times, *args, **kwargs)
            for component, index, value in self.faults.get(key, []):
                result[component][-1].flat[index] = value
            return result

        def dyn_exact(self, n, operator, hamiltonian, times):
            self.physical_calls += 1
            result = super().dyn_exact(n, operator, hamiltonian, times)
            for index, value in self.physical_faults.get(self.physical_calls, []):
                result[-1].flat[index] = value
            return result


@unittest.skipIf(np is None, "NumPy is required; JAX is not required")
class CpuTimingCoreTests(unittest.TestCase):
    def setUp(self):
        self.ham = SimpleNamespace(
            H2_spinless=np.array([[0, 1], [1, 0]], dtype=np.float32),
            H4_spinless=np.zeros((2,) * 4, dtype=np.float32),
        )
        self.events = []

    def run_flow(self, runtime=None, **options):
        runtime = runtime or InjectedRuntime()
        defaults = dict(nan_policy="zero", diagnostics_policy="timing",
                        return_operators=True)
        defaults.update(options)
        grid = defaults.pop("grid", [0., 1.])
        cutoff = defaults.pop("cutoff", .4)
        with patch.object(cpu, "_runtime", return_value=runtime.tuple()):
            return cpu.run_original_cpu(
                2, self.ham, grid, cutoff, progress_callback=self.events.append,
                **defaults)

    def test_h_nan_repair_does_not_certify_original_convergence(self):
        runtime = InjectedRuntime(faults={
            ("H", 1): [(0, 1, np.nan), (0, 2, np.nan)]})
        result = self.run_flow(runtime)
        self.assertTrue(result["stop_criterion_met"])
        self.assertIsNone(result["original_h_converged"])
        self.assertEqual(result["stop_reason"], "repaired_h2_cutoff")
        self.assertEqual(result["timing_status"], "timing_completed_sanitized")
        self.assertTrue(result["requested_sites_completed"])
        self.assertTrue(result["nan_repair"]["h_was_repaired"])
        self.assertEqual(result["nan_repair"]["total_count"], 2)
        self.assertEqual(result["nan_repair"]["by_phase"], {"hamiltonian": 2})
        self.assertEqual(result["nan_repair"]["event_count"], 1)
        np.testing.assert_array_equal(result["arrays"]["H0_diag"], np.zeros((2, 2)))
        repaired_events = [e for e in self.events if e["phase"] == "nan_repair"]
        self.assertEqual(len(repaired_events), 1)
        self.assertEqual(repaired_events[0]["repair"]["step"], 1)
        stats = result["nan_repair"]
        self.assertGreaterEqual(stats["first_repair_after_s"], stats["first_repair_before_s"])
        self.assertGreaterEqual(stats["check_repair_s"],
                                stats["first_repair_after_s"] - stats["first_repair_before_s"])
        self.assertEqual(stats["first_event"], stats["last_event"])

    def test_h4_nan_alone_also_marks_h_trajectory_modified(self):
        result = self.run_flow(InjectedRuntime(faults={("H", 1): [(1, 0, np.nan)]}))
        self.assertTrue(result["stop_criterion_met"])
        self.assertIsNone(result["original_h_converged"])
        self.assertTrue(result["nan_repair"]["h_was_repaired"])

    def test_operator_repair_preserves_original_h_convergence(self):
        result = self.run_flow(InjectedRuntime(faults={
            ("forward", 1): [(1, 0, np.nan)]}))
        self.assertTrue(result["original_h_converged"])
        self.assertFalse(result["nan_repair"]["h_was_repaired"])
        self.assertEqual(result["nan_repair"]["by_phase"], {"operator_forward": 1})
        self.assertTrue(result["numerical_modified"])
        self.assertEqual(result["operators"]["forward4"][0].flat[0], 0)

    def test_complex_backward_nan_clears_entire_coefficient(self):
        result = self.run_flow(InjectedRuntime(faults={
            ("backward", 1): [(0, 0, complex(float("nan"), 7.))]}))
        self.assertEqual(result["operators"]["backward2"][0, 0, 0], 0j)
        self.assertEqual(result["operators"]["backward2"].dtype, np.complex64)
        self.assertEqual(result["nan_repair"]["total_count"], 1)
        self.assertTrue(result["original_h_converged"])

    def test_physical_time_complex_nan_is_repaired_before_backward(self):
        runtime = InjectedRuntime(physical_faults={1: [(0, complex(3., float("nan")))]})
        result = self.run_flow(runtime)
        self.assertEqual(result["operators"]["backward2"][0, 0, 0], 0j)
        self.assertEqual(result["nan_repair"]["by_phase"], {"physical_time": 1})
        self.assertEqual(runtime.counts["backward"], 2)

    def test_inf_has_priority_over_nan_in_another_component(self):
        runtime = InjectedRuntime(faults={
            ("H", 1): [(0, 0, np.nan), (1, 0, np.inf)]})
        with self.assertRaisesRegex(cpu.InfDetectedError, "component 1"):
            self.run_flow(runtime)
        self.assertFalse(any(e["phase"] == "nan_repair" for e in self.events))
        self.assertFalse(any(e["phase"] == "complete" for e in self.events))
        self.assertNotIn("forward", runtime.counts)

    def test_complex_inf_and_nan_in_same_coefficient_are_not_repaired(self):
        runtime = InjectedRuntime(physical_faults={1: [(0, complex(np.inf, np.nan))]})
        with self.assertRaises(cpu.InfDetectedError):
            self.run_flow(runtime)
        self.assertNotIn("backward", runtime.counts)

    def test_raise_policy_still_rejects_first_nan(self):
        runtime = InjectedRuntime(faults={("H", 1): [(1, 0, np.nan)]})
        with self.assertRaisesRegex(FloatingPointError, "hamiltonian, component 1"):
            self.run_flow(runtime, nan_policy="raise", diagnostics_policy="standard")
        self.assertNotIn("forward", runtime.counts)

    def test_initial_nan_remains_invalid_even_with_zero_policy(self):
        self.ham.H2_spinless[0, 0] = np.nan
        runtime = InjectedRuntime()
        with self.assertRaisesRegex(ValueError, "initial Hamiltonian must be finite"):
            self.run_flow(runtime)
        self.assertEqual(runtime.calls, [])

    def test_density_nan_is_zeroed_and_counted(self):
        with patch.object(cpu, "_density", side_effect=[np.nan, 1.]):
            result = self.run_flow()
        self.assertEqual(result["density"], [0., 1.])
        self.assertEqual(result["nan_repair"]["by_phase"], {"observable": 1})
        self.assertEqual(result["timing_status"], "timing_completed_sanitized")

    def test_density_inf_still_prevents_site_completion(self):
        with patch.object(cpu, "_density", return_value=np.inf), \
                self.assertRaises(cpu.InfDetectedError):
            self.run_flow()
        self.assertFalse(any(e["phase"] == "site" and e["event"] == "complete"
                             for e in self.events))

    def test_solver_exception_after_a_site_never_emits_complete(self):
        runtime = InjectedRuntime(raise_on=("forward", 2))
        with self.assertRaisesRegex(RuntimeError, "injected solver failure"):
            self.run_flow(runtime)
        self.assertEqual(len([e for e in self.events
                              if e["phase"] == "site" and e["event"] == "complete"]), 1)
        self.assertFalse(any(e["phase"] == "complete" for e in self.events))

    def test_fixed_endpoint_below_convergence_target_is_not_success(self):
        result = self.run_flow(stop_at_cutoff=False, cutoff=.01)
        self.assertTrue(result["completed"])  # Legacy: all requested sites ran.
        self.assertTrue(result["requested_sites_completed"])
        self.assertFalse(result["stop_criterion_met"])
        self.assertFalse(result["original_h_converged"])
        self.assertEqual(result["timing_status"], "timing_incomplete")
        self.assertEqual(result["stop_reason"], "fixed_endpoint")

    def test_empty_site_request_is_not_a_completed_timing_measurement(self):
        result = self.run_flow(sites=[])
        self.assertFalse(result["requested_sites_completed"])
        self.assertEqual(result["timing_status"], "timing_incomplete")

    def test_timing_diagnostics_only_scan_h4_at_the_end(self):
        with patch.object(cpu, "_offdiag_h4", wraps=cpu._offdiag_h4) as scan:
            result = self.run_flow()
        self.assertEqual(scan.call_count, 1)
        self.assertEqual(result["diagnostics"]["h4_step_evaluations"], 0)
        self.assertEqual(result["diagnostics"]["h4_final_evaluations"], 1)
        self.assertGreaterEqual(result["timing"]["final_diagnostics_s"], 0)
        self.assertEqual(result["timing"]["diagnostics_s"],
                         result["timing"]["final_diagnostics_s"])
        self.assertEqual(result["timing"]["stage_sum_s"],
                         result["timing"]["hamiltonian_s"] +
                         sum(row["total_s"] for row in result["timing"]["sites"]))

    def test_finite_outputs_match_standard_mode_and_legacy_fields_remain(self):
        standard = self.run_flow(nan_policy="raise", diagnostics_policy="standard")
        timing = self.run_flow()
        for key in ("H0_diag", "Hint_diag", "dl_list"):
            np.testing.assert_array_equal(standard["arrays"][key], timing["arrays"][key])
        for key in ("forward2", "forward4", "backward2", "backward4"):
            np.testing.assert_array_equal(standard["operators"][key], timing["operators"][key])
        self.assertEqual(standard["status"], "complete")
        self.assertTrue(standard["completed"])
        self.assertEqual(timing["timing_status"], "timing_completed_unmodified")
        self.assertFalse(timing["numerical_modified"])
        self.assertGreater(standard["diagnostics"]["h4_step_evaluations"], 0)

    def test_timing_and_sanitized_results_do_not_make_legacy_full_estimate(self):
        timing = self.run_flow(sites=[0])
        self.assertIsNone(timing["estimate"])
        sanitized = self.run_flow(InjectedRuntime(faults={
            ("forward", 1): [(1, 0, np.nan)]}), sites=[0], diagnostics_policy="standard")
        self.assertIsNone(sanitized["estimate"])
        standard = self.run_flow(sites=[0], nan_policy="raise", diagnostics_policy="standard")
        self.assertTrue(standard["estimate"]["is_estimate"])

    def test_invalid_policies_are_rejected(self):
        for options in ({"nan_policy": "ignore"}, {"diagnostics_policy": "none"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_flow(**options)


if __name__ == "__main__":
    unittest.main()
