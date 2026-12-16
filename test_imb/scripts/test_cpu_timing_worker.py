#!/usr/bin/env python3
"""Standard-library tests of worker scopes, status integrity and error records."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu_timing_worker as worker


def context(n=9):
    return dict(case=dict(id="test_only", protocol_id=worker.PROTOCOL_ID, n=n, dim=2,
        dis_type="linear", d=1.0, J=1.0, delta=.1, t_val=10., seed=None,
        sites=worker.expected_sites(n), physical_cores=1, nan_policy="zero",
        diagnostics_policy="timing", cutoff=.001, h_rtol=1e-6, h_atol=1e-6,
        o_rtol=1e-6, o_atol=1e-6, until_converged=True, stop_at_cutoff=True,
        extension_step=.1, return_operators=False,
        grid=dict(initial_zero=True, points=10000, log10_min=-3, log10_max=3)),
        output="unused", affinity=[0], memory_limit_bytes=2**30,
        disk_floor_gib=0, source_sha256={})


def completed(n=9):
    sites = worker.expected_sites(n)
    return dict(n=n, sites=sites, requested_sites_completed=True, stop_criterion_met=True,
        original_h_converged=True, numerical_modified=False,
        timing_status="timing_completed_unmodified", density=[.5] * n,
        nan_repair=dict(total_count=0, h_was_repaired=False),
        timing=dict(hamiltonian_s=100., sites=[dict(site=site, total_s=1000. if site == 0 else float(site))
                                              for site in sites]))


class WorkerTests(unittest.TestCase):
    def test_estimator_keeps_H_and_first_compile_once(self):
        result = completed(25)
        estimate = worker.estimate_full_stage_sum(result)
        self.assertEqual(estimate["sample_site_count"], 2)
        self.assertEqual(estimate["full_total_s"], 100 + 1000 + 24 * 1)
        self.assertEqual(estimate["sensitivity_low_s"], 100 + 1000 + 24 * 1)
        self.assertEqual(estimate["sensitivity_high_s"], 100 + 1000 + 24 * 1)
        self.assertFalse(estimate["sensitivity_is_confidence_interval"])

    def test_no_estimate_for_repaired_incomplete_or_n4(self):
        updates = [dict(original_h_converged=None), dict(numerical_modified=True),
                   dict(requested_sites_completed=False), dict(sites=[0, 1, 2, 3]),
                   dict(timing_status="timing_completed_sanitized"),
                   dict(nan_repair={"total_count": 1})]
        for update in updates:
            with self.subTest(update=update):
                result = completed()
                result.update(update)
                self.assertIsNone(worker.estimate_full_stage_sum(result))
        self.assertIsNone(worker.estimate_full_stage_sum(completed(4)))
        result = completed()
        result["timing"]["sites"][-1]["total_s"] = float("nan")
        self.assertIsNone(worker.estimate_full_stage_sum(result))

    def test_sampling_completion_does_not_require_all_n_sites(self):
        result = completed()
        result["completed"] = False  # The legacy field means all n, not sample scope.
        worker.validate_completed_result(result, context()["case"])
        result["timing"]["sites"].pop()
        with self.assertRaisesRegex(ValueError, "requested timing target"):
            worker.validate_completed_result(result, context()["case"])

    def test_H_repair_never_claims_original_convergence(self):
        result = completed()
        result.update(timing_status="timing_completed_sanitized", numerical_modified=True,
                      nan_repair=dict(total_count=2, h_was_repaired=True))
        with self.assertRaisesRegex(ValueError, "repaired H"):
            worker.validate_completed_result(result, context()["case"])
        result["original_h_converged"] = None
        worker.validate_completed_result(result, context()["case"])
        self.assertIsNone(worker.estimate_full_stage_sum(result))

    def test_mislabeled_sanitization_is_rejected(self):
        result = completed()
        result["nan_repair"]["total_count"] = 1
        with self.assertRaisesRegex(ValueError, "repair metadata"):
            worker.validate_completed_result(result, context()["case"])

    def test_context_rejects_scope_policy_and_affinity_drift(self):
        worker.validate_context(context())
        for path, value in (("sites", list(range(10))), ("nan_policy", "raise"),
                            ("diagnostics_policy", "standard"), ("n", 8),
                            ("physical_cores", 64), ("return_operators", True)):
            with self.subTest(path=path):
                data = context()
                data["case"][path] = value
                with self.assertRaises(ValueError):
                    worker.validate_context(data)

    def test_context_accepts_two_site_scope_and_rejects_mixed_scope(self):
        worker.validate_context(context(9))
        data = context(9)
        data["case"]["sites"] = [0, 1, 2]
        with self.assertRaises(ValueError):
            worker.validate_context(data)
        data = context(4)
        worker.validate_context(data)
        data["case"]["sites"] = [0, 1]
        with self.assertRaises(ValueError):
            worker.validate_context(data)

    def test_atomic_metadata_never_serializes_nonstandard_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            worker.save(path, dict(value=float("nan"), infinity=float("inf"), nested=[1.]))
            self.assertEqual(worker.read(path), dict(value=None, infinity=None, nested=[1.]))
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_source_verification_rejects_escape_and_changes(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(worker, "ROOT", Path(directory)):
            path = Path(directory) / "code.py"
            path.write_text("x = 1\n")
            expected = worker.digest(path)
            worker.verify_sources({"code.py": expected})
            path.write_text("x = 2\n")
            with self.assertRaisesRegex(ValueError, "Frozen source changed"):
                worker.verify_sources({"code.py": expected})
            with self.assertRaises(ValueError):
                worker.verify_sources({"../outside.py": expected})

    def test_progress_tracks_repair_and_complete_sites_without_ED(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(worker, "disk_guard"):
            recorder = worker.ProgressRecorder(directory, context()["case"], time.perf_counter(), 0)
            recorder(dict(phase="nan_repair", event="repair", site=0,
                repair=dict(phase="operator_forward", count=1), nan_repair=dict(total_count=1)))
            recorder(dict(phase="site", event="complete", site=0,
                          site_elapsed_s=.1, density=0., nan_repair=dict(total_count=1)))
            progress = worker.read(Path(directory) / "progress.json")
            self.assertEqual(progress["sites_completed"], [0])
            self.assertEqual(progress["nan_repair"]["total_count"], 1)
            self.assertEqual(progress["density_completed"], {"0": 0.})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                recorder(dict(phase="site", event="complete", site=0, site_elapsed_s=.1, density=0.))

    def test_finite_grid_failure_stops_before_operator_work(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(worker, "disk_guard"):
            recorder = worker.ProgressRecorder(directory, context()["case"], time.perf_counter(), 0)
            with self.assertRaises(worker.IncompleteTiming):
                recorder(dict(phase="hamiltonian", event="complete", converged=False))
            self.assertEqual(recorder.value["sites_completed"], [])

    def test_Inf_and_no_endpoint_exceptions_leave_auditable_failures(self):
        class InfDetectedError(FloatingPointError):
            pass
        for error, code in ((InfDetectedError("injected Inf"), "inf_detected"),
                            (RuntimeError("solver has no endpoint"), "execution_error"),
                            (MemoryError("injected resource limit"), "memory_limit")):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "case.json"
                worker.save(path, context())
                with patch.object(worker, "disk_guard"), patch.object(worker, "load_runtime", side_effect=error):
                    self.assertEqual(worker.worker(path), 1)
                result = worker.read(Path(directory) / "result.json")
                self.assertEqual(result["error_code"], code)
                self.assertEqual(result["error_type"], type(error).__name__)
                self.assertNotIn(result["status"], worker.SUCCESS)
                self.assertIsNone(result["estimate"])
                self.assertFalse((Path(directory) / "final_arrays.npz").exists())

    def test_existing_result_is_not_overwritten_or_rerun(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            result_path = Path(directory) / "result.json"
            worker.save(path, context())
            worker.save(result_path, {"status": "preserved_terminal"})
            with patch.object(worker, "load_runtime", side_effect=AssertionError("rerun")):
                self.assertEqual(worker.worker(path), 1)
            self.assertEqual(worker.read(result_path), {"status": "preserved_terminal"})


if __name__ == "__main__":
    unittest.main()
