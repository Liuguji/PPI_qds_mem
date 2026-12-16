"""Standard-library tests for the unlimited random suite's execution contract."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).with_name("run_random_full_experiment.py")
SPEC = importlib.util.spec_from_file_location("random_full_runner_tested", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


VALIDATOR_SPEC = importlib.util.spec_from_file_location(
    "random_full_validator_tested", SCRIPT.with_name("validate_random_full_experiment.py"))
validator = importlib.util.module_from_spec(VALIDATOR_SPEC)
VALIDATOR_SPEC.loader.exec_module(validator)


class ValidationProgressTests(unittest.TestCase):
    def test_completion_events_with_existing_n_are_logged(self):
        for phase in ("forward_complete", "complete"):
            with self.subTest(phase=phase):
                event = dict(phase=phase, event="complete", n=4, step=6604,
                             flow_time=9.174713650824652, converged=True,
                             nfe={"forward_joint": 123})
                original = dict(event)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    validator.log_progress(event, n=4, physical_time=0.)
                self.assertEqual(output.getvalue().splitlines(), [
                    "PROGRESS " + json.dumps(dict(event, t=0.))])
                self.assertEqual(event, original)

    def test_case_context_can_replace_existing_log_fields(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            validator.log_progress(dict(phase="complete", n=9, t=0.),
                                   n=4, physical_time=10.)
        record = json.loads(output.getvalue().removeprefix("PROGRESS "))
        self.assertEqual(record, dict(phase="complete", n=4, t=10.))

    def test_intermediate_progress_is_not_printed(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            validator.log_progress(dict(phase="forward", n=4, step=1),
                                   n=4, physical_time=0.)
        self.assertEqual(output.getvalue(), "")


class RunnerContractTests(unittest.TestCase):
    def test_plan_only_never_launches_workers_and_has_no_scientific_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            with mock.patch.object(runner.subprocess, "Popen", side_effect=AssertionError("worker started")), \
                    mock.patch.object(runner, "source_hashes", return_value={"code/example.py": "frozen"}):
                self.assertEqual(runner.main(["--output", str(out), "--plan-only"]), 0)
            plan = json.loads((out / "plan.json").read_text())
            self.assertEqual([case["n"] for case in plan["cases"]], [1, 4, 9, 16, 25, 36])
            self.assertEqual([case["checkpoint_interval"] for case in plan["cases"]], [1, 81, 88, 100, 102, 101])
            self.assertEqual(plan["limits"], dict(total_steps=None, flow_time=None, wall_timeout_s=None))
            self.assertEqual(plan["error_control"], "joint")
            self.assertIsNone(plan["h4_cutoff"])
            self.assertFalse(any(out.glob("n*")))
            self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "planned")

    def test_output_reuse_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                runner.main(["--output", tmp, "--plan-only"])

    def test_no_limit_options_and_invalid_settings_are_rejected(self):
        for args in (["--max-steps", "10000"], ["--lmax", "1000"], ["--case-timeout-s", "20"],
                     ["--n-values", "9", "4"], ["--n-values", "4", "4"],
                     ["--reverse-max-step", "nan"], ["--reverse-max-step", "0"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    runner.main(["--output", "/tmp/uncreated_random_plan", "--plan-only", *args])

    def test_source_mismatch_rejected_before_worker_starts(self):
        with mock.patch.object(runner, "source_hashes", return_value={"code/a.py": "changed"}):
            with self.assertRaisesRegex(RuntimeError, "frozen source mismatch: code/a.py"):
                runner.verify_sources({"code/a.py": "original"})

    def test_completed_flag_alone_does_not_accept_a_case(self):
        result = dict(completed=True, converged=True, full_pipeline_completed=True,
                      operator_count=4, all_operators_finite=True,
                      steps_evolved=20, reverse_intervals_completed=20,
                      backward_h_check_passed=True,
                      H2_offdiag_max=.0009, Density=[1, 0, 1, 0], Imbalance=1.)
        self.assertTrue(all(runner.acceptance_checks(result, 4).values()))
        for changed in (dict(operator_count=3), dict(H2_offdiag_max=.00101),
                        dict(H2_offdiag_max=float("nan")), dict(all_operators_finite=False),
                        dict(reverse_intervals_completed=19), dict(backward_h_check_passed=None),
                        dict(Imbalance=None), dict(Imbalance=float("inf")),
                        dict(full_pipeline_completed=False)):
            with self.subTest(changed=changed):
                self.assertFalse(all(runner.acceptance_checks(dict(result, **changed), 4).values()))
        with tempfile.TemporaryDirectory() as tmp:
            case = dict(n=4, output=tmp, checkpoint_interval=81, reverse_max_step=.02)
            report = dict(completed=True, checks=runner.acceptance_checks(result, 4), result=result)
            self.assertFalse(runner.case_record(case, report, 0)["completed"])
            (Path(tmp) / "arrays.npz").write_bytes(b"file presence checked by controller")
            self.assertTrue(runner.case_record(case, report, 0)["completed"])
            self.assertFalse(runner.case_record(case, report, 1)["completed"])

    def test_nonfinite_scalar_rejected_before_saving_success(self):
        fake_np = argparse.Namespace(ndarray=bytes, generic=complex)
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(FloatingPointError):
                    runner.split_arrays({"Imbalance": value}, fake_np, {})

    def test_environment_preserves_gpu_selection_and_limits_cpu_threads(self):
        with mock.patch.dict(runner.os.environ, {"PYFLOW_ODE_RTOL": "0.2"}):
            env = runner.environment(0)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["MKL_NUM_THREADS"], "1")
        self.assertNotIn("PYFLOW_ODE_RTOL", env)

    def test_import_does_not_import_torch_or_numpy(self):
        script = ("import runpy,sys; "
                  f"runpy.run_path({str(SCRIPT)!r},run_name='runner_import_only'); "
                  "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules")
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
