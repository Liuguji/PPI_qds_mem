"""Future CPU-only orchestration tests; fake workers never import CUDA code.

These tests have been authored without being executed. They exercise the
failure boundary and result protocol of the sweep, not the flow equations.
"""
from __future__ import annotations

import csv
import itertools
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_full_gpu_trajectory_sweep as runner


def successful_report(case, *, peak_allocated=1000, peak_reserved=2000):
    n, steps = case["n"], 20
    points = steps + 1
    result = dict(n=n, solver=case["solver"], completed=True, converged=True,
        full_pipeline_completed=True, all_operators_finite=True,
        operator_count=n, steps_evolved=steps, trajectory_points=points,
        reverse_intervals_completed=steps, trajectory_retained_through_complete=True,
        trajectory_bytes=points * 4 * (n ** 2 + n ** 4),
        trajectory_storage="cuda_dense_all_endpoints", compression=False,
        operator_batch_size=None, reverse_operator_batch_size=None,
        hamiltonian_recomputations=0, timing=dict(total_s=12.0))
    return dict(n=n, solver=case["solver"], status="completed", completed=True,
        forward_completed=True, checks=runner.acceptance_checks(result, n),
        result=result, worker_elapsed_s=13.0,
        maxima=dict(trajectory_points=points, trajectory_bytes=result["trajectory_bytes"],
                    peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved),
        last_progress=dict(phase="complete", event="complete", steps_evolved=steps,
                           trajectory_points=points, trajectory_bytes=result["trajectory_bytes"]))


class FakeProcess:
    """A completed process, a hung process, or a cancellation boundary."""

    def __init__(self, pid, exit_code=0, mode="complete"):
        self.pid, self.mode = pid, mode
        self.returncode = exit_code if mode == "complete" else None

    def poll(self):
        if self.mode == "cancel":
            self.mode = "hung"
            raise runner.SuiteCancelled("synthetic user cancellation")
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise runner.subprocess.TimeoutExpired("fake worker", timeout)
        return self.returncode


class FakeWorkers:
    """Replace only the process boundary; the real suite writes its outputs."""

    def __init__(self, outcomes=None):
        self.outcomes = outcomes or {}
        self.cases = []
        self.processes = []

    def __call__(self, command, **kwargs):
        case = runner.read(command[command.index("--worker") + 1])
        self.cases.append(case)
        directory = Path(case["output"])
        options = self.outcomes.get((case["solver"], case["n"]), {})
        mode = options.get("mode", "complete")
        report = options.get("report", "success")
        if report == "success":
            document = successful_report(case,
                peak_allocated=options.get("peak_allocated", 1000),
                peak_reserved=options.get("peak_reserved", 2000))
        elif report is None:
            document = None
        else:
            document = dict(report)
        if document is not None:
            runner.save(directory / "result.json", document)
        if "progress" in options:
            runner.save(directory / "progress.json", options["progress"])
        if "memory_row" in options:
            row = options["memory_row"]
            with (directory / "memory_samples.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
        process = FakeProcess(10000 + len(self.cases), options.get("exit_code", 0), mode)
        self.processes.append(process)
        return process


def failed_report(*, failure_type="cuda_oom", forward_completed=False,
                  points=5001, trajectory_bytes=90000, peak=99999):
    return dict(status="failed", completed=False, failure_type=failure_type,
        error="synthetic worker failure", forward_completed=forward_completed,
        failure_stage=dict(phase="reverse" if forward_completed else "forward"),
        maxima=dict(trajectory_points=points, trajectory_bytes=trajectory_bytes,
                    peak_allocated_bytes=peak, peak_reserved_bytes=peak + 1),
        last_progress=dict(phase="reverse" if forward_completed else "forward",
                           steps_evolved=points - 1, trajectory_points=points,
                           trajectory_bytes=trajectory_bytes,
                           forward_completed=forward_completed))


class SweepTests(unittest.TestCase):
    def args(self, output, *extra):
        return runner.build_parser().parse_args(["--output", str(output), *extra])

    def run_suite(self, output, workers, *extra):
        with patch.object(runner.subprocess, "Popen", side_effect=workers), \
                patch.object(runner.signal, "signal"), \
                patch.object(runner, "source_hashes", return_value={}), \
                patch.object(runner, "environment", return_value={}):
            return runner.suite(self.args(output, *extra))

    def test_first_failure_skips_only_that_solver_and_next_starts_at_n9(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers({("dopri5", 16): dict(
                report=failed_report(), exit_code=1)})
            self.assertEqual(self.run_suite(output, workers), 1)
            self.assertEqual([(c["solver"], c["n"]) for c in workers.cases],
                [("dopri5", 9), ("dopri5", 16),
                 ("rk4", 9), ("rk4", 16), ("rk4", 25), ("rk4", 36)])
            for n in (25, 36):
                skipped = runner.read(output / "dopri5" / f"n{n}" / "result.json")
                self.assertEqual(skipped["status"], "skipped_after_failure")
                self.assertEqual(skipped["skipped_after_n"], 16)
                self.assertFalse((output / "dopri5" / f"n{n}" / "worker.log").exists())
            summary = runner.read(output / "summary.json")["integrators"]
            self.assertEqual(summary["dopri5"]["max_successful_n"], 9)
            self.assertEqual(summary["rk4"]["max_successful_n"], 36)
            self.assertEqual(runner.read(output / "suite_status.json")["status"],
                             "completed_with_failures")

    def test_second_solver_failure_also_stops_its_remaining_sizes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers({("rk4", 9): dict(
                report=failed_report(failure_type="nonfinite"), exit_code=1)})
            self.assertEqual(self.run_suite(output, workers), 1)
            self.assertEqual([(c["solver"], c["n"]) for c in workers.cases],
                [("dopri5", 9), ("dopri5", 16), ("dopri5", 25), ("dopri5", 36),
                 ("rk4", 9)])
            summary = runner.read(output / "summary.json")["integrators"]
            self.assertEqual(summary["dopri5"]["max_successful_n"], 36)
            self.assertIsNone(summary["rk4"]["max_successful_n"])
            self.assertEqual(summary["rk4"]["skipped_sizes"], [16, 25, 36])

    def test_all_successful_cases_report_full_tested_capacity(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers()
            self.assertEqual(self.run_suite(output, workers), 0)
            self.assertEqual(len(workers.cases), 8)
            summary = runner.read(output / "summary.json")
            self.assertEqual(summary["status"], "completed")
            for solver in ("dopri5", "rk4"):
                row = summary["integrators"][solver]
                self.assertEqual(row["max_successful_n"], 36)
                self.assertEqual(row["max_forward_completed_n"], 36)
                self.assertEqual(row["completed_count"], 4)
                self.assertIsNone(row["first_failure"])

    def test_failed_peak_is_not_claimed_as_successful_capacity(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers({("dopri5", 16): dict(
                report=failed_report(forward_completed=True), exit_code=1)})
            self.assertEqual(self.run_suite(output, workers), 1)
            row = runner.read(output / "summary.json")["integrators"]["dopri5"]
            self.assertEqual(row["max_successful_n"], 9)
            self.assertEqual(row["max_forward_completed_n"], 16)
            self.assertEqual(row["largest_attempted_n"], 16)
            self.assertEqual(row["successful_maxima"]["peak_allocated_bytes"], 1000)
            self.assertEqual(row["all_attempts_maxima"]["peak_allocated_bytes"], 99999)
            self.assertEqual(row["all_attempts_maxima"]["trajectory_points"], 5001)

    def test_nonconverged_forward_is_not_a_forward_capacity_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            report = failed_report(failure_type="not_converged")
            report["last_progress"].update(phase="forward", event="complete",
                                            converged=False, forward_completed=False)
            workers = FakeWorkers({("dopri5", 9): dict(report=report, exit_code=1)})
            self.assertEqual(self.run_suite(output, workers), 1)
            row = runner.read(output / "summary.json")["integrators"]["dopri5"]
            self.assertIsNone(row["max_forward_completed_n"])
            self.assertIsNone(row["max_successful_n"])

    def test_zero_exit_without_result_and_nonzero_exit_with_success_are_failures(self):
        for outcome in (dict(report=None, exit_code=0),
                        dict(report="success", exit_code=7)):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / "suite"
                workers = FakeWorkers({("dopri5", 9): outcome})
                self.assertEqual(self.run_suite(output, workers), 1)
                status = runner.read(output / "suite_status.json")
                first = status["cases"][0]
                self.assertEqual(first["status"], "failed")
                self.assertFalse(first["completed"])
                self.assertEqual([(c["solver"], c["n"]) for c in workers.cases][1],
                                 ("rk4", 9))
                self.assertIsNone(runner.read(output / "summary.json")["integrators"]
                                  ["dopri5"]["max_successful_n"])

    def test_crash_recovers_progress_and_sampled_peaks(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers({("dopri5", 9): dict(report=None, exit_code=-9,
                progress=dict(phase="reverse", trajectory_points=101,
                              trajectory_bytes=20000, forward_completed=True),
                memory_row=dict(trajectory_points=100, trajectory_bytes=19000,
                                peak_allocated_bytes=123456, peak_reserved_bytes=234567))})
            self.assertEqual(self.run_suite(output, workers), 1)
            row = runner.read(output / "summary.json")["integrators"]["dopri5"]
            self.assertEqual(row["all_attempts_maxima"]["trajectory_points"], 101)
            self.assertEqual(row["all_attempts_maxima"]["trajectory_bytes"], 20000)
            self.assertEqual(row["all_attempts_maxima"]["peak_allocated_bytes"], 123456)
            self.assertEqual(row["max_forward_completed_n"], 9)
            self.assertIsNone(row["max_successful_n"])

    def test_timeout_terminates_worker_and_continues_next_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers({("dopri5", 9): dict(report=None, mode="hung")})

            def terminate(process):
                process.returncode = -15

            with patch.object(runner, "terminate_worker", side_effect=terminate) as stop, \
                    patch.object(runner.time, "monotonic", side_effect=itertools.count(0, 10)):
                self.assertEqual(self.run_suite(output, workers, "--case-timeout-s", "1"), 1)
            stop.assert_called_once_with(workers.processes[0])
            self.assertEqual([(c["solver"], c["n"]) for c in workers.cases],
                [("dopri5", 9), ("rk4", 9), ("rk4", 16), ("rk4", 25), ("rk4", 36)])
            row = runner.read(output / "summary.json")["integrators"]["dopri5"]
            self.assertEqual(row["first_failure"]["failure_type"], "timeout")

    def test_user_cancellation_stops_the_whole_suite(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers({("dopri5", 9): dict(report=None, mode="cancel")})

            def terminate(process):
                process.returncode = -15

            with patch.object(runner, "terminate_worker", side_effect=terminate) as stop:
                self.assertEqual(self.run_suite(output, workers), 130)
            stop.assert_called_once_with(workers.processes[0])
            self.assertEqual([(c["solver"], c["n"]) for c in workers.cases], [("dopri5", 9)])
            self.assertEqual(runner.read(output / "suite_status.json")["status"], "cancelled")

    def test_worker_launch_error_still_switches_to_next_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "suite"
            workers = FakeWorkers()

            def launch(command, **kwargs):
                case = runner.read(command[command.index("--worker") + 1])
                if case["solver"] == "dopri5":
                    raise OSError("synthetic process launch failure")
                return workers(command, **kwargs)

            self.assertEqual(self.run_suite(output, launch), 1)
            self.assertEqual([(case["solver"], case["n"]) for case in workers.cases],
                [("rk4", 9), ("rk4", 16), ("rk4", 25), ("rk4", 36)])
            first = runner.read(output / "summary.json")["integrators"]["dopri5"]["first_failure"]
            self.assertEqual(first["failure_type"], "worker_launch_error")
            self.assertEqual(runner.read(output / "dopri5/n9/result.json")["status"], "failed")

    def test_device_query_error_preserves_allocator_high_water_marks(self):
        def broken_query(device):
            raise RuntimeError("synthetic driver query error")

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(
            memory_allocated=lambda device: 100, memory_reserved=lambda device: 200,
            max_memory_allocated=lambda device: 300, max_memory_reserved=lambda device: 400,
            mem_get_info=broken_query))
        values = runner.memory_read(fake_torch)
        self.assertEqual(values["peak_allocated_bytes"], 300)
        self.assertEqual(values["peak_reserved_bytes"], 400)
        self.assertIsNone(values["device_free_bytes"])
        self.assertIn("mem_get_info", values["read_errors"])

    def test_plan_only_starts_no_worker_and_imports_no_scientific_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "plan"
            scientific = {name for name in runner.sys.modules
                          if name.split(".")[0] in ("torch", "numpy", "torchdiffeq", "jax")}
            with patch.object(runner.subprocess, "Popen") as popen, \
                    patch.object(runner, "source_hashes", return_value={}):
                self.assertEqual(runner.suite(self.args(output, "--plan-only")), 0)
            popen.assert_not_called()
            self.assertEqual(scientific, {name for name in runner.sys.modules
                if name.split(".")[0] in ("torch", "numpy", "torchdiffeq", "jax")})
            self.assertEqual(runner.read(output / "suite_status.json")["status"], "planned")
            self.assertEqual(len(runner.read(output / "plan.json")["cases"]), 8)
            self.assertFalse((output / "dopri5").exists())

    def test_existing_output_is_rejected_before_any_worker_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "existing"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("existing data", encoding="utf-8")
            with patch.object(runner.subprocess, "Popen") as popen:
                with self.assertRaises(FileExistsError):
                    runner.suite(self.args(output))
            popen.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "existing data")


if __name__ == "__main__":
    unittest.main()
