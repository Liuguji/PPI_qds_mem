#!/usr/bin/env python3
"""Queue recovery semantics, estimator, and real subprocess failure isolation."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cpu_paper_suite as runner


def cases(*ids):
    return {"cases": [dict(id=cid, depends_on=[]) for cid in ids]}


class QueueTests(unittest.TestCase):
    def test_failure_dependency_and_independent_success(self):
        plan = cases("bad", "good", "dependent", "last")
        plan["cases"][2]["depends_on"] = ["bad"]
        called = []
        def execute(case):
            called.append(case["id"])
            if case["id"] == "bad":
                raise FloatingPointError("injected numerical failure")
            return {"status": "completed"}
        with tempfile.TemporaryDirectory() as tmp:
            states = runner.run_queue(plan, tmp, execute)
            self.assertEqual(called, ["bad", "good", "last"])
            self.assertEqual(states["bad"]["status"], "failed")
            self.assertEqual(states["dependent"]["status"], "blocked_dependency")
            self.assertEqual(states["last"]["status"], "completed")
            self.assertEqual(runner.read(Path(tmp)/"outcomes.json"), states)
            # Resuming never silently reruns a completed OR failed experiment.
            runner.run_queue(plan, tmp, lambda c: self.fail("terminal case was rerun"))

    def test_explicit_cancellation_stops_queue(self):
        called = []
        def execute(case):
            called.append(case["id"])
            return {"status": "cancelled"}
        with tempfile.TemporaryDirectory() as tmp:
            runner.run_queue(cases("cancel", "later"), tmp, execute)
        self.assertEqual(called, ["cancel"])

    def test_marker_cancellation_before_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            states = runner.run_queue(cases("never"), tmp,
                lambda c: self.fail("cancelled queue executed"), cancelled=lambda: True)
        self.assertEqual(states, {})

    def test_invalid_status_is_failure_then_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            states = runner.run_queue(cases("bad", "good"), tmp,
                lambda c: {"status": "running" if c["id"] == "bad" else "completed"})
        self.assertEqual(states["bad"]["status"], "failed")
        self.assertEqual(states["good"]["status"], "completed")

    def test_ten_site_estimate_excludes_repeated_compilation(self):
        result = dict(completed=False,n=25,sites=list(range(10)),timing=dict(
            hamiltonian_s=100,sites=[dict(site=i,total_s=1000 if i==0 else i) for i in range(10)]))
        estimate = runner.estimate_ten_sites(result)
        self.assertEqual(estimate["full_total_s"],100+1000+24*5)
        self.assertEqual(estimate["sensitivity_low_s"],100+1000+24)
        self.assertEqual(estimate["sensitivity_high_s"],100+1000+24*9)
        self.assertFalse(estimate["sensitivity_is_confidence_interval"])
        result["sites"] = list(range(9))
        self.assertIsNone(runner.estimate_ten_sites(result)["full_total_s"])
        result["completed"] = True
        self.assertIsNone(runner.estimate_ten_sites(result))

    def test_atomic_json_rejects_nonstandard_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.json"
            runner.save(path, {"nan":float("nan"),"infinity":float("inf")})
            self.assertEqual(json.loads(path.read_text()), {"nan":None,"infinity":None})
            self.assertFalse(path.with_name("test.json.tmp").exists())

    def test_smoke_failure_is_not_reported_as_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(runner.validate_smoke(tmp, {}))
            self.assertFalse(runner.read(Path(tmp)/"validation.json")["passed"])


@unittest.skipUnless(importlib.util.find_spec("psutil"), "psutil needed for real supervisor")
class SubprocessTests(unittest.TestCase):
    def test_actual_child_failure_memory_kill_then_success(self):
        from cpu_baseline_supervisor import supervise
        commands = {
            "exit7": "raise SystemExit(7)",
            "memory": "import time; x=bytearray(128*1024*1024); time.sleep(30)",
            "good": "print('successful independent successor')",
        }
        with tempfile.TemporaryDirectory() as tmp:
            def execute(case):
                result = supervise([sys.executable,"-c",commands[case["id"]]],
                    Path(tmp)/case["id"], timeout_s=15, memory_limit_bytes=64*2**20,
                    sample_interval_s=.02)
                return dict(status=result["status"], measurement=result)
            states = runner.run_queue(cases("exit7", "memory", "good"), tmp, execute)
            self.assertEqual(states["exit7"]["status"], "failed")
            self.assertEqual(states["exit7"]["measurement"]["exit_code"], 7)
            self.assertEqual(states["memory"]["status"], "memory_limit")
            self.assertEqual(states["good"]["status"], "completed")
            for state in states.values():
                self.assertFalse(state["measurement"]["worker_still_running"])


if __name__ == "__main__":
    unittest.main()
