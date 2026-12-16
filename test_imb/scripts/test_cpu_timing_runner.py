#!/usr/bin/env python3
"""Controller tests for budget clocks, fail-stop groups and durable recovery."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cpu_timing_suite as runner


class Clock:
    def __init__(self): self.value = 1000.
    def __call__(self): return self.value
    def advance(self, delta): self.value += delta


def plan():
    cases, groups = [], []
    for gi, label in enumerate(("a", "b")):
        ids = []
        for n in (4, 9, 16):
            cid = label + str(n)
            cases.append(dict(id=cid, n=n, action="run"))
            ids.append(cid)
        groups.append(dict(group_id=label, group_order=gi, budget_s=10., ordered_case_ids=ids))
    return dict(cases=cases, parameter_groups=groups, campaign_started_epoch=1000.,
                budget=dict(compute_deadline_offset_s=100., campaign_total_s=120.))


class QueueTests(unittest.TestCase):
    def test_failure_skips_only_larger_scales_then_next_group(self):
        called = []
        def execute(c, budget, group):
            called.append(c["id"])
            return dict(status="solver_error" if c["id"] == "a9" else "timing_completed_unmodified")
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(plan(), tmp, execute, clock=Clock(), cleanup_reserve_s=0)
            self.assertEqual(called, ["a4", "a9", "b4", "b9", "b16"])
            self.assertEqual(out["a16"]["status"], "skipped_after_group_failure")
            self.assertEqual(out["a16"]["blocked_by_case_id"], "a9")
            runner.run_queue(plan(), tmp, lambda *x: self.fail("terminal rerun"), clock=Clock())

    def test_sanitized_complete_advances_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(plan(), tmp, lambda *x: dict(status="timing_completed_sanitized"),
                                   clock=Clock(), cleanup_reserve_s=0)
            self.assertEqual(len(out), 6)
            self.assertTrue(all(x["status"] == "timing_completed_sanitized" for x in out.values()))

    def test_budget_is_shared_between_scales_and_next_group_is_independent(self):
        clock, allowances = Clock(), []
        def execute(c, budget, group):
            allowances.append((c["id"], budget))
            clock.advance(6.)
            return dict(status="timing_completed_unmodified" if budget >= 6 else "budget_exhausted")
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(plan(), tmp, execute, clock=clock, cleanup_reserve_s=0)
            self.assertEqual(allowances, [("a4", 10.), ("a9", 4.), ("b4", 10.), ("b9", 4.)])
            self.assertEqual(out["a16"]["status"], "skipped_after_group_budget")
            self.assertEqual(out["b16"]["status"], "skipped_after_group_budget")

    def test_global_deadline_stops_new_groups(self):
        p, clock = plan(), Clock()
        p["budget"]["compute_deadline_offset_s"] = 5.
        def execute(*args):
            clock.advance(5.)
            return dict(status="budget_exhausted")
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(p, tmp, execute, clock=clock, cleanup_reserve_s=0)
            self.assertEqual(out["b4"]["status"], "not_run_budget")
            self.assertEqual(runner.read(Path(tmp)/"queue_state.json")["status"], "global_budget_stop")

    def test_cancellation_stops_entire_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(plan(), tmp, lambda *x: dict(status="cancelled"), clock=Clock(),
                                   cleanup_reserve_s=0)
            self.assertEqual(list(out), ["a4"])
            runner.run_queue(plan(), tmp, lambda *x: self.fail("cancel rerun"), clock=Clock())

    def test_cancel_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(plan(), tmp, lambda *x: self.fail("dispatch"),
                                   clock=Clock(), cancelled=lambda: True)
            self.assertFalse(out)

    def test_history_does_not_consume_execution_budget_or_launch_worker(self):
        p, calls = plan(), []
        p["cases"][0]["action"] = "historical_stage_subset_verified"
        def execute(c, budget, group):
            calls.append((c["id"], budget))
            return dict(status="timing_completed_unmodified")
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(p, tmp, execute, clock=Clock(), cleanup_reserve_s=0)
            self.assertEqual(out["a4"]["status"], "historical_stage_subset_verified")
            self.assertEqual(calls[0], ("a9", 10.))

    def test_unresolved_history_never_silently_reruns(self):
        p = plan(); p["cases"][0]["action"] = "history_resolution_needed"
        calls = []
        def execute(c, *args):
            calls.append(c["id"]); return dict(status="timing_completed_unmodified")
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(p, tmp, execute, clock=Clock(), cleanup_reserve_s=0)
            self.assertEqual(calls, ["b4", "b9", "b16"])
            self.assertEqual(out["a9"]["status"], "blocked_history")

    def test_dead_worker_recovery_does_not_restart_or_reset_group(self):
        p, clock = plan(), Clock()
        with tempfile.TemporaryDirectory() as tmp:
            state = dict(manifest_hash=runner.manifest_hash(p), campaign_started_epoch=1000.,
                compute_deadline_epoch=1100., campaign_deadline_epoch=1120., last_clock_epoch=1002.,
                groups={"a":dict(started_epoch=1000., deadline_epoch=1010.)},
                outcomes={"a4":dict(status="running")})
            runner.save(Path(tmp)/"queue_state.json", state)
            called = []
            def execute(c, *args):
                called.append(c["id"]); return dict(status="timing_completed_unmodified")
            out = runner.run_queue(p, tmp, execute, clock=clock, cleanup_reserve_s=0)
            self.assertEqual(called, ["b4", "b9", "b16"])
            self.assertEqual(out["a4"]["status"], "interrupted")
            self.assertEqual(runner.read(Path(tmp)/"queue_state.json")["groups"]["a"]["deadline_epoch"],1010.)

    def test_corrupt_state_and_changed_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"queue_state.json"; path.write_text("broken")
            with self.assertRaises(json.JSONDecodeError):
                runner.run_queue(plan(),tmp,lambda *x:None,clock=Clock())
            path.unlink()
            runner.run_queue(plan(),tmp,lambda *x:dict(status="cancelled"),clock=Clock())
            p=plan(); p["budget"]["compute_deadline_offset_s"]+=1
            with self.assertRaises(ValueError): runner.run_queue(p,tmp,lambda *x:None,clock=Clock())

    def test_worker_not_confirmed_dead_holds_all_groups(self):
        calls = []
        def execute(case, *args):
            calls.append(case["id"])
            raise runner.WorkerStillRunning("exit unconfirmed")
        with tempfile.TemporaryDirectory() as tmp:
            out = runner.run_queue(plan(), tmp, execute, clock=Clock(), cleanup_reserve_s=0)
            self.assertEqual(calls, ["a4"])
            self.assertEqual(out["a4"]["status"], "running")
            self.assertEqual(runner.read(Path(tmp)/"queue_state.json")["status"], "worker_state_unknown")

    def test_failure_before_repair_accounting_still_reports_and_advances_group(self):
        p = plan()
        for case in p["cases"]:
            case.update(dis_type="test", d=1.,
                        sites=list(range(4)) if case["n"] == 4 else [0, 1])
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            def execute(case, *args):
                calls.append(case["id"])
                status = "solver_error" if case["id"] == "a4" else "timing_completed_unmodified"
                if status == "solver_error":
                    runner.save(Path(tmp)/"cases"/case["id"]/"result.json",
                                dict(status=status, nan_repair=None, error="runtime import failure"))
                return dict(status=status)
            def update(outcomes, status, active, state):
                runner.write_report(p, tmp, outcomes, status, active, state)
            out = runner.run_queue(p, tmp, execute, clock=Clock(), cleanup_reserve_s=0, on_update=update)
            self.assertEqual(calls, ["a4", "b4", "b9", "b16"])
            self.assertEqual(out["a9"]["status"], "skipped_after_group_failure")
            report = runner.read(Path(tmp)/"summary.json")
            self.assertEqual(report["status"], "finished")
            self.assertIsNone(report["cases"][0]["nan_count"])

    def test_committed_measurement_recovers_success_without_rerun(self):
        p = plan()
        p["cases"][0].update(sites=[0, 1, 2, 3], protocol_id="test-protocol")
        with tempfile.TemporaryDirectory() as tmp:
            state = dict(manifest_hash=runner.manifest_hash(p), campaign_started_epoch=1000.,
                compute_deadline_epoch=1100., campaign_deadline_epoch=1120., last_clock_epoch=1002.,
                groups={"a":dict(started_epoch=1000., deadline_epoch=1010.)},
                outcomes={"a4":dict(status="running")})
            runner.save(Path(tmp)/"queue_state.json", state)
            folder = Path(tmp)/"cases/a4"
            runner.save(folder/"measurement.json", dict(status="completed", worker_still_running=False))
            runner.save(folder/"input_identity.json", {"input_sha256":"fixture"})
            runner.save(folder/"result.json", dict(status="timing_completed_unmodified", case_id="a4",
                protocol_id="test-protocol", sites=[0, 1, 2, 3], stop_criterion_met=True,
                nan_repair=dict(total_count=0), timing=dict(sites=[dict(site=i) for i in range(4)])))
            calls = []
            def execute(case, *args):
                calls.append(case["id"])
                return dict(status="timing_completed_unmodified")
            out = runner.run_queue(p, tmp, execute, clock=Clock(), cleanup_reserve_s=0)
            self.assertEqual(calls, ["a9", "a16", "b4", "b9", "b16"])
            self.assertEqual(out["a4"]["status"], "timing_completed_unmodified")
            self.assertTrue(out["a4"]["recovered_completed"])


@unittest.skipUnless(importlib.util.find_spec("psutil"), "psutil required for process isolation")
class ActualWorkerTests(unittest.TestCase):
    def test_failed_child_and_budget_kill_leave_next_group_independent(self):
        from cpu_baseline_supervisor import supervise
        import time
        p = plan()
        p["campaign_started_epoch"] = time.time()
        p["budget"]["compute_deadline_offset_s"] = 120.
        for group in p["parameter_groups"]:
            group["budget_s"] = 30.
        called, measured = [], []
        with tempfile.TemporaryDirectory() as tmp:
            def execute(case, allowance, group):
                cid = case["id"]; called.append(cid)
                code = ("raise SystemExit(7)" if cid == "a4" else
                        "import time; time.sleep(30)" if cid == "b9" else "print('ok')")
                m = supervise([sys.executable, "-c", code], Path(tmp)/"cases"/cid,
                              timeout_s=min(allowance, .3 if cid == "b9" else 10.),
                              memory_limit_bytes=256*2**20, sample_interval_s=.02)
                measured.append(m)
                return dict(status={"completed":"timing_completed_unmodified",
                                    "timeout":"budget_exhausted"}.get(m["status"],m["status"]),
                            measurement=m)
            out = runner.run_queue(p, tmp, execute, cleanup_reserve_s=1.)
            self.assertEqual(called,["a4","b4","b9"])
            self.assertEqual(out["a4"]["measurement"]["exit_code"],7)
            self.assertEqual(out["a9"]["status"],"skipped_after_group_failure")
            self.assertEqual(out["b4"]["status"],"timing_completed_unmodified")
            self.assertEqual(out["b9"]["status"],"budget_exhausted")
            self.assertEqual(out["b16"]["status"],"skipped_after_group_budget")
            self.assertTrue(all(not m["worker_still_running"] for m in measured))


if __name__ == "__main__":
    unittest.main()
