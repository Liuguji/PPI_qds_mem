#!/usr/bin/env python3
"""Prepare and run the CPU timing campaign in isolated workers.

The queue never retries terminal cases. Numerical failure, budget exhaustion,
historical timing and repaired computations remain distinct outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SUCCESS = {"timing_completed_unmodified", "timing_completed_sanitized",
           "historical_stage_subset_verified"}
FAILURES = {"failed", "input_validation_failed", "device_mismatch",
            "shape_mismatch", "dtype_mismatch", "inf_detected", "solver_error",
            "oom", "memory_limit", "memory_preflight_rejected", "resource_rejected",
            "disk_limit", "interrupted", "timing_incomplete"}
TERMINAL = SUCCESS | FAILURES | {
    "budget_exhausted", "skipped_after_group_failure", "skipped_after_group_budget",
    "history_resolution_needed", "blocked_history", "not_run_budget", "cancelled"}


class WorkerStillRunning(RuntimeError):
    """Do not start any independent successor until worker identity is resolved."""


def utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch,
                                  timezone.utc).isoformat()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                              allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    # Corrupt durable state must not be interpreted as a fresh queue.
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def root_path(relative):
    path = (ROOT / relative).resolve()
    path.relative_to(ROOT.resolve())
    return path


def manifest_hash(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_sources(plan):
    for relative, expected in plan.get("source_sha256", {}).items():
        if digest(root_path(relative)) != expected:
            raise ValueError("Frozen source changed: " + relative)
    for artifact in plan.get("artifacts", []):
        if digest(root_path(artifact["path"])) != artifact["sha256"]:
            raise ValueError("Historical artifact changed: " + artifact["path"])


def prepare(output, package=None, design=None):
    from cpu_timing_plan import build_plan
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Use a new preparation directory")
    started = time.time()
    plan = build_plan(ROOT, design)
    plan["campaign_started_epoch"] = started
    plan["campaign_started_at"] = utc(started)
    plan["prepared_at"] = utc()
    files = set((ROOT / "code").rglob("*.py"))
    files.update((ROOT / "test_imb/scripts").glob("*cpu*.py"))
    files.add(root_path(plan["design_path"]))
    files.add(ROOT / "test_imb/configs/cpu_gpu_parameter_plan_20261102.json")
    files.add(ROOT / "test_imb/configs/cpu_paper_suite_20261102.json")
    files.add(ROOT / "test_imb/configs/cpu_baseline_lab.json")
    files.add(ROOT / "test_imb/CPU_GPU_PARAMETER_PLAN_20261102.md")
    plan["source_sha256"] = {p.relative_to(ROOT).as_posix(): digest(p)
                              for p in sorted(files) if p.is_file()}
    save(output / "manifest.json", plan)
    if package:
        members = set(plan["source_sha256"])
        members.update(a["path"] for a in plan.get("artifacts", []))
        with tarfile.open(package, "w:gz") as archive:
            archive.add(output / "manifest.json", arcname="manifest.json")
            for name in sorted(members):
                archive.add(root_path(name), arcname="sources/" + name)
        save(output / "package.json", {"path": str(Path(package).resolve()),
             "sha256": digest(package), "bytes": Path(package).stat().st_size})
    print(json.dumps({"cases": len(plan["cases"]), "manifest": str(output / "manifest.json"),
                      "actions": dict(Counter(c["action"] for c in plan["cases"])),
                      "package": package}))
    return plan


def groups_of(plan):
    return sorted(plan["parameter_groups"], key=lambda g: g["group_order"])


def validate_fresh_result(case, folder):
    folder = Path(folder)
    result = read(folder / "result.json", {})
    status = result.get("status")
    if status not in SUCCESS - {"historical_stage_subset_verified"}:
        raise ValueError("Worker exited without a complete timing result")
    if result.get("case_id") != case["id"]:
        raise ValueError("Worker result case identity differs")
    if result.get("protocol_id") != case.get("protocol_id"):
        raise ValueError("Worker result protocol differs")
    if result.get("sites") != case["sites"] or not result.get("stop_criterion_met"):
        raise ValueError("Worker timing has wrong scope or incomplete H stopping condition")
    rows = result.get("timing", {}).get("sites", [])
    if [r["site"] for r in rows] != case["sites"]:
        raise ValueError("Missing complete operator timing rows")
    if not (folder / "input_identity.json").is_file():
        raise ValueError("Missing frozen input identity")
    repairs = result.get("nan_repair", {}).get("total_count")
    if not isinstance(repairs, int) or repairs < 0:
        raise ValueError("Missing NaN repair accounting")
    if (status == "timing_completed_unmodified") != (repairs == 0):
        raise ValueError("Timing kind conflicts with NaN repair count")
    return status


def run_queue(plan, output, execute_case, *, clock=time.time,
              cancelled=lambda: False, on_update=lambda *args: None,
              cleanup_reserve_s=10.0):
    """Durable group fail-stop queue; execute_case(case, allowed_s, group_state).

    The caller checks worker liveness before recovery. Tests inject a clock and
    executor; production reserves cleanup time inside each immutable deadline.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    h = manifest_hash(plan)
    state = read(output / "queue_state.json")
    if state is None:
        t0 = plan.get("campaign_started_epoch", clock())
        state = {"manifest_hash": h, "campaign_started_epoch": t0,
                 "compute_deadline_epoch": t0 + plan["budget"]["compute_deadline_offset_s"],
                 "campaign_deadline_epoch": t0 + plan["budget"]["campaign_total_s"],
                 "groups": {}, "outcomes": {}, "last_clock_epoch": t0}
    elif state["manifest_hash"] != h:
        raise ValueError("Cannot resume with a changed manifest")
    outcomes = state["outcomes"]
    cases = {c["id"]: c for c in plan["cases"]}

    def stamp():
        state["last_clock_epoch"] = max(state["last_clock_epoch"], clock())
        return state["last_clock_epoch"]

    def persist(status="running", active=None):
        state.update(status=status, active_case=active, updated_at=utc(stamp()))
        save(output / "queue_state.json", state)
        save(output / "outcomes.json", outcomes)
        on_update(outcomes, status, active, state)

    def set_outcome(cid, status, **fields):
        outcomes[cid] = dict(status=status, finished_at=utc(stamp()), **fields)

    # Recover stopped workers only after run_suite's process identity check.
    for cid, previous in list(outcomes.items()):
        if previous.get("status") == "running":
            measurement = read(output / "cases" / cid / "measurement.json", {})
            if measurement.get("status") == "timeout":
                set_outcome(cid, "budget_exhausted", reason="recovered_supervisor_timeout")
            elif measurement.get("status") == "cancelled":
                set_outcome(cid, "cancelled", reason="recovered_user_cancel")
            elif measurement.get("status") == "completed" and not measurement.get("worker_still_running", True):
                try:
                    status = validate_fresh_result(cases[cid], output / "cases" / cid)
                    set_outcome(cid, status, measurement=measurement, recovered_completed=True)
                except (ValueError, KeyError, TypeError):
                    set_outcome(cid, "interrupted", reason="completed_supervision_without_valid_timing_result")
            else:
                set_outcome(cid, "interrupted", reason="dead_worker_without_resumable_state")
    if any(o.get("status") == "cancelled" for o in outcomes.values()):
        persist("cancelled")
        return outcomes
    persist()

    for group in groups_of(plan):
        gid = group["group_id"]
        gs = state["groups"].setdefault(gid, {"started_epoch": None, "deadline_epoch": None})
        blocker = None
        block_kind = None
        for cid in group["ordered_case_ids"]:
            case = cases[cid]
            if cancelled():
                persist("cancelled")
                return outcomes
            prior = outcomes.get(cid, {})
            status = prior.get("status")
            if status in TERMINAL:
                if status in FAILURES or status == "skipped_after_group_failure":
                    blocker, block_kind = cid, "failure"
                elif status in {"budget_exhausted", "skipped_after_group_budget"}:
                    blocker, block_kind = cid, "budget"
                elif status in {"history_resolution_needed", "blocked_history"}:
                    blocker, block_kind = cid, "history"
                continue
            # Previously completed history remains available independently of
            # another unresolved historical record; no new worker is launched.
            if case["action"] == "historical_stage_subset_verified":
                set_outcome(cid, "historical_stage_subset_verified", historical=True)
                persist()
                continue
            if case["action"] == "history_resolution_needed":
                set_outcome(cid, "history_resolution_needed", reason=case.get("history_error"))
                blocker, block_kind = cid, "history"
                persist()
                continue
            if blocker:
                label = {"failure": "skipped_after_group_failure",
                         "budget": "skipped_after_group_budget", "history": "blocked_history"}[block_kind]
                set_outcome(cid, label, blocked_by_case_id=blocker, not_executed=True)
                persist()
                continue
            current = stamp()
            if current >= state["compute_deadline_epoch"] - cleanup_reserve_s:
                for other in plan["cases"]:
                    if other["id"] not in outcomes:
                        set_outcome(other["id"], "not_run_budget", reason="global_compute_deadline",
                                    not_executed=True)
                persist("global_budget_stop")
                return outcomes
            if case["action"] != "run" or group["budget_s"] <= 0:
                raise ValueError("New execution lacks an authorized group budget")
            if gs["started_epoch"] is None:
                gs["started_epoch"] = current
                gs["deadline_epoch"] = min(current + group["budget_s"], state["compute_deadline_epoch"])
            remaining = gs["deadline_epoch"] - current - cleanup_reserve_s
            if remaining <= 0:
                set_outcome(cid, "skipped_after_group_budget", not_executed=True,
                            reason="group_window_consumed_before_dispatch")
                blocker, block_kind = cid, "budget"
                persist()
                continue
            outcomes[cid] = {"status": "running", "started_at": utc(current),
                             "deadline_epoch": gs["deadline_epoch"], "worker_allowance_s": remaining}
            persist(active=cid)
            try:
                outcome = execute_case(case, remaining, gs)
                if outcome.get("status") not in SUCCESS | FAILURES | {"budget_exhausted", "cancelled"}:
                    raise ValueError("Executor returned an invalid terminal status")
            except WorkerStillRunning as exc:
                outcomes[cid]["reason"] = str(exc)
                persist("worker_state_unknown", active=cid)
                return outcomes
            except Exception as exc:
                outcome = {"status": "failed", "error": type(exc).__name__ + ": " + str(exc),
                           "traceback": traceback.format_exc()}
            outcomes[cid] = dict(outcome, finished_at=utc(stamp()))
            gs["elapsed_wall_s"] = max(0., stamp() - gs["started_epoch"])
            if outcome["status"] in FAILURES:
                blocker, block_kind = cid, "failure"
            elif outcome["status"] == "budget_exhausted":
                blocker, block_kind = cid, "budget"
            persist()
            if outcome["status"] == "cancelled":
                persist("cancelled")
                return outcomes
        gs["closed_at"] = utc(stamp())
        persist()
    persist("finished")
    return outcomes


def write_report(plan, output, outcomes, status, active, state):
    output = Path(output)
    rows = []
    for case in plan["cases"]:
        cid = case["id"]
        outcome = outcomes.get(cid, {})
        result = read(output / "cases" / cid / "result.json", {})
        timing = result.get("timing", {})
        m = outcome.get("measurement", {})
        history = result.get("status") == "historical_stage_subset_verified"
        rows.append(dict(case_id=cid, protocol_id=case.get("protocol_id"),
            n=case["n"], layout=case["dis_type"], d=case["d"], site_count=len(case["sites"]),
            status=outcome.get("status", "pending"), historical=history,
            solver_wall_s=None if history else result.get("solver_wall_s", timing.get("total_s")),
            stage_sum_s=result.get("stage_sum_s", timing.get("stage_sum_s")),
            estimated_full_stage_sum_s=(result.get("estimate") or {}).get("full_total_s"),
            worker_wall_s=None if history else result.get("worker_wall_s"),
            original_h_converged=result.get("original_h_converged"),
            stop_criterion_met=result.get("stop_criterion_met"),
            numerical_modified=result.get("numerical_modified"),
            nan_count=(result.get("nan_repair") or {}).get("total_count"),
            rss_peak_bytes=None if history else m.get("peak_rss_bytes"),
            blocked_by_case_id=outcome.get("blocked_by_case_id"),
            reason=outcome.get("reason", outcome.get("error"))))
    save(output / "summary.json", dict(status=status, active_case=active, updated_at=utc(),
        counts=dict(Counter(r["status"] for r in rows)), cases=rows,
        compute_deadline_at=utc(state["compute_deadline_epoch"]),
        campaign_deadline_at=utc(state["campaign_deadline_epoch"])))
    tmp = output / "summary.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case_id"])
        w.writeheader(); w.writerows(rows)
    tmp.replace(output / "summary.csv")
    lines = ["# CPU 计时运行记录", "", "状态：`%s`；更新时间UTC：%s。" % (status, utc()),
             "协议：`%s`。" % plan.get("protocol_id"),
             "", "历史阶段汇总、正常实测、NaN修复计时分别标记。pending/running不是完成结果。",
             "阶段和为实测采样站点之和；全n估计秒是按采样站点外推的估算值，不是实测。"
             "本轮不执行ED或物理精度验收。组内失败跳过更大规模；预算停止单独标记。", "",
             "| 势 | n | 采样site数 | 状态 | 阶段和秒 | 全n估计秒 |",
             "|---|---:|---:|---|---:|---:|"]
    for r in rows:
        def cell(value):
            return "" if value is None else value
        lines.append("| {layout} | {n} | {site_count} | {status} | {stage} | {estimate} |".format(
            layout=r["layout"], n=r["n"], site_count=r["site_count"], status=r["status"],
            stage=cell(r["stage_sum_s"]), estimate=cell(r["estimated_full_stage_sum_s"])))
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(plan, output):
    import fcntl
    import psutil
    from cpu_baseline_supervisor import supervise
    from run_cpu_baseline import environment, memory_estimate, physical_affinity
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_sources(plan)
        prior = read(output / "manifest.json")
        if prior is not None and manifest_hash(prior) != manifest_hash(plan):
            raise ValueError("Output belongs to a different manifest")
        if (not (output / "queue_state.json").exists()
                and time.time() >= plan["campaign_started_epoch"] + plan["budget"]["setup_s"]):
            raise RuntimeError("Preparation deadline expired; formal execution was not started")
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                args = proc.info["cmdline"] or []
                if proc.pid != os.getpid() and "--worker" in args and any(str(output) in a for a in args):
                    raise RuntimeError("Existing worker still active: PID %d" % proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        save(output / "manifest.json", plan)
        for cid, record in plan.get("history_results", {}).items():
            save(output / "cases" / cid / "result.json", record)
        tmp, cache = output.parent / "tmp", output.parent / "cache"
        tmp.mkdir(exist_ok=True); cache.mkdir(exist_ok=True)
        anchor_epoch, anchor_mono = time.time(), time.monotonic()

        def clock():
            return max(time.time(), anchor_epoch + time.monotonic() - anchor_mono)

        def execute(case, allowance, group_state):
            import shutil
            before = clock()
            folder = output / "cases" / case["id"]
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(output).free < 20 * 2**30 or shutil.disk_usage("/").free < 2 * 2**30:
                return dict(status="disk_limit", reason="preflight_disk_floor")
            affinity = physical_affinity(case.get("physical_cores", 64))
            limit = min(int(psutil.virtual_memory().available * .7), 350 * 2**30)
            points = len(case["grid"]["values"]) if "values" in case["grid"] else case["grid"]["points"]
            required = memory_estimate(case["n"], points)
            if required["preflight_bytes"] > limit:
                return dict(status="memory_preflight_rejected", required=required, memory_limit_bytes=limit)
            context = dict(case=case, output=str(output), affinity=affinity,
                memory_limit_bytes=limit, disk_floor_gib=20,
                source_sha256=plan.get("source_sha256", {}), group_deadline_epoch=group_state["deadline_epoch"])
            save(folder / "case.json", context)
            env = environment(case.get("physical_cores", 64))
            env.update(TMPDIR=str(tmp), XDG_CACHE_HOME=str(cache))
            allowance = min(allowance - (clock() - before),
                            group_state["deadline_epoch"] - clock() - 10.)
            if allowance <= 0:
                return dict(status="budget_exhausted", reason="preflight_consumed_remaining_budget")
            measurement = supervise([sys.executable, str(Path(__file__).with_name("cpu_timing_worker.py")),
                "--worker", str(folder / "case.json")], folder, timeout_s=allowance,
                memory_limit_bytes=limit, sample_interval_s=.5, env=env)
            save(folder / "measurement.json", measurement)
            if measurement.get("worker_still_running"):
                raise WorkerStillRunning("Supervision could not confirm worker exit; dispatch held")
            result = read(folder / "result.json", {})
            measured = measurement["status"]
            if measured == "timeout":
                return dict(status="budget_exhausted", reason="group_or_campaign_deadline", measurement=measurement)
            if measured == "cancelled":
                return dict(status="cancelled", measurement=measurement)
            if measured != "completed":
                failure = result.get("status")
                if failure not in FAILURES:
                    failure = measured if measured in FAILURES else "failed"
                return dict(status=failure, measurement=measurement,
                            error=result.get("error", measurement.get("termination_reason")))
            status = validate_fresh_result(case, folder)
            return dict(status=status, measurement=measurement)

        def update(outcomes, status, active, state):
            save(output / "controller.json", dict(pid=os.getpid(), status=status, active_case=active,
                manifest_hash=manifest_hash(plan), updated_at=utc(),
                compute_deadline_at=utc(state["compute_deadline_epoch"]),
                campaign_deadline_at=utc(state["campaign_deadline_epoch"])))
            write_report(plan, output, outcomes, status, active, state)

        return run_queue(plan, output, execute, clock=clock,
                         cancelled=lambda: (output / "CANCEL").exists(), on_update=update)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--execute", metavar="MANIFEST")
    p.add_argument("--output", required=True)
    p.add_argument("--package")
    p.add_argument("--design", help="Timing design JSON; defaults to the sample2 design")
    args = p.parse_args()
    if args.prepare:
        prepare(args.output, args.package, args.design)
    else:
        if args.design:
            p.error("--design is only valid with --prepare")
        run_suite(read(args.execute), args.output)


if __name__ == "__main__":
    main()
