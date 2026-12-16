#!/usr/bin/env python3
"""Run one case from a prepared timing manifest in isolation.

This is the tail-run path for a single unfinished target: it reuses the suite
supervisor, source-hash gate and fresh-result validation without touching the
durable campaign queue (whose manifest is frozen for its whole run).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_cpu_timing_suite as suite


def utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch,
                                  timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allowance-hours", type=float, default=100.)
    parser.add_argument("--physical-cores", type=int, default=64)
    args = parser.parse_args()
    if not 0 < args.allowance_hours < 1000:
        parser.error("--allowance-hours must be finite and between 0 and 1000")

    import psutil
    from run_cpu_baseline import environment, memory_estimate, physical_affinity
    from cpu_baseline_supervisor import supervise

    plan = suite.read(args.manifest)
    suite.verify_sources(plan)
    case = next((c for c in plan["cases"] if c["id"] == args.case_id), None)
    if case is None:
        parser.error("Unknown case_id: " + args.case_id)
    if case.get("action") != "run":
        parser.error("Case is not runnable: %s (%s)" % (case["id"], case.get("action")))

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    folder = output / "cases" / case["id"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        parser.error("Refusing to overwrite an existing result: " + str(folder))

    import shutil
    if shutil.disk_usage(output).free < 20 * 2**30 or shutil.disk_usage("/").free < 2 * 2**30:
        raise SystemExit("disk_limit: preflight_disk_floor")

    affinity = physical_affinity(args.physical_cores)
    limit = min(int(psutil.virtual_memory().available * .7), 350 * 2**30)
    points = len(case["grid"]["values"]) if "values" in case["grid"] else case["grid"]["points"]
    required = memory_estimate(case["n"], points)
    if required["preflight_bytes"] > limit:
        raise SystemExit("memory_preflight_rejected: %s > %s" % (required["preflight_bytes"], limit))

    started = time.time()
    deadline = started + args.allowance_hours * 3600
    context = dict(case=case, output=str(output), affinity=affinity,
                   memory_limit_bytes=limit, disk_floor_gib=20,
                   source_sha256=plan.get("source_sha256", {}),
                   group_deadline_epoch=deadline)
    suite.save(folder / "case.json", context)

    tmp, cache = output.parent / "tmp", output.parent / "cache"
    tmp.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    env = environment(args.physical_cores)
    env.update(TMPDIR=str(tmp), XDG_CACHE_HOME=str(cache))

    measurement = supervise([sys.executable, str(HERE / "cpu_timing_worker.py"),
                             "--worker", str(folder / "case.json")],
                            folder, timeout_s=max(1., args.allowance_hours * 3600 - 10.),
                            memory_limit_bytes=limit, sample_interval_s=.5, env=env)
    suite.save(folder / "measurement.json", measurement)
    if measurement.get("worker_still_running"):
        raise SystemExit("worker_state_unknown: supervision could not confirm worker exit")

    result = suite.read(folder / "result.json", {})
    measured = measurement["status"]
    if measured == "timeout":
        status, reason = "budget_exhausted", "single_case_deadline"
    elif measured == "cancelled":
        status, reason = "cancelled", "user_cancel"
    elif measured == "completed":
        status, reason = suite.validate_fresh_result(case, folder), None
    else:
        status = result.get("status") if result.get("status") in suite.FAILURES else measured
        status = status if status in suite.FAILURES else "failed"
        reason = result.get("error") or measurement.get("termination_reason")

    estimate = (result.get("estimate") or {})
    row = dict(case_id=case["id"], protocol_id=case.get("protocol_id"), n=case["n"],
               layout=case.get("dis_type"), site_count=len(case["sites"]),
               sites=json.dumps(case["sites"]), status=status,
               solver_wall_s=result.get("solver_wall_s"),
               stage_sum_s=result.get("stage_sum_s"),
               estimated_full_stage_sum_s=estimate.get("full_total_s"),
               worker_wall_s=result.get("worker_wall_s"),
               nan_count=(result.get("nan_repair") or {}).get("total_count"),
               peak_rss_bytes=measurement.get("peak_rss_bytes"),
               reason=reason, finished_at=utc())
    suite.save(output / "summary.json", dict(protocol_id=plan.get("protocol_id"),
        manifest=str(args.manifest.resolve()), started_at=utc(started), cases=[row]))
    with (output / "summary.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (output / "summary.csv.tmp").replace(output / "summary.csv")
    print(json.dumps(row, ensure_ascii=False))
    return 0 if status in suite.SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())
