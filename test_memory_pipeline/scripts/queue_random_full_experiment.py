#!/usr/bin/env python3
"""Run a frozen validation/formal experiment plan after the GPU is idle.

This controller has no case timeout. It never signals unrelated processes.
Each stage's command and required JSON assertions are part of the saved plan.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from zoneinfo import ZoneInfo


class Cancelled(Exception):
    pass


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def save(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def verify_sources(root):
    count = 0
    for line in (root / "manifest.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        relative = Path(name.lstrip("*"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe source manifest path")
        source = root / relative
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f"missing or symlinked frozen source: {relative}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"frozen source changed: {relative}")
        count += 1
    return count


def gpu_processes():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    if result.stderr.strip():
        raise RuntimeError(result.stderr.strip())
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def check_assertions(root, assertions):
    checked = []
    for assertion in assertions:
        path = root / assertion["path"]
        value = json.loads(path.read_text())
        for key in assertion["key"].split("."):
            value = value[key]
        if value != assertion["equals"] or type(value) is not type(assertion["equals"]):
            raise RuntimeError(f"stage assertion failed: {assertion}; actual={value!r}")
        checked.append(assertion)
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args(argv)
    plan_path = args.plan.resolve(strict=True)
    root = plan_path.parent
    plan = json.loads(plan_path.read_text())
    state_path = root / "controller_status.json"
    if state_path.exists():
        raise RuntimeError("controller status already exists; refusing to restart/overwrite")
    state = dict(status="starting", started_at=now(), pid=os.getpid(),
                 plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                 root=str(root), stage=None, active_pid=None, stages=[],
                 total_steps_cap=None, flow_time_cap=None, case_timeout_s=None)
    active = None

    def cancelled(signum, frame):
        raise Cancelled(f"received signal {signum}")

    def check_cancel():
        if (root / "CANCEL").exists():
            raise Cancelled("experiment CANCEL file exists")

    signal.signal(signal.SIGTERM, cancelled)
    signal.signal(signal.SIGINT, cancelled)
    save(state_path, state)
    try:
        state["verified_source_files"] = verify_sources(root)
        state.update(status="waiting_for_idle_gpu", stage="readiness")
        while True:
            check_cancel()
            processes = gpu_processes()
            state["readiness"] = dict(checked_at=now(), compute_processes=processes)
            save(state_path, state)
            if not processes:
                break
            time.sleep(10)
        for stage in plan["stages"]:
            check_cancel()
            verify_sources(root)
            if hashlib.sha256(plan_path.read_bytes()).hexdigest() != state["plan_sha256"]:
                raise RuntimeError("experiment plan changed after startup")
            record = dict(name=stage["name"], command=stage["command"],
                          started_at=now(), status="running")
            state["stages"].append(record)
            state.update(status="running", stage=stage["name"])
            env = dict(os.environ)
            env.update(plan.get("environment", {}))
            with (root / (stage["name"] + ".log")).open("xb") as log:
                active = subprocess.Popen(stage["command"], cwd=root, env=env,
                                          stdout=log, stderr=subprocess.STDOUT)
                record["pid"] = active.pid
                state["active_pid"] = active.pid
                save(state_path, state)
                while active.poll() is None:
                    check_cancel()
                    time.sleep(1)
                record.update(exit_code=active.returncode, finished_at=now())
                state["active_pid"] = None
                if active.returncode:
                    record["status"] = "failed"
                    raise RuntimeError(f"stage {stage['name']} exited {active.returncode}")
                record["assertions"] = check_assertions(root, stage.get("assertions", []))
                record["status"] = "completed"
                active = None
                save(state_path, state)
        state.update(status="completed", stage="finished", finished_at=now())
    except BaseException as exc:
        if active is not None and active.poll() is None:
            # This is the stage process created above, never a discovered PID.
            active.terminate()
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                active.kill()
                active.wait()
        state.update(status="cancelled" if isinstance(exc, Cancelled) else "failed",
                     error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                     active_pid=None, finished_at=now())
        if state["stages"] and state["stages"][-1]["status"] == "running":
            state["stages"][-1].update(status=state["status"], finished_at=now())
        save(state_path, state)
        return 1
    finally:
        state["updated_at"] = now()
        save(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
