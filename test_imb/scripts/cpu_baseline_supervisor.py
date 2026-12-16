"""Bounded supervision of one CPU worker; no scientific dependencies are loaded.

RSS is the sum of live process-tree RSS samples, not a kernel high-water mark.
CPU time sums the latest user+system observation for every process identity seen.
Very short-lived descendants can fall between samples. Kernel high-water
measurements, when available, are supplied separately by the worker.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

import psutil


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _progress(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return str(value.get("phase", "startup")), value.get("site")
    except (OSError, ValueError, TypeError):
        # A worker may not have emitted progress yet, or be replacing the file.
        pass
    return None


def _cancel_marker(directory):
    for parent in (directory, directory.parent, directory.parent.parent):
        marker = parent / "CANCEL"
        if marker.exists():
            return str(marker)
    return None


def _group_exists(group):
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class _AdoptedWorker:
    """Observe a verified existing worker without pretending it is our child."""

    def __init__(self, pid, command, original_epoch):
        self.pid = int(pid)
        self.process = None
        self.create_time = None
        try:
            process = psutil.Process(self.pid)
            created = process.create_time()
            if abs(created - original_epoch) > 300:
                raise ValueError("adopted PID start time does not match the original run")
            if process.cmdline()[1:] != command[1:]:
                raise ValueError("adopted PID command does not match this worker case")
            if os.getpgid(self.pid) != self.pid:
                raise ValueError("adopted worker must own its original private process group")
            self.process, self.create_time = process, created
        except psutil.NoSuchProcess:
            pass

    def exited(self):
        if self.process is None:
            return True
        try:
            return (not self.process.is_running()
                    or self.process.status() == psutil.STATUS_ZOMBIE)
        except psutil.NoSuchProcess:
            return True

    def poll(self):
        # POSIX wait cannot recover a non-child's exit code.
        self.exited()
        return None

    def wait(self, timeout=None):
        deadline = time.monotonic() + (timeout if timeout is not None else 1.0)
        while not self.exited():
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(["adopted", str(self.pid)], timeout)
            time.sleep(0.02)
        return None


def _exited(worker):
    if isinstance(worker, _AdoptedWorker):
        return worker.exited()
    return worker.poll() is not None


def _adopted_completion(directory, original_epoch):
    """Accept only a finished result written for the original worker's run."""
    try:
        path = directory / "result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        if path.stat().st_mtime < original_epoch:
            return "failed", "adopted worker exited; result.json predates this run"
        if result.get("status") in ("complete", "partial_sites_completed"):
            return "completed", "adopted worker exited with a finished result.json"
        return "failed", "adopted worker exited; result.json does not report a finished run"
    except (OSError, ValueError, TypeError):
        return "failed", "adopted worker exited without a readable finished result.json"


def _restore_samples(path):
    """Reconstruct summaries from the previous controller's durable CSV."""
    state = dict(metrics={}, peak_rss=0, max_threads=0, max_processes=0,
                 samples=0, elapsed=0.0, cpu=0.0, phase="startup", site=None)
    if not path.exists() or path.stat().st_size == 0:
        return state
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                elapsed, cpu = float(row["elapsed_s"]), float(row["cpu_s"])
                rss, threads = int(row["rss_bytes"]), int(row["threads"])
                processes = int(row["pid_count"])
                phase = row["phase"]
            except (KeyError, ValueError, TypeError):
                continue
            for label in (state["phase"], phase):
                state["metrics"].setdefault(label, dict(
                    peak_rss_bytes=0, cpu_s=0.0, wall_s=0.0, max_threads=0, samples=0))
            previous = state["metrics"][state["phase"]]
            previous["wall_s"] += max(0.0, elapsed - state["elapsed"])
            previous["cpu_s"] += max(0.0, cpu - state["cpu"])
            current = state["metrics"][phase]
            current["peak_rss_bytes"] = max(current["peak_rss_bytes"], rss)
            current["max_threads"] = max(current["max_threads"], threads)
            current["samples"] += 1
            state["peak_rss"] = max(state["peak_rss"], rss)
            state["max_threads"] = max(state["max_threads"], threads)
            state["max_processes"] = max(state["max_processes"], processes)
            state["samples"] += 1
            state.update(elapsed=max(state["elapsed"], elapsed),
                         cpu=max(state["cpu"], cpu), phase=phase, site=row.get("site"))
    return state


def _stop_group(worker):
    """Stop only the private process group created for this worker."""
    signals = []
    try:
        os.killpg(worker.pid, signal.SIGTERM)
        signals.append("SIGTERM")
    except ProcessLookupError:
        pass
    except PermissionError:
        signals.append("SIGTERM_PERMISSION_DENIED")
        return signals
    deadline = time.monotonic() + 5.0
    while _group_exists(worker.pid) and time.monotonic() < deadline:
        # Reap the leader promptly, so its zombie does not prolong the grace.
        worker.poll()
        time.sleep(0.05)
    if _group_exists(worker.pid):
        try:
            os.killpg(worker.pid, signal.SIGKILL)
            signals.append("SIGKILL")
        except ProcessLookupError:
            pass
        except PermissionError:
            signals.append("SIGKILL_PERMISSION_DENIED")
    try:
        worker.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass
    return signals


def supervise(
    command,
    case_dir,
    timeout_s,
    memory_limit_bytes,
    sample_interval_s=0.5,
    env=None,
    *,
    adopt_pid=None,
    original_started_at=None,
):
    """Run an argv list and record resources until exit or an explicit limit.

    ``env`` supplies the complete child environment. Working directory is inherited;
    ``case_dir`` selects output files, not the worker's working directory.
    CANCEL is checked in the case directory and its two immediate ancestors.
    ``timeout_s=None`` disables the wall deadline; memory limits and CANCEL
    remain active. The worker must finish its requested site trajectories.
    The returned status is one of completed, timeout, memory_limit, cancelled,
    failed. Newly spawned workers require exit code zero for ``completed``.
    ``adopt_pid`` attaches to a matching, already running private worker group;
    it never restarts that worker. In this mode ``original_started_at`` must be
    the original timezone-aware ISO timestamp. The existing resources.csv is
    appended and its summaries restored. Total timeout includes pre-adoption
    elapsed time. A non-child exit is confirmed by a finished result.json, and
    exit_code remains None because the kernel does not provide it to us.
    Worker stdout/stderr and supervisor errors remain in ``worker.log``.
    """
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("command must be a nonempty argv sequence, not a shell string")
    argv = [os.fspath(value) for value in command]
    timeout_s = None if timeout_s is None else float(timeout_s)
    sample_interval_s = float(sample_interval_s)
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError("timeout_s must be None or finite and positive")
    if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
        raise ValueError("sample_interval_s must be finite and positive")
    if (isinstance(memory_limit_bytes, bool)
            or int(memory_limit_bytes) != memory_limit_bytes
            or memory_limit_bytes <= 0):
        raise ValueError("memory_limit_bytes must be a positive integer")
    memory_limit_bytes = int(memory_limit_bytes)
    directory = Path(case_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / "worker.log"
    resource_path = directory / "resources.csv"
    progress_path = directory / "progress.json"
    child_env = None
    if env is not None:
        child_env = {str(key): str(value) for key, value in env.items()}

    session_started_at = _utc_now()
    session_started = time.monotonic()
    original_epoch = None
    if adopt_pid is not None:
        if isinstance(adopt_pid, bool) or int(adopt_pid) != adopt_pid or adopt_pid <= 0:
            raise ValueError("adopt_pid must be a positive integer")
        if original_started_at is None:
            raise ValueError("original_started_at is required when adopting a worker")
        original = datetime.fromisoformat(str(original_started_at).replace("Z", "+00:00"))
        if original.tzinfo is None:
            raise ValueError("original_started_at must include its timezone")
        original_epoch = original.timestamp()
        age = time.time() - original_epoch
        if age < -1:
            raise ValueError("original_started_at is in the future")
        started_at = original.isoformat()
        started = session_started - max(0.0, age)
    else:
        if original_started_at is not None:
            raise ValueError("original_started_at is only valid with adopt_pid")
        started_at, started = session_started_at, session_started
    restored = _restore_samples(resource_path) if adopt_pid is not None else None
    worker = None
    root_process = None
    known = {}
    latest_cpu = {}
    phase_metrics = {}
    previous_time = started
    previous_cpu = 0.0
    previous_phase = "startup"
    latest_phase = "startup"
    latest_site = None
    peak_rss = 0
    max_threads = 0
    max_processes = 0
    samples = 0
    observation_errors = 0
    status = None
    reason = None
    error = None
    stop_signals = []
    cancelled_by = None
    descendants_cleanup = False
    if restored is not None:
        phase_metrics = restored["metrics"]
        previous_time = started + restored["elapsed"]
        previous_cpu = restored["cpu"]
        previous_phase = latest_phase = restored["phase"]
        latest_site = restored["site"]
        peak_rss, max_threads = restored["peak_rss"], restored["max_threads"]
        max_processes, samples = restored["max_processes"], restored["samples"]

    def metric(phase):
        return phase_metrics.setdefault(phase, dict(
            peak_rss_bytes=0, cpu_s=0.0, wall_s=0.0, max_threads=0, samples=0,
        ))

    with log_path.open("a", encoding="utf-8", buffering=1) as log, \
            resource_path.open("a" if adopt_pid is not None else "w",
                               encoding="utf-8", newline="") as resources:
        if adopt_pid is not None and resource_path.stat().st_size:
            with resource_path.open("rb") as previous_stream:
                previous_stream.seek(-1, os.SEEK_END)
                if previous_stream.read(1) != b"\n":
                    resources.write("\n")
        writer = csv.DictWriter(resources, fieldnames=[
            "timestamp_utc", "elapsed_s", "phase", "site", "pid_count",
            "rss_bytes", "cpu_s", "threads", "effective_cpu_cores",
        ])
        if adopt_pid is None or resource_path.stat().st_size == 0:
            writer.writeheader()
        resources.flush()

        def sample():
            nonlocal previous_time, previous_cpu, previous_phase
            nonlocal latest_phase, latest_site, peak_rss, max_threads
            nonlocal max_processes, samples, observation_errors
            progress = _progress(progress_path)
            if progress is not None:
                latest_phase, latest_site = progress
            if root_process is not None:
                candidates = [root_process]
                try:
                    candidates += root_process.children(recursive=True)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    observation_errors += 1
                for process in candidates:
                    try:
                        identity = (process.pid, process.create_time())
                        known.setdefault(identity, process)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        observation_errors += 1
            rss, threads, process_count = 0, 0, 0
            for identity, process in list(known.items()):
                try:
                    if not process.is_running():
                        continue
                    with process.oneshot():
                        cpu = process.cpu_times()
                        latest_cpu[identity] = max(
                            latest_cpu.get(identity, 0.0), float(cpu.user + cpu.system))
                        rss += int(process.memory_info().rss)
                        threads += int(process.num_threads())
                        process_count += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    observation_errors += 1
            now = time.monotonic()
            cpu_s = max(previous_cpu, sum(latest_cpu.values()))
            delta_time = max(0.0, now - previous_time)
            delta_cpu = max(0.0, cpu_s - previous_cpu)
            previous_metric = metric(previous_phase)
            previous_metric["wall_s"] += delta_time
            previous_metric["cpu_s"] += delta_cpu
            current_metric = metric(latest_phase)
            current_metric["peak_rss_bytes"] = max(current_metric["peak_rss_bytes"], rss)
            current_metric["max_threads"] = max(current_metric["max_threads"], threads)
            current_metric["samples"] += 1
            peak_rss = max(peak_rss, rss)
            max_threads = max(max_threads, threads)
            max_processes = max(max_processes, process_count)
            samples += 1
            writer.writerow(dict(
                timestamp_utc=_utc_now(), elapsed_s=now - started,
                phase=latest_phase, site=latest_site, pid_count=process_count,
                rss_bytes=rss, cpu_s=cpu_s, threads=threads,
                effective_cpu_cores=delta_cpu / delta_time if delta_time else 0.0,
            ))
            resources.flush()
            previous_time, previous_cpu, previous_phase = now, cpu_s, latest_phase
            return rss

        try:
            cancelled_by = _cancel_marker(directory)
            if cancelled_by and adopt_pid is None:
                status, reason = "cancelled", "CANCEL existed before worker launch"
            else:
                log.write("\nSUPERVISOR_START " + json.dumps(dict(
                    started_at=started_at, command=argv, timeout_s=timeout_s,
                    memory_limit_bytes=memory_limit_bytes,
                )) + "\n")
                if adopt_pid is None:
                    worker = subprocess.Popen(
                        argv, stdout=log, stderr=subprocess.STDOUT,
                        env=child_env, start_new_session=True,
                    )
                    try:
                        root_process = psutil.Process(worker.pid)
                    except psutil.NoSuchProcess:
                        pass
                else:
                    worker = _AdoptedWorker(adopt_pid, argv, original_epoch)
                    root_process = worker.process
                    adoption = dict(
                        supervisor_pid=os.getpid(), worker_pid=worker.pid,
                        worker_create_time=worker.create_time,
                        original_started_at=started_at, timeout_s=timeout_s,
                        adopted_at=session_started_at,
                        worker_alive=not worker.exited(), resources_mode="append",
                    )
                    adoption_tmp = directory / "supervisor_adoption.json.tmp"
                    adoption_tmp.write_text(json.dumps(adoption, indent=2) + "\n",
                                            encoding="utf-8")
                    adoption_tmp.replace(directory / "supervisor_adoption.json")
                    log.write("SUPERVISOR_ADOPT " + json.dumps(adoption) + "\n")
                while True:
                    rss = sample()
                    exit_code = worker.poll()
                    if _exited(worker):
                        if adopt_pid is not None:
                            status, reason = _adopted_completion(directory, original_epoch)
                        else:
                            status = "completed" if exit_code == 0 else "failed"
                            reason = "worker exited with code %d" % exit_code
                        break
                    cancelled_by = _cancel_marker(directory)
                    elapsed = time.monotonic() - started
                    if cancelled_by:
                        status, reason = "cancelled", "CANCEL marker observed"
                    elif rss > memory_limit_bytes:
                        status, reason = "memory_limit", "sampled process-tree RSS exceeded limit"
                    elif timeout_s is not None and elapsed >= timeout_s:
                        status, reason = "timeout", "worker exceeded wall-clock timeout"
                    if status is not None:
                        stop_signals = _stop_group(worker)
                        sample()
                        break
                    # Wake at the deadline even when the sampling interval is long.
                    time.sleep(sample_interval_s if timeout_s is None else
                               min(sample_interval_s, max(0.001, timeout_s - elapsed)))
                live_tracked_descendants = False
                if adopt_pid is not None:
                    for process in known.values():
                        try:
                            if (process.pid != worker.pid and process.is_running()
                                    and process.status() != psutil.STATUS_ZOMBIE):
                                live_tracked_descendants = True
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                if (_exited(worker) and _group_exists(worker.pid)
                        and (adopt_pid is None or live_tracked_descendants)):
                    # A finished worker must not leave detached group members
                    # consuming resources after supervision has returned.
                    descendants_cleanup = True
                    stop_signals.extend(_stop_group(worker))
                    sample()
        except BaseException as exc:
            # Preserve the traceback, while ensuring a failing supervisor cannot
            # leave the worker running without limits.
            status = "failed"
            reason = "supervisor exception"
            error = dict(type=type(exc).__name__, message=str(exc),
                         traceback=traceback.format_exc())
            log.write("\nSUPERVISOR_ERROR\n" + error["traceback"] + "\n")
            if worker is not None:
                stop_signals.extend(_stop_group(worker))
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                status = "cancelled"
                reason = "supervisor interrupted"

        wall_s = time.monotonic() - started
        cpu_s = max(previous_cpu, sum(latest_cpu.values()))
        for values in phase_metrics.values():
            values["effective_cpu_cores"] = (
                values["cpu_s"] / values["wall_s"] if values["wall_s"] else 0.0)
        result = dict(
            status=status or "failed",
            completed=status == "completed",
            exit_code=worker.poll() if worker is not None else None,
            pid=worker.pid if worker is not None else None, command=argv,
            started_at=started_at, finished_at=_utc_now(), wall_s=wall_s,
            session_started_at=session_started_at,
            session_wall_s=time.monotonic() - session_started,
            adopted=adopt_pid is not None,
            completion_evidence=("result_json_after_adopted_process_exit"
                                 if adopt_pid is not None else "child_exit_code"),
            peak_rss_bytes=peak_rss, cpu_s=cpu_s,
            effective_cpu_cores=cpu_s / wall_s if wall_s else 0.0,
            max_threads=max_threads, max_processes=max_processes,
            phase_metrics=phase_metrics, sample_count=samples,
            sample_interval_s=sample_interval_s,
            timeout_s=timeout_s, memory_limit_bytes=memory_limit_bytes,
            termination_reason=reason, termination_signals=stop_signals,
            cancelled_by=cancelled_by, descendants_cleanup=descendants_cleanup,
            worker_still_running=bool(worker is not None and not _exited(worker)),
            error=error, observation_errors=observation_errors,
            resources_file=str(resource_path), log_file=str(log_path),
            resource_scope="sum_of_sampled_live_process_tree_rss",
            cpu_scope="sum_of_latest_observed_user_and_system_time_per_process_identity",
            adoption_cpu_note=(
                "Preserves prior sampled total as a lower bound; CPU of descendants "
                "that exited before adoption cannot be separated from the surviving tree."
                if adopt_pid is not None else None),
            phase_attribution="interval CPU/wall assigned to previous observed phase",
            kernel_high_water_bytes=None,
        )
        log.write("SUPERVISOR_FINISH " + json.dumps(result, ensure_ascii=False) + "\n")
        return result
