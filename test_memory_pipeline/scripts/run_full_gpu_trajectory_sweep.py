"""Prepare/run the single-A100 full-CUDA-H-trajectory capacity sweep.

Default order: dopri5 n=9/16/25/36, then rk4 n=9/16/25/36. The first
unsuccessful case stops larger sizes for that solver, not the next solver.
Every case is an isolated process. --plan-only writes a plan without importing
Torch or starting workers. No experiments are started by importing this file.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
SOLVERS = ("dopri5", "rk4")
SIZES = (9, 16, 25, 36)
MAX_FIELDS = ("trajectory_points", "trajectory_bytes", "peak_allocated_bytes",
              "peak_reserved_bytes")


class SuiteCancelled(Exception):
    pass


class HardwareMismatch(RuntimeError):
    pass


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(safe_json(value), indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def source_hashes():
    paths = sorted((ROOT / "code").rglob("*.py")) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def environment(gpu_id):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("PYFLOW_"):
            del env[key]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        env[key] = "1"
    env.update(CUDA_VISIBLE_DEVICES=str(gpu_id), JAX_PLATFORMS="cpu",
               JAX_PLATFORM_NAME="cpu", JAX_ENABLE_X64="false", PYFLOW_FLOAT32="1",
               PYTHONUNBUFFERED="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    return env


def cancel_handler(signum, frame):
    raise SuiteCancelled(f"received signal {signum}")


def memory_read(torch):
    result, errors = {}, {}
    for key, method in (("allocated_bytes", "memory_allocated"),
                        ("reserved_bytes", "memory_reserved"),
                        ("peak_allocated_bytes", "max_memory_allocated"),
                        ("peak_reserved_bytes", "max_memory_reserved")):
        try:
            result[key] = getattr(torch.cuda, method)(0)
        except Exception as exc:
            result[key] = None
            errors[key] = repr(exc)
    try:
        result["device_free_bytes"], result["device_total_bytes"] = torch.cuda.mem_get_info(0)
    except Exception as exc:
        result.update(device_free_bytes=None, device_total_bytes=None)
        errors["mem_get_info"] = repr(exc)
    if errors:
        result["read_errors"] = errors
    return result


class MemorySampler:
    """Native whole-run CUDA peaks plus periodic phase-labelled samples."""

    def __init__(self, torch, output, state, interval):
        self.torch, self.output, self.state, self.interval = torch, output, state, interval
        self.started = time.perf_counter()
        self.stop = threading.Event()
        self.thread = None
        self.errors = []
        self.stage_sampled_maxima = {}
        self.rss_peak = 0

    def start(self):
        def loop():
            try:
                import psutil
                process = psutil.Process()
            except ImportError:
                process = None
            fields = ("timestamp", "elapsed_s", "phase", "operation", "steps_evolved",
                      "trajectory_points", "trajectory_bytes", "allocated_bytes",
                      "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes",
                      "device_free_bytes", "device_total_bytes", "process_rss_bytes")
            with (self.output / "memory_samples.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                while True:
                    try:
                        snapshot = self.state.copy()
                        phase = snapshot.get("phase", "initialization")
                        memory = memory_read(self.torch)
                        rss = process.memory_info().rss if process else None
                        if rss is not None:
                            self.rss_peak = max(self.rss_peak, rss)
                        peaks = self.stage_sampled_maxima.setdefault(phase, {})
                        for key in ("allocated_bytes", "reserved_bytes"):
                            if memory[key] is not None:
                                peaks[key] = max(peaks.get(key, 0), memory[key])
                        if memory.get("read_errors") and len(self.errors) < 20:
                            self.errors.append(str(memory["read_errors"]))
                        writer.writerow(dict(timestamp=now(), elapsed_s=time.perf_counter() - self.started,
                            **{key: snapshot.get(key) for key in fields[2:7]},
                            **memory, process_rss_bytes=rss))
                        stream.flush()
                    except Exception as exc:
                        if len(self.errors) < 20:
                            self.errors.append(repr(exc))
                    if self.stop.wait(self.interval):
                        break
        self.thread = threading.Thread(target=loop, daemon=True, name="full-gpu-memory-sampler")
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)


def split_arrays(value, np, arrays, key="result"):
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise FloatingPointError(f"nonfinite result array: {key}")
        arrays[key] = value
        return dict(npz_key=key, shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, dict):
        return {str(k): split_arrays(v, np, arrays, key + "/" + str(k)) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [split_arrays(v, np, arrays, key + "/" + str(i)) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError(f"nonfinite result scalar: {key}")
    return value


def acceptance_checks(result, n):
    steps = result.get("steps_evolved")
    points = result.get("trajectory_points")
    return dict(completed=result.get("completed") is True,
                converged=result.get("converged") is True,
                full_pipeline=result.get("full_pipeline_completed") is True,
                finite_operators=result.get("all_operators_finite") is True,
                all_sites=result.get("operator_count") == n,
                all_endpoints=isinstance(steps, int) and points == steps + 1,
                all_reverse_intervals=isinstance(steps, int)
                    and result.get("reverse_intervals_completed") == steps,
                retained_through_complete=result.get("trajectory_retained_through_complete") is True,
                exact_trajectory_payload=isinstance(points, int)
                    and result.get("trajectory_bytes") == points * 4 * (n ** 2 + n ** 4),
                gpu_dense_storage=result.get("trajectory_storage") == "cuda_dense_all_endpoints",
                no_compression=result.get("compression") is False,
                no_operator_batching="operator_batch_size" in result
                    and result["operator_batch_size"] is None,
                no_reverse_batching="reverse_operator_batch_size" in result
                    and result["reverse_operator_batch_size"] is None,
                no_replay=result.get("hamiltonian_recomputations") == 0)


def classify_exception(exc, torch):
    if isinstance(exc, SuiteCancelled):
        return "cancelled"
    if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
        return "cuda_oom"
    message = str(exc).lower()
    if "out of memory" in message and "cuda" in message:
        return "cuda_oom"
    if isinstance(exc, HardwareMismatch):
        return "hardware_mismatch"
    if "notconverged" in type(exc).__name__.lower():
        return "not_converged"
    if isinstance(exc, FloatingPointError) or "nonfinite" in type(exc).__name__.lower():
        return "nonfinite"
    return "exception"


def worker(case_path):
    case = read(case_path)
    output = Path(case["output"])
    state = dict(phase="initialization", event="start", steps_evolved=0,
                 trajectory_points=0, trajectory_bytes=0)
    metadata = dict(n=case["n"], solver=case["solver"], started_at=now(), completed=False,
                    status="initializing", pid=os.getpid(), host=platform.node(),
                    python=sys.executable, config=case, forward_completed=False,
                    maxima={key: (0 if key.startswith("trajectory_") else None) for key in MAX_FIELDS},
                    precision_validation="not independently certified; successful means full finite converged execution")
    save(output / "config.json", metadata)
    save(output / "progress.json", state)
    torch = sampler = None
    started = time.perf_counter()
    last_flush = 0.0
    signal.signal(signal.SIGTERM, cancel_handler)
    signal.signal(signal.SIGINT, cancel_handler)

    def progress(record):
        nonlocal last_flush
        if (Path(case["suite_output"]) / "CANCEL").exists():
            raise SuiteCancelled("suite CANCEL file exists")
        state.update(record)
        for key in ("trajectory_points", "trajectory_bytes"):
            metadata["maxima"][key] = max(metadata["maxima"][key], int(state.get(key, 0)))
        if (state.get("phase") == "forward" and state.get("event") == "complete"
                and record.get("converged") is True):
            metadata["forward_completed"] = True
        elapsed = time.perf_counter() - started
        event = dict(state, timestamp=now(), worker_elapsed_s=elapsed,
                     forward_completed=metadata["forward_completed"])
        significant = record.get("event") in ("start", "complete", "failed", "error")
        if significant or elapsed - last_flush >= case["progress_interval_s"]:
            with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(safe_json(event), ensure_ascii=False, allow_nan=False) + "\n")
            save(output / "progress.json", event)
            last_flush = elapsed
        if significant:
            print(json.dumps(safe_json(event), ensure_ascii=False), flush=True)

    try:
        if source_hashes() != case["source_sha256"]:
            raise RuntimeError("source files changed after the suite was prepared")
        sys.path.insert(0, str(ROOT / "code"))
        import numpy as np
        import torch
        import torchdiffeq
        from core.full_gpu_trajectory import run_full_gpu_trajectory
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; no CPU fallback is configured")
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        props = torch.cuda.get_device_properties(0)
        target_gpu = "A100" in props.name.upper() and 38 * 2 ** 30 <= props.total_memory <= 42 * 2 ** 30
        metadata.update(gpu=dict(name=props.name, total_memory_bytes=props.total_memory,
                        uuid=str(getattr(props, "uuid", "unknown")),
                        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        requested_physical_gpu_id=case["gpu_id"], target_a100_40gb=target_gpu),
                        versions=dict(torch=torch.__version__, torchdiffeq=torchdiffeq.__version__,
                                      numpy=np.__version__))
        save(output / "config.json", metadata)
        if not target_gpu and not case["allow_other_gpu"]:
            raise HardwareMismatch(f"expected A100 40GB; found {props.name}, {props.total_memory} bytes")
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        metadata["initial_gpu_memory"] = memory_read(torch)
        model = {key: case[key] for key in ("dim", "dis_type", "d", "J", "delta", "seed")}
        if model["dis_type"] == "random":
            model["onsite"] = np.random.RandomState(model["seed"]).uniform(
                -model["d"], model["d"], case["n"]).tolist()
        metadata.update(effective_model=model, status="running")
        save(output / "config.json", metadata)
        sampler = MemorySampler(torch, output, state, case["sample_interval"])
        sampler.start()
        result = run_full_gpu_trajectory(case["n"], model, device="cuda:0", solver=case["solver"],
            rtol=case["rtol"], atol=case["atol"], substeps=case["rk4_substeps"],
            flow_lmin=case["lmin"], flow_lmax=case["lmax"], flow_grid_size=case["grid_points"],
            cutoff=case["cutoff"], h4_cutoff=case["h4_cutoff"], t_val=case["t_val"],
            progress_callback=progress, return_operators=False)
        torch.cuda.synchronize(0)
        metadata["checks"] = acceptance_checks(result, case["n"])
        arrays = {}
        metadata["result"] = split_arrays(result, np, arrays)
        if arrays:
            np.savez(output / "arrays.npz", **arrays)
        if not all(metadata["checks"].values()):
            raise RuntimeError(f"full-trajectory acceptance failed: {metadata['checks']}")
        metadata.update(completed=True, status="completed", forward_completed=True)
    except BaseException as exc:
        metadata.update(completed=False, status="failed", failure_type=classify_exception(exc, torch),
                        error=repr(exc), failure_stage=state.copy(), traceback=traceback.format_exc())
        if metadata["failure_type"] == "cancelled":
            metadata["status"] = "cancelled"
        traceback.print_exc()
    finally:
        if sampler:
            sampler.close()
            metadata.update(sampled_phase_maxima=sampler.stage_sampled_maxima,
                            process_rss_sample_peak_bytes=sampler.rss_peak,
                            sampler_errors=sampler.errors,
                            phase_peak_scope="periodic samples only; native peaks below cover the whole run")
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    metadata["gpu_memory"] = memory_read(torch)
                    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                        metadata["maxima"][key] = metadata["gpu_memory"][key]
                    if metadata.get("failure_type") == "cuda_oom":
                        (output / "cuda_memory_summary.txt").write_text(
                            torch.cuda.memory_summary(0), encoding="utf-8")
            except Exception as exc:
                metadata["gpu_memory_error"] = repr(exc)
        for key in ("trajectory_points", "trajectory_bytes"):
            metadata["maxima"][key] = max(metadata["maxima"][key], int(state.get(key, 0)))
        metadata.update(finished_at=now(), worker_elapsed_s=time.perf_counter() - started,
                        last_progress=state.copy())
        save(output / "progress.json", dict(state, forward_completed=metadata["forward_completed"]))
        save(output / "result.json", metadata)
    return 0 if metadata["completed"] else (130 if metadata["status"] == "cancelled" else 1)


def terminate_worker(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait(timeout=10)


def recovered_maxima(directory, report):
    maxima = {key: report.get("maxima", {}).get(key) for key in MAX_FIELDS}
    progress = read(directory / "progress.json")
    for key in ("trajectory_points", "trajectory_bytes"):
        maxima[key] = max(maxima[key] or 0, int(progress.get(key, 0)))
    path = directory / "memory_samples.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                for key in MAX_FIELDS:
                    try:
                        if row.get(key) not in (None, ""):
                            maxima[key] = max(maxima[key] or 0, int(row[key]))
                    except (ValueError, TypeError):
                        pass
    return maxima


def case_record(case, report, exit_code, failure_override=None):
    directory = Path(case["output"])
    checks = report.get("checks", {})
    successful = (failure_override is None and exit_code == 0 and report.get("completed") is True
                  and bool(checks) and all(checks.values())
                  and all(acceptance_checks(report.get("result", {}), case["n"]).values()))
    progress = report.get("last_progress") or read(directory / "progress.json")
    return dict(n=case["n"], solver=case["solver"], directory=str(directory),
                status="completed" if successful else "failed", completed=successful,
                exit_code=exit_code, failure_type=None if successful else
                    (failure_override or report.get("failure_type") or "worker_exit_or_missing_result"),
                error=report.get("error") if not successful else None,
                failure_stage=None if successful else report.get("failure_stage", progress),
                forward_completed=bool(report.get("forward_completed") or progress.get("forward_completed")),
                steps_evolved=report.get("result", {}).get("steps_evolved", progress.get("steps_evolved")),
                timing=report.get("result", {}).get("timing"),
                gpu=report.get("gpu"), maxima=recovered_maxima(directory, report),
                peak_scope=("final native whole-run high-water marks" if all(
                    report.get("gpu_memory", {}).get(key) is not None
                    for key in ("peak_allocated_bytes", "peak_reserved_bytes"))
                    else "available final/periodic native counters; incomplete observations are lower bounds"),
                worker_elapsed_s=report.get("worker_elapsed_s"))


def maxima_summary(rows):
    return {key: max((row.get("maxima", {}).get(key) for row in rows
                     if row.get("maxima", {}).get(key) is not None), default=None)
            for key in MAX_FIELDS}


def summary_document(status):
    summary = dict(status=status["status"], updated_at=now(), scope=status["scope"],
                   maxima_scope="independent maxima, not simultaneous; failed attempts are not successful capacity; interrupted workers may provide only observed lower bounds",
                   integrators={})
    for solver in status["config"]["solvers"]:
        rows = [row for row in status["cases"] if row["solver"] == solver]
        attempted = [row for row in rows if row["status"] in ("completed", "failed", "cancelled")]
        successful = [row for row in rows if row.get("completed") is True]
        failures = [row for row in rows if row["status"] == "failed"]
        summary["integrators"][solver] = dict(
            max_successful_n=max((row["n"] for row in successful), default=None),
            max_forward_completed_n=max((row["n"] for row in attempted if row.get("forward_completed")), default=None),
            largest_attempted_n=max((row["n"] for row in attempted), default=None),
            successful_maxima=maxima_summary(successful), all_attempts_maxima=maxima_summary(attempted),
            first_failure=failures[0] if failures else None,
            attempted_count=len(attempted), completed_count=len(successful),
            skipped_sizes=[row["n"] for row in rows if row["status"] == "skipped_after_failure"])
    return summary


def persist_suite(output, status):
    save(output / "suite_status.json", status)
    save(output / "summary.json", summary_document(status))
    fields = ("solver", "n", "status", "completed", "exit_code", "failure_type",
              "forward_completed", "steps_evolved", *MAX_FIELDS, "worker_elapsed_s", "directory", "error")
    temporary = output / "cases.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in status["cases"]:
            writer.writerow({key: row.get("maxima", {}).get(key) if key in MAX_FIELDS
                             else row.get(key) for key in fields})
    temporary.replace(output / "cases.csv")


def suite(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {key: value for key, value in vars(args).items() if key != "worker"}
    frozen = source_hashes()
    status = dict(status="planned" if args.plan_only else "running", started_at=now(),
                  pid=os.getpid(), config=config, source_sha256=frozen, cases=[], active_case=None,
                  scope="single GPU; dense full H trajectory retained on CUDA; all n operators joint; no batching/replay")
    common_keys = ("gpu_id", "grid_points", "lmin", "lmax", "cutoff", "h4_cutoff", "t_val",
                   "rtol", "atol", "rk4_substeps", "sample_interval", "progress_interval_s",
                   "dim", "dis_type", "d", "J", "delta", "seed", "allow_other_gpu")
    planned_cases = [dict(solver=solver, n=n, output=str(output / solver / f"n{n}"),
                         suite_output=str(output), source_sha256=frozen,
                         **{key: getattr(args, key) for key in common_keys})
                     for solver in args.solvers for n in args.n_values]
    save(output / "plan.json", dict(config=config, cases=planned_cases,
        stop_rule="first unsuccessful n stops remaining sizes for that solver, then starts the next solver",
        integrator_note="dopri5 uses H-only scaled RMS; rk4 uses fixed substeps and ignores rtol/atol for step control"))
    persist_suite(output, status)
    if args.plan_only:
        return 0
    signal.signal(signal.SIGTERM, cancel_handler)
    signal.signal(signal.SIGINT, cancel_handler)
    process = None
    try:
        for solver in args.solvers:
            first_failure = None
            for case in (item for item in planned_cases if item["solver"] == solver):
                if (output / "CANCEL").exists():
                    raise SuiteCancelled("suite CANCEL file exists")
                directory = Path(case["output"])
                directory.mkdir(parents=True, exist_ok=False)
                save(directory / "case.json", case)
                if first_failure is not None:
                    skipped = dict(n=case["n"], solver=solver, directory=str(directory),
                                   status="skipped_after_failure", completed=False,
                                   skipped_after_n=first_failure["n"],
                                   reason=first_failure["failure_type"], finished_at=now())
                    status["cases"].append(skipped)
                    save(directory / "result.json", skipped)
                    persist_suite(output, status)
                    continue
                if source_hashes() != frozen:
                    raise RuntimeError("source files changed during the suite; no further cases were launched")
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "case.json")]
                status["active_case"] = dict(solver=solver, n=case["n"], directory=str(directory), command=command)
                persist_suite(output, status)
                override = None
                started = time.monotonic()
                with (directory / "worker.log").open("w", encoding="utf-8") as log:
                    try:
                        process = subprocess.Popen(command, cwd=ROOT, env=environment(args.gpu_id),
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=(os.name == "posix"))
                    except OSError as exc:
                        process, code, override = None, None, "worker_launch_error"
                        save(directory / "result.json", dict(completed=False, status="failed",
                            failure_type=override, error=repr(exc), traceback=traceback.format_exc()))
                    if process is not None:
                        status["active_case"]["pid"] = process.pid
                        persist_suite(output, status)
                        while process.poll() is None:
                            if (output / "CANCEL").exists():
                                raise SuiteCancelled("suite CANCEL file exists")
                            if args.case_timeout_s > 0 and time.monotonic() - started >= args.case_timeout_s:
                                override = "timeout"
                                terminate_worker(process)
                                break
                            try:
                                process.wait(timeout=1)
                            except subprocess.TimeoutExpired:
                                pass
                        code = process.wait()
                report = read(directory / "result.json")
                if report.get("status") == "cancelled" and override is None:
                    raise SuiteCancelled("worker was cancelled")
                record = case_record(case, report, code, override)
                if not record["completed"]:
                    error = ("case timeout" if override == "timeout" else
                             report.get("error") or f"worker exit={code}; missing or invalid full-run result")
                    worker_status, worker_completed = report.get("status"), report.get("completed")
                    report.update(n=case["n"], solver=solver, completed=False, status="failed",
                                  failure_type=record["failure_type"],
                                  error=error, worker_reported_status=worker_status,
                                  worker_reported_completed=worker_completed,
                                  last_progress=report.get("last_progress") or read(directory / "progress.json"),
                                  finished_at=now(),
                                  maxima=record["maxima"], exit_code=code,
                                  failure_stage=record["failure_stage"], peak_scope=record["peak_scope"],
                                  forward_completed=record["forward_completed"])
                    record["error"] = report["error"]
                    save(directory / "result.json", report)
                record["attempt_wall_s"] = time.monotonic() - started
                status["cases"].append(record)
                status["active_case"] = None
                process = None
                persist_suite(output, status)
                if not record["completed"]:
                    first_failure = record
        status.update(status="completed_with_failures" if any(
            row["status"] == "failed" for row in status["cases"]) else "completed", finished_at=now())
        persist_suite(output, status)
        return 1 if status["status"] == "completed_with_failures" else 0
    except (SuiteCancelled, KeyboardInterrupt) as exc:
        if process is not None:
            terminate_worker(process)
        status.update(status="cancelled", error=str(exc), finished_at=now())
        if status.get("active_case"):
            active = status["active_case"]
            case = next(item for item in planned_cases if item["solver"] == active["solver"] and item["n"] == active["n"])
            report = read(Path(case["output"]) / "result.json")
            row = case_record(case, report, process.returncode if process is not None else None, "cancelled")
            row.update(status="cancelled", error=str(exc))
            status["cases"].append(row)
            save(Path(case["output"]) / "result.json", dict(report, completed=False,
                status="cancelled", failure_type="cancelled", error=str(exc),
                maxima=row["maxima"], exit_code=row["exit_code"],
                last_progress=report.get("last_progress") or read(Path(case["output"]) / "progress.json"),
                failure_stage=row["failure_stage"], peak_scope=row["peak_scope"]))
        status["active_case"] = None
        persist_suite(output, status)
        return 130
    except Exception as exc:
        if process is not None:
            terminate_worker(process)
        status.update(status="suite_error", error=repr(exc), traceback=traceback.format_exc(), finished_at=now())
        persist_suite(output, status)
        return 2


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=list(SOLVERS))
    parser.add_argument("--n-values", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA_VISIBLE_DEVICES selector; worker uses cuda:0")
    parser.add_argument("--allow-other-gpu", action="store_true", help="label non-A100-40GB measurements explicitly")
    parser.add_argument("--grid-points", type=int, default=10000)
    parser.add_argument("--lmin", type=float, default=1e-3)
    parser.add_argument("--lmax", type=float, default=1000.)
    parser.add_argument("--cutoff", type=float, default=1e-3)
    parser.add_argument("--h4-cutoff", type=float)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rk4-substeps", type=int, default=32)
    parser.add_argument("--t-val", type=float, default=10.)
    parser.add_argument("--case-timeout-s", type=float, default=86400., help="0 disables the per-case timeout")
    parser.add_argument("--sample-interval", type=float, default=.5)
    parser.add_argument("--progress-interval-s", type=float, default=1.)
    parser.add_argument("--dim", type=int, choices=(2,), default=2)
    parser.add_argument("--dis-type", choices=("linear", "random"), default="linear")
    parser.add_argument("--d", type=float, default=1.)
    parser.add_argument("--J", type=float, default=1.)
    parser.add_argument("--delta", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.worker is not None:
        return worker(args.worker)
    if args.output is None:
        parser.error("--output is required (use a new directory; resume/overwrite is not supported)")
    if args.n_values != sorted(set(args.n_values)) or len(args.solvers) != len(set(args.solvers)):
        parser.error("sizes must be unique and increasing; solvers must be unique")
    positive = (args.lmin, args.lmax, args.rtol, args.atol, args.sample_interval, args.progress_interval_s)
    if (not all(math.isfinite(v) and v > 0 for v in positive) or args.lmax <= args.lmin
            or args.grid_points < 3 or args.rk4_substeps < 1 or args.gpu_id < 0):
        parser.error("invalid grid, tolerance, substeps, GPU ID, or sampling setting")
    if any(not math.isfinite(v) for v in (args.cutoff, args.case_timeout_s, args.t_val, args.d, args.J, args.delta)):
        parser.error("parameters must be finite")
    if args.cutoff < 0 or args.case_timeout_s < 0 or args.d < 0:
        parser.error("cutoff, timeout and disorder strength must be nonnegative")
    if args.h4_cutoff is not None and (not math.isfinite(args.h4_cutoff) or args.h4_cutoff < 0):
        parser.error("H4 cutoff must be finite and nonnegative")
    return suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
