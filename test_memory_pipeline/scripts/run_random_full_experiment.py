#!/usr/bin/env python3
"""Run isolated, unlimited random full-flow cases on one A100 40GB.

Each case evolves all n operators dynamically with H until the H2 cutoff,
then performs t=10 and the complete reverse transform. The reference grid
is extended until convergence; no case timeout, flow-time cap, or total
step cap is configured. A numerical or resource failure stops the queue.
Use --plan-only to write the frozen plan without importing CUDA libraries.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from numbers import Real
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
SIZES = (1, 4, 9, 16, 25, 36)
CHECKPOINT_INTERVALS = {1: 1, 4: 81, 9: 88, 16: 100, 25: 102, 36: 101}
MODEL = dict(dim=2, dis_type="random", d=1.0, J=1.0, delta=0.1, seed=42)


class ExperimentCancelled(BaseException):
    """Explicit cancellation, propagated through numerical exception handlers."""


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        return jsonable(value.item())
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(jsonable(value), indent=2,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def source_hashes():
    files = sorted((ROOT / "code").rglob("*.py")) + [Path(__file__).resolve()]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}


def verify_sources(expected):
    current = source_hashes()
    if current != expected:
        changed = sorted(key for key in set(current) | set(expected)
                         if current.get(key) != expected.get(key))
        raise RuntimeError("frozen source mismatch: " + ", ".join(changed))
    return len(current)


def environment(gpu_id):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("PYFLOW_"):
            del env[key]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        env[key] = "1"
    env.update(CUDA_VISIBLE_DEVICES=str(gpu_id), JAX_PLATFORMS="cpu",
               JAX_PLATFORM_NAME="cpu", JAX_ENABLE_X64="false", PYFLOW_FLOAT32="1",
               PYTHONUNBUFFERED="1", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    return env


def signal_cancel(signum, frame):
    raise ExperimentCancelled(f"received signal {signum}")


def memory_read(torch):
    snapshot = {}
    for name, method in (("allocated_bytes", "memory_allocated"),
                         ("reserved_bytes", "memory_reserved"),
                         ("peak_allocated_bytes", "max_memory_allocated"),
                         ("peak_reserved_bytes", "max_memory_reserved")):
        try:
            snapshot[name] = int(getattr(torch.cuda, method)(0))
        except Exception as exc:
            snapshot[name] = None
            snapshot[name + "_error"] = repr(exc)
    try:
        free, total = torch.cuda.mem_get_info(0)
        snapshot.update(device_free_bytes=int(free), device_total_bytes=int(total))
    except Exception as exc:
        snapshot["device_memory_error"] = repr(exc)
    return snapshot


class MemorySampler:
    """Sample live allocations and retain the native whole-run high water marks."""

    def __init__(self, torch, output, state, interval):
        self.torch, self.output, self.state, self.interval = torch, output, state, interval
        self.stop = threading.Event()
        self.thread = None
        self.rss_peak = 0
        self.phase_sampled_peaks = {}
        self.errors = []
        self.started = time.perf_counter()

    def start(self):
        import psutil
        process = psutil.Process()

        def sample():
            fields = ("timestamp", "elapsed_s", "phase", "step", "flow_time",
                      "rss_bytes", "allocated_bytes", "reserved_bytes",
                      "peak_allocated_bytes", "peak_reserved_bytes",
                      "device_free_bytes", "device_total_bytes")
            with (self.output / "memory_samples.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                while True:
                    try:
                        state = self.state.copy()
                        rss = process.memory_info().rss
                        self.rss_peak = max(self.rss_peak, rss)
                        snapshot = memory_read(self.torch)
                        phase = state.get("phase", "initializing")
                        peaks = self.phase_sampled_peaks.setdefault(phase, {})
                        for key in ("allocated_bytes", "reserved_bytes"):
                            if snapshot.get(key) is not None:
                                peaks[key] = max(peaks.get(key, 0), snapshot[key])
                        writer.writerow(dict(timestamp=now(), elapsed_s=time.perf_counter() - self.started,
                            phase=phase, step=state.get("step", state.get("steps_evolved")),
                            flow_time=state.get("flow_time", state.get("l")), rss_bytes=rss, **snapshot))
                        stream.flush()
                    except Exception as exc:
                        if len(self.errors) < 20:
                            self.errors.append(repr(exc))
                    if self.stop.wait(self.interval):
                        break

        self.thread = threading.Thread(target=sample, daemon=True, name="random-full-memory-sampler")
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)


def split_arrays(value, np, arrays, key="result"):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc" or not np.isfinite(value).all():
            raise FloatingPointError(f"nonfinite or unsupported result array: {key}")
        arrays[key] = value
        return dict(npz_key=key, shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest())
    if isinstance(value, dict):
        return {str(name): split_arrays(item, np, arrays, key + "__" + str(name))
                for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [split_arrays(item, np, arrays, key + "__" + str(index))
                for index, item in enumerate(value)]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError(f"nonfinite result scalar: {key}")
    return value


def acceptance_checks(result, n):
    steps = result.get("steps_evolved")
    return dict(completed=result.get("completed") is True,
                converged=result.get("converged") is True,
                full_pipeline=result.get("full_pipeline_completed") is True,
                all_sites=result.get("operator_count") == n,
                finite_operators=result.get("all_operators_finite") is True,
                all_reverse_intervals=isinstance(steps, int) and steps >= 0
                    and result.get("reverse_intervals_completed") == steps,
                backward_h_checked=result.get("backward_h_check_passed") is True,
                h2_cutoff=isinstance(result.get("H2_offdiag_max"), Real)
                    and math.isfinite(result["H2_offdiag_max"])
                    and result["H2_offdiag_max"] <= 1e-3,
                density_present="Density" in result,
                finite_imbalance=isinstance(result.get("Imbalance"), Real)
                    and math.isfinite(result["Imbalance"]))


def failure_kind(exc, torch):
    if isinstance(exc, (ExperimentCancelled, KeyboardInterrupt)):
        return "cancelled"
    if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
        return "cuda_oom"
    text = str(exc).lower()
    if "cuda" in text and "out of memory" in text:
        return "cuda_oom"
    if isinstance(exc, FloatingPointError) or "nonfinite" in type(exc).__name__.lower():
        return "nonfinite"
    if "backward h" in text or "backward hamiltonian" in text:
        return "backward_h_endpoint"
    if "source mismatch" in text:
        return "source_changed"
    return "exception"


def worker(case_path):
    case = read(case_path)
    output = Path(case["output"])
    suite_output = Path(case["suite_output"])
    metadata = dict(n=case["n"], status="initializing", completed=False,
                    started_at=now(), pid=os.getpid(), config=case,
                    hostname=platform.node(), python=sys.executable)
    state = dict(phase="initializing", step=0)
    torch = sampler = None
    started = time.perf_counter()
    signal.signal(signal.SIGTERM, signal_cancel)
    signal.signal(signal.SIGINT, signal_cancel)
    save(output / "config.json", metadata)
    save(output / "status.json", dict(n=case["n"], status="initializing", completed=False,
                                      started_at=metadata["started_at"], pid=os.getpid()))
    save(output / "progress.json", state)
    try:
        metadata["verified_source_files"] = verify_sources(case["source_sha256"])
        if (suite_output / "CANCEL").exists():
            raise ExperimentCancelled("suite CANCEL file exists")
        sys.path.insert(0, str(ROOT / "code"))
        import numpy as np
        import torch
        import torchdiffeq
        from core.random_full_convergence import run_random_full_convergence

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no CPU fallback")
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.cuda.synchronize(0)
        properties = torch.cuda.get_device_properties(0)
        gpu = dict(name=properties.name, total_memory_bytes=int(properties.total_memory),
                   uuid=str(getattr(properties, "uuid", "unknown")))
        if "A100" not in properties.name or not 38 <= properties.total_memory / 2**30 <= 42:
            raise RuntimeError("hardware mismatch: expected one A100 40GB, got " + str(gpu))
        onsite = np.random.RandomState(MODEL["seed"]).uniform(-MODEL["d"], MODEL["d"], case["n"])
        model = dict(MODEL, onsite=onsite.tolist())
        metadata.update(status="running", gpu=gpu, model=model,
            onsite_sha256=hashlib.sha256(onsite.tobytes()).hexdigest(),
            versions=dict(torch=torch.__version__, torchdiffeq=torchdiffeq.__version__, numpy=np.__version__),
            limits=dict(total_steps=None, flow_time=None, wall_timeout_s=None),
            numerical_policy=dict(dtype="float32", solver="dopri5", rtol=1e-6, atol=1e-6,
                error_control="joint", h2_cutoff=1e-3, h4_cutoff=None,
                reverse_max_step=case["reverse_max_step"], check_rhs_finite=True,
                check_backward_h=True, check_operator_finite=True, automatic_retry=False))
        save(output / "config.json", metadata)
        save(output / "status.json", dict(n=case["n"], status="running", completed=False,
                                          started_at=metadata["started_at"], pid=os.getpid()))
        torch.cuda.reset_peak_memory_stats(0)
        sampler = MemorySampler(torch, output, state, case["sample_interval"])
        sampler.start()
        last_latest = -math.inf
        with (output / "progress.jsonl").open("w", encoding="utf-8") as events:
            def progress(record):
                nonlocal last_latest
                if (suite_output / "CANCEL").exists():
                    raise ExperimentCancelled("suite CANCEL file exists")
                if (output / "CANCEL").exists():
                    raise ExperimentCancelled("case CANCEL file exists")
                event = jsonable(dict(record, recorded_at=now()))
                state.update(event)
                events.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                events.flush()
                current = time.monotonic()
                if current - last_latest >= 1 or event.get("event") in ("complete", "converged", "failed"):
                    save(output / "progress.json", state)
                    last_latest = current

            result = run_random_full_convergence(case["n"], model,
                device="cuda:0", output_dir=output / "checkpoints",
                checkpoint_interval=case["checkpoint_interval"],
                reverse_max_step=case["reverse_max_step"], t_val=case["t_val"],
                cutoff=1e-3, rtol=1e-6, atol=1e-6,
                progress_callback=progress, return_operators=False)
        torch.cuda.synchronize(0)
        metadata["checks"] = acceptance_checks(result, case["n"])
        arrays = {}
        metadata["result"] = split_arrays(result, np, arrays)
        metadata["checks"]["density_shape"] = np.asarray(result.get("Density")).shape == (case["n"],)
        if arrays:
            temporary = output / "arrays.npz.tmp"
            with temporary.open("wb") as stream:
                np.savez(stream, **arrays)
            temporary.replace(output / "arrays.npz")
            metadata["arrays_file"] = "arrays.npz"
        if not all(metadata["checks"].values()):
            raise RuntimeError("full random acceptance failed: " + str(metadata["checks"]))
        metadata.update(status="completed", completed=True)
    except BaseException as exc:
        kind = failure_kind(exc, torch)
        metadata.update(status="cancelled" if kind == "cancelled" else "failed", completed=False,
                        failure_type=kind, failure_stage=state.copy(), error=repr(exc),
                        traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if sampler:
            sampler.close()
            metadata.update(process_rss_sample_peak_bytes=sampler.rss_peak,
                            sampled_phase_maxima=sampler.phase_sampled_peaks,
                            sampler_errors=sampler.errors)
        if torch is not None:
            try:
                metadata["gpu_memory"] = memory_read(torch)
            except BaseException as exc:
                metadata["gpu_memory_error"] = repr(exc)
        metadata.update(finished_at=now(), worker_elapsed_s=time.perf_counter() - started,
                        last_progress=state.copy(),
                        peak_scope="native whole-run GPU high-water marks; phase/RSS peaks are periodic samples")
        save(output / "progress.json", dict(state, status=metadata["status"], completed=metadata["completed"]))
        save(output / "result.json", metadata)
        save(output / "status.json", {key: metadata[key] for key in
            ("n", "status", "completed", "started_at", "finished_at", "pid", "worker_elapsed_s")})
    return 0 if metadata["completed"] else (130 if metadata["status"] == "cancelled" else 1)


def terminate_owned_worker(process):
    """Signal only the live child process group created by this controller."""
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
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
        process.wait()


def case_record(case, report, exit_code, override=None):
    checks = report.get("checks", {})
    result = report.get("result", {})
    completed = (override is None and exit_code == 0 and report.get("completed") is True
                 and bool(checks) and all(checks.values())
                 and all(acceptance_checks(result, case["n"]).values())
                 and (Path(case["output"]) / "arrays.npz").is_file())
    return dict(n=case["n"], directory=case["output"], completed=completed,
        status="completed" if completed else ("cancelled" if override == "cancelled" else "failed"),
        exit_code=exit_code, failure_type=None if completed else
            (override or report.get("failure_type") or "worker_exit_or_missing_result"),
        error=None if completed else report.get("error"),
        failure_stage=None if completed else report.get("failure_stage", report.get("last_progress")),
        steps_evolved=result.get("steps_evolved"), flow_time_reached=result.get("flow_time_reached"),
        H2_offdiag_max=result.get("H2_offdiag_max"), H4_offdiag_max=result.get("H4_offdiag_max"),
        Imbalance=result.get("Imbalance"), timing=result.get("timing"),
        gpu_memory=report.get("gpu_memory"),
        process_rss_sample_peak_bytes=report.get("process_rss_sample_peak_bytes"),
        worker_elapsed_s=report.get("worker_elapsed_s"),
        checkpoint_interval=case["checkpoint_interval"], reverse_max_step=case["reverse_max_step"])


def persist_suite(output, status):
    save(output / "suite_status.json", status)
    summary = {key: status.get(key) for key in
               ("status", "started_at", "finished_at", "active_case", "error", "cases", "limits")}
    summary.update(updated_at=now(), completed_count=sum(bool(row.get("completed")) for row in status["cases"]),
                   scope="H2 convergence and full H/all-O/t/reverse completion; no H4 convergence claim")
    save(output / "summary.json", summary)
    columns = ("n", "status", "completed", "steps_evolved", "flow_time_reached", "H2_offdiag_max",
               "H4_offdiag_max", "Imbalance", "checkpoint_interval", "reverse_max_step",
               "worker_elapsed_s", "failure_type", "directory")
    temporary = output / "cases.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(status["cases"])
    temporary.replace(output / "cases.csv")


def planned_cases(args, output, frozen):
    return [dict(n=n, output=str(output / f"n{n}"), suite_output=str(output),
                 checkpoint_interval=CHECKPOINT_INTERVALS[n],
                 reverse_max_step=args.reverse_max_step, t_val=args.t_val,
                 gpu_id=args.gpu_id, sample_interval=args.sample_interval,
                 source_sha256=frozen) for n in args.n_values]


def suite(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen = source_hashes()
    cases = planned_cases(args, output, frozen)
    status = dict(status="planned" if args.plan_only else "running", pid=os.getpid(),
                  started_at=now(), cases=[], active_case=None,
                  limits=dict(total_steps=None, flow_time=None, wall_timeout_s=None),
                  source_sha256=frozen, config=vars(args))
    save(output / "plan.json", dict(cases=cases, model=MODEL,
        precision="FP32", solver="dopri5", rtol=1e-6, atol=1e-6, error_control="joint",
        h2_cutoff=1e-3, h4_cutoff=None, limits=status["limits"],
        checkpoint_interval_scope="initial intervals from the existing H-only dense checkpoint plus one replay segment model; not a global optimum claim",
        stop_rule="stop queue on first failed case; preserve completed results and mark remaining sizes skipped",
        grid="[0] + logspace(-3,3,9999), extended with the same spacing until H2 convergence"))
    persist_suite(output, status)
    if args.plan_only:
        return 0
    signal.signal(signal.SIGTERM, signal_cancel)
    signal.signal(signal.SIGINT, signal_cancel)
    process = None
    active = None
    first_failure = None
    try:
        for case in cases:
            if (output / "CANCEL").exists():
                raise ExperimentCancelled("suite CANCEL file exists")
            directory = Path(case["output"])
            directory.mkdir(parents=True, exist_ok=False)
            save(directory / "case.json", case)
            if first_failure:
                row = dict(n=case["n"], directory=str(directory), status="skipped_after_failure",
                           completed=False, skipped_after_n=first_failure["n"],
                           reason=first_failure["failure_type"])
                status["cases"].append(row)
                save(directory / "result.json", row)
                persist_suite(output, status)
                continue
            verify_sources(frozen)
            active = case
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "case.json")]
            status["active_case"] = dict(n=case["n"], directory=str(directory), command=command)
            persist_suite(output, status)
            with (directory / "worker.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=environment(args.gpu_id),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=(os.name == "posix"))
                status["active_case"]["pid"] = process.pid
                persist_suite(output, status)
                while process.poll() is None:
                    if (output / "CANCEL").exists():
                        raise ExperimentCancelled("suite CANCEL file exists")
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                exit_code = process.wait()
            report = read(directory / "result.json")
            row = case_record(case, report, exit_code)
            if report.get("status") == "cancelled":
                raise ExperimentCancelled("worker cancellation requested")
            report.update(controller_accepted=row["completed"], worker_exit_code=exit_code)
            if not row["completed"]:
                report.update(worker_reported_completed=report.get("completed"),
                    worker_reported_status=report.get("status"), completed=False, status="failed",
                    failure_type=row["failure_type"],
                    error=report.get("error") or "worker exit or full-flow acceptance failed")
                row["error"] = report["error"]
            save(directory / "result.json", report)
            status["cases"].append(row)
            if not row["completed"]:
                first_failure = row
            status["active_case"] = None
            active = process = None
            persist_suite(output, status)
        status.update(status="stopped_after_failure" if first_failure else "completed", finished_at=now())
        persist_suite(output, status)
        return 1 if first_failure else 0
    except (ExperimentCancelled, KeyboardInterrupt) as exc:
        if process is not None:
            terminate_owned_worker(process)
        if active is not None:
            report = read(Path(active["output"]) / "result.json")
            row = case_record(active, report, process.returncode if process else None, "cancelled")
            row["error"] = str(exc)
            status["cases"].append(row)
        status.update(status="cancelled", active_case=None, error=str(exc), finished_at=now())
        persist_suite(output, status)
        return 130
    except Exception as exc:
        if process is not None:
            terminate_owned_worker(process)
        status.update(status="suite_error", active_case=None, error=repr(exc),
                      traceback=traceback.format_exc(), finished_at=now())
        persist_suite(output, status)
        return 2


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--n-values", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    parser.add_argument("--reverse-max-step", type=float, default=.02)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--sample-interval", type=float, default=.5)
    parser.add_argument("--t-val", type=float, default=10.)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker is not None:
        return worker(args.worker)
    if args.output is None:
        parser.error("--output must identify a new experiment directory")
    if args.n_values != sorted(set(args.n_values)):
        parser.error("n-values must be unique and increasing")
    if (args.gpu_id < 0 or not math.isfinite(args.reverse_max_step) or args.reverse_max_step <= 0
            or not math.isfinite(args.sample_interval) or args.sample_interval <= 0
            or not math.isfinite(args.t_val) or args.t_val < 0):
        parser.error("invalid GPU ID, reverse interval, memory sampling interval, or physical time")
    return suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
