#!/usr/bin/env python3
"""Run the native all-site GPU profiler in fresh, supervised processes.

The default is a read-only plan. Only --execute launches workers. No numerical
fallback, smaller operator batches, retries, or wall-time estimates are used.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parents[2]
PROFILER = ROOT / "test_memory_pipeline/scripts/profile_converged_run.py"
FIXED = dict(schema_version=1, L_values=list(range(1, 8)), dim=2,
             dis_type="linear", d=1.0, J=1.0, delta=.1, seed=42,
             t_val=10.0, grid_points=10000, lmax=1000.0, cutoff=.001,
             rtol=1e-6, atol=1e-6, gpu_ids=[0], cpu_threads=1,
             instrumentation="full", sample_interval_s=.5,
             compute_samples=16, compression="auto", wall_timeout_s=None)
OPTIMIZATIONS = dict(prefetch=True, async_checkpoint_d2h=True,
                     adaptive_checkpoint=True, adaptive_scheduling=True,
                     segment_slots=2, max_segment_slots=8)
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path):
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    allowed = set(FIXED) | {"optimizations", "memory_fraction", "memory_max_gib",
                            "concurrent_cpu_run", "notes"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError("unknown config keys: " + ", ".join(sorted(unknown)))
    for key, expected in FIXED.items():
        actual = config.get(key)
        if key == "dis_type":
            if actual not in ("linear", "random"):
                raise ValueError("dis_type must be linear or random")
            continue
        # In particular, true must not be accepted as an integer setting.
        if key not in config or actual != expected or (
                isinstance(expected, (int, float)) and isinstance(actual, bool)):
            raise ValueError(f"{key} must equal {expected!r}")
        if isinstance(expected, int) and type(actual) is not int:
            raise ValueError(f"{key} must be an integer")
        if isinstance(expected, list) and any(type(item) is not int for item in actual):
            raise ValueError(f"{key} must contain integers")
    if config.get("optimizations") != OPTIMIZATIONS:
        raise ValueError(f"optimizations must equal {OPTIMIZATIONS!r}")
    for key in ("memory_fraction", "memory_max_gib"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if config["memory_fraction"] > 1:
        raise ValueError("memory_fraction must be <= 1")
    concurrent = config.get("concurrent_cpu_run")
    if not isinstance(concurrent, str) or not Path(concurrent).is_absolute():
        raise ValueError("concurrent_cpu_run must be an absolute path")
    return config


def child_environment(config, base=None):
    env = dict(os.environ if base is None else base)
    for key in list(env):
        if key.startswith("PYFLOW_"):
            del env[key]
    # Existing CPU-baseline settings must not hide CUDA or select its JAX GPU.
    for key in THREAD_VARIABLES:
        env[key] = str(config["cpu_threads"])
    env.update(CUDA_VISIBLE_DEVICES="0", JAX_PLATFORMS="cpu",
               JAX_PLATFORM_NAME="cpu", PYTHONUNBUFFERED="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1",
               PYFLOW_FLOAT32="1", JAX_ENABLE_X64="false",
               PYFLOW_ODE_RTOL=str(config["rtol"]),
               PYFLOW_ODE_ATOL=str(config["atol"]))
    return env


def build_command(config, length, profile_dir):
    if type(length) is not int or length not in config["L_values"]:
        raise ValueError("L is outside this sweep")
    # Batch size, checkpoint interval, and segment slots are deliberately absent:
    # use the native single-GPU all-site execution and adaptive defaults.
    flags = {"n": length * length, "gpu-ids": "0", "output": profile_dir,
             "t-val": config["t_val"], "dim": config["dim"],
             "dis-type": config["dis_type"],
             "d": config["d"], "J": config["J"], "delta": config["delta"],
             "seed": config["seed"], "grid-points": config["grid_points"],
             "lmax": config["lmax"], "cutoff": config["cutoff"],
             "rtol": config["rtol"], "atol": config["atol"],
             "compression": config["compression"],
             "instrumentation": config["instrumentation"],
             "sample-interval": config["sample_interval_s"],
             "compute-samples": config["compute_samples"]}
    command = [sys.executable, str(PROFILER)]
    for key, value in flags.items():
        command.extend(["--" + key, str(value)])
    return command


def validate_profile(profile, n):
    """Verify the profiler's actual nested schema, including unbatched coverage."""
    errors = []
    if not isinstance(profile, dict):
        return ["missing or unreadable profiler result.json"]
    for key, expected in (("status", "formal_converged_completed"),
                          ("completed", True), ("formal_measurement", True),
                          ("capacity_probe", False)):
        if profile.get(key) != expected:
            errors.append(f"profile.{key} is not {expected!r}")
    result = profile.get("result")
    if not isinstance(result, dict):
        return errors + ["profile.result is missing"]
    if result.get("converged") is not True or result.get("h2_converged") is not True:
        errors.append("Hamiltonian did not satisfy the H2 convergence criterion")
    if result.get("gpu_ids") != [0] or result.get("live_state_devices") != ["cuda:0"]:
        errors.append("result was not computed on the selected single CUDA device")
    if result.get("operator_batch_count", 1) != 1 or result.get("operator_batch_size") not in (None, n):
        errors.append("operator batching changed the requested all-site execution")
    if result.get("forward_batch_ranges") != [[0, n]] or result.get("forward_batch_sizes") != [n]:
        errors.append("forward execution did not cover all sites in one GPU batch")
    if (result.get("reverse_batch_site_ids") != [list(range(n))]
            or result.get("reverse_batch_sizes") != [n]):
        errors.append("reverse execution did not complete the exact full site set")
    density = result.get("Density")
    if (not isinstance(density, dict) or density.get("shape") != [n]
            or density.get("dtype") != "float32" or not density.get("npz_key")):
        errors.append("Density array metadata does not describe all FP32 site values")
    imbalance = result.get("Imbalance")
    if isinstance(imbalance, bool) or not isinstance(imbalance, (int, float)) or not math.isfinite(imbalance):
        errors.append("Imbalance is not finite")
    for key in ("prefetch", "async_checkpoint_d2h", "adaptive_checkpoint", "adaptive_scheduling"):
        if result.get(key) is not True:
            errors.append(f"native optimization {key} was not enabled")
    # segment_slots_initial may be reduced by the native GPU-memory bound;
    # record that actual choice rather than falsely requiring exactly two.
    for key, expected in (("solver", "dopri5"), ("rtol", 1e-6), ("atol", 1e-6),
                          ("ode_error_control", "hamiltonian"),
                          ("check_operator_finite", True), ("check_backward_h", False),
                          ("ode_error_control_retry", None)):
        if key not in result or result[key] != expected:
            errors.append(f"result.{key} differs from the configured solver policy")
    return errors


def nested_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from nested_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from nested_strings(item)


def classify_failure(profile, monitoring, log_text=""):
    text = "\n".join(nested_strings(profile or {})) + "\n" + log_text
    lower = text.lower()
    # Only an actual CUDA allocation exception establishes CUDA OOM. Wrapped
    # producer/prefetch exceptions retain their original cause in the trace.
    if ((profile or {}).get("is_cuda_oom") is True
            or "cuda out of memory" in lower or "cuda error: out of memory" in lower
            or "torch.cuda.outofmemoryerror" in lower
            or "cuda_error_out_of_memory" in lower):
        return "cuda_oom"
    if "available gpu budget cannot hold" in lower or "reconstructed segment needs" in lower:
        return "capacity_preflight_rejected"
    if monitoring.get("status") == "memory_limit":
        return "host_memory_limit"
    if monitoring.get("status") == "cancelled":
        return "cancelled"
    if "cuda is required" in lower or "requires cuda" in lower:
        return "cuda_unavailable"
    if "forwardnotconverged" in lower:
        return "not_converged"
    return "profile_or_worker_failure"


class ProgressBridge:
    """Mirror host-only profiler events for the supervisor's phase attribution."""
    def __init__(self, case_dir, interval):
        self.case_dir, self.interval = Path(case_dir), interval
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="gpu-progress-bridge")
        self.offset = 0
        self.latest = None
        self.errors = []

    def poll(self):
        snapshot = read_json(self.case_dir / "profile/progress.json")
        if isinstance(snapshot, dict) and isinstance(snapshot.get("phase"), str):
            self.latest = snapshot.get("latest_progress")
            write_json(self.case_dir / "progress.json", dict(snapshot, site=None))
            return
        source = self.case_dir / "profile/progress.jsonl"
        try:
            with source.open(encoding="utf-8") as stream:
                stream.seek(self.offset)
                while True:
                    start = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        self.offset = start
                        break
                    self.offset = stream.tell()
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if record.get("kind") != "progress":
                        continue
                    self.latest = record
                    phase = record.get("phase", "unknown")
                    phase = {"forward_complete": "physical_time", "operator_batch_start": "forward",
                             "operator_batch_complete": "completed"}.get(phase, phase)
                    write_json(self.case_dir / "progress.json", dict(
                        phase=phase, site=None, updated_at=utc_now(), profiler_progress=record))
        except FileNotFoundError:
            pass

    def _run(self):
        while not self.stop_event.is_set():
            try:
                self.poll()
            except Exception as exc:
                if len(self.errors) < 10:
                    self.errors.append(repr(exc))
            self.stop_event.wait(self.interval)

    def start(self):
        write_json(self.case_dir / "progress.json", dict(phase="import", site=None))
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=max(2., 2 * self.interval))
        try:
            self.poll()
        except Exception as exc:
            self.errors.append(repr(exc))


def concurrent_cpu_snapshot(path, psutil_module):
    """Read only the named CPU run and matching process identities."""
    path = Path(path)
    snapshot = dict(at=utc_now(), run=str(path), exists=path.is_dir(), processes=[], progress=[])
    summary = read_json(path / "summary.json", {})
    if isinstance(summary, dict):
        snapshot["summary"] = {key: summary.get(key) for key in ("status", "active_case", "updated_at")}
    try:
        paths = sorted(path.glob("L*/run*/progress.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for file in paths[:10]:
            snapshot["progress"].append(dict(path=str(file), modified_at=file.stat().st_mtime,
                                             value=read_json(file)))
    except OSError as exc:
        snapshot["progress_error"] = repr(exc)
    try:
        for process in psutil_module.process_iter(["pid", "create_time", "cmdline", "status"]):
            try:
                info = process.info
                command = info.get("cmdline") or []
                run_prefix = path.parent if path.name == "results" else path
                if not any(str(run_prefix) in str(arg) for arg in command):
                    continue
                if not any("run_cpu_baseline.py" in str(arg) for arg in command):
                    continue
                snapshot["processes"].append({key: info.get(key) for key in
                                               ("pid", "create_time", "cmdline", "status")})
            except (psutil_module.NoSuchProcess, psutil_module.AccessDenied):
                continue
    except Exception as exc:
        snapshot["process_error"] = repr(exc)
    return snapshot


def collect_peaks(profile, case_dir, monitoring):
    peaks = dict(peak_host_rss_bytes=monitoring.get("peak_rss_bytes"),
                 gpu=(profile or {}).get("final_gpu_memory", {}),
                 sampled_gpu_peak_allocated_bytes=None,
                 sampled_gpu_peak_reserved_bytes=None,
                 whole_device_peak_used_mib=None)
    # Preserve useful peaks even if the worker died before writing result.json.
    for name, fields in (("memory_samples.csv", {
            "peak_allocated_bytes": "sampled_gpu_peak_allocated_bytes",
            "peak_reserved_bytes": "sampled_gpu_peak_reserved_bytes"}),
            ("device_samples.csv", {"memory_used_mib": "whole_device_peak_used_mib"})):
        try:
            with (Path(case_dir) / "profile" / name).open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if name == "device_samples.csv" and row.get("physical_gpu_index") != "0":
                        continue
                    for source, target in fields.items():
                        try:
                            value = float(row[source])
                            if math.isfinite(value):
                                peaks[target] = max(peaks[target] or 0, value)
                        except (KeyError, ValueError, TypeError):
                            continue
        except OSError:
            pass
    return peaks


def source_hashes():
    paths = list((ROOT / "code").rglob("*.py")) + [PROFILER, Path(__file__).resolve(),
            ROOT / "test_imb/scripts/cpu_baseline_supervisor.py"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(paths))}


def run_queue(config, output, *, supervise_fn=None, psutil_module=None):
    if psutil_module is None:
        import psutil as psutil_module
    if supervise_fn is None:
        from cpu_baseline_supervisor import supervise as supervise_fn
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # An exclusive marker prevents duplicate controllers and never overwrites a
    # prior run, even when a crashed controller left no final summary.
    marker = output / "RUN_CREATED"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()} {utc_now()}\n")
    if (output / "summary.json").exists() or any(output.glob("L*_n*")):
        raise ValueError("refusing to overwrite an existing GPU sweep")
    env = child_environment(config)
    manifest = dict(schema_version=1, started_at=utc_now(), controller_pid=os.getpid(),
                    config=config, python=sys.executable, host=platform.node(),
                    source_sha256=source_hashes(),
                    child_environment={key: env.get(key) for key in
                        (*THREAD_VARIABLES, "CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS",
                         "JAX_PLATFORM_NAME", "PYFLOW_ODE_RTOL", "PYFLOW_ODE_ATOL",
                         "XLA_FLAGS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                         "PYFLOW_FLOAT32", "JAX_ENABLE_X64")},
                    measurement_scope="fresh process per L; cold imports/JIT included; all n sites; one repeat",
                    host_resource_scope="supervised live process tree; sampled RSS and CPU user+system",
                    concurrency_note="CPU baseline continues; shared host resources may affect timing")
    write_json(output / "manifest.json", manifest)
    write_json(output / "concurrent_cpu_start.json", concurrent_cpu_snapshot(config["concurrent_cpu_run"], psutil_module))
    rows, failure = [], None
    state = dict(status="running", started_at=manifest["started_at"], cases=rows,
                 first_failure=None, concurrent_cpu_run=config["concurrent_cpu_run"])
    try:
        for length in config["L_values"]:
            n = length * length
            case_dir = output / f"L{length}_n{n}" / "run1_all_sites"
            if failure is not None:
                rows.append(dict(L=length, n=n, status="not_run_after_failure", completed=False))
                continue
            if (output / "CANCEL").exists():
                failure = dict(L=length, n=n, phase="not_started", kind="cancelled", peaks={})
                rows.append(dict(L=length, n=n, status="cancelled", completed=False))
                continue
            case_dir.mkdir(parents=True)
            command = build_command(config, length, case_dir / "profile")
            available = int(psutil_module.virtual_memory().available)
            memory_limit = max(1, int(min(available * config["memory_fraction"],
                                           config["memory_max_gib"] * 1024**3)))
            case = dict(L=length, n=n, repeat=1, sites=list(range(n)), command=command,
                        case_dir=str(case_dir), timeout_s=None, memory_limit_bytes=memory_limit,
                        available_memory_before_bytes=available)
            write_json(case_dir / "case.json", case)
            write_json(case_dir / "concurrent_cpu_start.json", concurrent_cpu_snapshot(config["concurrent_cpu_run"], psutil_module))
            state.update(active_case=case, updated_at=utc_now())
            write_json(output / "summary.json", state)
            bridge = ProgressBridge(case_dir, config["sample_interval_s"])
            bridge.start()
            try:
                monitoring = supervise_fn(command, case_dir, None, memory_limit,
                                          config["sample_interval_s"], env=env)
            finally:
                bridge.close()
            write_json(case_dir / "supervisor.json", monitoring)
            write_json(case_dir / "concurrent_cpu_end.json", concurrent_cpu_snapshot(config["concurrent_cpu_run"], psutil_module))
            profile = read_json(case_dir / "profile/result.json", {})
            if not isinstance(profile, dict):
                profile = {}
            errors = validate_profile(profile, n)
            if not (case_dir / "profile/arrays.npz").is_file():
                errors.append("profile/arrays.npz was not saved")
            success = monitoring.get("status") == "completed" and not errors
            peaks = collect_peaks(profile, case_dir, monitoring)
            result = profile.get("result", {})
            row = dict(L=length, n=n, case_dir=str(case_dir), completed=success,
                       status="complete" if success else "failed", profile_status=profile.get("status"),
                       wall_s=monitoring.get("wall_s"), cpu_s=monitoring.get("cpu_s"),
                       effective_cpu_cores=monitoring.get("effective_cpu_cores"), peaks=peaks,
                       pipeline_wall_s=profile.get("pipeline_wall_s"),
                       profiler_elapsed_s=profile.get("elapsed_s"),
                       validation_errors=errors, progress_bridge_errors=bridge.errors,
                       latest_progress=profile.get("latest_progress") or bridge.latest,
                       Imbalance=result.get("Imbalance") if success else None,
                       completed_sites=n if success else None,
                       convergence={key: result.get(key) for key in (
                           "converged", "h2_converged", "h4_converged", "H2_offdiag_max",
                           "H4_offdiag_max", "flow_termination_reason", "steps_evolved")},
                       native_policy={key: result.get(key) for key in (
                           "prefetch", "async_checkpoint_d2h", "adaptive_checkpoint",
                           "adaptive_scheduling", "segment_slots_initial", "segment_slots_max",
                           "segment_slots", "checkpoint_compression", "ckpt_step")})
            if not success:
                try:
                    # Traceback is normally in profile; log is a bounded fallback.
                    with (case_dir / "worker.log").open("rb") as stream:
                        stream.seek(0, 2)
                        stream.seek(max(0, stream.tell() - 256 * 1024))
                        log_text = stream.read().decode("utf-8", errors="replace")
                except OSError:
                    log_text = ""
                latest = row["latest_progress"] or {}
                context = profile.get("failure_context") or {}
                failure = dict(L=length, n=n, kind=classify_failure(profile, monitoring, log_text),
                               phase=profile.get("failure_stage") or context.get("stage") or
                                   latest.get("phase", read_json(case_dir / "progress.json", {}).get("phase", "unknown")),
                               stage_evidence=context.get("stage_evidence", "last_progress_only"),
                               peaks=peaks, error=profile.get("error") or monitoring.get("error"),
                               supervisor_status=monitoring.get("status"), case_dir=str(case_dir))
                row["failure"] = failure
            rows.append(row)
            write_json(case_dir / "measurement.json", row)
            state.update(first_failure=failure, updated_at=utc_now(), active_case=None)
            write_json(output / "summary.json", state)
    except BaseException as exc:
        active = state.get("active_case") or {}
        failure = failure or dict(kind="controller_failure", error=repr(exc),
                                   traceback=traceback.format_exc(), L=active.get("L"),
                                   n=active.get("n"), phase="controller", peaks={},
                                   active_case=active)
        recorded = {row["L"] for row in rows}
        for length in config["L_values"]:
            if length not in recorded:
                rows.append(dict(L=length, n=length * length,
                                 status="failed" if length == active.get("L") else "not_run_after_failure",
                                 completed=False))
    finally:
        state.update(status="completed" if failure is None else "stopped_after_failure",
                     first_failure=failure, active_case=None, finished_at=utc_now())
        write_json(output / "concurrent_cpu_end.json", concurrent_cpu_snapshot(config["concurrent_cpu_run"], psutil_module))
        write_json(output / "summary.json", state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if not args.execute:
        print(json.dumps(dict(mode="plan", config=config, output=str(args.output.resolve()),
                              commands=[build_command(config, length, args.output.resolve() /
                                        f"L{length}_n{length * length}/run1_all_sites/profile")
                                        for length in config["L_values"]]), ensure_ascii=False, indent=2))
        return 0
    state = run_queue(config, args.output)
    print(json.dumps({key: state[key] for key in ("status", "first_failure")}, ensure_ascii=False))
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
