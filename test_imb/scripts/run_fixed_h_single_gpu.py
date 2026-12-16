#!/usr/bin/env python3
"""Measure the CPU fixed-left-H algorithm on one GPU, through n=36.

The default is a read-only plan. --execute runs each L in a fresh supervised
process, with every site traversed serially and the full H history on the host.
There are no numerical fallbacks, retries, partial-site estimates or deadlines.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
FIXED = dict(schema_version=1, L_values=list(range(1, 7)), dim=2,
             dis_type="linear", d=1.0, J=1.0, delta=.1, seed=42,
             t_val=10.0, grid_points=10000, lmax=1000.0, cutoff=.001,
             rtol=1e-6, atol=1e-6, gpu_ids=[0], cpu_threads=1,
             sample_interval_s=.5, wall_timeout_s=None,
             method="cpu_fixed_h", dtype="float32",
             operator_policy="serial_all_sites")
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


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    unknown = set(config) - (set(FIXED) | {"memory_fraction", "memory_max_gib", "notes"})
    if unknown:
        raise ValueError("unknown config keys: " + ", ".join(sorted(unknown)))
    for key, expected in FIXED.items():
        actual = config.get(key)
        if key == "dis_type":
            if actual not in ("random", "linear"):
                raise ValueError("dis_type must be random or linear")
        elif key == "L_values":
            if (not isinstance(actual, list) or not actual
                    or any(type(x) is not int or not 1 <= x <= 6 for x in actual)
                    or actual != sorted(set(actual))):
                raise ValueError("L_values must be increasing distinct integers in 1..6 (n<=36)")
        elif (key not in config or actual != expected
              or isinstance(actual, bool) != isinstance(expected, bool)
              or (isinstance(expected, int) and type(actual) is not int)
              or (isinstance(expected, list) and
                  any(type(item) is not int for item in actual))):
            raise ValueError(f"{key} must equal {expected!r}")
    for key, expected in (("memory_fraction", .7), ("memory_max_gib", 350)):
        value = config.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value != expected):
            raise ValueError(f"{key} must equal {expected}")
    return config


def load_config(path):
    return validate_config(read_json(path))


def child_environment(config, base=None):
    env = dict(os.environ if base is None else base)
    for key in list(env):
        if key.startswith("PYFLOW_"):
            del env[key]
    for key in THREAD_VARIABLES:
        env[key] = str(config["cpu_threads"])
    env.update(CUDA_VISIBLE_DEVICES="0", JAX_PLATFORMS="cpu",
               JAX_PLATFORM_NAME="cpu", JAX_ENABLE_X64="false",
               PYTHONUNBUFFERED="1", PYFLOW_FLOAT32="1",
               USE_JIT_FLOW="0", TF_NUM_INTRAOP_THREADS="1",
               TF_NUM_INTEROP_THREADS="1", OMP_DYNAMIC="FALSE",
               MKL_DYNAMIC="FALSE", NVIDIA_TF32_OVERRIDE="0",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    return env


def build_command(config, length, case_dir):
    if type(length) is not int or length not in config["L_values"] or length > 6:
        raise ValueError("L is outside the n<=36 sweep")
    return [sys.executable, str(Path(__file__).resolve()), "--worker",
            str(Path(case_dir) / "case.json")]


def memory_estimate(n, points):
    # Mirrors the baseline's full uncompressed FP32 host trajectory allocation.
    capacity = points * (n*n + n**4) * 4
    allowance = int(capacity * 1.2) + 2 * 2**30 + 32 * (n*n + n**4) * 8
    return dict(trajectory_capacity_bytes=capacity, preflight_bytes=allowance,
                formula="1.2 * full FP32 H trajectory + 2 GiB + 32 complex snapshots")


def source_hashes():
    files = list((ROOT / "code").rglob("*.py")) + [
        Path(__file__).resolve(), Path(__file__).with_name("cpu_baseline_supervisor.py"),
        Path(__file__).with_name("run_cpu_baseline.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files))}


def command_output(argv):
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=10)
        return dict(command=argv, returncode=result.returncode,
                    stdout=result.stdout, stderr=result.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(command=argv, error=repr(exc))


class GpuSampler:
    """Durable sampled allocator and whole-device measurements; no solver calls.

    Allocator high-water marks are captured separately by worker.finally. The
    nvidia-smi memory figure includes the CUDA context and any other GPU users.
    """
    fields = ("timestamp", "elapsed_s", "phase", "site", "allocated_bytes",
              "reserved_bytes", "device_used_bytes", "device_total_bytes",
              "gpu_utilization_pct", "memory_utilization_pct", "power_w", "temperature_c")

    def __init__(self, torch_module, directory, progress, interval=.5):
        self.torch = torch_module
        self.directory = Path(directory)
        self.progress = progress
        self.interval = interval
        self.started = time.perf_counter()
        self.stop = threading.Event()
        self.thread = None
        self.samples = 0
        self.peaks = dict(allocated_bytes=0, reserved_bytes=0, device_used_bytes=0)
        self.errors = []

    def sample(self):
        row = dict(timestamp=utc_now(), elapsed_s=time.perf_counter()-self.started,
                   phase=self.progress.get("phase"), site=self.progress.get("site"))
        try:
            row.update(allocated_bytes=int(self.torch.cuda.memory_allocated(0)),
                       reserved_bytes=int(self.torch.cuda.memory_reserved(0)))
        except Exception as exc:
            self.errors.append(dict(timestamp=utc_now(), source="allocator", error=repr(exc)))
        try:
            query = subprocess.run([
                "nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
            if query.returncode:
                raise RuntimeError(query.stderr.strip())
            fields = [item.strip() for item in query.stdout.strip().splitlines()[0].split(",")]
            names = ("device_used_bytes", "device_total_bytes", "gpu_utilization_pct",
                     "memory_utilization_pct", "power_w", "temperature_c")
            for name, value in zip(names, fields):
                try:
                    number = float(value)
                    if math.isfinite(number):
                        row[name] = int(number * 2**20) if name.endswith("_bytes") else number
                except ValueError:
                    pass  # Some GPU/driver combinations report N/A for power.
        except (OSError, subprocess.TimeoutExpired, RuntimeError, IndexError) as exc:
            self.errors.append(dict(timestamp=utc_now(), source="nvidia-smi", error=repr(exc)))
        for key in self.peaks:
            self.peaks[key] = max(self.peaks[key], row.get(key, 0))
        self.samples += 1
        with (self.directory / "gpu_samples.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        # This survives an external SIGKILL even when the exact allocator peaks
        # cannot be recovered from the killed Python interpreter.
        write_json(self.directory / "gpu_sample_summary.json", self.summary())

    def summary(self):
        return dict(sample_interval_s=self.interval, sample_count=self.samples,
                    sampled_peak=self.peaks.copy(), errors=self.errors[-100:],
                    elapsed_s=time.perf_counter()-self.started,
                    device_memory_scope="whole physical GPU 0, includes other GPU processes",
                    allocator_scope="this worker's torch CUDA allocator on cuda:0")

    def start(self):
        self.sample()

        def loop():
            while not self.stop.wait(self.interval):
                self.sample()

        self.thread = threading.Thread(target=loop, name="gpu-resource-sampler", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.sample()


class WorkerCancelled(Exception):
    pass


def worker(case_file):
    started = time.perf_counter()
    case = read_json(case_file)
    config = validate_config(case["config"])
    folder = Path(case_file).resolve().parent
    controlled = child_environment(config)
    os.environ.clear()
    os.environ.update(controlled)
    progress = dict(started_at=utc_now(), phase="import", sites_completed=[],
                    density_completed={}, stage_times={}, site_times=[])
    last_written = 0.0
    sampler, torch, result = None, None, None

    def cancel(signum, _frame):
        raise WorkerCancelled(f"worker received signal {signum}")

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)

    def emit(event):
        nonlocal last_written
        stamp = time.perf_counter()
        progress.update(phase=event["phase"], site=event.get("site"), last_event=event,
                        updated_at=utc_now(), worker_elapsed_s=stamp-started)
        if event["phase"] == "site" and event["event"] == "complete":
            progress["sites_completed"].append(event["site"])
            progress["density_completed"][str(event["site"])] = event.get("density")
            progress["site_times"].append(event.get("site_elapsed_s"))
        if event["phase"] == "hamiltonian" and event["event"] == "complete":
            progress["hamiltonian_complete"] = event
        if event["event"] != "step" or stamp-last_written >= config["sample_interval_s"]:
            write_json(folder / "progress.json", progress)
            with (folder / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
            last_written = stamp
        if (event["phase"] == "hamiltonian" and event["event"] == "complete"
                and not event["converged"]):
            raise RuntimeError("Hamiltonian did not converge; operator run rejected")

    write_json(folder / "progress.json", progress)
    try:
        imports = time.perf_counter()
        sys.path.insert(0, str(ROOT / "code"))
        import numpy as np
        import torch as torch_module
        torch = torch_module
        from core.fixed_h_torch import run_fixed_h_torch
        from run_cpu_baseline import build_model
        torch.set_num_threads(config["cpu_threads"])
        torch.set_num_interop_threads(1)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(False)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("exactly one visible CUDA device is required; no CPU fallback")
        torch.cuda.set_device(0)
        torch.manual_seed(config["seed"])
        np.random.seed(config["seed"])
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        sampler = GpuSampler(torch, folder, progress, config["sample_interval_s"])
        sampler.start()
        import_s = time.perf_counter()-imports
        versions = {}
        for name in ("torch", "torchdiffeq", "numpy", "psutil"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "not installed"
        properties = torch.cuda.get_device_properties(0)
        write_json(folder / "environment.json", dict(
            python=sys.version, executable=sys.executable, platform=platform.platform(),
            versions=versions, cuda_runtime=torch.version.cuda,
            cuda_device=dict(name=properties.name, total_memory=properties.total_memory,
                             major=properties.major, minor=properties.minor),
            torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
            default_dtype=str(torch.get_default_dtype()),
            allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            environment={k: v for k, v in os.environ.items()
                         if k.startswith(("PYFLOW_", "JAX_", "OMP_", "MKL_", "XLA_", "OPENBLAS_",
                                          "NUMBA_", "TF_NUM_", "CUDA_", "NVIDIA_"))
                         or k in THREAD_VARIABLES or k == "USE_JIT_FLOW"},
            nvidia_smi=command_output(["nvidia-smi"])))
        model_started = time.perf_counter()
        hamiltonian = build_model(config, case["L"])
        grid = np.concatenate(([0.], np.logspace(-3., 3., config["grid_points"]-1)))
        np.savez(folder / "inputs.npz", H2=hamiltonian.H2_spinless,
                 H4=hamiltonian.H4_spinless, dl_list=grid)
        model_s = time.perf_counter()-model_started
        torch.cuda.synchronize(0)
        solver_started = time.perf_counter()
        result = run_fixed_h_torch(case["n"], hamiltonian, grid, config["cutoff"],
                                  t_val=config["t_val"], rtol=config["rtol"],
                                  atol=config["atol"], device="cuda:0", progress_callback=emit)
        torch.cuda.synchronize(0)
        result["synchronized_solver_wall_s"] = time.perf_counter()-solver_started
        result["import_s"] = import_s
        result["model_and_input_output_s"] = model_s
        output_started = time.perf_counter()
        arrays = result.pop("arrays")
        np.savez(folder / "final_arrays.npz", **arrays)
        result["arrays_file"] = "final_arrays.npz"
        result["output_s"] = time.perf_counter()-output_started
        errors = validate_result(result, case["n"])
        if errors:
            result.update(status="failed", completed=False, validation_errors=errors)
    except BaseException as exc:
        result = dict(status="cancelled" if isinstance(exc, WorkerCancelled) else "failed",
                      completed=False, error=repr(exc), traceback=traceback.format_exc(),
                      failure_phase=progress.get("phase"), progress=progress)
        print(result["traceback"], flush=True)
    finally:
        if result is None:
            result = dict(status="failed", completed=False, error="worker exited without a result")
        gpu = dict(device="cuda:0", peak_allocated_bytes=None, peak_reserved_bytes=None)
        if torch is not None and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize(0)
            except Exception as exc:
                gpu["final_synchronization_error"] = repr(exc)
            try:
                gpu.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(0)),
                           peak_reserved_bytes=int(torch.cuda.max_memory_reserved(0)),
                           final_allocated_bytes=int(torch.cuda.memory_allocated(0)),
                           final_reserved_bytes=int(torch.cuda.memory_reserved(0)))
            except Exception as exc:
                gpu["allocator_stats_error"] = repr(exc)
        if sampler is not None:
            try:
                sampler.close()
            except Exception as exc:
                sampler.errors.append(dict(source="sampler.close", error=repr(exc)))
            gpu["sampling"] = sampler.summary()
        result.update(identity=case, gpu_memory=gpu, finished_at=utc_now(),
                      worker_wall_s=time.perf_counter()-started,
                      kernel_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                      (1 if sys.platform == "darwin" else 1024))
        write_json(folder / "result.json", result)
    return 0 if result.get("completed") and result.get("converged") else 1


def validate_result(result, n):
    errors = []
    if not isinstance(result, dict):
        return ["missing result.json"]
    if result.get("status") != "complete" or result.get("completed") is not True:
        errors.append("result is not complete")
    if result.get("converged") is not True:
        errors.append("Hamiltonian did not converge")
    if result.get("sites") != list(range(n)) or result.get("all_sites_computed") is not True:
        errors.append("exact full site coverage was not reported")
    numerical = result.get("numerical", {})
    for key, expected in (("backend", "torch_cuda"), ("device", "cuda:0"),
                          ("solver", "torchdiffeq_dopri5"),
                          ("operator_h_mode", "fixed_left_endpoint"),
                          ("error_norm", "flat_elementwise_rms"),
                          ("ode_error_control", "all_state_elements"),
                          ("backward_state_representation", "complex_tuple"),
                          ("h_dtype", "float32"), ("forward_operator_dtype", "float32"),
                          ("backward_operator_dtype", "complex64"),
                          ("h_rtol", 1e-6), ("h_atol", 1e-6),
                          ("o_rtol", 1e-6), ("o_atol", 1e-6)):
        if numerical.get(key) != expected:
            errors.append(f"numerical.{key} differs from the fixed-H CUDA policy")
    if numerical.get("optimizations") != dict(checkpoint=False, compression=False,
            parallel_sites=False, batching=False, pipeline=False, joint_h_o=False):
        errors.append("fixed-H serial algorithm requires all pipeline optimizations off")
    density = result.get("density")
    if (not isinstance(density, list) or len(density) != n
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                   not math.isfinite(x) for x in density)):
        errors.append("density must contain one finite value per site")
    imbalance = result.get("imbalance")
    if (isinstance(imbalance, bool) or not isinstance(imbalance, (int, float))
            or not math.isfinite(imbalance)):
        errors.append("imbalance must be finite")
    return errors


def classify_failure(result, monitoring):
    text = json.dumps(result, ensure_ascii=False).lower()
    if "cuda out of memory" in text or "cuda.outofmemoryerror" in text or "torch.outofmemoryerror" in text:
        return "cuda_oom"
    if monitoring.get("status") == "memory_limit":
        return "host_memory_limit"
    if monitoring.get("status") == "cancelled" or result.get("status") == "cancelled":
        return "cancelled"
    return "failed"


SUMMARY_COLUMNS = ("L", "n", "status", "completed", "converged", "wall_s",
                   "worker_wall_s", "solver_s", "cpu_s", "peak_rss_bytes",
                   "kernel_peak_rss_bytes", "gpu_peak_allocated_bytes",
                   "gpu_peak_reserved_bytes", "gpu_sampled_device_used_bytes",
                   "hamiltonian_s", "operator_forward_s", "physical_time_s",
                   "operator_backward_s", "observable_s", "steps_evolved",
                   "imbalance", "case_dir")


def save_summary(output, state):
    state["updated_at"] = utc_now()
    write_json(output / "summary.json", state)
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(state["cases"])
    temporary.replace(output / "summary.csv")


def run_queue(config, output, *, supervise_fn=None, psutil_module=None):
    import fcntl
    validate_config(config)
    if psutil_module is None:
        import psutil as psutil_module
    if supervise_fn is None:
        from cpu_baseline_supervisor import supervise as supervise_fn
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = output / "RUN_CREATED"
        with marker.open("x") as stream:
            stream.write(utc_now()+"\n")
    except BaseException:
        lock.close()
        raise
    env = child_environment(config)
    manifest = dict(schema_version=1, started_at=utc_now(), controller_pid=os.getpid(),
                    config=config, python=sys.executable, host=platform.node(),
                    source_sha256=source_hashes(),
                    child_environment={key: env.get(key) for key in
                        (*THREAD_VARIABLES, "CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS",
                         "JAX_PLATFORM_NAME", "XLA_FLAGS", "TF_NUM_INTRAOP_THREADS",
                         "TF_NUM_INTEROP_THREADS", "PYFLOW_FLOAT32", "USE_JIT_FLOW",
                         "NVIDIA_TF32_OVERRIDE")},
                    hardware={"lscpu": command_output(["lscpu"]),
                              "nvidia_smi": command_output(["nvidia-smi"]),
                              "platform": platform.platform()},
                    measurement_scope="one fresh process per L; cold imports included; exact CPU fixed-left-H method; all sites serial",
                    cuda_timing_scope="synchronized perf_counter wall time; not sum of kernel durations",
                    gpu_memory_scope="exact process allocator high-water marks plus sampled whole-GPU memory",
                    cancel="Create CANCEL here to stop the active worker and remaining queue")
    write_json(output / "config.json", config)
    write_json(output / "manifest.json", manifest)
    rows, failure = [], None
    state = dict(status="running", started_at=manifest["started_at"], cases=rows,
                 first_failure=None, active_case=None)
    save_summary(output, state)
    try:
        for length in config["L_values"]:
            n = length*length
            if failure is not None:
                rows.append(dict(L=length, n=n, completed=False, status="not_run_after_failure"))
                continue
            if (output / "CANCEL").exists():
                failure = dict(kind="cancelled", L=length, n=n, phase="not_started")
                rows.append(dict(L=length, n=n, completed=False, status="cancelled"))
                continue
            folder = output / f"L{length}_n{n}" / "run1_fixed_h_all_sites"
            folder.mkdir(parents=True)
            available = int(psutil_module.virtual_memory().available)
            limit = max(1, int(min(available*config["memory_fraction"],
                                   config["memory_max_gib"]*2**30)))
            preflight = memory_estimate(n, config["grid_points"])
            case = dict(config=config, L=length, n=n, repeat=1, sites=list(range(n)),
                        mode="fixed_h_all_sites", timeout_s=None,
                        memory_limit_bytes=limit, memory_preflight=preflight,
                        available_memory_before_bytes=available, case_dir=str(folder))
            command = build_command(config, length, folder)
            case["command"] = command
            write_json(folder / "case.json", case)
            state["active_case"] = case
            save_summary(output, state)
            print(f"{utc_now()} starting L={length} n={n} fixed-H GPU, serial all sites", flush=True)
            if preflight["preflight_bytes"] > limit:
                monitoring = dict(status="memory_preflight_rejected")
                result = dict(status="memory_preflight_rejected", completed=False)
            else:
                monitoring = supervise_fn(command, folder, None, limit,
                                          config["sample_interval_s"], env=env)
                result = read_json(folder / "result.json", {})
                if not isinstance(result, dict):
                    result = {}
            write_json(folder / "supervisor.json", monitoring)
            errors = validate_result(result, n)
            for name in ("inputs.npz", "final_arrays.npz"):
                if not (folder / name).is_file():
                    errors.append(name+" was not saved")
            success = monitoring.get("status") == "completed" and not errors
            gpu = result.get("gpu_memory", {})
            sampled = gpu.get("sampling") or read_json(folder / "gpu_sample_summary.json", {})
            row = dict(L=length, n=n, completed=success, converged=result.get("converged"),
                       status="complete" if success else "failed", case_dir=str(folder),
                       result_status=result.get("status"), validation_errors=errors,
                       wall_s=monitoring.get("wall_s"), cpu_s=monitoring.get("cpu_s"),
                       peak_rss_bytes=monitoring.get("peak_rss_bytes"),
                       worker_wall_s=result.get("worker_wall_s"),
                       kernel_peak_rss_bytes=result.get("kernel_peak_rss_bytes"),
                       solver_s=result.get("synchronized_solver_wall_s"),
                       gpu_peak_allocated_bytes=gpu.get("peak_allocated_bytes"),
                       gpu_peak_reserved_bytes=gpu.get("peak_reserved_bytes"),
                       gpu_sampled_device_used_bytes=sampled.get("sampled_peak", {}).get("device_used_bytes"),
                       gpu_memory=gpu or {"sampling": sampled},
                       imbalance=result.get("imbalance") if success else None,
                       density=result.get("density") if success else None,
                       steps_evolved=result.get("steps_evolved"),
                       ode_calls=result.get("ode_calls"), nfe=result.get("nfe"),
                       numerical=result.get("numerical"), trajectory=result.get("trajectory"))
            for key in ("hamiltonian_s", "operator_forward_s", "physical_time_s",
                        "operator_backward_s", "observable_s"):
                row[key] = result.get("timing", {}).get(key)
            if not success:
                kind = ("host_memory_preflight_rejected" if monitoring.get("status") == "memory_preflight_rejected"
                        else classify_failure(result, monitoring))
                progress = read_json(folder / "progress.json", {})
                failure = dict(kind=kind, L=length, n=n, case_dir=str(folder),
                               phase=result.get("failure_phase", progress.get("phase", "unknown")),
                               error=result.get("error"), gpu_memory=row["gpu_memory"],
                               supervisor_status=monitoring.get("status"))
                row["failure"] = failure
            rows.append(row)
            write_json(folder / "measurement.json", row)
            state.update(active_case=None, first_failure=failure)
            save_summary(output, state)
    except BaseException as exc:
        active = state.get("active_case") or {}
        failure = failure or dict(kind="controller_failure", error=repr(exc),
                                   traceback=traceback.format_exc(), L=active.get("L"),
                                   n=active.get("n"), phase="controller")
        recorded = {row["L"] for row in rows}
        for length in config["L_values"]:
            if length not in recorded:
                rows.append(dict(L=length, n=length*length, completed=False,
                                 status="failed" if length == active.get("L") else "not_run_after_failure"))
    finally:
        state.update(status="completed" if failure is None else "stopped_after_failure",
                     first_failure=failure, active_case=None, finished_at=utc_now())
        save_summary(output, state)
        lock.close()
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        return worker(args.worker)
    if args.config is None or args.output is None:
        parser.error("--config and --output are required")
    config = load_config(args.config)
    if not args.execute:
        print(json.dumps(dict(mode="plan", config=config, output=str(args.output.resolve()),
                              commands=[build_command(config, length, args.output.resolve() /
                                        f"L{length}_n{length*length}/run1_fixed_h_all_sites")
                                        for length in config["L_values"]],
                              memory_preflight=[dict(n=length*length, **memory_estimate(
                                  length*length, config["grid_points"])) for length in config["L_values"]]),
                         ensure_ascii=False, indent=2))
        return 0
    state = run_queue(config, args.output)
    print(json.dumps({key: state[key] for key in ("status", "first_failure")}, ensure_ascii=False))
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
