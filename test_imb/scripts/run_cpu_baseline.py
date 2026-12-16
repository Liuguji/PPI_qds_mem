#!/usr/bin/env python3
"""Measured original CPU baseline. Default is plan only; --execute runs data.

Each case is a fresh process. H and sites remain serial at the algorithm level;
CPU affinity and numerical-library thread settings allow 64 physical cores.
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
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "test_imb/configs/cpu_baseline_lab.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def load_config(path):
    c = json.loads(Path(path).read_text())
    count_mode = c.get("stop_policy", "wall_timeout") == "site_count"
    if c.get("stop_policy", "wall_timeout") not in ("wall_timeout", "site_count"):
        raise ValueError("Unknown stop_policy")
    if count_mode:
        target = c.get("minimum_completed_sites")
        if type(target) is not int or target < 10:
            raise ValueError("site_count requires at least 10 complete sites")
        if (c.get("full_timeout_s") is not None
                or c.get("allow_predicted_sampling", False)):
            raise ValueError("site_count disables wall timeout and predicted sampling")
    if c["dim"] != 2 or c["dis_type"] not in ("linear", "random"):
        raise ValueError("This baseline requires dim=2 and linear or random potential")
    if (not c["L_values"] or len(set(c["L_values"])) != len(c["L_values"])
            or any(type(x) is not int or x < 1 for x in c["L_values"])):
        raise ValueError("L_values must be distinct positive integers")
    if any(c["optimizations"].values()) or not c["grid"]["initial_zero"]:
        raise ValueError("Baseline requires all optimizations off and initial zero")
    for name in ("h_rtol", "h_atol", "o_rtol", "o_atol",
                 "sample_timeout_s", "gate_timeout_s", "sample_interval_s",
                 "progress_interval_s") + (() if count_mode else ("full_timeout_s",)):
        if not math.isfinite(c[name]) or c[name] <= 0:
            raise ValueError("Invalid positive parameter: " + name)
    for name in ("physical_cores", "repeats"):
        if type(c[name]) is not int or c[name] < 1:
            raise ValueError("Invalid integer parameter: " + name)
    if (not 0 < c["memory_fraction"] < 1 or type(c["grid"]["points"]) is not int
            or c["grid"]["points"] < 2):
        raise ValueError("Invalid memory fraction or grid")
    if (not all(math.isfinite(c["grid"][x]) for x in ("log10_min", "log10_max"))
            or not -30 <= c["grid"]["log10_min"] < c["grid"]["log10_max"] <= 30):
        raise ValueError("Grid endpoints must increase")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**32:
        raise ValueError("seed must be a uint32 integer")
    if not math.isfinite(c["memory_max_gib"]) or c["memory_max_gib"] <= 0:
        raise ValueError("memory_max_gib must be positive")
    for name in ("d", "J", "delta", "t_val", "cutoff"):
        if not math.isfinite(c[name]):
            raise ValueError("Nonfinite parameter: " + name)
    if c["cutoff"] < 0:
        raise ValueError("cutoff cannot be negative")
    if count_mode and any(l * l < c["minimum_completed_sites"] for l in c["L_values"]):
        raise ValueError("Each scale must contain the requested number of sites")
    return c


def execution_selection(c, n):
    """Choose a fixed count of full site trajectories without a wall deadline."""
    if c.get("stop_policy") == "site_count":
        target = c["minimum_completed_sites"]
        return "site_count", list(range(target)), None
    return "full", None, c["full_timeout_s"]


def memory_estimate(n, points):
    capacity = points * (n * n + n ** 4) * 4
    # Conservative planning allowance, not a measured peak or a hard guarantee.
    allowance = int(capacity * 1.2) + 2 * 2**30 + 32 * (n * n + n**4) * 8
    return {"trajectory_capacity_bytes": capacity, "preflight_bytes": allowance,
            "formula": "1.2 * trajectory_capacity + 2 GiB + 32 complex snapshots"}


def physical_affinity(count):
    allowed = os.sched_getaffinity(0)
    topology = subprocess.check_output(
        ["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
    unique = {}
    for line in topology.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu, core, socket = map(int, line.split(","))
        if cpu in allowed:
            unique.setdefault((socket, core), cpu)
    selected = sorted(unique.values())
    if len(selected) < count:
        raise RuntimeError("Requested %d physical cores, only %d available" %
                           (count, len(selected)))
    return selected[:count]


def environment(count):
    env = dict(os.environ)
    # Do not inherit unrelated experiment switches from a login shell.
    for key in list(env):
        if key.startswith("PYFLOW_"):
            del env[key]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        env[key] = str(count)
    env.update({
        "TF_NUM_INTEROP_THREADS": "1", "OMP_DYNAMIC": "FALSE",
        "MKL_DYNAMIC": "FALSE", "USE_JIT_FLOW": "0",
        "PYFLOW_FLOAT32": "1", "PYFLOW_USE_TORCH": "0",
        "JAX_ENABLE_X64": "false", "JAX_DISABLE_JIT": "false", "JAX_PLATFORMS": "cpu",
        "JAX_PLATFORM_NAME": "cpu", "CUDA_VISIBLE_DEVICES": "",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=%d" % count,
        "PYTHONUNBUFFERED": "1",
    })
    return env


def source_hashes():
    files = list((ROOT / "code").rglob("*.py"))
    files += list((ROOT / "test_imb/scripts").glob("*cpu_baseline*.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def build_model(c, length):
    import numpy as np
    n = length * length
    if c["dis_type"] == "linear":
        onsite = np.arange(n, dtype=np.float32) * c["d"]
    elif c["dis_type"] == "random":
        # Match core.init.Hinit's seeded legacy NumPy sequence. Sample in
        # float64 before casting, and reset independently for each scale so
        # CPU and GPU receive the same disorder realization for a given seed.
        onsite = np.random.RandomState(c["seed"]).uniform(
            -c["d"], c["d"], n).astype(np.float32)
    elif c["dis_type"] == "curved":
        ratio = c.get("curvature_ratio")
        if ratio is not None:
            if not math.isfinite(ratio):
                raise ValueError("curvature_ratio must be finite")
            x = ratio * c["d"] * n * n / (n - 1) if n > 1 else 0.0
            if c.get("x") is not None and not math.isclose(
                    c["x"], x, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("x does not match curvature_ratio at this scale")
        else:
            x = c.get("x")
            if x is None or not math.isfinite(x):
                raise ValueError("curved requires an explicit finite curvature_ratio or x")
        index = np.arange(n, dtype=np.float64)
        onsite = (c["d"] * index + x * (index / n) ** 2).astype(np.float32)
    elif c["dis_type"] == "QPgolden":
        phases = (c.get("phase_row"), c.get("phase_col"))
        if any(value is None or not math.isfinite(value) for value in phases):
            raise ValueError("QPgolden requires explicit finite row/column phases")
        row, col = np.indices((length, length), dtype=np.float64)
        golden = (1.0 + np.sqrt(5.0)) / 2.0
        silver = 1.0 + np.sqrt(2.0)
        onsite = (c["d"] * (np.cos(2 * np.pi * row / golden + phases[0])
                            + np.cos(2 * np.pi * col / silver + phases[1])))
        onsite = onsite.reshape(-1, order="C").astype(np.float32)
    else:
        raise ValueError("Unsupported potential: " + str(c["dis_type"]))
    h2 = np.diag(onsite)
    h4 = np.zeros((n,) * 4, dtype=np.float32)
    for i in range(n):
        neighbors = []
        if i % length + 1 < length:
            neighbors.append(i + 1)
        if i + length < n:
            neighbors.append(i + length)
        for j in neighbors:
            h2[i, j] = h2[j, i] = c["J"]
            h4[i, i, j, j] = h4[j, j, i, i] = c["delta"] / 2
    return SimpleNamespace(H2_spinless=h2, H4_spinless=h4)


def worker(case_file):
    case = read_json(case_file)
    c = case["config"]
    folder = Path(case_file).parent
    start = time.perf_counter()
    controlled_env = environment(c["physical_cores"])
    os.environ.clear()
    os.environ.update(controlled_env)
    os.sched_setaffinity(0, case["affinity"])
    phase_start = {}
    progress = {"started_at": now(), "phase": "import", "sites_completed": [],
                "density_completed": {}, "stage_times": {}, "site_times": []}
    last_written = [0.0]

    def emit(event):
        stamp = time.perf_counter()
        phase, kind = event["phase"], event["event"]
        if kind == "start":
            phase_start[(phase, event.get("site"))] = stamp
        if kind == "complete":
            key = (phase, event.get("site"))
            if key in phase_start:
                elapsed = stamp - phase_start[key]
                progress["stage_times"][phase] = (
                    progress["stage_times"].get(phase, 0) + elapsed)
            if phase == "site":
                progress["sites_completed"].append(event["site"])
                progress["density_completed"][str(event["site"])] = event["density"]
                progress["site_times"].append(event["site_elapsed_s"])
            if phase == "hamiltonian":
                progress["hamiltonian_complete"] = event
        progress["phase"] = phase
        progress["site"] = event.get("site")
        progress["last_event"] = event
        progress["updated_at"] = now()
        progress["worker_elapsed_s"] = stamp - start
        if kind != "step" or stamp - last_written[0] >= c["progress_interval_s"]:
            save_json(folder / "progress.json", progress)
            with (folder / "progress.jsonl").open("a") as f:
                f.write(json.dumps(event, allow_nan=False) + "\n")
            last_written[0] = stamp
        if (phase == "hamiltonian" and kind == "complete"
                and c["require_converged"] and not event["converged"]):
            raise RuntimeError("Hamiltonian did not converge; operator run rejected")

    save_json(folder / "progress.json", progress)
    try:
        imports = time.perf_counter()
        sys.path.insert(0, str(ROOT / "code"))
        import numpy as np
        import jax
        from core.cpu_baseline import _runtime, run_original_cpu
        _runtime()
        if jax.config.jax_enable_x64 or any(d.platform != "cpu" for d in jax.devices()):
            raise RuntimeError("Effective JAX precision/backend differs from baseline")
        import_s = time.perf_counter() - imports
        versions = {name: importlib.metadata.version(name)
                    for name in ("jax", "jaxlib", "numpy", "scipy", "numba", "psutil")}
        save_json(folder / "environment.json", {
            "python": sys.version, "platform": platform.platform(), "versions": versions,
            "affinity": sorted(os.sched_getaffinity(0)),
            "environment": {k: v for k, v in os.environ.items()
                            if k.startswith(("PYFLOW_", "JAX_", "OMP_", "MKL_", "XLA_",
                                             "OPENBLAS_", "NUMBA_", "TF_NUM_"))
                            or k == "USE_JIT_FLOW"},
            "numpy_configuration": str(np.__config__.show(mode="dicts")),
            "jax_devices": [str(d) for d in jax.devices()],
        })
        model_start = time.perf_counter()
        ham = build_model(c, case["L"])
        np.random.seed(c["seed"])
        g = c["grid"]
        grid = np.concatenate(([0.0], np.logspace(
            g["log10_min"], g["log10_max"], g["points"] - 1)))
        np.savez(folder / "inputs.npz", H2=ham.H2_spinless, H4=ham.H4_spinless,
                 dl_list=grid)
        model_s = time.perf_counter() - model_start
        result = run_original_cpu(
            case["n"], ham, grid, c["cutoff"], t_val=c["t_val"],
            h_rtol=c["h_rtol"], h_atol=c["h_atol"],
            o_rtol=c["o_rtol"], o_atol=c["o_atol"],
            sites=case["sites"], progress_callback=emit)
        if c.get("stop_policy") == "site_count" and not result["completed"]:
            # Keep the raw result and the queue summary on the same estimator.
            result["estimate"] = estimate_after_incomplete(
                progress, [], case["n"], c["minimum_completed_sites"])
        output_start = time.perf_counter()
        arrays = result.pop("arrays")
        np.savez(folder / "final_arrays.npz", **arrays)
        result["arrays_file"] = "final_arrays.npz"
        result["identity"] = case
        result["import_s"] = import_s
        result["model_and_input_output_s"] = model_s
        result["output_s"] = time.perf_counter() - output_start
        result["worker_wall_s"] = time.perf_counter() - start
        result["kernel_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        result["nfe"] = None
        result["nfe_note"] = "JAX odeint does not expose RHS evaluation count"
        result["finished_at"] = now()
        save_json(folder / "result.json", result)
        return 0
    except Exception:
        failure = {"status": "failed", "completed": False, "finished_at": now(),
                   "error": traceback.format_exc(), "progress": progress,
                   "worker_wall_s": time.perf_counter() - start,
                   "kernel_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        save_json(folder / "result.json", failure)
        print(failure["error"], flush=True)
        return 1


def power_estimate(rows, n):
    """Low-confidence log/log extrapolation; never includes degenerate n=1."""
    points = {}
    for row in rows:
        if row["n"] > 1 and row.get("completed") and row.get("converged"):
            points.setdefault(row["n"], []).append(row["solver_s"])
    if len(points) < 2:
        return {"is_estimate": True, "status": "insufficient_data", "full_total_s": None}
    data = [(k, sum(v) / len(v)) for k, v in sorted(points.items())]
    xs, ys = zip(*[(math.log(k), math.log(v)) for k, v in data])
    xm, ym = sum(xs)/len(xs), sum(ys)/len(ys)
    exponent = sum((x-xm)*(y-ym) for x,y in zip(xs,ys)) / sum((x-xm)**2 for x in xs)
    estimate = math.exp(ym + exponent * (math.log(n)-xm))
    if exponent <= 0:
        return {"is_estimate": True, "status": "unstable_model", "full_total_s": None,
                "exponent": exponent, "source_points": data}
    scale = max(1.0, n/max(points))
    return {"is_estimate": True, "status": "low_confidence", "full_total_s": estimate,
            "formula": "log(T)=a+p*log(n)", "exponent": exponent,
            "source_points": data, "sensitivity_range_s": [estimate/scale, estimate*scale],
            "range_note": "Exponent +/- 1 sensitivity, not a confidence interval",
            "assumptions": "Convergence work, JIT and kernel efficiency may change with n"}


def site_estimate(progress, n):
    values = progress.get("site_times", [])
    sites = progress.get("sites_completed", [])
    h = progress.get("stage_times", {}).get("hamiltonian")
    if (not values or len(values) != len(sites) or len(set(sites)) != len(sites)
            or any(type(s) is not int or not 0 <= s < n for s in sites)
            or h is None or not math.isfinite(h) or h < 0
            or any(not math.isfinite(v) or v <= 0 for v in values)
            or not progress.get("hamiltonian_complete", {}).get("converged")):
        return None
    if len(values) > 1:
        warm = values[1:]
        total = h + values[0] + (n - 1) * sum(warm) / len(warm)
        sensitivity = [h + values[0] + (n-1)*min(warm),
                       h + values[0] + (n-1)*max(warm)]
        formula = "H_s + first_site_s + (n-1) * mean(completed_warm_site_s)"
    else:
        total = h + n * values[0]
        sensitivity = None
        formula = "H_s + n * first_site_s (cold single-site estimate)"
    return {"is_estimate": True, "status": "sampled_sites",
            "full_total_s": total, "formula": formula,
            "sampled_sites": sites, "site_times_s": values,
            "has_complete_site": True,
            "confidence": "conditional_multiple_sites" if len(values) >= 4 else "low",
            "cold_single_site": len(values) == 1,
            "sensitivity_range_s": sensitivity,
            "range_note": "Site min/max sensitivity, not a confidence interval",
            "limitations": "Each sample includes forward, physical time and completed backward; ordered sites may be unrepresentative; excludes import/output"}


def estimate_after_incomplete(progress, rows, n, minimum_completed_sites=None):
    if minimum_completed_sites is not None:
        measured = site_estimate(progress, n)
        count = len(progress.get("sites_completed", []))
        if measured is None or count < minimum_completed_sites:
            return {"is_estimate": False, "status": "insufficient_completed_sites",
                    "full_total_s": None, "minimum_completed_sites": minimum_completed_sites,
                    "completed_site_count": count}
        measured["minimum_completed_sites"] = minimum_completed_sites
        return measured
    measured = site_estimate(progress, n)
    if measured is not None:
        return measured
    rough = power_estimate(rows, n)
    rough.update(confidence="very_low", has_complete_site=False,
                 missing_evidence="No complete forward/physical-time/backward site at this n",
                 backward_cost_assumed_equal_to_forward=False,
                 suitable_for_speedup_claim=False)
    return rough


def summary(output, rows, status, **extra):
    save_json(output / "summary.json", {
        "status": status, "updated_at": now(), "cases": rows, **extra})
    columns = ["L", "n", "repeat", "mode", "status", "completed", "converged",
               "solver_s", "wall_s", "cpu_s", "peak_rss_bytes",
               "effective_cpu_cores", "imbalance", "estimated_total_s", "case_dir"]
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "summary.csv")


def execute(c, output, resume_file=None):
    import fcntl
    import psutil
    from cpu_baseline_supervisor import supervise
    if resume_file is not None and c.get("stop_policy") == "site_count":
        raise ValueError("site_count retests require a fresh output, not a timeout-run handoff")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / "CANCEL").exists():
        raise RuntimeError("CANCEL exists; queue remains stopped")
    if (output / "summary.json").exists() and resume_file is None:
        raise RuntimeError("Output already has a run; use a fresh directory")
    affinity = physical_affinity(c["physical_cores"])
    os.sched_setaffinity(0, affinity)
    env = environment(c["physical_cores"])
    resume = None
    rows = []
    if resume_file is not None:
        resume = read_json(resume_file)
        if resume is None or Path(resume["output"]).resolve() != output:
            raise RuntimeError("Resume descriptor does not match output")
        old = read_json(output / "config.json")
        policy_keys = {"full_timeout_s", "sample_timeout_s", "allow_predicted_sampling"}
        changed = {key for key in set(c) | set(old) if c.get(key) != old.get(key)}
        if changed - policy_keys:
            raise RuntimeError("Resume can only change timeout/sampling policy: %r" % changed)
        if c["full_timeout_s"] < old["full_timeout_s"]:
            raise RuntimeError("Resume must not shorten the current worker's budget")
        original = read_json(output / "manifest.json")
        if original["affinity"] != affinity:
            raise RuntimeError("Physical CPU affinity changed")
        hashes = source_hashes()
        control_files = {"test_imb/scripts/run_cpu_baseline.py",
                         "test_imb/scripts/cpu_baseline_supervisor.py",
                         "test_imb/scripts/test_cpu_baseline_harness.py"}
        scientific_changes = [
            name for name, digest in original["source_hashes"].items()
            if name not in control_files and hashes.get(name) != digest]
        if scientific_changes:
            raise RuntimeError("Scientific source changed; a new gate/run is required: %r" % scientific_changes)
        gate = read_json(output / "gate/metrics.json", {})
        if not gate.get("successful"):
            raise RuntimeError("No successful numerical gate to resume")
        state = read_json(output / "summary.json")
        rows = state["cases"]
        for row in rows:
            if not row.get("completed"):
                continue
            folder = Path(row["case_dir"])
            result = read_json(folder / "result.json", {})
            if (not result.get("completed") or not result.get("converged")
                    or not (folder / "final_arrays.npz").exists()
                    or result.get("identity", {}).get("n") != row["n"]):
                raise RuntimeError("Completed row does not match persisted result")
        revision = {
            "resumed_at": now(), "pid": os.getpid(), "descriptor": resume,
            "effective_config": c, "changed_policy_keys": sorted(changed),
            "source_hashes": hashes, "affinity": affinity,
            "original_manifest_preserved": True}
        save_json(output / ("resume_manifest_%s.json" % os.getpid()), revision)
        save_json(output / "active_controller.json", revision)
        print("Resuming queue with extended deadline; preserving existing worker", flush=True)
    else:
        save_json(output / "config.json", c)
        manifest = {
            "started_at": now(), "pid": os.getpid(), "host": platform.node(),
            "affinity": affinity, "source_hashes": source_hashes(),
            "lscpu": subprocess.check_output(["lscpu"], text=True),
            "memory_at_start": dict(psutil.virtual_memory()._asdict()),
            "cancel": "Create CANCEL in this results directory to stop the queue and active worker"}
        save_json(output / "manifest.json", manifest)
        save_json(output / "active_controller.json", manifest)
        summary(output, rows, "gate_running")
        gate_dir = output / "gate"
        gate_dir.mkdir()
        gate = supervise(
            [sys.executable, str(ROOT / "test_imb/scripts/test_cpu_baseline_numerics.py"),
             "-v", "--metrics-json", str(gate_dir / "metrics.json")],
            gate_dir, c["gate_timeout_s"],
            min(int(psutil.virtual_memory().available*c["memory_fraction"]),
                int(c["memory_max_gib"] * 2**30)),
            c["sample_interval_s"], env=env)
        save_json(gate_dir / "supervisor.json", gate)
        if gate["status"] != "completed":
            summary(output, rows, "gate_failed", gate=gate)
            return 1
        print("Numerical gate passed; starting formal sweep", flush=True)
    for length in c["L_values"]:
        n = length * length
        for repeat in range(1, c["repeats"]+1):
            if any(r["L"] == length and r["repeat"] == repeat and r.get("completed") for r in rows):
                continue
            if (output / "CANCEL").exists():
                summary(output, rows, "cancelled")
                return 2
            estimate = (power_estimate(rows, n) if c.get("allow_predicted_sampling", False)
                        else {"is_estimate": False, "status": (
                            "deferred_until_site_target" if c.get("stop_policy") == "site_count"
                            else "deferred_until_timeout"),
                              "full_total_s": None})
            prediction = estimate.get("full_total_s")
            sampled = (c.get("allow_predicted_sampling", False)
                       and prediction is not None and prediction > c["full_timeout_s"])
            mode, selected, budget = execution_selection(c, n)
            if sampled:
                mode = "sample"
                selected = list(dict.fromkeys([0, n//2, n-1, 1])) if n > 1 else None
                budget = c["sample_timeout_s"]
            case_dir = output / ("L%d_n%d" % (length, n)) / ("run%d_%s" % (repeat, mode))
            adopting = bool(resume and resume.get("active_case", {}).get("L") == length
                            and resume["active_case"]["repeat"] == repeat)
            if adopting:
                case_dir = Path(resume["case_dir"])
                if case_dir.resolve().parent.parent != output:
                    raise RuntimeError("Adopted case is outside this output directory")
                original_case = read_json(case_dir / "case.json")
                if (original_case["mode"] != "full" or original_case["sites"] is not None
                        or original_case["L"] != length or original_case["repeat"] != repeat
                        or original_case["n"] != n or original_case["affinity"] != affinity):
                    raise RuntimeError("Cannot change a running sampled worker into a full worker")
                if any(original_case["config"].get(k) != c.get(k)
                       for k in set(c) | set(original_case["config"])
                       if k not in policy_keys):
                    raise RuntimeError("Adopted case physics differs from effective configuration")
                mode, selected, sampled = "full", None, False
                try:
                    existing = psutil.Process(resume["worker_pid"])
                    if abs(existing.create_time() - resume["worker_create_time"]) > 0.01:
                        raise RuntimeError("Adopted PID was reused")
                except psutil.NoSuchProcess:
                    pass  # A result may have finished during controller handoff.
            else:
                attempt = 2
                while case_dir.exists():
                    case_dir = output / ("L%d_n%d" % (length,n)) / (
                        "run%d_%s_attempt%d" % (repeat,mode,attempt))
                    attempt += 1
                case_dir.mkdir(parents=True)
            limit = min(int(psutil.virtual_memory().available*c["memory_fraction"]),
                        int(c["memory_max_gib"] * 2**30))
            if adopting:
                limit = original_case["memory_limit_bytes"]
            preflight = memory_estimate(n, c["grid"]["points"])
            case = {"config": c, "L": length, "n": n, "repeat": repeat, "mode": mode,
                    "sites": selected, "affinity": affinity, "timeout_s": budget,
                    "memory_limit_bytes": limit, "memory_preflight": preflight,
                    "prior_estimate": estimate}
            if not adopting:
                save_json(case_dir / "case.json", case)
            save_json(case_dir / "execution_policy.json", {
                "effective_at": now(), "controller_pid": os.getpid(),
                "full_timeout_s": c["full_timeout_s"], "timeout_s": budget,
                "allow_predicted_sampling": c.get("allow_predicted_sampling", False),
                "stop_policy": c.get("stop_policy", "wall_timeout"),
                "minimum_completed_sites": c.get("minimum_completed_sites"),
                "deadline_origin": "original worker launch", "adopting": adopting})
            row = {"L": length, "n": n, "repeat": repeat, "mode": mode,
                   "case_dir": str(case_dir), "completed": False, "converged": False}
            if not adopting and preflight["preflight_bytes"] > limit:
                row.update(status="memory_preflight_rejected", estimate=estimate,
                           estimated_total_s=prediction)
                save_json(case_dir / "measurement.json", row)
                rows.append(row)
                summary(output, rows, "running")
                continue
            summary(output, rows, "running", active_case=case)
            print("%s L=%d n=%d mode=%s timeout_s=%s sites=%s" %
                  (now(), length, n, mode, budget, selected), flush=True)
            adoption = {}
            if adopting:
                adoption = {"adopt_pid": resume["worker_pid"],
                            "original_started_at": resume["worker_started_at"]}
            monitoring = supervise(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(case_dir/"case.json")],
                case_dir, budget, limit, c["sample_interval_s"], env=env, **adoption)
            result = read_json(case_dir / "result.json", {})
            progress = read_json(case_dir / "progress.json", {})
            h_done = progress.get("hamiltonian_complete", {})
            row.update({key: monitoring.get(key) for key in (
                "status", "wall_s", "cpu_s", "peak_rss_bytes", "effective_cpu_cores")})
            row.update(completed=bool(result.get("completed", False)),
                       converged=result.get("converged", h_done.get("converged")),
                       solver_s=result.get("timing", {}).get("total_s"),
                       imbalance=result.get("imbalance"))
            row["hamiltonian_progress"] = h_done or (
                progress.get("last_event") if progress.get("phase") == "hamiltonian" else None)
            row["sites_completed"] = progress.get("sites_completed", [])
            if monitoring["status"] == "completed":
                row["status"] = result.get("status", "missing_result")
            if result.get("kernel_peak_rss_bytes"):
                row["kernel_peak_rss_bytes"] = result["kernel_peak_rss_bytes"]
            if not row["completed"]:
                inferred = estimate_after_incomplete(
                    progress, rows, n, c.get("minimum_completed_sites")
                    if c.get("stop_policy") == "site_count" else None)
                row.update(estimate=inferred, estimated_total_s=inferred.get("full_total_s"))
            if c.get("stop_policy") == "site_count":
                row["sample_target_met"] = bool(
                    monitoring["status"] == "completed"
                    and (result.get("completed") or (
                        result.get("status") == "partial_sites_completed"
                        and row.get("estimated_total_s") is not None))
                    and len(row["sites_completed"]) >= c["minimum_completed_sites"])
                row["minimum_completed_sites"] = c["minimum_completed_sites"]
            save_json(case_dir / "supervisor.json", monitoring)
            save_json(case_dir / "measurement.json", row)
            rows.append(row)
            summary(output, rows, "running")
            print(json.dumps(row, allow_nan=False), flush=True)
            if monitoring.get("worker_still_running"):
                summary(output, rows, "controller_failed_worker_still_running")
                return 1
            if monitoring["status"] == "cancelled":
                summary(output, rows, "cancelled")
                return 2
    summary(output, rows, "finished", note="finished describes the queue; inspect each case status")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--resume", type=Path, help="Validated controller handoff descriptor")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker.resolve())
    c = load_config(args.config)
    if not args.execute:
        print(json.dumps({"mode": "plan_only", "config": c, "cases": [
            {"L": l, "n": l*l, **memory_estimate(l*l,c["grid"]["points"])}
            for l in c["L_values"]]}, indent=2))
        return 0
    if args.output is None:
        parser.error("--execute requires --output")
    return execute(c, args.output.resolve(), args.resume)


if __name__ == "__main__":
    sys.exit(main())
