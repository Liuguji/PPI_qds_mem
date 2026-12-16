#!/usr/bin/env python3
"""One isolated CPU timing case. Importing this module does not load JAX or ED.

The controller owns deadlines and process-tree memory sampling. This worker
owns actual input identity, lightweight progress, and honest timing scopes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_ID = "cpu_timing_sample2_nan_zero_v1"
SUCCESS = {"timing_completed_unmodified", "timing_completed_sanitized"}


def expected_sites(n):
    """n=4 keeps its four sites; every larger scale samples sites 0 and 1."""
    return list(range(4)) if n == 4 else [0, 1]


def now():
    return datetime.now(timezone.utc).isoformat()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


class DiskLimit(RuntimeError):
    pass


class IncompleteTiming(RuntimeError):
    pass


def disk_guard(output, floor_gib):
    if shutil.disk_usage(output).free < float(floor_gib) * 2**30:
        raise DiskLimit("Output filesystem below %.3f GiB free" % floor_gib)
    if sys.platform.startswith("linux") and shutil.disk_usage("/").free < 2 * 2**30:
        raise DiskLimit("System filesystem below 2 GiB free")


def validate_context(context):
    case = context["case"]
    n = case["n"]
    if type(n) is not int or n < 4 or math.isqrt(n) ** 2 != n:
        raise ValueError("n must be a square integer of at least four")
    if case.get("dim", 2) != 2 or case.get("L", math.isqrt(n)) != math.isqrt(n):
        raise ValueError("Only the declared square two-dimensional model is supported")
    if case["sites"] != expected_sites(n):
        raise ValueError("Timing protocol requires sites=%r" % (expected_sites(n),))
    if case.get("return_operators", False):
        raise ValueError("Timing worker never exports final operators")
    if case.get("nan_policy") != "zero" or case.get("diagnostics_policy") != "timing":
        raise ValueError("Timing protocol requires zero/timing numerical policies")
    if case.get("protocol_id", PROTOCOL_ID) != PROTOCOL_ID:
        raise ValueError("Unexpected timing protocol")
    if type(case.get("physical_cores")) is not int or case["physical_cores"] < 1:
        raise ValueError("physical_cores must be a positive integer")
    affinity = context["affinity"]
    if (not isinstance(affinity, list) or len(affinity) != case["physical_cores"]
            or any(type(cpu) is not int or cpu < 0 for cpu in affinity)
            or len(set(affinity)) != len(affinity)):
        raise ValueError("Affinity must identify the requested distinct cores")
    memory = context["memory_limit_bytes"]
    if type(memory) is not int or memory <= 0:
        raise ValueError("memory_limit_bytes must be a positive integer")
    floor = context["disk_floor_gib"]
    if not isinstance(floor, (int, float)) or not math.isfinite(floor) or floor < 0:
        raise ValueError("disk_floor_gib must be finite and nonnegative")
    for name in ("d", "J", "delta", "t_val", "cutoff", "extension_step",
                 "h_rtol", "h_atol", "o_rtol", "o_atol"):
        value = case[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Nonfinite/invalid parameter: " + name)
    if case["cutoff"] < 0 or any(case[key] <= 0 for key in
            ("extension_step", "h_rtol", "h_atol", "o_rtol", "o_atol")):
        raise ValueError("Invalid cutoff, extension step or tolerance")
    if any(type(case[key]) is not bool for key in ("until_converged", "stop_at_cutoff")):
        raise ValueError("Stopping flags must be booleans")
    if case["until_converged"] and not case["stop_at_cutoff"]:
        raise ValueError("Unbounded extension requires cutoff stopping")


def verify_sources(source_sha256):
    root = ROOT.resolve()
    for relative, expected in source_sha256.items():
        path = (root / relative).resolve()
        path.relative_to(root)
        if digest(path) != expected:
            raise ValueError("Frozen source changed: " + relative)


def make_grid(case, np):
    spec = case["grid"]
    if spec.get("anchor_case_id") or spec.get("refinement", 0):
        raise ValueError("Timing worker does not use alternate/anchored flow grids")
    if "values" in spec:
        if not case.get("nonformal_validation", False):
            raise ValueError("Explicit short grids require nonformal_validation=true")
        grid = np.asarray(spec["values"], dtype=np.float64)
    else:
        if spec.get("initial_zero") is not True or type(spec["points"]) is not int or spec["points"] < 2:
            raise ValueError("Invalid initial-zero grid specification")
        low, high = float(spec["log10_min"]), float(spec["log10_max"])
        if not math.isfinite(low) or not math.isfinite(high) or not -30 <= low < high <= 30:
            raise ValueError("Invalid grid endpoints")
        grid = np.concatenate(([0.0], np.logspace(low, high, spec["points"] - 1)))
    if (grid.ndim != 1 or len(grid) < 2 or grid[0] != 0
            or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0)):
        raise ValueError("Grid must begin at zero and be finite and strictly increasing")
    return grid


def freeze_inputs(folder, case, ham, grid, np):
    n = case["n"]
    h2, h4 = np.asarray(ham.H2_spinless), np.asarray(ham.H4_spinless)
    for name, array, shape in (("H2", h2, (n, n)), ("H4", h4, (n,) * 4)):
        if array.shape != shape or array.dtype != np.dtype(np.float32) or not np.isfinite(array).all():
            raise ValueError(name + " must be finite FP32 with the exact model shape")
    initial_state = np.zeros(n, dtype=np.uint8)
    initial_state[::2] = 1
    arrays = dict(onsite=np.diag(h2).copy(), H2=h2, H4=h4,
                  initial_state=initial_state, sites=np.asarray(case["sites"], dtype=np.int64),
                  dl_list=grid)
    array_identity = {}
    for name, array in arrays.items():
        contiguous = np.ascontiguousarray(array)
        array_identity[name] = dict(shape=list(contiguous.shape), dtype=contiguous.dtype.str,
                                    sha256=hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest())
    content_hash = hashlib.sha256(json.dumps(array_identity, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
    expected = case.get("input_sha256")
    if expected is not None and expected != content_hash:
        raise ValueError("Actual input hash differs from frozen expected hash")
    np.savez(folder / "inputs.npz", **arrays)
    identity = dict(schema_version=1, input_sha256=content_hash, arrays=array_identity,
        archive=dict(path="inputs.npz", sha256=digest(folder / "inputs.npz")),
        initial_state_convention="even flattened indices occupied (original CDW contraction)",
        protocol_id=case.get("protocol_id", PROTOCOL_ID), sites=case["sites"],
        grid_protocol=case["grid"], until_converged=case["until_converged"],
        extension_step=case["extension_step"], case_id=case["id"])
    save(folder / "input_identity.json", identity)
    return identity


def estimate_full_stage_sum(result):
    """A conditional full-n stage estimate from the sampled sites, never a measured wall time."""
    sites = result.get("sites")
    if (not isinstance(sites, list) or len(sites) < 2 or result.get("n", 0) <= len(sites)
            or result.get("original_h_converged") is not True
            or result.get("numerical_modified") is not False
            or result.get("requested_sites_completed") is not True
            or result.get("timing_status") != "timing_completed_unmodified"
            or result.get("nan_repair", {}).get("total_count", 0) != 0
            or sites != expected_sites(result.get("n"))):
        return None
    rows = result.get("timing", {}).get("sites", [])
    if [row.get("site") for row in rows] != sites:
        return None
    try:
        times = [float(row["total_s"]) for row in rows]
        h = float(result["timing"]["hamiltonian_s"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(h) or h < 0 or any(not math.isfinite(t) or t <= 0 for t in times):
        return None
    n, k = result["n"], len(times)
    full = h + times[0] + (n - 1) * sum(times[1:]) / (k - 1)
    return dict(is_estimate=True, status="estimated", sampled_sites=list(sites),
        sample_site_count=k, formula="H_s + site0_s + (n-1)*mean(site1_s..site%d_s)" % (k - 1),
        full_total_s=full, estimated_full_compute_s=full,
        sensitivity_low_s=h + times[0] + (n - 1) * min(times[1:]),
        sensitivity_high_s=h + times[0] + (n - 1) * max(times[1:]),
        sensitivity_is_confidence_interval=False, timing_scope="stage_compute_only",
        includes_first_compilation=True, original_algorithm_only=True)


def classify_error(exc):
    if isinstance(exc, DiskLimit):
        return "disk_limit", "disk_limit"
    if isinstance(exc, MemoryError):
        return "memory_limit", "memory_limit"
    if isinstance(exc, IncompleteTiming):
        return "timing_incomplete", "h_not_converged"
    if type(exc).__name__ == "InfDetectedError":
        return "failed", "inf_detected"
    if isinstance(exc, FloatingPointError):
        return "failed", "numerical_execution_error"
    if isinstance(exc, ValueError):
        return "failed", "invalid_input_or_protocol"
    return "failed", "execution_error"


def validate_completed_result(result, case):
    """Check completion bookkeeping only, without physical accuracy assertions."""
    if result.get("timing_status") not in SUCCESS:
        return
    selected = case["sites"]
    if (result.get("n") != case["n"] or result.get("sites") != selected
            or result.get("requested_sites_completed") is not True
            or result.get("stop_criterion_met") is not True
            or [row.get("site") for row in result.get("timing", {}).get("sites", [])] != selected):
        raise ValueError("Core completion does not cover the requested timing target")
    density = result.get("density", [])
    if any(site >= len(density) or density[site] is None
           or not math.isfinite(float(density[site])) for site in selected):
        raise ValueError("Completed site has no finite post-policy density")
    repair = result.get("nan_repair", {})
    modified = result.get("numerical_modified")
    if result["timing_status"] == "timing_completed_unmodified":
        if modified is not False or repair.get("total_count", 0) != 0 or result.get("original_h_converged") is not True:
            raise ValueError("Unmodified completion contradicts numerical repair metadata")
    elif modified is not True or repair.get("total_count", 0) < 1:
        raise ValueError("Sanitized completion lacks recorded repair evidence")
    if repair.get("h_was_repaired") and result.get("original_h_converged") is not None:
        raise ValueError("A repaired H cannot certify original H convergence")
    timing = result["timing"]
    values = [timing["hamiltonian_s"]] + [row["total_s"] for row in timing["sites"]]
    if any(not math.isfinite(float(value)) or value < 0 for value in values):
        raise ValueError("Invalid stage duration")


class ProgressRecorder:
    def __init__(self, folder, case, started, floor_gib):
        self.folder, self.case, self.started = Path(folder), case, started
        self.floor_gib = floor_gib
        self.last_written = 0.0
        self.last_phase = None
        self.repair_seen = False
        self.value = dict(phase="startup", sites_completed=[], density_completed={},
                          site_times=[], stage_times={}, started_at=now(), case_id=case["id"],
                          protocol_id=case.get("protocol_id", PROTOCOL_ID),
                          nonformal_validation=bool(case.get("nonformal_validation", False)))

    def __call__(self, event):
        stamp = time.perf_counter()
        phase, kind = event["phase"], event["event"]
        effective_phase = event.get("repair", {}).get("phase", phase) if phase == "nan_repair" else phase
        self.value.update(phase=effective_phase, site=event.get("site"), last_event=event,
                          updated_at=now(), worker_elapsed_s=stamp - self.started)
        if "nan_repair" in event:
            self.value["nan_repair"] = event["nan_repair"]
        if phase == "site" and kind == "complete":
            site = event["site"]
            if site in self.value["sites_completed"]:
                raise ValueError("Duplicate completed site event")
            self.value["sites_completed"].append(site)
            self.value["density_completed"][str(site)] = event["density"]
            self.value["site_times"].append(dict(site=site, total_s=event["site_elapsed_s"]))
        if phase == "hamiltonian" and kind == "complete":
            self.value["hamiltonian_complete"] = event
        first_repair = phase == "nan_repair" and not self.repair_seen
        if phase == "nan_repair":
            self.repair_seen = True
        if (kind in ("start", "complete") or effective_phase != self.last_phase
                or first_repair or stamp - self.last_written >= 2):
            disk_guard(self.folder, self.floor_gib)
            save(self.folder / "progress.json", self.value)
            with (self.folder / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(safe(event), ensure_ascii=False, allow_nan=False) + "\n")
            self.last_written = stamp
            self.last_phase = effective_phase
        if (phase == "hamiltonian" and kind == "complete" and self.case["stop_at_cutoff"]
                and not event.get("stop_criterion_met", event.get("converged", False))):
            raise IncompleteTiming("H returned before reaching its prescribed cutoff")


def load_runtime(context):
    from run_cpu_baseline import environment, build_model
    controlled = environment(context["case"]["physical_cores"])
    os.environ.clear()
    os.environ.update(controlled)
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Formal CPU affinity requires the Linux lab environment")
    os.sched_setaffinity(0, context["affinity"])
    import numpy as np
    import jax
    import psutil
    sys.path.insert(0, str(ROOT / "code"))
    from core.cpu_baseline import run_original_cpu, _runtime
    _runtime()
    if jax.config.jax_enable_x64 or any(device.platform != "cpu" for device in jax.devices()):
        raise RuntimeError("Unexpected JAX precision or non-CPU device")
    return SimpleNamespace(np=np, jax=jax, psutil=psutil,
                           build_model=build_model, run_original_cpu=run_original_cpu)


def worker(case_path):
    started = time.perf_counter()
    folder = Path(case_path).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        print("Refusing to overwrite an existing worker result: " + str(folder), file=sys.stderr)
        return 1
    context, case, recorder = {}, {}, None
    try:
        context = read(case_path)
        case = context["case"]
        validate_context(context)
        recorder = ProgressRecorder(folder, case, started, context["disk_floor_gib"])
        save(folder / "progress.json", recorder.value)
        disk_guard(folder, context["disk_floor_gib"])
        verify_sources(context.get("source_sha256", {}))
        runtime = load_runtime(context)
        np, jax = runtime.np, runtime.jax
        import_s = time.perf_counter() - started
        versions = {name: importlib.metadata.version(name)
                    for name in ("jax", "jaxlib", "numpy", "scipy", "numba", "psutil")}
        save(folder / "environment.json", dict(python=sys.version, platform=platform.platform(),
            hostname=platform.node(), affinity=sorted(os.sched_getaffinity(0)), versions=versions,
            memory_available_bytes=runtime.psutil.virtual_memory().available,
            devices=[str(device) for device in jax.devices()],
            environment={key: value for key, value in os.environ.items()
                         if key.startswith(("JAX_", "XLA_", "OMP_", "MKL_", "OPENBLAS_", "NUMBA_", "TF_", "PYFLOW_"))
                         or key in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES", "USE_JIT_FLOW")},
            source_sha256=context.get("source_sha256", {})))
        input_started = time.perf_counter()
        ham = runtime.build_model(case, math.isqrt(case["n"]))
        grid = make_grid(case, np)
        input_identity = freeze_inputs(folder, case, ham, grid, np)
        input_preparation_s = time.perf_counter() - input_started
        disk_guard(folder, context["disk_floor_gib"])
        solve_started = time.perf_counter()
        result = runtime.run_original_cpu(case["n"], ham, grid, case["cutoff"],
            t_val=case["t_val"], h_rtol=case["h_rtol"], h_atol=case["h_atol"],
            o_rtol=case["o_rtol"], o_atol=case["o_atol"], sites=case["sites"],
            progress_callback=recorder, return_operators=False,
            until_converged=case["until_converged"], stop_at_cutoff=case["stop_at_cutoff"],
            extension_step=case["extension_step"], nan_policy=case["nan_policy"],
            diagnostics_policy=case["diagnostics_policy"],
            trajectory_memory_limit_bytes=int(context["memory_limit_bytes"] * .8),
            trajectory_block_points=128)
        # The core synchronizes every endpoint; synchronize its final array tree
        # before stopping this outer timer as an explicit future-proof boundary.
        jax.tree_util.tree_map(lambda value: value.block_until_ready()
                               if hasattr(value, "block_until_ready") else value,
                               result.get("arrays", {}))
        solver_wall_s = time.perf_counter() - solve_started
        validate_completed_result(result, case)
        output_started = time.perf_counter()
        arrays = result.pop("arrays", {})
        used_grid = arrays.pop("dl_list", None)
        arrays.clear()  # No final H2/H4 or O2/O4 export in this protocol.
        result.pop("operators", None)
        if used_grid is not None:
            np.save(folder / "used_flow_grid.npy", used_grid, allow_pickle=False)
            result["used_flow_grid"] = dict(path="used_flow_grid.npy",
                                           sha256=digest(folder / "used_flow_grid.npy"),
                                           points=int(len(used_grid)))
        result["core_status"] = result.get("status")
        result["status"] = result.get("timing_status", "timing_incomplete")
        if result["status"] not in SUCCESS | {"timing_incomplete"}:
            raise ValueError("Unknown core timing status")
        result["estimate"] = estimate_full_stage_sum(result)
        timing = result["timing"]
        stage_sum = float(timing["hamiltonian_s"]) + sum(float(row["total_s"]) for row in timing["sites"])
        timing["stage_sum_s"] = stage_sum
        timing["solver_wall_s"] = solver_wall_s
        result.update(case_id=case["id"], case=case, protocol_id=case.get("protocol_id", PROTOCOL_ID),
            nonformal_validation=bool(case.get("nonformal_validation", False)),
            measurement_source="new_worker_measurement", input_identity=input_identity,
            input_sha256=input_identity["input_sha256"], source_sha256=context.get("source_sha256", {}),
            solver_wall_s=solver_wall_s, stage_sum_s=stage_sum, import_s=import_s,
            input_preparation_s=input_preparation_s, arrays_file=None,
            kernel_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                  (1 if sys.platform == "darwin" else 1024))
        result["execution_identity_sha256"] = hashlib.sha256(json.dumps(dict(
            case=case, input_sha256=input_identity["input_sha256"],
            protocol_id=result["protocol_id"], source_sha256=context.get("source_sha256", {})),
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if result["status"] == "timing_incomplete":
            result.update(error_type="IncompleteTiming", error_code="incomplete_target",
                          error="Returned without completing the timing target")
        result["output_s"] = time.perf_counter() - output_started
        result["worker_wall_s"] = time.perf_counter() - started
        result["finished_at"] = now()
        save(folder / "result.json", result)
        # Include the first result write in the measured output/worker interval.
        # The controller's supervisor wall remains the complete process wall.
        result["output_s"] = time.perf_counter() - output_started
        result["worker_wall_s"] = time.perf_counter() - started
        result["worker_wall_scope"] = "through_first_result_write; supervisor includes final metadata write and exit"
        save(folder / "result.json", result)
        return 0 if result["status"] in SUCCESS else 1
    except Exception as exc:
        status, code = classify_error(exc)
        progress = recorder.value if recorder is not None else {}
        save(folder / "result.json", dict(status=status, timing_status="timing_incomplete",
            case_id=case.get("id"), protocol_id=case.get("protocol_id", PROTOCOL_ID),
            nonformal_validation=bool(case.get("nonformal_validation", False)),
            error_type=type(exc).__name__, error_code=code, error=str(exc),
            traceback=traceback.format_exc(), progress=progress,
            nan_repair=progress.get("nan_repair"), estimate=None,
            finished_at=now(), worker_wall_s=time.perf_counter() - started))
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path, help="Path to controller-authored case.json")
    args = parser.parse_args()
    return worker(args.worker)


if __name__ == "__main__":
    raise SystemExit(main())
