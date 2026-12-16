#!/usr/bin/env python3
"""Execution-mechanism gates; no ED or physical-accuracy acceptance tests.

By default only the timing unit tests run. --real-smoke explicitly adds five
tiny JAX worker processes: four potentials at n=4 and a five-site n=9 case.
These use a short finite grid and a deliberately loose cutoff, and are never
formal measurements. Test deadlines are separate from formal group budgets.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time

from cpu_timing_worker import PROTOCOL_ID, SUCCESS, digest, read, save

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "test_imb/scripts"


def stop_test_tree(child):
    """Bounded cleanup, including supervised descendants with private sessions."""
    try:
        import psutil
        parent = psutil.Process(child.pid)
        processes = parent.children(recursive=True) + [parent]
        for process in reversed(processes):
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(processes, timeout=3)
        for process in alive:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
    except (ImportError, ProcessLookupError):
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except Exception:
        # Do not leave a test worker alive when process inspection races exit.
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait(timeout=10)


def run_gate(name, argv, directory, timeout_s, env):
    started = time.monotonic()
    log = directory / (name + ".log")
    print("START " + name, flush=True)
    timed_out = False
    with log.open("w", encoding="utf-8") as stream:
        child = subprocess.Popen([sys.executable] + argv, cwd=ROOT, env=env,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_test_tree(child)
            code = child.returncode
    content = log.read_text(encoding="utf-8", errors="replace")
    skipped = bool(re.search(r"\bskipped=[1-9][0-9]*", content))
    record = dict(gate=name, exit_code=code, wall_s=time.monotonic() - started,
                  timeout=timed_out, skipped_tests=skipped, log=str(log),
                  passed=code == 0 and not timed_out and not skipped)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    if not record["passed"]:
        print(content[-6000:], flush=True)
    return record


def smoke_cases():
    cases = []
    for disorder, n in [(name, 4) for name in ("linear", "curved", "QPgolden", "random")] + [("random", 9)]:
        case = dict(id=f"VALIDATION_ONLY_{disorder}_n{n}", protocol_id=PROTOCOL_ID,
            nonformal_validation=True, experiment_kind="short_grid_mechanism_smoke",
            n=n, dim=2, dis_type=disorder, d=1., J=1., delta=.1, t_val=.01,
            seed=42 if disorder == "random" else None,
            curvature_ratio=.5 if disorder == "curved" else None,
            x=.5 * n * n / (n - 1) if disorder == "curved" else None,
            phase_row=0., phase_col=0., sites=list(range(4)) if n == 4 else [0, 1],
            physical_cores=1, nan_policy="zero", diagnostics_policy="timing",
            cutoff=2., h_rtol=1e-6, h_atol=1e-6, o_rtol=1e-6, o_atol=1e-6,
            until_converged=False, stop_at_cutoff=False, extension_step=.1,
            return_operators=False, grid=dict(values=[0., .001, .002]))
        cases.append(case)
    return cases


def verify_smoke_result(folder, case):
    import numpy as np
    result = read(folder / "result.json")
    identity = read(folder / "input_identity.json")
    if result.get("status") not in SUCCESS:
        raise ValueError("Smoke worker did not complete its timing target")
    if not result.get("nonformal_validation") or result.get("case_id") != case["id"]:
        raise ValueError("Smoke output lost its nonformal identity")
    if (result.get("sites") != case["sites"] or not result.get("requested_sites_completed")
            or result.get("steps_evolved") != 2):
        raise ValueError("Smoke did not exercise the short H flow and all requested sites")
    expected_calls = 2 * len(case["sites"])
    calls = result.get("ode_calls", {})
    if (calls.get("hamiltonian") != 2 or calls.get("operator_forward") != expected_calls
            or calls.get("operator_backward") != expected_calls):
        raise ValueError("Smoke did not perform each forward and backward interval")
    if identity["archive"]["sha256"] != digest(folder / "inputs.npz"):
        raise ValueError("Frozen input archive hash mismatch")
    if result.get("input_sha256") != identity.get("input_sha256"):
        raise ValueError("Result does not identify its actual frozen inputs")
    actual_identity = {}
    with np.load(folder / "inputs.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"onsite", "H2", "H4", "initial_state", "sites", "dl_list"}:
            raise ValueError("Frozen input archive is missing actual model inputs")
        for name in archive.files:
            array = np.ascontiguousarray(archive[name])
            actual_identity[name] = dict(shape=list(array.shape), dtype=array.dtype.str,
                sha256=hashlib.sha256(memoryview(array).cast("B")).hexdigest())
        if archive["sites"].tolist() != case["sites"]:
            raise ValueError("Frozen actual sites do not match requested scope")
    if actual_identity != identity["arrays"]:
        raise ValueError("Actual input arrays differ from recorded identities")
    actual_hash = hashlib.sha256(json.dumps(actual_identity, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    if actual_hash != identity["input_sha256"]:
        raise ValueError("Combined actual input hash differs from recorded identity")
    if any((folder / name).exists() for name in ("operators.npz", "final_arrays.npz")):
        raise ValueError("Timing worker unexpectedly exported large final arrays")
    if result.get("reference") is not None:
        raise ValueError("Timing worker unexpectedly produced physical-reference validation")
    if result.get("solver_wall_s", -1) < result.get("stage_sum_s", 0):
        raise ValueError("Stage sum exceeds enclosing measured solver wall")
    if result.get("worker_wall_s", -1) < result.get("solver_wall_s", 0):
        raise ValueError("Worker wall cannot be shorter than solver wall")
    if case["n"] == 4 and result.get("estimate") is not None:
        raise ValueError("n4 must use actual complete-site time")
    if result.get("numerical_modified") and result.get("estimate") is not None:
        raise ValueError("A repaired trajectory must not estimate original-algorithm time")
    return dict(case_id=case["id"], status=result["status"], n=case["n"],
                sites=case["sites"], input_sha256=result["input_sha256"],
                solver_wall_s=result["solver_wall_s"], nonformal_validation=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--real-smoke", action="store_true",
                        help="Execute only the five explicitly nonformal short-grid cases")
    parser.add_argument("--unit-timeout-s", type=float, default=300.)
    parser.add_argument("--smoke-timeout-s", type=float, default=180.)
    args = parser.parse_args()
    if not 0 < args.unit_timeout_s < float("inf") or not 0 < args.smoke_timeout_s < float("inf"):
        parser.error("Test timeouts must be finite and positive")
    run = args.run_dir.resolve()
    output = run / "validation"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "validation.json").exists():
        parser.error("Use a fresh run directory; validation evidence is not overwritten")
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        env[key] = "1"
    env.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false", CUDA_VISIBLE_DEVICES="",
               USE_JIT_FLOW="0", PYTHONUNBUFFERED="1")
    save(output / "environment.json", dict(python=sys.version, platform=platform.platform(),
        hostname=platform.node(), allowed_affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity") else None,
        checked_at=datetime.now(timezone.utc).isoformat(), nonformal_validation=True))
    gates, smoke = [], []

    def report():
        passed = bool(gates) and all(gate["passed"] for gate in gates)
        value = dict(passed=passed, ready_for_formal_run=passed and args.real_smoke and len(smoke) == 5,
            validation_scope="execution_mechanisms_only_no_ED_or_physical_accuracy",
            nonformal_validation=True, formal_numeric_experiments_started=False,
            real_smoke_requested=args.real_smoke, gates=gates, smoke=smoke)
        save(output / "validation.json", value)
        return value

    gates.append(run_gate("timing_unit", ["-m", "unittest", "discover", "-s", str(SCRIPTS),
        "-p", "test_cpu_timing_*.py", "-v"], output, args.unit_timeout_s, env))
    report()
    if not gates[-1]["passed"]:
        return 1
    if args.real_smoke:
        import psutil
        from run_cpu_baseline import physical_affinity
        affinity = physical_affinity(1)
        memory_limit = min(int(psutil.virtual_memory().available * .5), 8 * 2**30)
        cases = smoke_cases()
        save(output / "smoke_manifest.json", dict(nonformal_validation=True, cases=cases,
            reason="Short fixed grid and loose cutoff exercise execution only; never formal performance evidence"))
        for case in cases:
            folder = run / "smoke" / case["id"]
            folder.mkdir(parents=True, exist_ok=True)
            case_path = folder / "case.json"
            save(case_path, dict(case=case, output=str(run), affinity=affinity,
                memory_limit_bytes=memory_limit, disk_floor_gib=.25, source_sha256={}))
            gate = run_gate(case["id"], [str(SCRIPTS / "cpu_timing_worker.py"), "--worker", str(case_path)],
                            output, args.smoke_timeout_s, env)
            gates.append(gate)
            if gate["passed"]:
                try:
                    smoke.append(verify_smoke_result(folder, case))
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    gate.update(passed=False, validation_error=type(exc).__name__ + ": " + str(exc))
                    print(json.dumps(gate, ensure_ascii=False), flush=True)
            report()
            if not gate["passed"]:
                return 1
    print(json.dumps(report(), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
