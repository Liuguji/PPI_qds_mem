#!/usr/bin/env python3
"""Validate the single-GPU reproduction of the original fixed-left-H CPU flow.

This deliberately integrates only n=1 and n=4 on [0, .01, .03].  Passing
establishes short-flow agreement and isolated physical-time formula agreement;
it does not certify numerical accuracy of a converged 10,000-point full flow.
Each invocation requires a new output directory and retains failures as JSON.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
GRID = [0.0, 0.01, 0.03]
MODEL = dict(dim=2, d=1.0, J=1.0, delta=0.1, seed=42)
COMPARISON_TOLERANCE = dict(atol=1e-4, rtol=1e-4)
PHYSICAL_TOLERANCE = dict(atol=2e-6, rtol=2e-6)


def configure_environment():
    """Choose the same float32 CPU reference while allowing only CUDA 0."""
    for key in list(os.environ):
        if key.startswith("PYFLOW_"):
            del os.environ[key]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "0", "JAX_PLATFORMS": "cpu",
        "JAX_PLATFORM_NAME": "cpu", "JAX_ENABLE_X64": "false",
        "PYFLOW_FLOAT32": "1", "USE_JIT_FLOW": "0",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=1",
        "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE",
    })


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def save_report(output, report):
    def safe(value):
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {key: safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(item) for item in value]
        return value

    temporary = output / "report.json.tmp"
    temporary.write_text(json.dumps(safe(report), indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(output / "report.json")


def comparison(np, actual, expected, tolerance):
    """Record whole-array errors, including complex components, before asserting."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    same_shape = actual.shape == expected.shape
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    record = dict(actual_shape=list(actual.shape), expected_shape=list(expected.shape),
                  actual_dtype=str(actual.dtype), expected_dtype=str(expected.dtype),
                  same_shape=same_shape, finite=finite, tolerance=tolerance)
    if same_shape and finite:
        error = np.abs(actual.astype(np.complex128) - expected.astype(np.complex128))
        record.update(max_abs=float(np.max(error)),
                      rms=float(np.sqrt(np.mean(error ** 2))),
                      reference_max_abs=float(np.max(np.abs(expected))),
                      passed=bool(np.allclose(actual, expected, **tolerance)))
    else:
        record.update(max_abs=None, rms=None, reference_max_abs=None, passed=False)
    return record


def check_norm(np, torch, norm, output, report):
    record = dict(kind="flat_error_norm", status="running")
    report["norm_checks"].append(record)
    report["active"] = dict(stage="flat_error_norm")
    save_report(output, report)
    # Unequal block sizes distinguish flattened RMS from max-of-blocks RMS.
    real = (torch.tensor([3.0], device="cuda:0"),
            torch.zeros(15, device="cuda:0"))
    complex_state = (
        torch.tensor([3.0 + 4.0j], dtype=torch.complex64, device="cuda:0"),
        torch.zeros(24, dtype=torch.complex64, device="cuda:0"),
    )
    expected_real, expected_complex = 0.75, 1.0
    actual_real = float(norm(real).detach().cpu())
    actual_complex = float(norm(complex_state).detach().cpu())
    record.update(real_norm=actual_real, real_expected=expected_real,
                  complex_norm=actual_complex, complex_expected=expected_complex,
                  complex_counting="one complex tensor element contributes abs(z)**2",
                  tolerance=1e-7)
    save_report(output, report)
    require(np.isfinite([actual_real, actual_complex]).all(), "Nonfinite flat RMS norm")
    require(abs(actual_real - expected_real) <= 1e-7, "RMS must weight real blocks by element count")
    require(abs(actual_complex - expected_complex) <= 1e-7,
            "Complex RMS must use abs(z)^2 with complex-element counting")
    record["status"] = "passed"
    save_report(output, report)


def check_physical_time(np, torch, gpu_helper, dyn_exact, output, report):
    """Use the independent original CPU formula, including removable limits."""
    n = 3
    rng = np.random.RandomState(731)
    o2 = (rng.uniform(-0.4, 0.4, (n, n))
          + 1j * rng.uniform(-0.4, 0.4, (n, n))).astype(np.complex64)
    o4 = (rng.uniform(-0.1, 0.1, (n,) * 4)
          + 1j * rng.uniform(-0.1, 0.1, (n,) * 4)).astype(np.complex64)
    h4 = rng.uniform(-0.2, 0.2, (n,) * 4).astype(np.float32)
    cases = dict(zero_frequency=[0.0, 0.0, 0.0],
                 near_degenerate=[0.0, 1e-7, 2e-7],
                 generic=[-0.3, 0.8, 1.9])
    for name, energies in cases.items():
        h2 = np.diag(energies).astype(np.float32)
        h_flat = np.concatenate((h2.ravel(), h4.ravel())).astype(np.complex64)
        num = np.concatenate((o2.ravel(), o4.ravel())).astype(np.complex64)
        for physical_time in (0.0, 10.0):
            record = dict(kind=name, n=n, t_val=physical_time, status="running")
            report["physical_time_checks"].append(record)
            report["active"] = dict(stage="physical_time", case=name, t_val=physical_time)
            save_report(output, report)
            expected = dyn_exact(n, num, h_flat, np.asarray([0.0, physical_time]))[-1]
            expected2 = expected[:n * n].reshape(n, n)
            expected4 = expected[n * n:].reshape((n,) * 4)
            with torch.no_grad():
                actual2, actual4 = gpu_helper(
                    torch.as_tensor(o2, device="cuda:0"),
                    torch.as_tensor(o4, device="cuda:0"),
                    torch.as_tensor(h2, device="cuda:0"),
                    torch.as_tensor(h4, device="cuda:0"), physical_time)
            torch.cuda.synchronize(0)
            actual2 = actual2.detach().cpu().numpy()
            actual4 = actual4.detach().cpu().numpy()
            checks = dict(quadratic=comparison(np, actual2, expected2, PHYSICAL_TOLERANCE),
                          quartic=comparison(np, actual4, expected4, PHYSICAL_TOLERANCE))
            record["comparisons"] = checks
            if name == "zero_frequency" and physical_time:
                # Both source branches are nonzero in this independent fixture.
                for branch, index, coefficient in (
                    ("k_equals_q", (0, 1, 2, 2),
                     (h4[0, 0, 2, 2] - h4[1, 1, 2, 2]) * o2[0, 1]),
                    ("i_equals_j", (2, 2, 0, 1),
                     (h4[0, 0, 2, 2] - h4[1, 1, 2, 2]) * o2[0, 1]),
                ):
                    limit = o4[index] + coefficient * physical_time / 2.0
                    checks[branch + "_explicit_limit"] = comparison(
                        np, actual4[index], limit, PHYSICAL_TOLERANCE)
                    require(abs(coefficient) > 1e-5, "Degenerate source fixture is ineffective")
            save_report(output, report)
            require(all(item["passed"] for item in checks.values()),
                    f"Physical-time mismatch: {name}, t={physical_time}: {checks}")
            record["status"] = "passed"
            save_report(output, report)
            print(f"Physical-time gate passed: {name}, t={physical_time:g}", flush=True)


def check_short_flows(np, torch, run_original_cpu, run_fixed_h_torch,
                      build_model, output, report):
    grid = np.asarray(GRID, dtype=np.float64)
    for dis_type in ("random", "linear"):
        model = dict(MODEL, dis_type=dis_type)
        for length in (1, 2):
            n = length * length
            ham = build_model(model, length)
            for physical_time in (0.0, 10.0):
                record = dict(dis_type=dis_type, L=length, n=n, t_val=physical_time,
                              status="running", grid=GRID, cutoff=0.0,
                              tolerances=dict(rtol=1e-6, atol=1e-6))
                report["short_flow_checks"].append(record)
                report["active"] = dict(stage="short_flow", dis_type=dis_type,
                                        n=n, t_val=physical_time)
                save_report(output, report)
                started = time.perf_counter()
                cpu = run_original_cpu(
                    n, ham, grid, 0.0, t_val=physical_time,
                    h_rtol=1e-6, h_atol=1e-6, o_rtol=1e-6, o_atol=1e-6,
                    return_operators=True)
                record["cpu_elapsed_s"] = time.perf_counter() - started
                started = time.perf_counter()
                gpu = run_fixed_h_torch(
                    n, ham, grid, 0.0, t_val=physical_time,
                    rtol=1e-6, atol=1e-6, device="cuda:0", return_operators=True)
                torch.cuda.synchronize(0)
                record["gpu_elapsed_s"] = time.perf_counter() - started
                checks = {}
                artifact = {}
                for key in ("H0_diag", "Hint_diag", "dl_list"):
                    checks[key] = comparison(np, gpu["arrays"][key], cpu["arrays"][key],
                                             COMPARISON_TOLERANCE)
                    artifact["cpu_" + key] = cpu["arrays"][key]
                    artifact["gpu_" + key] = gpu["arrays"][key]
                for key in ("forward2", "forward4", "backward2", "backward4"):
                    checks[key] = comparison(np, gpu["operators"][key], cpu["operators"][key],
                                             COMPARISON_TOLERANCE)
                    artifact["cpu_" + key] = cpu["operators"][key]
                    artifact["gpu_" + key] = gpu["operators"][key]
                for key in ("density", "imbalance"):
                    checks[key] = comparison(np, gpu[key], cpu[key], COMPARISON_TOLERANCE)
                    artifact["cpu_" + key] = np.asarray(cpu[key])
                    artifact["gpu_" + key] = np.asarray(gpu[key])
                filename = f"{dis_type}_n{n}_t{physical_time:g}.npz"
                np.savez_compressed(output / filename, **artifact)
                steps = int(cpu["steps_evolved"])
                expected_calls = dict(hamiltonian=steps, operator_forward=n * steps,
                                      operator_backward=n * steps)
                record.update(comparisons=checks, arrays_file=str(output / filename),
                              cpu_ode_calls=cpu["ode_calls"], gpu_ode_calls=gpu["ode_calls"],
                              expected_ode_calls=expected_calls, cpu_steps=steps,
                              gpu_steps=int(gpu["steps_evolved"]),
                              cpu_numerical=cpu["numerical"], gpu_numerical=gpu["numerical"],
                              gpu_ode_error_control=gpu.get(
                                  "ode_error_control", gpu["numerical"].get("ode_error_control")),
                              cpu_imbalance=float(cpu["imbalance"]),
                              gpu_imbalance=float(gpu["imbalance"]))
                save_report(output, report)
                require(all(item["passed"] for item in checks.values()),
                        f"Whole-array CPU/GPU disagreement: {dis_type}, n={n}, t={physical_time}: {checks}")
                require(gpu["steps_evolved"] == steps, "CPU/GPU H steps differ")
                require(cpu["ode_calls"] == gpu["ode_calls"] == expected_calls,
                        "Fixed-H solver calls must be H steps and site_count * steps for operators")
                for label, result in (("CPU", cpu), ("GPU", gpu)):
                    require(result["all_sites_computed"] and result["sites"] == list(range(n)),
                            f"{label} must compute every site exactly once")
                    require(result["numerical"]["operator_h_mode"] == "fixed_left_endpoint",
                            f"{label} operator intervals must freeze the left H endpoint")
                    require(np.asarray(result["operators"]["backward2"]).dtype == np.complex64
                            and np.asarray(result["operators"]["backward4"]).dtype == np.complex64,
                            f"{label} backward operators must retain complex64")
                    require(np.asarray(result["operators"]["forward2"]).dtype == np.float32
                            and np.asarray(result["operators"]["forward4"]).dtype == np.float32,
                            f"{label} forward operators must use float32")
                    require(np.asarray(result["arrays"]["H0_diag"]).dtype == np.float32
                            and np.asarray(result["arrays"]["Hint_diag"]).dtype == np.float32,
                            f"{label} Hamiltonian must use float32")
                require(gpu["numerical"]["error_norm"] == "flat_elementwise_rms",
                        "GPU error norm must match JAX flattened-state element RMS")
                require(gpu.get("ode_error_control", gpu["numerical"].get("ode_error_control"))
                        == "all_state_elements", "Unexpected GPU error-control mode")
                record["status"] = "passed"
                save_report(output, report)
                print(f"Fixed-H CPU/GPU gate passed: {dis_type}, n={n}, t={physical_time:g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must name a new directory; refusing to overwrite validation artifacts")
    output.mkdir(parents=True)
    report = dict(status="running", successful=False, started_at=now(),
                  scope="n1/n4 random+linear short-flow CPU/GPU whole-array equivalence and isolated physical-time formulas",
                  full_flow_precision_certified=False, cpu_threads=1, gpu_ids=[0],
                  comparison_tolerance=COMPARISON_TOLERANCE,
                  physical_time_tolerance=PHYSICAL_TOLERANCE, model=MODEL,
                  norm_checks=[], physical_time_checks=[], short_flow_checks=[])
    save_report(output, report)
    started = time.perf_counter()
    try:
        configure_environment()
        sys.path.insert(0, str(ROOT / "code"))
        import numpy as np
        import torch
        import jax
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        require(torch.cuda.is_available(), "CUDA 0 is required for the GPU validation gate")
        require(torch.cuda.device_count() == 1, "Only CUDA_VISIBLE_DEVICES=0 may be visible")
        require(not jax.config.jax_enable_x64, "CPU reference requires JAX float32")
        require(all(device.platform == "cpu" for device in jax.devices()), "JAX must remain on CPU")
        torch.cuda.set_device(0)
        from core.cpu_baseline import _runtime, run_original_cpu
        from core.dynamics_exact import dyn_exact
        from core.fixed_h_torch import run_fixed_h_torch, _flat_rms_norm, _physical_time_torch
        from run_cpu_baseline import build_model
        _runtime()
        configure_environment()
        torch.set_num_threads(1)
        report.update(device_name=torch.cuda.get_device_name(0),
                      versions={name: importlib.metadata.version(name)
                                for name in ("numpy", "torch", "torchdiffeq", "jax", "scipy")},
                      jax_devices=[str(device) for device in jax.devices()],
                      torch_tf32=False,
                      environment={key: os.environ.get(key) for key in (
                          "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                          "NUMBA_NUM_THREADS", "JAX_PLATFORMS", "JAX_ENABLE_X64",
                          "CUDA_VISIBLE_DEVICES", "USE_JIT_FLOW", "PYFLOW_FLOAT32")})
        save_report(output, report)
        check_norm(np, torch, _flat_rms_norm, output, report)
        check_physical_time(np, torch, _physical_time_torch, dyn_exact, output, report)
        check_short_flows(np, torch, run_original_cpu, run_fixed_h_torch,
                          build_model, output, report)
        report.update(status="passed", successful=True, active=None,
                      finished_at=now(), elapsed_s=time.perf_counter() - started)
        save_report(output, report)
        print(json.dumps(dict(status="passed", report=str(output / "report.json"))), flush=True)
        return 0
    except Exception:
        error = traceback.format_exc()
        for key in ("norm_checks", "physical_time_checks", "short_flow_checks"):
            for record in report[key]:
                if record["status"] == "running":
                    record["status"] = "failed"
        report.update(status="failed", successful=False, error=error,
                      finished_at=now(), elapsed_s=time.perf_counter() - started)
        (output / "error.log").write_text(error, encoding="utf-8")
        save_report(output, report)
        print(error, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
