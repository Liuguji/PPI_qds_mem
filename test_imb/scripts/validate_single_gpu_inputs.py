#!/usr/bin/env python3
"""Single-GPU input identity and short-flow mechanism gate.

This validates L=1..7 inputs, but integrates only n=1,4,9 on [0,.01,.03].
It is not a precision certification of a converged full flow or a benchmark.
The pipeline retains its default compression, asynchronous transfer, prefetch,
and adaptive policies; every operator site stays in one single-GPU invocation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
MODEL = dict(dim=2, dis_type="linear", d=1.0, J=1.0, delta=0.1, seed=42)
SHORT_GRID = [0.0, 0.01, 0.03]


def configure_environment():
    # Set before importing NumPy, Torch, SciPy, JAX, or any project modules.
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


def save_report(folder, report):
    destination = folder / "report.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(destination)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def array_identity(np, value):
    value = np.ascontiguousarray(value)
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest(),
                hash_scope="C-order raw array bytes; shape/dtype recorded separately")


def require_identical(np, actual, expected, label):
    require(actual.dtype == expected.dtype, f"{label}: dtype differs")
    np.testing.assert_array_equal(actual, expected, err_msg=label)
    require(np.ascontiguousarray(actual).tobytes(order="C")
            == np.ascontiguousarray(expected).tobytes(order="C"),
            f"{label}: C-order bytes differ")


def check_inputs(np, torch, flow, build_gpu_hamiltonian, build_model, output,
                 cpu_results, report, model, build_gpu_model_parameters):
    grid = np.concatenate(([0.0], np.logspace(-3.0, 3.0, 9999)))
    device = torch.device("cuda:0")
    for length in range(1, 8):
        n = length ** 2
        folder = output / f"L{length}_n{n}"
        folder.mkdir(parents=True, exist_ok=True)
        record = dict(L=length, n=n, status="running", cpu_inputs=[])
        report["inputs"].append(record)
        report["active"] = dict(stage="input_identity", L=length)
        save_report(output, report)
        cpu = build_model(model, length)
        gpu_model = build_gpu_model_parameters(np, n, model)
        h2, h4, metadata = build_gpu_hamiltonian(n, gpu_model, device)
        gpu2, gpu4 = h2.cpu().numpy(), h4.cpu().numpy()
        require_identical(np, gpu2, cpu.H2_spinless, "GPU builder H2 vs CPU builder")
        require_identical(np, gpu4, cpu.H4_spinless, "GPU builder H4 vs CPU builder")
        # Exercise the initializer actually called by the GPU flow, not a copy.
        initial = flow._init_flow_imb_memory_gpu_state(
            n, gpu_model, grid, len(grid), 1e-3, 10.0, device)
        actual = dict(H2=initial["H2"].cpu().numpy(),
                      H4=initial["H4"].cpu().numpy(), dl_list=initial["grid"])
        require_identical(np, actual["H2"], cpu.H2_spinless, "pipeline initial H2")
        require_identical(np, actual["H4"], cpu.H4_spinless, "pipeline initial H4")
        require_identical(np, actual["dl_list"], grid, "pipeline initial grid")
        np.savez(folder / "inputs.npz", **actual)
        record.update(arrays={key: array_identity(np, value) for key, value in actual.items()},
                      inputs_file=str(folder / "inputs.npz"), builder_metadata=metadata,
                      initializer_metadata=initial["metadata"])
        matches = sorted(cpu_results.glob(f"L{length}_n{n}/run*/inputs.npz"))
        for old_path in matches:
            comparison = dict(path=str(old_path), status="running")
            record["cpu_inputs"].append(comparison)
            save_report(output, report)
            with np.load(old_path, allow_pickle=False) as old:
                for key, value in actual.items():
                    require_identical(np, value, old[key], f"{old_path}: {key}")
                comparison["arrays"] = {
                    key: array_identity(np, old[key]) for key in actual}
            comparison["status"] = "passed"
        record.update(status="passed", cpu_input_files_compared=len(matches),
                      cpu_comparison_status="passed" if matches else "no_existing_file")
        save_report(output, report)
        print(f"Input identity passed: L={length}, n={n}, CPU files={len(matches)}", flush=True)
        del initial, h2, h4, gpu2, gpu4, actual, cpu


def check_mechanisms(np, torch, flow, build_model, scipy_reference, output, report,
                     model, build_gpu_model_parameters):
    grid = np.asarray(SHORT_GRID, dtype=np.float64)
    for length in (1, 2, 3):
        n = length ** 2
        cpu = build_model(model, length)
        gpu_model = build_gpu_model_parameters(np, n, model)
        for physical_time in (0.0, 10.0):
            record = dict(L=length, n=n, t_val=physical_time, status="running",
                          grid=SHORT_GRID, cutoff=1e-12, require_converged=False)
            report["mechanisms"].append(record)
            report["active"] = dict(stage="short_flow_mechanism", L=length, t_val=physical_time)
            save_report(output, report)
            # Deliberately omit operator_batch_size and _operator_site_range.
            # The optimized production defaults are not replaced by dense/sync policies.
            out = flow.flow_imb_memory_pipeline(
                n=n, hamiltonian=gpu_model, dl_list=grid, qmax=len(grid),
                cutoff=1e-12, t_val=physical_time, gpu_ids=(0,),
                solver="dopri5", rtol=1e-6, atol=1e-6,
                check_operator_finite=True, check_backward_h=False,
                retry_joint_on_failure=False, diagnostics=True, return_operators=True)
            torch.cuda.synchronize(0)
            operators = out["operators"]
            physical_arrays = dict(H0_diag=np.asarray(out["H0_diag"]),
                                   Hint=np.asarray(out["Hint"]),
                                   Density=np.asarray(out["Density"]),
                                   **{key: np.asarray(value) for key, value in operators.items()})
            artifact = output / f"L{length}_n{n}" / f"gate_t{physical_time:g}.npz"
            np.savez(artifact, **physical_arrays, dl_list=out["dl_list"])
            finite = {key: bool(np.isfinite(value).all())
                      for key, value in physical_arrays.items()}
            imbalance_finite = bool(np.isfinite(out["Imbalance"]))
            record.update(arrays_file=str(artifact), finite=finite,
                          imbalance_finite=imbalance_finite,
                          imbalance=float(out["Imbalance"]) if imbalance_finite else None,
                          converged=bool(out["converged"]),
                          steps_evolved=int(out["steps_evolved"]),
                          ode_error_control=out["ode_error_control"],
                          ode_error_control_retry=out["ode_error_control_retry"],
                          forward_batch_sizes=out["forward_batch_sizes"],
                          reverse_batch_sizes=out["reverse_batch_sizes"],
                          site_ids=out["reverse_batch_site_ids"],
                          rtol=float(out["rtol"]), atol=float(out["atol"]),
                          effective_optimizations={key: out[key] for key in (
                              "checkpoint_compression", "compression_device", "async_checkpoint_d2h",
                              "prefetch", "adaptive_scheduling", "adaptive_checkpoint")})
            save_report(output, report)
            require(all(finite.values()) and imbalance_finite, "Nonfinite physical output")
            require(out["gpu_ids"] == [0] and out["forward_gpu_ids"] == [0]
                    and out["reverse_operator_gpu_ids"] == [0], "Expected only CUDA 0")
            require(out["forward_batch_sizes"] == [n]
                    and out["reverse_batch_sizes"] == [n], "All sites must share one GPU batch")
            require("operator_batch_count" not in out, "Unexpected repeated operator-batch flow")
            site_ids = np.concatenate([np.asarray(ids, dtype=np.int64)
                                       for ids in out["reverse_batch_site_ids"]])
            np.testing.assert_array_equal(np.sort(site_ids), np.arange(n))
            for key in ("forward2", "backward2"):
                require(operators[key].shape == (n, n, n), f"{key} omitted operator sites")
            for key in ("forward4", "backward4"):
                require(operators[key].shape == (n,) * 5, f"{key} omitted operator sites")
            require(out["checkpoint_compression"] == "auto", "Compression default changed")
            for key in ("async_checkpoint_d2h", "prefetch", "adaptive_scheduling", "adaptive_checkpoint"):
                require(out[key] is True, f"Optimization disabled: {key}")
            if physical_time == 0.0:
                expected2 = np.zeros((n, n, n), dtype=np.float32)
                expected2[np.arange(n), np.arange(n), np.arange(n)] = 1.0
                expected_density = (np.arange(n) % 2 == 0).astype(np.float32)
                expected_imbalance = 2.0 * ((n + 1) // 2) / n
                errors = dict(
                    quadratic=float(np.max(np.abs(operators["backward2"] - expected2))),
                    quartic=float(np.max(np.abs(operators["backward4"]))),
                    density=float(np.max(np.abs(out["Density"] - expected_density))),
                    imbalance=abs(float(out["Imbalance"]) - expected_imbalance),
                    diagnostic=float(out["diagnostics"]["operator_roundtrip_max_abs"]),
                )
                record.update(t0_errors=errors, t0_max_abs_tolerance=1e-4,
                              expected_imbalance=expected_imbalance)
                save_report(output, report)
                require(all(np.isfinite(value) and value <= 1e-4 for value in errors.values()),
                        f"t=0 roundtrip exceeds 1e-4: {errors}")
            elif n == 4:
                reference = scipy_reference(cpu, grid, physical_time)
                errors = {key: float(np.max(np.abs(physical_arrays[key] - expected)))
                          for key, expected in reference.items()}
                record.update(scipy_reference_max_abs_errors=errors,
                              scipy_reference_tolerance=dict(rtol=5e-5, atol=3e-5))
                save_report(output, report)
                for key, expected in reference.items():
                    np.testing.assert_allclose(physical_arrays[key], expected,
                                               rtol=5e-5, atol=3e-5, err_msg=key)
            record["status"] = "passed"
            save_report(output, report)
            print(f"Short mechanism gate passed: L={length}, n={n}, t={physical_time:g}", flush=True)
            del out, operators, physical_arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-results", type=Path,
                        default=Path("results/cpu_baseline").resolve())
    parser.add_argument("--config", type=Path,
                        help="same GPU sweep config as the formal run; omitted keeps the linear gate")
    args = parser.parse_args(argv)
    model = dict(MODEL)
    if args.config is not None:
        from run_single_gpu_sweep import load_config
        config = load_config(args.config)
        model = {key: config[key] for key in MODEL}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.json").exists():
        parser.error("refusing to overwrite an existing validation report")
    report = dict(status="running", started_at=now(), model=model,
                  config_file=str(args.config.resolve()) if args.config else None,
                  scope="input identity L1..7 and short-flow mechanisms n1/n4/n9 only",
                  full_flow_precision_certified=False, gpu_ids=[0], operator_batch_size=None,
                  cpu_threads=1, cpu_results=str(args.cpu_results),
                  formal_input_grid=dict(points=10000, initial_zero=True, log10_min=-3, log10_max=3),
                  require_converged=False, inputs=[], mechanisms=[])
    save_report(output, report)
    try:
        configure_environment()
        sys.path.insert(0, str(ROOT / "code"))
        sys.path.insert(0, str(ROOT / "test_memory_pipeline/scripts"))
        import numpy as np
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(torch.cuda.is_available(), "CUDA 0 is required")
        require(torch.cuda.device_count() == 1, "Only CUDA_VISIBLE_DEVICES=0 may be visible")
        torch.cuda.set_device(0)
        flow = importlib.import_module("core.diag_routines.spinless_fermion copy")
        from core.memory_pipeline_devices import build_gpu_hamiltonian
        from run_cpu_baseline import build_model
        from profile_converged_run import build_gpu_model_parameters
        from smoke_test import scipy_reference
        # Legacy optional imports can overwrite thread environment variables.
        configure_environment()
        torch.set_num_threads(1)
        report["device_name"] = torch.cuda.get_device_name(0)
        report["versions"] = dict(numpy=np.__version__, torch=torch.__version__)
        report["finite_scope"] = "Hamiltonian, density, imbalance and complete operators; log l-bit statistics excluded"
        save_report(output, report)
        check_inputs(np, torch, flow, build_gpu_hamiltonian, build_model, output,
                     args.cpu_results, report, model, build_gpu_model_parameters)
        check_mechanisms(np, torch, flow, build_model, scipy_reference, output,
                         report, model, build_gpu_model_parameters)
        report.update(status="passed", successful=True, finished_at=now(), active=None)
        save_report(output, report)
        print(json.dumps(dict(status="passed", report=str(output / "report.json"))), flush=True)
        return 0
    except Exception:
        error = traceback.format_exc()
        report.update(status="failed", successful=False, finished_at=now(), error=error)
        for record in report["inputs"] + report["mechanisms"]:
            if record["status"] == "running":
                record["status"] = "failed"
        (output / "error.log").write_text(error, encoding="utf-8")
        save_report(output, report)
        print(error, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
