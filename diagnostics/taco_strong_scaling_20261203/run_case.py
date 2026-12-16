"""Run one fresh-process, full-grid strong-scaling case, after a short warmup."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(os.environ["PPI_SCALING_PROJECT"]).resolve()
sys.path.insert(0, str(PROJECT))
from flow_imb_optimized import OptimizationOptions, flow_imb_memory_pipeline


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--gpus", type=int, choices=[1, 2, 4], required=True)
    parser.add_argument("--grid", type=int, default=10000)
    parser.add_argument("--probe-intervals", type=int, help="Timing probe on the initial production intervals")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.device_count() == args.gpus, torch.cuda.device_count()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    hamiltonian = dict(dim=2, dis_type="linear", d=1.0, J=1.0, delta=0.1, seed=42)
    settings = dict(
        cutoff=1e-3, t_val=10.0, gpu_ids=list(range(args.gpus)), rtol=1e-6, atol=1e-6,
        ode_error_control="hamiltonian", check_operator_finite=True, check_backward_h=False,
        prefetch=True, async_checkpoint_d2h=True, diagnostics=True, return_operators=False,
        solver="dopri5", flow_lmin=1e-3, flow_lmax=1000., flow_grid_size=args.grid,
        checkpoint_compression="auto", compression_coo_encoding="sliced",
        compression_phase_aware=True, ckpt_step=40, segment_slots=1, max_segment_slots=1,
        adaptive_scheduling=False, adaptive_checkpoint=False, h_recompute_policy="current",
        retry_joint_on_failure=False,
    )
    if args.n % args.gpus:
        count, remainder = divmod(args.n, args.gpus)
        settings["operator_counts"] = [count] * (args.gpus - remainder) + [count + 1] * remainder
    if args.probe_intervals is not None:
        if not 1 <= args.probe_intervals < args.grid:
            raise ValueError("timing probe must be shorter than the full grid")
        settings["qmax"] = args.probe_intervals + 1
    model_files = sorted((PROJECT / "flow_imb_optimized").rglob("*.py"))
    metadata = dict(n=args.n, gpus=args.gpus, hamiltonian=hamiltonian, settings=settings,
                    visible_uuids=os.environ["CUDA_VISIBLE_DEVICES"], hardware=subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader"],text=True).strip().splitlines(),
                    sources={str(p.relative_to(PROJECT)): digest(p) for p in model_files},
                    runner_sha256=digest(Path(__file__)), torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    python=platform.python_version(), tf32=False, cpu_threads=torch.get_num_threads(),
                    allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"))
    write_json(args.output / "config.json", metadata)
    warm_settings = dict(settings, qmax=None, dl_list=np.array([0., 0.0005, 0.001, 0.0015, 0.002]), ckpt_step=2)
    flow_imb_memory_pipeline(args.n, hamiltonian, optimizations=OptimizationOptions(), **warm_settings)
    for gpu in range(args.gpus):
        torch.cuda.synchronize(gpu)
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(gpu)
    started = time.perf_counter()
    def progress(event):
        phase = event["phase"]
        step = event.get("step", 0)
        segment = event.get("completed_segments", 0)
        if (phase == "forward" and step % 400) or (phase == "reverse" and segment % 10):
            return
        print(json.dumps({k:v for k,v in event.items() if k in
                         ("phase","step","completed_segments","total_segments","elapsed_s")}), flush=True)

    result = flow_imb_memory_pipeline(args.n, hamiltonian, optimizations=OptimizationOptions(),
                                      progress_callback=progress, **settings)
    for gpu in range(args.gpus):
        torch.cuda.synchronize(gpu)
    wall = time.perf_counter() - started
    metrics = {k:result[k] for k in (
        "timing","steps_evolved","flow_time_reached","converged","flow_termination_reason","H2_offdiag_max",
        "H4_offdiag_max","checkpoint_count","checkpoint_cpu_bytes","checkpoint_formats",
        "forward_batch_sizes","forward_sampling_owner","reverse_h_policy","nfe","ode_solves","transfers")}
    for key in ("H2_offdiag_max","H4_offdiag_max","flow_time_reached"):
        metrics[key] = float(metrics[key])
    metrics["peak_allocated_bytes"] = [torch.cuda.max_memory_allocated(i) for i in range(args.gpus)]
    metrics["peak_reserved_bytes"] = [torch.cuda.max_memory_reserved(i) for i in range(args.gpus)]
    metrics["wall_s"] = wall
    metrics["imbalance"] = float(result["Imbalance"])
    metrics["density"] = np.asarray(result["Density"]).tolist()
    arrays = {key:np.asarray(result[key]) for key in
              ("Density","Imbalance","H0_diag","Hint","LIOM Interactions","dl_list")}
    arrays["operator_site_ids"] = np.concatenate(result["operator_site_ids"]).astype(np.int64)
    assert np.array_equal(arrays["operator_site_ids"], np.arange(args.n))
    assert result["forward_sampling_owner"] == 0
    metrics["outputs_finite"] = all(bool(np.isfinite(a).all()) for a in arrays.values())
    if args.probe_intervals is None:
        assert result["converged"] and result["flow_termination_reason"] == "h2_cutoff"
        assert result["H2_offdiag_max"] < settings["cutoff"]
    else:
        assert result["steps_evolved"] == args.probe_intervals and not result["converged"]
    assert sum(result["forward_batch_sizes"]) == args.n
    if args.grid == 10000 and args.probe_intervals is None:
        fine_dir = PROJECT / "results/n_sweep_latest" / f"n{args.n}"
        if not fine_dir.exists():
            fine_dir = PROJECT / "diagnostics/ppt_eval_20261202/results/n_sweep_latest" / f"n{args.n}"
        baseline = np.load(fine_dir / "arrays.npz")
        metadata = json.loads((fine_dir / "result.json").read_text())
        errors = {k:float(np.max(np.abs(arrays[k] - baseline[k]))) for k in baseline}
        metrics["fine_reference_errors"] = errors
        metrics["validation_passed"] = (metrics["outputs_finite"] and result["steps_evolved"] == metadata["steps_evolved"]
                                        and all(v < 1e-5 for v in errors.values()))
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    write_json(args.output / "result.json", metrics)
    if not metrics.get("validation_passed", metrics["outputs_finite"]):
        print("Output validation exceeded the prespecified tolerance",metrics.get("fine_reference_errors"),flush=True)
    print(f"{args.n=} {args.gpus=} {wall=:.3f} steps={result['steps_evolved']} nfe={result['nfe']}",flush=True)


if __name__ == "__main__":
    main()
