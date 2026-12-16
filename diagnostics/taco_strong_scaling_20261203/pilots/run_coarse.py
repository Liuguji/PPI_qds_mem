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
    parser.add_argument("--grid", type=int, default=1024)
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
    model_files = sorted((PROJECT / "flow_imb_optimized").rglob("*.py"))
    metadata = dict(n=args.n, gpus=args.gpus, hamiltonian=hamiltonian, settings=settings,
                    visible_uuids=os.environ["CUDA_VISIBLE_DEVICES"], hardware=subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader"],text=True).strip().splitlines(),
                    sources={str(p.relative_to(PROJECT)): digest(p) for p in model_files},
                    runner_sha256=digest(Path(__file__)), torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    python=platform.python_version(), tf32=False, cpu_threads=torch.get_num_threads(),
                    allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"))
    write_json(args.output / "config.json", metadata)
    warm_settings = dict(settings, dl_list=np.array([0., 0.0005, 0.001, 0.0015, 0.002]), ckpt_step=2)
    flow_imb_memory_pipeline(args.n, hamiltonian, optimizations=OptimizationOptions(), **warm_settings)
    for gpu in range(args.gpus):
        torch.cuda.synchronize(gpu)
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(gpu)
    started = time.perf_counter()
    result = flow_imb_memory_pipeline(args.n, hamiltonian, optimizations=OptimizationOptions(), **settings)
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
    arrays = {key:np.asarray(result[key]) for key in ("Density","Imbalance","H0_diag","Hint","dl_list")}
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert result["converged"] and result["flow_termination_reason"] == "h2_cutoff"
    solves = result["ode_solves"]
    assert sum(result["forward_batch_sizes"]) == args.n
    assert result["H2_offdiag_max"] < settings["cutoff"]
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    write_json(args.output / "result.json", metrics)
    print(f"{args.n=} {args.gpus=} {wall=:.3f} steps={result['steps_evolved']} nfe={result['nfe']}",flush=True)


if __name__ == "__main__":
    main()
