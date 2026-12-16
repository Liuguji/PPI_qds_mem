"""Compare installed torchdiffeq/reference RHS and the optimized pipeline in a fresh GPU process."""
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


MODEL = dict(dim=2, dis_type="linear", d=1.0, J=1.0, delta=0.1, seed=42)
SETTINGS = dict(
    cutoff=1e-3, t_val=10.0, gpu_ids=[0], rtol=1e-6, atol=1e-6,
    ode_error_control="hamiltonian", check_operator_finite=True, check_backward_h=False,
    prefetch=True, async_checkpoint_d2h=True, diagnostics=True, return_operators=False,
    solver="dopri5", flow_lmin=1e-3, flow_lmax=1000.0, flow_grid_size=10000,
    checkpoint_compression="auto", compression_coo_encoding="sliced",
    compression_phase_aware=True, ckpt_step=40, segment_slots=1, max_segment_slots=1,
    adaptive_scheduling=False, adaptive_checkpoint=False, h_recompute_policy="current",
    retry_joint_on_failure=False,
)
OUTPUTS = ("Density", "Imbalance", "H0_diag", "Hint", "dl_list", "LIOM Interactions", "operator_site_ids")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("standard", "optimized"))
    args = parser.parse_args()
    import torch
    import torchdiffeq

    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from flow_imb_optimized import OptimizationOptions, flow_imb_memory_pipeline

    assert torch.cuda.device_count() == 1, "Launch with exactly one visible GPU"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    opts = OptimizationOptions.from_value(args.variant == "optimized")
    args.output.mkdir(parents=True, exist_ok=False)
    package = sorted((project / "flow_imb_optimized").rglob("*.py"))
    installed = Path(torchdiffeq.__file__).resolve().parent
    metadata = dict(
        n=16, variant=args.variant, hamiltonian=MODEL, settings=SETTINGS,
        visible_uuids=os.environ["CUDA_VISIBLE_DEVICES"],
        hardware=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id", "--format=csv,noheader"],
            text=True).strip().splitlines(),
        sources={str(p.relative_to(project)): digest(p) for p in package},
        torchdiffeq_source_sha256={str(p.relative_to(installed)): digest(p) for p in sorted(installed.rglob("*.py"))},
        runner_sha256=digest(Path(__file__)), python=platform.python_version(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda, torchdiffeq=torchdiffeq.__version__,
        tf32=False, cpu_threads=torch.get_num_threads(), allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
        optimization_options=opts.to_dict(),
    )
    write_json(args.output / "config.json", metadata)
    # Match the four-interval warmup and post-warmup allocator reset of the scaling study.
    warm_settings = dict(SETTINGS, dl_list=np.array([0., 0.0005, 0.001, 0.0015, 0.002]), ckpt_step=2)
    flow_imb_memory_pipeline(16, MODEL, optimizations=opts, **warm_settings)
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    r = flow_imb_memory_pipeline(16, MODEL, optimizations=opts, **SETTINGS)
    torch.cuda.synchronize(0)
    wall_s = time.perf_counter() - started
    peak_allocated = int(torch.cuda.max_memory_allocated(0))
    peak_reserved = int(torch.cuda.max_memory_reserved(0))
    arrays = {k: np.asarray(r[k]) for k in OUTPUTS}
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert r["converged"] and r["flow_termination_reason"] == "h2_cutoff"
    assert sorted(arrays["operator_site_ids"].ravel().tolist()) == list(range(16))
    required = ("timing", "steps_evolved", "flow_time_reached", "converged", "flow_termination_reason",
                "H2_offdiag_max", "H4_offdiag_max", "ckpt_step", "checkpoint_count", "checkpoint_cpu_bytes",
                "checkpoint_formats", "forward_batch_sizes", "nfe", "ode_solves", "rhs_backend",
                "ode_backend", "optimization_effective")
    metrics = {k: r[k] for k in required}
    for k in ("flow_time_reached", "H2_offdiag_max", "H4_offdiag_max"):
        metrics[k] = float(metrics[k])
    assert (r["rhs_backend"], r["ode_backend"]) == (
        ("reference", "standard") if args.variant == "standard" else ("axis_tail_k", "lowmem"))
    assert r["H2_offdiag_max"] < SETTINGS["cutoff"] and r["ckpt_step"] == SETTINGS["ckpt_step"]
    metrics.update(wall_s=wall_s, peak_allocated_bytes=peak_allocated,
                   peak_reserved_bytes=peak_reserved, imbalance=float(r["Imbalance"]))
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    write_json(args.output / "result.json", metrics)
    print(f"{args.variant} {wall_s:.3f} s, steps {r['steps_evolved']}, nfe {r['nfe']}", flush=True)


if __name__ == "__main__":
    main()
