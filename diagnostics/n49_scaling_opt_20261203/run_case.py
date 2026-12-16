"""Measure one n=49 production-grid solve in a fresh interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ARRAY_KEYS = ("Density", "Imbalance", "H0_diag", "Hint", "LIOM Interactions", "dl_list", "operator_site_ids")
HEAD_ENV = "QDS_N49_FUSED_HEAD"
COUNTS = {1: [49], 4: [11, 12, 13, 13]}
MODEL = dict(dim=2, dis_type="linear", d=1., J=1., delta=.1, seed=42)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings_for(gpus, executor, slots):
    return dict(gpu_ids=list(range(gpus)), operator_counts=COUNTS[gpus],
                forward_executor=executor, segment_slots=slots, max_segment_slots=slots,
                cutoff=.001, rtol=1e-6, atol=1e-6, t_val=10., solver="dopri5",
                flow_grid_size=10000, flow_lmin=.001, flow_lmax=1000.,
                ode_error_control="hamiltonian", check_operator_finite=True,
                check_backward_h=False, diagnostics=True, return_operators=False,
                prefetch=True, async_checkpoint_d2h=True, ckpt_step=40,
                checkpoint_prefetch_slots=4, checkpoint_prefetch_ahead=1,
                checkpoint_compression="auto", compression_device="auto",
                compression_coo_encoding="sliced", compression_phase_aware=True,
                adaptive_checkpoint=False, adaptive_scheduling=False,
                h_recompute_policy="current", multigpu_trial_graph=False,
                retry_joint_on_failure=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=(1, 4), required=True)
    parser.add_argument("--forward-executor", choices=("thread", "process"), default="thread")
    parser.add_argument("--slots", type=int, choices=(1, 2), help="Default 1 on one GPU, 2 on four GPUs")
    parser.add_argument("--intervals", type=int, help="Prefix of the unmodified 10000-point grid")
    parser.add_argument("--forward-snapshot", type=Path,
                        help="Run the forward stage only, saving its states to this new directory")
    args = parser.parse_args()
    if args.intervals is not None and not 1 <= args.intervals < 10000:
        parser.error("--intervals must be between 1 and 9999")
    if args.gpus == 1 and args.forward_executor == "process":
        parser.error("The process executor needs multiple GPUs")
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    import torch
    from flow_imb_optimized import flow_imb_memory_pipeline

    if torch.cuda.device_count() != args.gpus:
        parser.error(f"Set CUDA_VISIBLE_DEVICES to the intended {args.gpus} physical GPU(s)")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    slots = args.slots or (1 if args.gpus == 1 else 2)
    settings = settings_for(args.gpus, args.forward_executor, slots)
    if args.intervals is not None:
        settings["qmax"] = args.intervals + 1
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(n=49, model=MODEL, settings=settings, intervals=args.intervals,
                  head_env={HEAD_ENV: os.environ.get(HEAD_ENV, "0")},
                  stage="forward_only" if args.forward_snapshot else "complete",
                  runner_sha256=digest(Path(__file__)), visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                  sources={str(p.relative_to(source)): digest(p) for p in
                           sorted((source / "flow_imb_optimized").rglob("*.py"))},
                  device_info=[str(torch.cuda.get_device_properties(i)) for i in range(args.gpus)],
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"), tf32=False, cpu_threads=1,
                  gpu_processes_before_warmup=subprocess.check_output(
                      ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                       "--format=csv,noheader"], text=True).splitlines())
    write_json(args.output / "config.json", config)

    # A full warm call exercises both directions and the checkpoint boundary.
    # New forward workers created inside the timed call count towards wall time.
    warm = dict(settings, qmax=5, ckpt_step=2)
    flow_imb_memory_pipeline(49, MODEL, **warm)
    for rank in range(args.gpus):
        torch.cuda.synchronize(rank)
        with torch.cuda.device(rank):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(rank)

    def progress(event):
        phase = event.get("phase")
        index = event.get("step", 0) if phase == "forward" else event.get("completed_segments", 0)
        if (phase == "forward" and index % 400 == 0) or (phase == "reverse" and index % 10 == 0):
            print(phase, index, round(event["elapsed_s"], 3), flush=True)

    if args.forward_snapshot:
        settings.update(forward_only=True, save_forward_to=str(args.forward_snapshot.resolve()))
    start = time.perf_counter()
    result = flow_imb_memory_pipeline(49, MODEL, progress_callback=progress, **settings)
    for rank in range(args.gpus):
        torch.cuda.synchronize(rank)
    wall = time.perf_counter() - start
    if args.forward_snapshot:
        manifest = json.loads((args.forward_snapshot / "manifest.json").read_text())
        data = {key: result[key] for key in ("steps_evolved", "converged", "nfe", "ode_solves",
                                             "forward_executor", "forward_process_workers",
                                             "forward_process_startup_s", "forward_process_handoff_s")}
        data.update(forward_s=manifest["metadata"]["original_forward_s"],
                    wall_including_snapshot_write_s=wall, snapshot=str(args.forward_snapshot.resolve()))
        write_json(args.output / "forward_only.json", data)
        return
    fields = ("steps_evolved", "converged", "flow_termination_reason", "flow_time_reached",
              "H2_offdiag_max", "H4_offdiag_max", "timing", "nfe", "ode_solves",
              "checkpoint_count", "checkpoint_cpu_bytes", "transfers", "forward_batch_sizes",
              "forward_sampling_owner", "h_recompute_policy", "static_schedule",
              "peak_allocated_bytes", "forward_executor", "forward_process_workers",
              "forward_process_startup_s", "forward_process_handoff_s")
    measured = {key: result[key] for key in fields}
    measured["wall_s"] = wall
    measured["parent_peak_reserved_bytes"] = [torch.cuda.max_memory_reserved(i) for i in range(args.gpus)]
    measured["peak_scope"] = result.get("peak_allocated_bytes_scope", "parent_allocator")
    segments = result["reverse_segment_records"]
    measured["reverse_segments"] = len(segments)
    keys = ("index", "reverse_intervals", "producer_rank", "h_prepare_gpu_s", "operator_batch_sizes",
            "consumer_gpu_compute_s", "consumer_gpu_finished_s", "consumer_gpu_data_wait_s", "consumer_gpu_nfe")
    write_json(args.output / "segments.json", [{key: row[key] for key in keys} for row in segments])
    measured["reverse_nfe_by_rank"] = [sum(row["consumer_gpu_nfe"][rank] for row in segments)
                                       for rank in range(args.gpus)]
    last = [max(row["consumer_gpu_finished_s"]) for row in segments]
    if len(last) > 3:
        measured["steady_segment_median_s"] = float(np.median(np.diff(last)[1:-1]))
    measured["peak_inflight"] = result["telemetry"].get("peak_inflight_segments")
    arrays = {k: np.asarray(result[k]) for k in ARRAY_KEYS[:-1]}
    arrays["operator_site_ids"] = np.concatenate(result["operator_site_ids"]).astype(np.int64)
    expected = min(args.intervals or 9999, 6352)
    measured["valid"] = bool(
        result["forward_batch_sizes"] == COUNTS[args.gpus] and
        result["forward_executor"] == args.forward_executor and
        (args.forward_executor != "process" or len(result["forward_process_workers"]) == args.gpus - 1) and
        result["steps_evolved"] == expected and bool(result["converged"]) == (expected == 6352) and
        result["flow_termination_reason"] == ("h2_cutoff" if expected == 6352 else "flow_lmax_insufficient") and
        result["ode_solves"]["forward_joint"] == result["ode_solves"]["backward_joint"] == expected * args.gpus and
        result["transfers"]["operator_redistribution_bytes"] == 0 and
        sum(measured["reverse_nfe_by_rank"]) == result["nfe"]["backward_joint"] and
        np.array_equal(arrays["operator_site_ids"], np.arange(49)) and
        all(np.isfinite(value).all() for value in arrays.values()))
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    write_json(args.output / "result.json", measured)
    print(f"wall={wall:.3f}s steps={expected} validated={measured['valid']}", flush=True)
    if not measured["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
