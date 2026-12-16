"""Run the December 15 n=49 settings with current code and locally generated H."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch


MODEL = dict(dim=2, dis_type="linear", d=1.0, J=1.0, delta=0.1, seed=42)
SHARDS = {1: [49], 4: [10, 13, 13, 13]}
CONVERGENCE_STEPS = 6352
EXACT_OUTPUTS = ("H0_diag", "Hint", "LIOM Interactions", "dl_list", "operator_site_ids")
TOLERANT_OUTPUTS = ("Density", "Imbalance")
OUTPUT_SHAPES = {"Density": (49,), "Imbalance": (), "H0_diag": (49, 49), "Hint": (49,) * 4,
                 "LIOM Interactions": (48,), "operator_site_ids": (49,)}


def read_reference(path, cards, steps, grid):
    """Reject a failed or incompatible run before starting a costly GPU solve."""
    import numpy as np

    reference = json.loads(path.read_text())
    if not isinstance(reference, dict):
        raise ValueError("expected a benchmark summary")
    ids = reference.get("gpu_ids")
    other_cards = 4 if cards == 1 else 1
    if (not isinstance(ids, list) or len(ids) != other_cards
            or any(type(device) is not int or device < 0 for device in ids)
            or len(set(ids)) != other_cards or reference.get("operator_counts") != SHARDS[other_cards]):
        raise ValueError("expected the other GPU count and its n=49 shard layout")
    wall = reference.get("wall_s")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("expected a positive finite wall_s")
    checks = reference.get("checks")
    required = {"expected_endpoint", "original_grid", "finite", "fixed_shards",
                "eta_intervals", "fused_shapes", "graph_replays"}
    if not isinstance(checks, dict) or not required.issubset(checks):
        raise ValueError("missing benchmark checks")
    for name, passed in checks.items():
        if name == "graph_replays" and steps < CONVERGENCE_STEPS and passed is None:
            continue  # Very short prefixes can end before CUDA graph capture.
        if passed is not True:
            raise ValueError(f"reference failed check: {name}")
    if "fusion" in checks:
        expected = reference.get("expected_calls")
        if (not isinstance(expected, list) or len(expected) != other_cards
                or any(type(count) is not int or count <= 0 for count in expected)
                or reference.get("native_calls") != expected or reference.get("grouped_t7_calls") != expected):
            raise ValueError("inconsistent reference kernel counts")
    outputs = reference.get("outputs")
    if not isinstance(outputs, dict) or not all(isinstance(outputs.get(k), str) for k in EXACT_OUTPUTS):
        raise ValueError("missing result digests")
    if reference.get("steps") != steps or outputs["dl_list"] != hashlib.sha256(grid.tobytes()).hexdigest():
        raise ValueError("expected the same flow grid and interval count")
    for key in TOLERANT_OUTPUTS:
        array = np.asarray(outputs.get(key))
        if array.shape != OUTPUT_SHAPES[key] or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError(f"invalid {key} shape or values")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="One or four visible CUDA indices, e.g. 0 or 0,1,2,3")
    parser.add_argument("--intervals", type=int, help="Run only this prefix of the original flow grid")
    parser.add_argument("--compare-to", type=Path, help="JSON summary from the other GPU count")
    args = parser.parse_args()
    try:
        devices = [int(value) for value in args.gpus.split(",")]
    except ValueError:
        parser.error("--gpus must be comma-separated integer indices")
    if len(devices) not in SHARDS or len(set(devices)) != len(devices) or min(devices) < 0:
        parser.error("--gpus requires one or four distinct nonnegative indices")
    if args.intervals is not None and not 1 <= args.intervals < CONVERGENCE_STEPS:
        parser.error(f"--intervals must be between 1 and {CONVERGENCE_STEPS - 1}")
    steps = args.intervals or CONVERGENCE_STEPS

    os.environ.update(QDS_N49_FUSED_HEAD="1", QDS_ETA_H_GRAPH="both", QDS_ETA_PACK_O="1",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for name in ("QDS_DISABLE_NATIVE_HEAD", "QDS_DISABLE_TRITON", "QDS_TAIL_BLOCK_CD", "QDS_TAIL_WARPS"):
        os.environ.pop(name, None)

    # Torch imports the stdlib code module through pdb. The legacy source
    # directory is also named code, so load Torch before exposing that path.
    repo = Path(__file__).resolve().parents[2]
    original_path = sys.path[:]
    try:
        sys.path[:] = [entry for entry in original_path if Path(entry).resolve() != repo]
        import numpy as np
        import torch
    finally:
        sys.path[:] = original_path
    if not __package__:
        sys.path.insert(0, str(repo))
    from flow_imb_optimized import flow_imb_memory_pipeline, h_stage_graph
    from flow_imb_optimized.kernels import head_middle, native_head, triton_tail

    widths = SHARDS[len(devices)]
    settings = dict(
        gpu_ids=devices, operator_counts=widths,
        forward_executor="eta", reverse_eta_broadcast=True, multigpu_trial_graph=False,
        solver="dopri5", ode_error_control="hamiltonian", rtol=1e-6, atol=1e-6, cutoff=0.001,
        t_val=10.0, flow_grid_size=10000, flow_lmin=0.001, flow_lmax=1000.0,
        ckpt_step=40, segment_slots=2, max_segment_slots=2,
        checkpoint_prefetch_slots=4, checkpoint_prefetch_ahead=1,
        checkpoint_compression="auto", compression_device="auto", compression_coo_encoding="sliced",
        compression_phase_aware=True, adaptive_checkpoint=False, adaptive_scheduling=False,
        h_recompute_policy="current", prefetch=True, async_checkpoint_d2h=True,
        diagnostics=True, check_operator_finite=True, check_backward_h=False,
        return_operators=False, retry_joint_on_failure=False,
    )
    grid = np.r_[0.0, np.logspace(np.log10(settings["flow_lmin"]), np.log10(settings["flow_lmax"]),
                                 settings["flow_grid_size"] - 1)][:steps + 1]
    reference = None
    if args.compare_to:
        try:
            reference = read_reference(args.compare_to, len(devices), steps, grid)
        except (OSError, ValueError) as exc:
            parser.error(f"--compare-to: {exc}")
    if max(devices) >= torch.cuda.device_count():
        parser.error("Selected indices are outside the visible CUDA devices")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with redirect_stdout(sys.stderr):
        flow_imb_memory_pipeline(49, MODEL, **dict(settings, qmax=5, ckpt_step=2))
    for device in devices:
        torch.cuda.synchronize(device)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    h_stage_graph.reset_stats()
    head_middle.reset_used_shapes()

    # Match the original benchmark's successful launches, in user-supplied rank order.
    ranks = {device: rank for rank, device in enumerate(devices)}
    native_calls = [0] * len(devices)
    tail_calls = [0] * len(devices)
    original_head, original_tail = native_head.try_head, triton_tail._grouped_t7

    def count_head(dst, eta4, o2):
        success = original_head(dst, eta4, o2)
        if success:
            native_calls[ranks[dst.device.index]] += 1
        return success

    def count_tail(o4, eta2, out, no):
        value = original_tail(o4, eta2, out, no)
        tail_calls[ranks[o4.device.index]] += 1
        return value

    def progress(event):
        if event["phase"] == "forward" and event["step"] % 400 == 0:
            print("forward", event["step"], round(event["elapsed_s"], 3), file=sys.stderr, flush=True)
        elif event["phase"] == "reverse" and event["completed_segments"] % 20 == 0:
            print("reverse", event["completed_segments"], round(event["elapsed_s"], 3), file=sys.stderr, flush=True)

    if args.intervals is not None:
        settings["qmax"] = steps + 1
    with (redirect_stdout(sys.stderr), patch.object(native_head, "try_head", count_head),
          patch.object(triton_tail, "_grouped_t7", count_tail)):
        start = perf_counter()
        result = flow_imb_memory_pipeline(49, MODEL, progress_callback=progress, **settings)
        for device in devices:
            torch.cuda.synchronize(device)
        wall = perf_counter() - start

    arrays = {key: np.asarray(result[key]) for key in (*EXACT_OUTPUTS[:-1], *TOLERANT_OUTPUTS)}
    arrays["operator_site_ids"] = np.concatenate(result["operator_site_ids"]).astype(np.int64)
    graphs = h_stage_graph.stats()
    full = args.intervals is None
    forward_eta, reverse_eta = result["forward_eta_metrics"], result["reverse_eta_metrics"]
    expected_calls = [f + r for f, r in zip(forward_eta["o_rhs_nfe_by_rank"], reverse_eta["o_rhs_nfe_by_rank"])]
    expected_shapes = {(device, width) for device, shard in zip(devices, widths) for width in (shard, 2 * shard)}
    checks = dict(
        expected_endpoint=result["steps_evolved"] == steps and bool(result["converged"]) == full
        and result["flow_termination_reason"] == ("h2_cutoff" if full else "flow_lmax_insufficient"),
        original_grid=bool(np.array_equal(arrays["dl_list"], grid)),
        output_shapes=all(arrays[k].shape == shape for k, shape in OUTPUT_SHAPES.items()),
        finite=all(bool(np.isfinite(array).all()) for array in arrays.values()),
        fixed_shards=result["forward_batch_sizes"] == result["reverse_batch_sizes"] == widths
        and result["transfers"]["operator_redistribution_bytes"] == 0
        and bool(np.array_equal(arrays["operator_site_ids"], np.arange(49))),
        eta_intervals=forward_eta["intervals"] == reverse_eta["intervals"] == steps,
        fused_shapes=set(head_middle.used_shapes()) == expected_shapes and not head_middle.failed_shapes(),
        fusion=native_calls == tail_calls == expected_calls and min(expected_calls) > 0,
        no_graph_fallbacks=all(not info["fallbacks"] for info in graphs.values()),
        graph_replays=all(info["replays"] > 0 for info in graphs.values()) if full else None,
    )
    outputs = {key: hashlib.sha256(arrays[key].tobytes()).hexdigest() for key in EXACT_OUTPUTS}
    outputs.update({key: arrays[key].tolist() for key in TOLERANT_OUTPUTS})
    summary = dict(gpu_ids=devices, gpu_names=[torch.cuda.get_device_name(i) for i in devices],
                   operator_counts=widths, steps=result["steps_evolved"], torch=str(torch.__version__),
                   cuda=torch.version.cuda, wall_s=wall, forward_s=result["timing"]["forward_joint_s"],
                   reverse_s=result["timing"]["backward_pipeline_s"],
                   peak_allocated_gib={i: value / 2**30 for i, value in result["peak_allocated_bytes"].items()},
                   peak_reserved_gib={i: torch.cuda.max_memory_reserved(i) / 2**30 for i in devices},
                   graphs=graphs, native_calls=native_calls, grouped_t7_calls=tail_calls,
                   expected_calls=expected_calls, checks=checks, outputs=outputs)
    if reference is not None:
        # Older summaries contain only shape checks, which also pass on the Triton fallback.
        summary["reference_fusion_verified"] = reference["checks"].get("fusion") is True
        other = reference["outputs"]
        if checks["output_shapes"]:
            deltas = {key: float(np.max(np.abs(arrays[key] - np.asarray(other[key])))) for key in TOLERANT_OUTPUTS}
            summary["pair_max_abs_difference"] = deltas
            checks["pair_outputs"] = (all(outputs[key] == other[key] for key in EXACT_OUTPUTS)
                                      and all(delta <= 1e-6 for delta in deltas.values()))
        if False not in checks.values():
            single, four = (summary, reference) if len(devices) == 1 else (reference, summary)
            summary["wall_speedup"] = single["wall_s"] / four["wall_s"]
    print(json.dumps(summary, indent=2))
    return 1 if False in checks.values() else 0


if __name__ == "__main__":
    sys.exit(main())
