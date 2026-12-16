"""Matched n=49 runs. Both GPU counts replay the same two sets of eta packets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cards", type=int, choices=[1, 4], required=True)
    parser.add_argument("--intervals", type=int)
    parser.add_argument('--split', type=str)
    parser.add_argument('--hgraph', choices=('off','forward','reverse','both','all'), default='off')
    parser.add_argument('--option', default='plain')
    parser.add_argument('--pack', action='store_true', help='Use the production packed O path')
    args = parser.parse_args()
    os.environ['QDS_ETA_H_GRAPH']=args.hgraph
    os.environ['QDS_ETA_PACK_O']=str(int(args.pack))
    root, out, cards = args.root.resolve(), args.out, args.cards
    ref = json.loads(args.reference.read_text())
    devices = ref.get("devices") or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [device.strip() for device in devices.split(",")[:cards]]
    if len(ids) != cards or any(not device.startswith("GPU-") for device in ids):
        parser.error("Provide full GPU UUIDs in CUDA_VISIBLE_DEVICES for the archived benchmark")
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                      "--format=csv,noheader"], text=True).splitlines()
    if len(set(ids)) != cards or set(ids).intersection(active):
        raise RuntimeError("Selected GPUs must be distinct and idle")
    os.environ.update(CUDA_VISIBLE_DEVICES=",".join(ids), QDS_N49_FUSED_HEAD="1",
                      PYTORCH_CUDA_ALLOC_CONF=ref["allocator"], OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for key in ("QDS_DISABLE_NATIVE_HEAD", "QDS_DISABLE_TRITON", "QDS_TAIL_BLOCK_CD", "QDS_TAIL_WARPS"):
        os.environ.pop(key, None)
    sys.path.insert(0, str(root/"diagnostics/n49_forward_opt_20261203"))
    import torch
    import bench
    from flow_imb_optimized import flow_imb_memory_pipeline as solve
    from flow_imb_optimized.kernels import head_middle, native_head, triton_tail

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ranks = range(cards)
    widths = list(map(int,args.split.split(','))) if args.split else bench.COUNTS[cards]
    assert sum(widths)==49 and len(widths)==cards
    bench.COUNTS[cards]=widths
    try:
        from flow_imb_optimized import h_stage_graph
    except ImportError:
        if args.hgraph!='off':
            raise
        h_stage_graph=None
    if args.option!='plain':
        from variants import select
        select(args.option)
    settings = bench.settings_for(cards, "eta", 2)
    settings["reverse_eta_broadcast"] = True
    reference = dict(ref["settings"], gpu_ids=list(ranks), operator_counts=widths)
    if (torch.cuda.device_count() != cards or settings != reference or ref["model"] != bench.MODEL
            or bench.digest(Path(bench.__file__)) != ref["runner"]
            or any(bench.digest(bench.HELPERS/k) != h for k,h in ref["helper_sha256"].items())):
        raise ValueError("Unexpected devices, benchmark or numerical settings")
    if args.intervals is not None:
        if not 1 <= args.intervals < 6352:
            raise ValueError("Omit --intervals to run to convergence")
        settings["qmax"] = args.intervals + 1
    sources = {str(p.relative_to(root)): bench.digest(p)
               for p in sorted((root/"flow_imb_optimized").rglob("*.py")) if "tests" not in p.parts}
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(n=49, model=bench.MODEL, settings=settings, intervals=args.intervals,
               devices=",".join(ids), torch=str(torch.__version__), cuda=str(torch.version.cuda),
               device_info=[str(torch.cuda.get_device_properties(i)) for i in ranks],
               allocator=ref["allocator"], tf32=False, head=True, cpu_threads=1,
               sources=sources, runner=bench.digest(Path(__file__)), bench=ref["runner"],
               helper_sha256=ref["helper_sha256"])
    cfg.update(hgraph=args.hgraph, option=args.option, pack=args.pack)
    bench.write_json(out/"config.json", cfg)
    print("RUN",out.name,widths,args.hgraph,args.option,args.intervals,flush=True)
    if 'priority' in args.option.split('+'):
        torch.cuda.set_stream(torch.cuda.Stream(device=0, priority=-1))
    solve(49, bench.MODEL, **dict(settings, qmax=5, ckpt_step=2))
    for i in ranks:
        torch.cuda.synchronize(i)
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(i)
    if h_stage_graph:
        h_stage_graph.reset_stats()
    samples = []
    head_middle.reset_used_shapes()
    native_calls, tail_calls = [0]*cards, [0]*cards
    original_head, original_tail = native_head.try_head, triton_tail._grouped_t7

    # Count successful dispatches only. These wrappers do not synchronize GPUs.
    def count_head(dst, eta4, o2):
        success = original_head(dst, eta4, o2)
        if success:
            native_calls[dst.device.index] += 1
        return success

    def count_tail(o4, eta2, dst, no):
        value = original_tail(o4, eta2, dst, no)
        tail_calls[dst.device.index] += 1
        return value

    def progress(event):
        if event["phase"] == "forward":
            samples.append([event["step"], event["elapsed_s"]])
            if event["step"] % 400 == 0:
                print("forward", *samples[-1], flush=True)
        elif event["phase"] == "reverse" and event["completed_segments"] % 20 == 0:
            print("reverse", event["completed_segments"], event["elapsed_s"], flush=True)

    with patch.object(native_head, "try_head", count_head), patch.object(triton_tail, "_grouped_t7", count_tail):
        start = time.perf_counter()
        result = solve(49, bench.MODEL, progress_callback=progress, **settings)
        for i in ranks:
            torch.cuda.synchronize(i)
        wall = time.perf_counter() - start
    arrays = {k: np.asarray(result[k]) for k in bench.ARRAY_KEYS[:-1]}
    arrays["operator_site_ids"] = np.concatenate(result["operator_site_ids"]).astype(np.int64)
    np.savez_compressed(out/"arrays.npz", **arrays)
    data = {k: result[k] for k in bench.FIELDS}
    segments = result["reverse_segment_records"]
    f, r = result["forward_eta_metrics"], result["reverse_eta_metrics"]
    packed = args.pack or 'packed' in args.option.split('+')
    required_shapes = set(enumerate(widths))
    if packed:
        required_shapes.update((i,2*w) for i,w in enumerate(widths))
    expected_calls = [a + (1 if packed else 2)*b for a,b in zip(f["o_rhs_nfe_by_rank"], r["o_rhs_nfe_by_rank"])]
    data.update(wall_s=wall, forward_progress=samples, operator_site_ids=result["operator_site_ids"],
                forward_eta_metrics=f, forward_process_window=1, thread_forward_by_rank=None,
                peak_reserved_bytes={i: torch.cuda.max_memory_reserved(i) for i in ranks},
                native_calls=native_calls, grouped_t7_calls=tail_calls, expected_calls=expected_calls,
                head_shapes=head_middle.used_shapes(), failed_head_shapes=head_middle.failed_shapes(),
                segment_count=len(segments), overlap_h_recompute=result["telemetry"]["overlap_h_recompute"],
                reverse_nfe_by_rank=[sum(row["consumer_gpu_nfe"][i] for row in segments) for i in ranks])
    data['graphs']=h_stage_graph.stats() if h_stage_graph else {}
    steps = data["steps_evolved"]
    full = args.intervals is None
    checks = dict(steps=steps == (6352 if full else args.intervals),
                  end=data["converged"] == full and data["flow_termination_reason"] ==
                  ("h2_cutoff" if full else "flow_lmax_insufficient"),
                  grid=np.array_equal(arrays["dl_list"], np.r_[0.,np.logspace(-3,3,9999)][:steps+1]),
                  finite=all(np.isfinite(a).all() for a in arrays.values()),
                  shards=data["forward_batch_sizes"] == result["reverse_batch_sizes"] == widths,
                  sites=np.array_equal(arrays["operator_site_ids"], np.arange(49)),
                  no_migration=result["transfers"]["operator_redistribution_bytes"] == 0,
                  forward=data["forward_executor"] == "eta" and f["intervals"] == steps,
                  reverse=r["intervals"] == steps and r["replay_endpoint_rhs"] is False,
                  segments=sum(s["reverse_intervals"] for s in segments) == steps,
                  local_or_peer=all((x == 0 if cards == 1 else x > 0)
                                    for x in (f["d2d_bytes"], f["final_h_d2d_bytes"], r["d2d_bytes"])),
                  shapes=set(head_middle.used_shapes()) == required_shapes and not head_middle.failed_shapes(),
                  fusion=native_calls == tail_calls == expected_calls,
                  **bench.work_checks(data))
    if h_stage_graph:
        for direction in ("forward","reverse"):
            info=data['graphs'][direction]
            wanted=args.hgraph in ('both','all',direction)
            checks[direction+'_graph']=((info['replays']>0)==wanted and not info['fallbacks'])
    data["checks"] = {k: bool(v) for k,v in checks.items()}
    bench.write_json(out/"result.json", data)
    print("graphs",data['graphs'], flush=True)
    print("wall", wall, "forward", data["timing"]["forward_joint_s"],
          "reverse", data["timing"]["backward_pipeline_s"], "kernels", native_calls, tail_calls,
          "peak_GiB", max(data["peak_allocated_bytes"].values())/2**30, flush=True)
    if not all(checks.values()):
        raise RuntimeError([k for k,v in checks.items() if not v])


if __name__ == "__main__":
    main()
