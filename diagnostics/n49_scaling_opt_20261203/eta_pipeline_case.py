"""Run a frozen n=49 four-GPU production pipeline with H or stage-eta broadcasts."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from compare import compare_arrays
from run_case import ARRAY_KEYS, COUNTS, HEAD_ENV, MODEL, digest, settings_for, write_json


HERE = Path(__file__).resolve().parent
GPU_COUNT = 4


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    run = modes.add_parser("run", help="One run in the current fresh interpreter")
    pair = modes.add_parser("pair", help="Launch and compare fresh processes in alternating order")
    for p in (run, pair):
        p.add_argument("--source", type=Path, default=HERE.parents[1])
        p.add_argument("--output", type=Path, required=True)
        length = p.add_mutually_exclusive_group()
        length.add_argument("--intervals", type=int,
                            help="Initial intervals of the unchanged 10,000-point grid (default 121)")
        length.add_argument("--full", action="store_true", help="Stop at physical convergence")
        p.add_argument("--forward-executor", choices=("thread", "process"), default="thread")
        p.add_argument("--head-fusion", choices=("off", "on"),
                       help=f"Set {HEAD_ENV} for this run (defaults to the environment, otherwise off)")
        p.add_argument("--observe-baseline-trials", action="store_true",
                       help="Verification-only: instrument the H-broadcast control's callback decisions")
    run.add_argument("--mode", choices=("off", "on"), required=True)
    pair.add_argument("--rounds", type=int, default=1)
    pair.add_argument("--first", choices=("off", "on"), default="off")
    comp = modes.add_parser("compare", help="Compare completed runs from the same freeze")
    comp.add_argument("cases", type=Path, nargs="+")
    comp.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


@contextmanager
def observe_baseline_trials(enabled):
    # Baseline callback registration can affect timing. Instrumented comparisons
    # report correctness and timings but deliberately omit a speedup estimate.
    decisions = {rank: [] for rank in range(GPU_COUNT)}
    if not enabled:
        yield None
        return
    from flow_imb_optimized import ode_lowmem
    from flow_imb_optimized.forward_process import CountedJointRHS

    original_solve = ode_lowmem.solve_endpoint
    def solve(rhs, *args, **kwargs):
        if getattr(rhs, "counter", None) == "backward_joint":
            decisions[rhs.masks[0].device.index].append([])
        return original_solve(rhs, *args, **kwargs)

    def callback(decision):
        def count(rhs, t, state, dt):
            if rhs.counter == "backward_joint":
                decisions[rhs.masks[0].device.index][-1].append(decision)
        return count
    added = []
    try:
        for name, flag in (("callback_accept_step", True), ("callback_reject_step", False)):
            if hasattr(CountedJointRHS, name):
                raise RuntimeError(f"Production class already defines {name}; inspect its telemetry")
            setattr(CountedJointRHS, name, callback(flag))
            added.append(name)
        ode_lowmem.solve_endpoint = solve
        yield decisions
    finally:
        ode_lowmem.solve_endpoint = original_solve
        for name in added:
            delattr(CountedJointRHS, name)


def execute(args):
    if args.head_fusion is not None:
        os.environ[HEAD_ENV] = "1" if args.head_fusion == "on" else "0"
    head_setting = os.environ.get(HEAD_ENV, "0")
    if head_setting not in ("0", "1"):
        raise SystemExit(f"{HEAD_ENV} must be 0 or 1")
    source = args.source.resolve()
    sys.path.append(str(source))
    import torch
    from flow_imb_optimized import pipeline
    if head_setting == "1":
        from flow_imb_optimized.kernels import head_middle
        if not head_middle.enabled():
            raise RuntimeError("Requested fused head did not enable in the production module")

    gpu_ids = list(range(GPU_COUNT))
    if torch.cuda.device_count() != GPU_COUNT:
        raise SystemExit("Expose exactly four GPUs in the same physical order for both runs")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    intervals = None if args.full else (121 if args.intervals is None else args.intervals)
    if intervals is not None and not 1 <= intervals < 6352:
        raise SystemExit("--intervals must be 1..6351, or use --full")
    expected = 6352 if intervals is None else intervals
    enabled = args.mode == "on"
    settings = settings_for(GPU_COUNT, args.forward_executor, 2)
    settings["reverse_eta_broadcast"] = enabled
    if intervals is not None:
        settings["qmax"] = intervals + 1
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(model=MODEL, settings=settings, intervals=intervals,
                    head_env={HEAD_ENV: head_setting},
                    observe_baseline_trials=args.observe_baseline_trials, physical_order=os.getenv("CUDA_VISIBLE_DEVICES"),
                    devices=[str(torch.cuda.get_device_properties(i)) for i in gpu_ids],
                    torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"), cpu_threads=1,
                    tf32=False, source_hashes={str(p.relative_to(source)): digest(p) for p in
                        sorted((source / "flow_imb_optimized").rglob("*.py"))},
                    runner_hashes={name:digest(HERE / name) for name in
                                   ("eta_pipeline_case.py", "run_case.py", "compare.py")})
    write_json(args.output / "config.json", protocol)
    pipeline.flow_imb_memory_pipeline(49, MODEL, **dict(settings, qmax=5, ckpt_step=2))
    for rank in gpu_ids:
        torch.cuda.synchronize(rank)
        with torch.cuda.device(rank):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(rank)

    def progress(event):
        phase = event.get("phase")
        count = event.get("step", 0) if phase == "forward" else event.get("completed_segments", 0)
        if (phase == "forward" and count % 400 == 0) or (phase == "reverse" and count % 10 == 0):
            print(phase, count, round(event["elapsed_s"], 3), flush=True)

    if head_setting == "1":
        head_middle.reset_used_shapes()
    with observe_baseline_trials(args.observe_baseline_trials and not enabled) as observed:
        started = time.perf_counter()
        data = pipeline.flow_imb_memory_pipeline(49, MODEL, progress_callback=progress, **settings)
        for rank in gpu_ids:
            torch.cuda.synchronize(rank)
        wall = time.perf_counter() - started
    result_keys = ("steps_evolved", "flow_time_reached", "converged", "flow_termination_reason",
                   "forward_executor", "forward_batch_sizes", "checkpoint_count", "checkpoint_steps",
                   "checkpoint_formats", "checkpoint_cpu_bytes", "timing", "transfers", "nfe",
                   "ode_solves", "static_schedule", "forward_process_workers", "peak_allocated_bytes",
                   "forward_process_startup_s", "forward_process_handoff_s", "reverse_eta_broadcast")
    result = {name: data[name] for name in result_keys}
    if head_setting == "1":
        result["head_kernel"] = dict(used_shapes=head_middle.used_shapes(),
                                     failed_shapes=head_middle.failed_shapes(),
                                     scope="parent process timed solve; failure cache includes warmup")
    records = sorted(data["reverse_segment_records"], key=lambda row: row["index"])
    if not records:
        raise RuntimeError("No reverse segment records")
    finished = [max(row["consumer_gpu_finished_s"]) for row in records]
    by_rank = [sum(row["consumer_gpu_nfe"][rank] for row in records) for rank in gpu_ids]
    if enabled:
        result["reverse_eta_metrics"] = data["reverse_eta_metrics"]
    arrays = {key: np.asarray(data[key]) for key in ARRAY_KEYS[:-1]}
    arrays["operator_site_ids"] = np.concatenate(data["operator_site_ids"]).astype(np.int64)
    result.update(wall_s=wall, reverse_work_by_rank=by_rank, reverse_segments=len(records),
                  segment_finish_intervals_s=np.diff(finished).tolist(), baseline_observed_decisions=observed,
                  peak_inflight=data["telemetry"]["peak_inflight_segments"],
                  parent_peak_reserved_bytes=[torch.cuda.max_memory_reserved(rank) for rank in gpu_ids],
                  peak_allocated_scope=data.get("peak_allocated_bytes_scope", "parent_allocator"))
    if len(finished) >= 4:
        result["steady_segment_median_s"] = float(np.median(np.diff(finished)[1:-1]))
    nfe, solves = result["nfe"], result["ode_solves"]
    forward_s = data["timing"]["forward_joint_s"]
    reverse_s = data["timing"]["backward_pipeline_s"]
    checks = dict(mode=(result["reverse_eta_broadcast"] == enabled),
                  wall_covers_solver_stages=0 < forward_s <= wall and 0 < reverse_s <= wall and
                      forward_s + reverse_s <= wall + 1e-6,
                  grid=result["steps_evolved"] == expected,
                  stop=(bool(result["converged"]) == args.full and result["flow_termination_reason"]
                        == ("h2_cutoff" if args.full else "flow_lmax_insufficient")),
                  ownership=result["forward_batch_sizes"] == COUNTS[4] and all(
                      row["producer_rank"] == 0 and row["operator_batch_sizes"] == COUNTS[4] for row in records),
                  executor=(result["forward_executor"] == args.forward_executor and
                            (args.forward_executor != "process" or len(data["forward_process_workers"]) == 3)),
                  seven_finite=all(np.isfinite(a).all().item() for a in arrays.values()),
                  sites=np.array_equal(arrays["operator_site_ids"], np.arange(49)),
                  actual_replay=sum(r["recompute_intervals"] for r in records) == solves["recompute_h"],
                  intervals=sum(r["reverse_intervals"] for r in records) == expected)
    if enabled:
        eta = result["reverse_eta_metrics"]
        trials = eta["accepted_trials"] + eta["rejected_trials"]
        endpoint_calls = eta["packets"] if eta.get("replay_endpoint_rhs", True) else 0
        flags = [interval for row in records for interval in row["eta_trial_decisions"]]
        h_work = [count for row in records for count in row["eta_interval_h_nfe"]]
        h_expected = [6 * len(interval) + 1 + int(i == 0) for i, interval in enumerate(flags)]
        checks.update(joint_unused=nfe["backward_joint"] == solves["backward_joint"] == 0,
                      eta_counts=eta["intervals"] == solves["backward_eta_h"] == expected and
                        solves["backward_eta_o"] == GPU_COUNT * expected,
                      eta_nfe=(nfe["backward_eta_h"] == eta["h_rhs_nfe"] and
                               nfe["backward_eta_o"] == sum(by_rank) and eta["o_rhs_nfe_by_rank"] == by_rank),
                      bounded_packets=eta["packet_depth"] == 2 and eta["packets"] >= expected,
                      real_trials=eta["accepted_trials"] >= expected and eta["rejected_trials"] >= 0,
                      o_replay_work=by_rank == [6 * trials + endpoint_calls] * GPU_COUNT,
                      decisions_per_interval=len(flags) == expected and all(any(interval) for interval in flags),
                      accepted_decisions=sum(sum(interval) for interval in flags) == eta["accepted_trials"],
                      total_trials=sum(map(len, flags)) == trials,
                      h_plan_work_per_interval=h_work == h_expected and sum(h_work) == eta["h_rhs_nfe"],
                      rank_interval_o_work=all(
                          len(row["eta_o_nfe_by_interval"]) == GPU_COUNT and
                          all(len(costs) == row["reverse_intervals"] and sum(costs) == total
                              for costs, total in zip(row["eta_o_nfe_by_interval"], row["consumer_gpu_nfe"]))
                          for row in records))
    else:
        checks["joint_calls"] = solves["backward_joint"] == GPU_COUNT * expected and nfe["backward_joint"] == sum(by_rank)
        if observed is not None:
            checks["baseline_trial_observation"] = all(
                len(intervals) == expected and all(any(sequence) for sequence in intervals)
                for intervals in observed.values())
    if head_setting == "1":
        expected_shapes = {(rank, width) for rank, width in enumerate(COUNTS[4])}
        actual = set(map(tuple, result["head_kernel"]["used_shapes"]))
        failed = set(map(tuple, result["head_kernel"]["failed_shapes"]))
        checks["head_on_four_rank_shapes"] = expected_shapes <= actual and not (failed & expected_shapes)
    result["checks"] = checks
    np.savez_compressed(args.output / "arrays.npz", **arrays)
    write_json(args.output / "segments.json", records)
    write_json(args.output / "result.json", result)
    print(f"wall={wall:.3f}s checks={checks}", flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


def compare(cases, output):
    runs = [(p, json.loads((p / "config.json").read_text()), json.loads((p / "result.json").read_text()))
            for p in cases]
    off = [item for item in runs if not item[1]["settings"]["reverse_eta_broadcast"]]
    on = [item for item in runs if item[1]["settings"]["reverse_eta_broadcast"]]
    if not off or not on:
        raise ValueError("Comparison requires both off and on")
    ref_dir, ref_cfg, ref = off[0]
    def controls(cfg):
        return dict(cfg, settings={k:v for k,v in cfg["settings"].items() if k != "reverse_eta_broadcast"})
    reference_segments = json.loads((ref_dir / "segments.json").read_text())
    rows = []
    with np.load(ref_dir / "arrays.npz", allow_pickle=False) as reference_arrays:
        for directory, cfg, data in runs:
            if controls(cfg) != controls(ref_cfg):
                raise ValueError(f"{directory}: config or source hashes differ beyond reverse_eta_broadcast")
            enabled = cfg["settings"]["reverse_eta_broadcast"]
            delta, exact, arrays_pass = compare_arrays(directory, reference_arrays, 1e-5)
            with np.load(directory / "arrays.npz", allow_pickle=False) as candidate:
                bitwise = {key: memoryview(np.ascontiguousarray(candidate[key])).cast("B") ==
                                memoryview(np.ascontiguousarray(reference_arrays[key])).cast("B")
                           for key in ARRAY_KEYS}
            records = json.loads((directory / "segments.json").read_text())
            checks = dict(run=all(data["checks"].values()), arrays=arrays_pass, forward_and_stop=all(
                data[key] == ref[key] for key in ("steps_evolved", "flow_time_reached", "converged",
                    "flow_termination_reason", "checkpoint_steps", "checkpoint_formats", "checkpoint_cpu_bytes")),
                same_forward_and_recompute_counts=all(data[k][p] == ref[k][p] for k in ("ode_solves","nfe")
                                                      for p in ("forward_joint","recompute_h")),
                same_segments=len(records) == len(reference_segments) and all(
                    all(r[k] == s[k] for k in ("index","reverse_intervals","recompute_intervals","producer_rank"))
                    for r,s in zip(records,reference_segments)))
            if enabled:
                eta = data["reverse_eta_metrics"]
                checks["h_plan_matches_joint_nfe_per_rank"] = all(
                    nfe == eta["h_rhs_nfe"] for nfe in ref["reverse_work_by_rank"])
                checks["segment_h_work_matches_each_control_rank"] = all(
                    all(nfe == r["eta_h_rhs_nfe"] for nfe in s["consumer_gpu_nfe"])
                    for r,s in zip(records,reference_segments))
                if ref["baseline_observed_decisions"] is not None:
                    flags = [interval for rec in records for interval in rec["eta_trial_decisions"]]
                    checks["same_trial_sequence_each_interval_rank"] = all(
                        sequence == flags for sequence in ref["baseline_observed_decisions"].values())
            else:
                checks["same_joint_calls_by_rank"] = data["reverse_work_by_rank"] == ref["reverse_work_by_rank"]
            t = data["timing"]
            rows.append(dict(path=str(directory), mode="on" if enabled else "off", wall_s=data["wall_s"],
                forward_s=t["forward_joint_s"], reverse_s=t["backward_pipeline_s"],
                h_recompute_event_s=t["h_recompute_gpu_s"], h_recompute_nfe=data["nfe"]["recompute_h"],
                d2d_bytes=data["transfers"]["d2d_bytes"], d2d_event_s=t["d2d_copy_gpu_s"],
                joint_nfe_by_rank=None if enabled else data["reverse_work_by_rank"],
                eta=data.get("reverse_eta_metrics"),
                baseline_trial_counts=({
                    rank:dict(accepted=sum(sum(v) for v in intervals),
                              rejected=sum(len(v)-sum(v) for v in intervals))
                    for rank,intervals in data["baseline_observed_decisions"].items()}
                    if data["baseline_observed_decisions"] is not None else None),
                steady_segment_median_s=data.get("steady_segment_median_s"), peak_inflight=data["peak_inflight"],
                parent_peak_reserved_bytes=data["parent_peak_reserved_bytes"], peak_allocated_bytes=data["peak_allocated_bytes"],
                peak_allocated_scope=data["peak_allocated_scope"], arrays_max_abs=delta,
                arrays_exact=exact, arrays_bitwise=bitwise, checks=checks, passed=all(checks.values())))
    medians = {mode:{field:statistics.median(r[field] for r in rows if r["mode"] == mode)
                      for field in ("wall_s","forward_s","reverse_s")} for mode in ("off","on")}
    passed = all(row["passed"] for row in rows)
    timed = passed and not ref_cfg["observe_baseline_trials"]
    summary = dict(passed=passed, performance_comparison=timed, medians=medians, runs=rows,
                   end_to_end_speedup=medians["off"]["wall_s"] / medians["on"]["wall_s"] if timed else None,
                   reverse_speedup=medians["off"]["reverse_s"] / medians["on"]["reverse_s"] if timed else None)
    write_json(output, summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "runs"}, indent=2))
    if not passed:
        raise SystemExit(1)


def main():
    args = arguments()
    if args.command == "run":
        execute(args)
    elif args.command == "compare":
        compare(args.cases, args.output)
    else:
        if args.rounds < 1:
            raise SystemExit("--rounds must be positive")
        args.output.mkdir(parents=True, exist_ok=False)
        cases = []
        order = [args.first, "on" if args.first == "off" else "off"]
        for number in range(args.rounds):
            for mode in (order if number % 2 == 0 else reversed(order)):
                out = args.output / f"r{number+1}_{mode}"
                cases.append(out)
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "run", "--source", str(args.source),
                       "--output", str(out), "--forward-executor", args.forward_executor, "--mode", mode]
                if args.head_fusion is not None:
                    cmd.extend(["--head-fusion", args.head_fusion])
                if args.full:
                    cmd.append("--full")
                elif args.intervals is not None:
                    cmd.extend(["--intervals", str(args.intervals)])
                if args.observe_baseline_trials:
                    cmd.append("--observe-baseline-trials")
                print(out, flush=True)
                with out.with_suffix(".log").open("x") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        compare(cases, args.output / "comparison.json")


if __name__ == "__main__":
    main()
