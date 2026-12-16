"""Paired n=49 solves on the production grid, with a single-card scaling reference."""

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HELPERS = ROOT / "diagnostics/n49_scaling_opt_20261203"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HELPERS))
from compare import compare_arrays, load_run  # noqa: E402
from run_case import ARRAY_KEYS, COUNTS, MODEL, digest, settings_for, write_json  # noqa: E402


FIELDS = (
    "nfe",
    "ode_solves",
    "timing",
    "steps_evolved",
    "flow_time_reached",
    "flow_termination_reason",
    "converged",
    "forward_batch_sizes",
    "forward_sampling_owner",
    "forward_executor",
    "forward_process_workers",
    "forward_process_startup_s",
    "forward_process_handoff_s",
    "checkpoint_steps",
    "checkpoint_formats",
    "checkpoint_cpu_bytes",
    "derivative_cache_hits",
    "transfers",
    "reverse_eta_metrics",
    "peak_allocated_bytes",
    "H2_offdiag_max",
    "H4_offdiag_max",
)
ENDPOINT = (
    "steps_evolved",
    "flow_time_reached",
    "flow_termination_reason",
    "converged",
    "H2_offdiag_max",
    "H4_offdiag_max",
    "checkpoint_cpu_bytes",
)
SCHEDULE = {
    "gpu_ids",
    "operator_counts",
    "forward_executor",
    "forward_process_window",
    "segment_slots",
    "max_segment_slots",
    "reverse_eta_broadcast",
}


@contextmanager
def observe_thread_shards(pipeline, nranks, enabled):
    """Read the existing solver's per-rank counters for replicated threaded forward."""
    counts = [dict(nfe=0, solves=0, derivative_cache_hits=0) for _ in range(nranks)]
    if not enabled:
        yield None
        return
    factory = pipeline._make_interval_solver

    def observed_factory(**kwargs):
        solve = factory(**kwargs)

        def observed(rhs, state, delta, phase):
            if phase != "forward_joint":
                return solve(rhs, state, delta, phase)
            device = state[0].device
            before = rhs.calls
            reused = (phase, str(device)) in kwargs["previous_derivatives"]
            endpoint = solve(rhs, state, delta, phase)
            local = counts[device.index]
            local["nfe"] += rhs.calls - before
            local["solves"] += 1
            local["derivative_cache_hits"] += int(reused)
            return endpoint

        return observed

    with patch.object(pipeline, "_make_interval_solver", observed_factory):
        yield counts


def forward_work(data):
    eta = data.get("forward_eta_metrics")
    ranks = len(data["forward_batch_sizes"])
    if eta is not None:
        return dict(
            kind="shared_eta",
            h_by_rank=[
                eta["h_rhs_nfe"] if i == data["forward_sampling_owner"] else 0 for i in range(ranks)
            ],
            o_by_rank=eta["o_rhs_nfe_by_rank"],
            controller_nfe=eta["h_rhs_nfe"],
            controller_fsal=eta["derivative_cache_hits"],
            trials=eta["accepted_trials"] + eta["rejected_trials"],
        )
    observed = data.get("thread_forward_by_rank")
    aggregate = dict(
        nfe=data["nfe"]["forward_joint"],
        solves=data["ode_solves"]["forward_joint"],
        derivative_cache_hits=data.get("derivative_cache_hits", {}).get("forward_joint"),
    )
    if observed is None and ranks == 1:
        observed = [aggregate]
    workers = data.get("forward_process_workers", {})
    if observed is None and workers:
        owner = data["forward_sampling_owner"]
        if set(map(int, workers)) == set(range(ranks)) - {owner}:
            observed = [workers.get(str(i)) for i in range(ranks)]
            observed[owner] = {
                k: v - sum(w[k] for w in workers.values()) if v is not None else None
                for k, v in aggregate.items()
            }
    # Older multi-thread artifacts have only an aggregate. Never divide it to
    # fabricate evidence for equal per-rank work.
    values = [row["nfe"] for row in observed] if observed is not None else None
    return dict(
        kind="replicated_joint",
        h_by_rank=values,
        o_by_rank=values,
        controller_nfe=values[data["forward_sampling_owner"]] if values else None,
        fsal_by_rank=[r["derivative_cache_hits"] for r in observed] if observed else None,
        solves_by_rank=[r["solves"] for r in observed] if observed else None,
    )


def reverse_work(data):
    eta = data.get("reverse_eta_metrics")
    observed = data.get("reverse_nfe_by_rank", data.get("reverse_work_by_rank"))
    if eta:
        return dict(
            kind="shared_eta",
            controller_nfe=eta["h_rhs_nfe"],
            h_by_rank=[eta["h_rhs_nfe"]] + [0] * (len(eta["o_rhs_nfe_by_rank"]) - 1),
            o_by_rank=eta["o_rhs_nfe_by_rank"],
            observed_segments_o_by_rank=observed,
            trials=eta["accepted_trials"] + eta["rejected_trials"],
            packets=eta["packets"],
        )
    if observed is None and len(data["forward_batch_sizes"]) == 1:
        observed = [data["nfe"]["backward_joint"]]
    return dict(
        kind="replicated_joint",
        controller_nfe=observed[0] if observed else None,
        h_by_rank=observed,
        o_by_rank=observed,
    )


def work_checks(data, *, old=False):
    f, r = forward_work(data), reverse_work(data)
    nfe, solves = data["nfe"], data["ode_solves"]
    steps, ranks = data["steps_evolved"], len(data["forward_batch_sizes"])
    hits = data.get("derivative_cache_hits", {})
    checks = {}
    if f["kind"] == "shared_eta":
        costs = 6 * f["trials"]
        checks.update(
            forward_h=f["controller_nfe"] == nfe["forward_eta_h"] == 2 + costs,
            forward_o=f["o_by_rank"] == [1 + costs] * ranks
            and sum(f["o_by_rank"]) == nfe["forward_eta_o"],
            forward_fsal=f["controller_fsal"] == hits.get("forward_eta_h") == steps - 1,
            forward_solves=solves["forward_eta_h"] == steps
            and solves["forward_eta_o"] == ranks * steps,
            no_forward_joint=nfe["forward_joint"] == solves["forward_joint"] == 0,
        )
    else:
        checks.update(
            forward_h_o=f["h_by_rank"] is not None
            and sum(f["h_by_rank"]) == nfe["forward_joint"]
            and len(set(f["h_by_rank"])) == 1,
            forward_solves=f["solves_by_rank"] == [steps] * ranks,
            forward_fsal=f["fsal_by_rank"] == [steps - 1] * ranks
            and hits.get("forward_joint") == ranks * (steps - 1),
        )
    if r["kind"] == "shared_eta":
        # Legacy runs also evaluated one unused operator derivative per packet.
        endpoint_rhs = data["reverse_eta_metrics"].get("replay_endpoint_rhs", True)
        expected_o = 6 * r["trials"] + (r["packets"] if endpoint_rhs else 0)
        checks.update(
            reverse_h=r["controller_nfe"] == nfe["backward_eta_h"] == 6 * r["trials"] + steps + 1,
            reverse_o=r["o_by_rank"] == [expected_o] * ranks
            and sum(r["o_by_rank"]) == nfe["backward_eta_o"],
            reverse_solves=solves["backward_eta_h"] == steps
            and solves["backward_eta_o"] == ranks * steps,
            no_reverse_joint=nfe["backward_joint"] == solves["backward_joint"] == 0,
        )
        if not old or r["observed_segments_o_by_rank"] is not None:
            checks["reverse_segment_counts"] = r["o_by_rank"] == r["observed_segments_o_by_rank"]
    else:
        checks["reverse_joint"] = (
            r["o_by_rank"] is not None
            and sum(r["o_by_rank"]) == nfe["backward_joint"]
            and solves["backward_joint"] == steps * ranks
        )
    checks["reverse_outer_fsal"] = hits.get("backward_joint") == 0
    return checks


def run(args):
    import torch
    from flow_imb_optimized import pipeline
    from flow_imb_optimized.kernels import head_middle

    devices = torch.cuda.device_count()
    if devices != args.cards or (devices == 1 and (args.executor != "thread" or args.window != 1)):
        raise ValueError("Select the specified physical GPU(s) before launching the interpreter")
    if os.environ.get("QDS_N49_FUSED_HEAD") != "1":
        raise ValueError("Set QDS_N49_FUSED_HEAD=1 for the frozen n=49 comparison")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = settings_for(devices, args.executor, 2)
    settings["reverse_eta_broadcast"] = devices > 1
    if "forward_process_window" in inspect.signature(pipeline.flow_imb_memory_pipeline).parameters:
        settings["forward_process_window"] = args.window
    elif args.window != 1:
        raise ValueError("This solver checkout only supports the original process window of 1")
    if args.intervals is not None:
        if not 1 <= args.intervals < 6352:
            raise ValueError("Use a prefix of 1..6351 or omit --intervals for natural convergence")
        settings["qmax"] = args.intervals + 1
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    sources = {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted((ROOT / "flow_imb_optimized").rglob("*.py"))
        if "tests" not in p.parts
    }
    config = dict(
        n=49,
        model=MODEL,
        settings=settings,
        intervals=args.intervals,
        devices=os.environ["CUDA_VISIBLE_DEVICES"],
        torch=str(torch.__version__),
        device_info=[str(torch.cuda.get_device_properties(i)) for i in range(devices)],
        cuda=str(torch.version.cuda),
        allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
        tf32=False,
        head=True,
        cpu_threads=1,
        sources=sources,
        runner=digest(Path(__file__)),
        helper_sha256={name: digest(HELPERS / name) for name in ("run_case.py", "compare.py")},
    )
    write_json(out / "config.json", config)
    pipeline.flow_imb_memory_pipeline(49, MODEL, **dict(settings, qmax=5, ckpt_step=2))
    for i in range(devices):
        torch.cuda.synchronize(i)
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(i)
    head_middle.reset_used_shapes()
    samples = []

    def progress(event):
        if event["phase"] == "forward":
            samples.append([event["step"], event["elapsed_s"]])
            if event["step"] % 800 == 0:
                print("forward", *samples[-1], flush=True)
        elif event["phase"] == "reverse" and event.get("completed_segments", 0) % 20 == 0:
            print("reverse", event.get("completed_segments"), event["elapsed_s"], flush=True)

    with observe_thread_shards(
        pipeline, devices, args.executor == "thread" and devices > 1
    ) as shards:
        start = time.perf_counter()
        result = pipeline.flow_imb_memory_pipeline(
            49, MODEL, progress_callback=progress, **settings
        )
        for i in range(devices):
            torch.cuda.synchronize(i)
        elapsed = time.perf_counter() - start
    arrays = {name: np.asarray(result[name]) for name in ARRAY_KEYS[:-1]}
    arrays["operator_site_ids"] = np.concatenate(result["operator_site_ids"]).astype(np.int64)
    data = {name: result[name] for name in FIELDS}
    data["forward_process_window"] = result.get("forward_process_window", 1)
    data.update(
        wall_s=elapsed,
        forward_progress=samples,
        head_shapes=head_middle.used_shapes(),
        failed_head_shapes=head_middle.failed_shapes(),
        forward_eta_metrics=result.get("forward_eta_metrics"),
        thread_forward_by_rank=shards,
        operator_site_ids=result["operator_site_ids"],
    )
    rows = result["reverse_segment_records"]
    data["reverse_nfe_by_rank"] = [
        sum(r["consumer_gpu_nfe"][rank] for r in rows) for rank in range(devices)
    ]
    steps = args.intervals or 6352
    widths = COUNTS[devices]
    checks = dict(
        steps=result["steps_evolved"] == steps,
        reason=result["flow_termination_reason"]
        == ("h2_cutoff" if args.intervals is None else "flow_lmax_insufficient"),
        convergence=result["converged"] == (args.intervals is None),
        shard=result["forward_batch_sizes"] == widths,
        target_sites=np.array_equal(arrays["operator_site_ids"], np.arange(49)),
        finite=all(np.isfinite(a).all() for a in arrays.values()),
        no_migration=result["transfers"]["operator_redistribution_bytes"] == 0,
        matched_head=devices == 1 or set(head_middle.used_shapes()) == set(enumerate(widths)),
        no_head_fallback=not head_middle.failed_shapes(),
        reverse=(result["reverse_eta_metrics"] is not None) == (devices == 4),
        **work_checks(data),
    )
    data["checks"] = {k: bool(v) for k, v in checks.items()}
    np.savez_compressed(out / "arrays.npz", **arrays)
    write_json(out / "result.json", data)
    print(
        "wall",
        round(elapsed, 3),
        "forward",
        round(result["timing"]["forward_joint_s"], 3),
        "valid",
        all(checks.values()),
        flush=True,
    )
    if not all(checks.values()):
        raise SystemExit(1)


def source_manifest(cfg):
    return {k: v for k, v in cfg.get("sources", {}).items() if "tests" not in Path(k).parts}


def source_id(sources):
    return (
        hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        if sources
        else None
    )


def compare_case(path, cfg, data, ref_path, ref_cfg, ref_data, *, single=False):
    with np.load(ref_path / "arrays.npz", allow_pickle=False) as ref:
        errors, _, passed = compare_arrays(path, ref, 1e-6)
        with np.load(path / "arrays.npz", allow_pickle=False) as actual:
            bits = {k: actual[k].tobytes() == ref[k].tobytes() for k in ARRAY_KEYS}
    manifest, reference_manifest = source_manifest(cfg), source_manifest(ref_cfg)
    changed = sorted(
        k
        for k in manifest.keys() | reference_manifest.keys()
        if manifest.get(k) != reference_manifest.get(k)
    )
    ignored = SCHEDULE if single else {"forward_executor", "forward_process_window"}

    def options(config):
        return {k: v for k, v in config["settings"].items() if k not in ignored}

    f, rf = forward_work(data), forward_work(ref_data)
    r, rr = reverse_work(data), reverse_work(ref_data)
    ref_nfe, nfe = ref_data["nfe"], data["nfe"]
    ref_hits = ref_data.get("derivative_cache_hits", {})
    hits = data.get("derivative_cache_hits", {})
    has_runner = bool(cfg.get("runner") and ref_cfg.get("runner"))
    is_history = single and (bool(changed) or not has_runner or cfg["runner"] != ref_cfg["runner"])
    known = data.get("checks", {})
    endpoint_keys = [k for k in ENDPOINT if k in ref_data and k in data]

    def physical_id(config):
        return (config.get("visible") or config.get("devices", "")).split(",")

    ref_ids, case_ids = physical_id(ref_cfg), physical_id(cfg)

    def runtime(c):
        return (
            c.get("torch", c.get("torch_version")),
            c.get("cuda", c.get("cuda_version")),
            c.get("allocator"),
            c.get("tf32"),
            c.get("cpu_threads"),
            c.get("head", c.get("head_env", {}).get("QDS_N49_FUSED_HEAD") == "1"),
        )

    ref_device = ref_cfg.get("device_info")
    device = cfg.get("device_info")
    checks = dict(
        own=bool(known) and all(known.values()),
        reference_valid=bool(
            ref_data.get("valid") or (ref_data.get("checks") and all(ref_data["checks"].values()))
        ),
        inputs=cfg.get("n", 49) == ref_cfg.get("n", 49) == 49
        and cfg["model"] == ref_cfg["model"]
        and cfg["intervals"] == ref_cfg["intervals"]
        and options(cfg) == options(ref_cfg),
        same_source=bool(manifest) and manifest == reference_manifest,
        same_runner=has_runner
        and cfg["runner"] == ref_cfg["runner"]
        and cfg.get("helper_sha256") == ref_cfg.get("helper_sha256"),
        runtime=runtime(cfg) == runtime(ref_cfg),
        device_order=(case_ids[:1] == ref_ids if single else case_ids == ref_ids)
        and (
            not ref_device
            or not device
            or (device[:1] == ref_device if single else device == ref_device)
        ),
        outputs=passed,
        endpoint=all(data[k] == ref_data[k] for k in endpoint_keys),
        forward_work=f["controller_nfe"] is not None
        and f["controller_nfe"] == rf["controller_nfe"],
        reverse_work=r["controller_nfe"] is not None
        and r["controller_nfe"] == rr["controller_nfe"],
        recompute_work=nfe["recompute_h"] == ref_nfe["recompute_h"]
        and data["ode_solves"]["recompute_h"] == ref_data["ode_solves"]["recompute_h"],
    )
    if not single:
        checks["same_reverse_shards"] = (
            r["o_by_rank"] == rr["o_by_rank"] and r["o_by_rank"] is not None
        )
        checks["same_reverse_trials"] = data.get("reverse_eta_metrics") == ref_data.get(
            "reverse_eta_metrics"
        )
        checks["same_checkpoint_layout"] = all(
            data[k] == ref_data[k]
            for k in ("checkpoint_steps", "checkpoint_formats", "forward_batch_sizes")
        )
    if ref_hits:
        checks["same_recompute_fsal"] = hits.get("recompute_h") == ref_hits.get("recompute_h")
    checks.update(work_checks(data, old="thread_forward_by_rank" not in data))
    if single and not is_history:
        checks["single_checkpoint_layout"] = all(
            data[k] == ref_data[k] for k in ("checkpoint_steps", "checkpoint_formats")
        )
        checks["validated_single_card"] = ref_data["forward_batch_sizes"] == [49] and ref_cfg[
            "settings"
        ]["gpu_ids"] == [0]
        checks.update({f"single_{key}": v for key, v in work_checks(ref_data).items()})
    return dict(
        source_sha256=source_id(manifest),
        reference_source_sha256=source_id(reference_manifest),
        changed_sources=changed,
        runner_sha256=cfg.get("runner"),
        reference_runner_sha256=ref_cfg.get("runner"),
        reference_scope="historical" if is_history else "paired",
        checks=checks,
        endpoint={k: [ref_data[k], data[k]] for k in endpoint_keys},
        arrays_max_abs=errors,
        arrays_bitwise=bits,
        forward_work=f,
        reverse_work=r,
        reference_forward_work=rf,
        reference_reverse_work=rr,
        derivative_cache_hits=hits,
        reference_derivative_cache_hits=ref_hits,
        reference_wall_s=ref_data["wall_s"],
        wall_speedup=ref_data["wall_s"] / data["wall_s"],
        forward_speedup=ref_data["timing"]["forward_joint_s"] / data["timing"]["forward_joint_s"],
    )


def compare(args):
    reference = args.cases[0]
    base_cfg, base = load_run(reference)
    if args.single is not None:
        single_cfg, single = load_run(args.single)
        if single_cfg["settings"]["gpu_ids"] != [0] or single["forward_batch_sizes"] != [49]:
            raise ValueError("--single must be a single-GPU n=49 run")
    rows = []
    for path in args.cases:
        cfg, data = load_run(path)
        pair = compare_case(path, cfg, data, reference, base_cfg, base)
        timings, samples = data["timing"], data.get("forward_progress", [])
        steady = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(samples, samples[1:])]
        row = dict(
            case=path.name,
            executor=data["forward_executor"],
            window=data["forward_process_window"],
            wall_s=data["wall_s"],
            forward_s=timings["forward_joint_s"],
            reverse_s=timings["backward_pipeline_s"],
            time_evo_s=timings["time_evo_s"],
            steady_checkpoint_s_per_interval=statistics.median(steady) if steady else None,
            startup_s=data["forward_process_startup_s"],
            handoff_s=data["forward_process_handoff_s"],
            **pair,
        )
        if args.single is not None:
            comparison = compare_case(path, cfg, data, args.single, single_cfg, single, single=True)
            row["single"] = comparison
            if comparison["reference_scope"] == "paired":
                row["checks"]["single_comparison"] = all(comparison["checks"].values())
        rows.append(row)
    valid = all(all(row["checks"].values()) for row in rows)
    write_json(
        args.output,
        dict(
            passed=valid,
            reference=reference.name,
            single=str(args.single) if args.single else None,
            rows=rows,
        ),
    )
    print(json.dumps([(r["case"], round(r["wall_s"], 3), r["checks"]) for r in rows]))
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--cards", type=int, choices=(1, 4), default=4)
    p.add_argument("--executor", choices=("thread", "process", "eta"), required=True)
    p.add_argument("--window", type=int, default=1)
    p.add_argument("--intervals", type=int)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("cases", type=Path, nargs="+")
    p.add_argument(
        "--single",
        type=Path,
        help="Compare against a 1-GPU solve; foreign or older runners are labeled historical",
    )
    p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (run if args.command == "run" else compare)(args)
