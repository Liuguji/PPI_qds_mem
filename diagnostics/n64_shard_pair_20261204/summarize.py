"""Audit six alternating n=64 shard runs and summarize paired timings, on CPU.

python summarize.py [RESULTS] [--out report.json] [--atol 1e-6]
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


COUNTS = {"a": [15, 17, 16, 16], "b": [15, 16, 17, 16]}
LABELS = [f"{variant}{rep}" for rep in range(1, 4) for variant in COUNTS]
ARRAYS = ("Density", "Imbalance", "H0_diag", "Hint", "LIOM Interactions", "dl_list", "operator_site_ids")
SHAPES = ((64,), (), (64, 64), (64,)*4, (63,), (242,), (64,))
EXACT_ARRAYS = {"dl_list", "operator_site_ids"}
OLD_DENSITY_DIFF = 2.0 ** -40
DRIVER_CHECKS = set("steps stop checkpoint_steps shards ownership no_migration grid finite segments "
                    "forward_h forward_o forward_fsal reverse_h reverse_o recompute_nfe".split())
SEGMENT_WORK = (
    "index", "start_step", "end_step", "reverse_intervals", "recompute_intervals", "recompute_nfe",
    "eta_interval_h_nfe", "eta_o_nfe_by_interval", "eta_trial_decisions", "eta_h_rhs_nfe",
    "eta_accepted_trials", "eta_rejected_trials", "eta_packets", "eta_d2d_bytes", "consumer_gpu_nfe",
)
RESULT_WORK = (
    "steps_evolved", "flow_time_reached", "flow_termination_reason", "converged", "H2_offdiag_max",
    "H4_offdiag_max", "checkpoint_steps", "checkpoint_formats", "checkpoint_cpu_bytes", "replay_steps",
    "h_recompute_steps", "nfe", "ode_solves", "derivative_cache_hits",
)


def read(path):
    return json.loads(path.read_text())


def selected(mapping, keys):
    return {key: mapping[key] for key in keys}


def controls(config):
    fixed = selected(config, ("n", "model", "sources", "runner_sha256", "monitor_sha256",
                              "settings_helper_sha256", "gpu_uuid_order", "environment", "lookahead",
                              "torch", "cuda", "tf32", "devices"))
    for key in ("settings", "warm_settings"):
        fixed[key] = {k: v for k, v in config[key].items() if k != "operator_counts"}
    return fixed


def array_metadata(folder):
    metadata = {}
    with np.load(folder / "arrays.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(ARRAYS):
            raise ValueError(f"Unexpected arrays: {archive.files}")
        for key, shape in zip(ARRAYS, SHAPES):
            a = archive[key]
            if a.shape != shape or a.dtype.kind not in "iufc" or not np.isfinite(a).all():
                raise ValueError(f"Expected finite numeric {key} with shape {shape}, got {a.shape}/{a.dtype}")
            metadata[key] = dict(shape=list(a.shape), dtype=a.dtype.str,
                                 sha256=hashlib.sha256(np.ascontiguousarray(a)).hexdigest())
        if not np.array_equal(archive["operator_site_ids"], np.arange(64)):
            raise ValueError("Incorrect operator_site_ids")
    return metadata


def compare_arrays(left, right, atol):
    values = {}
    for key in ARRAYS:
        a, b = left["arrays"][key], right["arrays"][key]
        if (a["shape"], a["dtype"]) != (b["shape"], b["dtype"]):
            values[key] = dict(bitwise=False, max_abs=None, passed=False, error="shape/dtype mismatch")
            continue
        exact = a["sha256"] == b["sha256"]
        diff = 0.0
        if not exact:
            with np.load(left["path"] / "arrays.npz", allow_pickle=False) as x, \
                 np.load(right["path"] / "arrays.npz", allow_pickle=False) as y:
                av, bv = x[key].reshape(-1), y[key].reshape(-1)
                dtype = np.complex128 if av.dtype.kind == "c" else np.float64
                for start in range(0, av.size, 1 << 18):
                    chunk = slice(start, start + (1 << 18))
                    delta = av[chunk].astype(dtype) - bv[chunk].astype(dtype)
                    diff = max(diff, float(np.abs(delta).max()))
        values[key] = dict(bitwise=exact, max_abs=diff, passed=exact if key in EXACT_ARRAYS else diff <= atol)
    return values


def sample_windows(folder, order, wall, forward_s, reverse_s):
    events = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    launch, = [e["unix_s"] for e in events if e["event"] == "launch"]
    f_end, = [e["unix_s"] for e in events if e["event"] == "forward_complete"]
    r_begin, = [e["unix_s"] for e in events if e["event"] == "reverse" and e["completed_segments"] == 0]
    wall_end = launch + wall
    f_begin, r_end = f_end - forward_s, r_begin + reverse_s
    if not (launch <= f_begin < f_end <= r_begin < r_end <= wall_end + 0.05):
        raise ValueError("Solver timings disagree with callback boundaries")
    windows = {
        "solver": [(launch, wall_end)],
        "forward": [(f_begin, f_end)],
        "reverse": [(r_begin, min(r_end, wall_end))],
        "forward_and_reverse": [(f_begin, f_end), (r_begin, min(r_end, wall_end))],
    }
    with (folder / "gpu.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = {}
    for name, spans in windows.items():
        ranks = []
        for uuid in order:
            samples = [r for r in rows if r["uuid"] == uuid and r["phase"] != "warmup"
                       and any(start <= float(r["unix_s"]) < end for start, end in spans)]
            if not samples:
                raise ValueError(f"No GPU samples for {uuid} in {name}")
            util = [float(r["utilization.gpu"]) for r in samples]
            if not all(0 <= value <= 100 for value in util):
                raise ValueError(f"Invalid utilization for {uuid}")
            ranks.append(dict(samples=len(samples), mean_util_pct=statistics.mean(util),
                              peak_used_mib=max(int(r["memory.used"]) for r in samples),
                              total_mib=int(samples[0]["memory.total"])))
        summary[name] = dict(seconds=sum(end-start for start, end in spans),
                             ranges_unix_s=spans, by_rank=ranks)
    return summary


def inspect_case(folder, label):
    if (folder / "failure.json").exists():
        failure = read(folder / "failure.json")
        raise ValueError(f"{failure['type']} in {failure['phase']}: {failure['message']}")
    status = int((folder / "exit").read_text())
    if status != 0:
        raise ValueError(f"driver exit {status}")
    c, d, seg = [read(folder / filename) for filename in ("config.json", "result.json", "segments.json")]
    counts, settings = COUNTS[label[0]], c["settings"]
    steps, k = 241, 40
    checkpoints = list(range(0, steps, k)) + [steps]
    ranges = list(zip(checkpoints, checkpoints[1:]))[::-1]
    sites = [list(range(sum(counts[:i]), sum(counts[:i+1]))) for i in range(4)]
    f, r = d["forward_eta_metrics"], d["reverse_eta_metrics"]
    timing = dict(wall_s=d["wall_s"], forward_s=d["timing"]["forward_joint_s"],
                  reverse_s=d["timing"]["backward_pipeline_s"])
    timing["other_s"] = timing["wall_s"] - timing["forward_s"] - timing["reverse_s"]
    flags = [t for s in seg for t in s["eta_trial_decisions"]]
    ft = f["accepted_trials"] + f["rejected_trials"]
    rt = r["accepted_trials"] + r["rejected_trials"]
    endpoint_calls = r["packets"] if r.get("replay_endpoint_rhs", True) else 0
    nfe = d["nfe"]
    checks = dict(
        driver_checks=DRIVER_CHECKS <= d["checks"].keys() and all(v is True for v in d["checks"].values()),
        expected_setup=c["n"] == 64 and settings["qmax"] == steps+1 and settings["ckpt_step"] == k
            and c["lookahead"] == "off" and c["tf32"] is False and settings["forward_executor"] == "eta"
            and settings["reverse_eta_broadcast"] is True and c["warm_settings"]["qmax"] == 5
            and c["warm_settings"]["ckpt_step"] == 2 and len(set(c["gpu_uuid_order"])) == 4,
        expected_counts=all(x == counts for x in (settings["operator_counts"], c["warm_settings"]["operator_counts"],
                            d["forward_batch_sizes"], d["reverse_batch_sizes"])),
        static_ownership=d["reverse_batch_site_ids"] == sites and not d["reverse_h_batch_migrated"]
            and not d["reverse_operator_rebalance_history"] and d["transfers"]["operator_redistribution_bytes"] == 0
            and all(s["operator_site_ids"] == sites and s["producer_rank"] == 0 and not s["h_batch_migrated"]
                    and s["operator_batch_sizes"] == s["operator_batch_sizes_after"] == counts for s in seg),
        endpoint=d["steps_evolved"] == steps and not d["converged"]
            and d["flow_termination_reason"] == "flow_lmax_insufficient",
        segments=d["checkpoint_steps"] == checkpoints and d["segment_count"] == len(seg)
            and [(s["start_step"], s["end_step"]) for s in seg] == ranges
            and sum(s["reverse_intervals"] for s in seg) == steps
            and all(s["index"] == i and s["reverse_intervals"] == len(s["eta_trial_decisions"])
                    == len(s["eta_interval_h_nfe"])
                    and len(s["eta_o_nfe_by_interval"]) == 4
                    and all(len(x) == s["reverse_intervals"] for x in s["eta_o_nfe_by_interval"])
                    for i, s in enumerate(seg)),
        trials=len(flags) == f["intervals"] == r["intervals"] == steps
            and all(t and all(type(v) is bool for v in t) and t[-1] for t in flags)
            and sum(sum(t) for t in flags) == r["accepted_trials"]
            and sum(len(t)-sum(t) for t in flags) == r["rejected_trials"],
        rhs_counts=f["h_rhs_nfe"] == nfe["forward_eta_h"] == 2 + 6*ft
            and f["o_rhs_nfe_by_rank"] == [1 + 6*ft]*4 and sum(f["o_rhs_nfe_by_rank"]) == nfe["forward_eta_o"]
            and f["derivative_cache_hits"] == steps-1 and sum(s["recompute_nfe"] for s in seg) == nfe["recompute_h"]
            and r["h_rhs_nfe"] == nfe["backward_eta_h"] == sum(sum(s["eta_interval_h_nfe"]) for s in seg)
            == steps + 1 + 6*rt and r["o_rhs_nfe_by_rank"] == [endpoint_calls + 6*rt]*4
            and r["o_rhs_nfe_by_rank"] == [sum(sum(s["eta_o_nfe_by_interval"][i]) for s in seg) for i in range(4)]
            and sum(r["o_rhs_nfe_by_rank"]) == nfe["backward_eta_o"],
        timing=all(math.isfinite(v) and v >= 0 for v in timing.values()),
    )
    work = selected(d, RESULT_WORK)
    eta_keys = ("intervals", "h_rhs_nfe", "o_rhs_nfe_by_rank", "accepted_trials", "rejected_trials",
                "packets", "packet_depth", "d2d_bytes")
    work.update(forward_eta=selected(f, eta_keys + ("derivative_cache_hits", "final_h_d2d_bytes")),
                reverse_eta=selected(r, eta_keys), segments=[selected(s, SEGMENT_WORK) for s in seg])
    arrays = array_metadata(folder)
    windows = sample_windows(folder, c["gpu_uuid_order"], timing["wall_s"], timing["forward_s"], timing["reverse_s"])
    last_rank = [max(range(4), key=s["consumer_gpu_finished_s"].__getitem__) for s in seg]
    full_segments = [s for s in seg if s["reverse_intervals"] == k]
    finish_spread_ms = [1000 * (max(s["consumer_gpu_finished_s"]) - min(s["consumer_gpu_finished_s"]))
                        for s in full_segments]
    gap = sum(max(0.0, min(s["h_submitted_s"], min(s["consumer_gpu_started_s"][1:]))
                  - max(s["producer_started_s"], max(prev["consumer_gpu_finished_s"][1:])))
              for prev, s in zip(seg, seg[1:]))
    fixed = controls(c)
    control_sha = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
    row = dict(counts=counts, driver_checks=d["checks"], checks=checks, timing=timing, gpu_windows=windows,
               gpu_uuid_order=c["gpu_uuid_order"], forward_eta=work["forward_eta"], reverse_eta=work["reverse_eta"],
               nfe=work["nfe"], checkpoint_steps=d["checkpoint_steps"], arrays=arrays,
               last_consumer_by_segment=last_rank, full_segment_median_finish_spread_ms=statistics.median(finish_spread_ms),
               peers_idle_during_h_between_segments_s=gap,
               runner_sha256=c["runner_sha256"], fixed_controls_sha256=control_sha)
    return dict(path=folder, arrays=arrays, controls=fixed, work=work, row=row)


def compare(left, right, atol):
    changed_controls = [k for k in left["controls"] if left["controls"][k] != right["controls"][k]]
    changed_work = [k for k in left["work"] if left["work"][k] != right["work"][k]]
    arrays = compare_arrays(left, right, atol)
    density = arrays["Density"]["max_abs"]
    return dict(controls_differ=changed_controls, work_differ=changed_work, arrays=arrays,
                density_above_historical_difference=None if density is None else density > OLD_DENSITY_DIFF,
                all_bitwise=all(a["bitwise"] for a in arrays.values()),
                passed=not changed_controls and not changed_work and all(a["passed"] for a in arrays.values()))


def summarize(root, atol):
    runs, rows, comparisons, pairs = {}, {}, {}, []
    errors = (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile)
    for label in LABELS:
        try:
            runs[label] = inspect_case(root / label, label)
            rows[label] = runs[label]["row"]
        except errors as exc:
            rows[label] = dict(error=str(exc))
    for a, b in (("a1", "a2"), ("a1", "a3"), ("b1", "b2"), ("b1", "b3"),
                 ("a1", "b1"), ("a2", "b2"), ("a3", "b3")):
        if a not in runs or b not in runs:
            continue
        pair = f"{a}/{b}"
        try:
            comparisons[pair] = compare(runs[a], runs[b], atol)
        except errors as exc:
            comparisons[pair] = dict(error=str(exc), passed=False)
        if a[0] != b[0]:
            ta, tb = rows[a]["timing"], rows[b]["timing"]
            delta = {k: ta[k]-tb[k] for k in ta}
            pairs.append(dict(pair=pair, a_minus_b_s=delta, b_wall_reduction_pct=100*delta["wall_s"]/ta["wall_s"]))
    valid = (len(runs) == 6 and len(comparisons) == 7 and all(all(x["row"]["checks"].values()) for x in runs.values())
             and all(x["passed"] for x in comparisons.values()))
    paired_stats = {}
    if len(pairs) == 3:
        for k in pairs[0]["a_minus_b_s"]:
            values = [p["a_minus_b_s"][k] for p in pairs]
            paired_stats[k] = dict(mean=statistics.mean(values), median=statistics.median(values),
                                   min=min(values), max=max(values), b_faster_pairs=sum(v > 0 for v in values))
    return dict(passed=valid, runs=rows, comparisons=comparisons, pairs=pairs, paired_a_minus_b_s=paired_stats,
                numerical_policy=dict(atol=atol, rtol=0, exact_arrays=sorted(EXACT_ARRAYS),
                                      historical_density_max_abs=OLD_DENSITY_DIFF,
                                      historical_comparison="Older even split versus [15,17,16,16]; observation only."),
                interpretation=[
                    "wall_s runs from the warmed solver call through four-device synchronization, before output archive.",
                    "solver samples are bounded by the launch log timestamp plus wall_s. Forward and reverse compute "
                    "windows use callback timestamps and the corresponding phase durations. Edges are approximate "
                    "at the sampling cadence. forward_and_reverse pools their samples per GPU.",
                    "Mean utilization is the arithmetic mean of recorded device utilization samples. Peak MiB is "
                    "sampled board memory, ordered by gpu_uuid_order. Device utilization includes any external activity.",
                    "Work comparison includes forward acceptance/rejection totals and exact per-interval reverse "
                    "trial decisions and per-rank NFE. The driver does not archive individual forward trial decisions.",
                    "Positive paired A minus B seconds mean B was faster. Three A-then-B pairs have a fixed order.",
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    report = summarize(args.results, args.atol)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(payload + "\n")
    else:
        print(payload)
    raise SystemExit(0 if report["passed"] else 1)
