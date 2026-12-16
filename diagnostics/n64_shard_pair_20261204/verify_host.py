"""Audit a single host2 anchor run against the three same-shard A repeats on CPU."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import summarize


A_LABELS = ("a1", "a2", "a3")
HOST = "host2"
STRIDE_ENV = "QDS_N64_HOST_ANCHOR_STRIDE"
PIPELINE = "flow_imb_optimized/pipeline.py"
HELPER = "flow_imb_optimized/_host_anchor_candidate.py"
H_BYTES = 4 * (64**4 + 64**2)
BASE_SHA = "635178d68056793783c3eb772aacbbbc365c7380e4041e857ec3cb4f08dd85d9"
HOST_SHA = "1067ad4bc56d0b790bc8d56db46c8079cf774ab9214db6fd1707fc77df1cd961"


def load_run(root, label):
    folder = root / label
    # The existing inspector validates the A sharding and calls array_metadata
    # and sample_windows on the actual seven arrays and per-rank hardware log.
    case = summarize.inspect_case(folder, "a")
    cfg, raw, segments, memory = (summarize.read(folder / name) for name in
                                  ("config.json", "result.json", "segments.json", "memory.json"))
    with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
        grid = np.r_[0., np.logspace(-3, 3, 9999)][:242]
        case["row"]["checks"]["exact_original_grid"] = np.array_equal(arrays["dl_list"], grid)
    settings = cfg["settings"]
    case["row"]["checks"]["same_problem"] = (
        cfg["model"].get("seed") == 42 and settings["flow_grid_size"] == 10000
        and settings["ode_error_control"] == "hamiltonian" and settings["solver"] == "dopri5"
        and settings["rtol"] == settings["atol"] == 1e-6 and settings["check_operator_finite"]
        and settings["segment_slots"] == 2 and raw["forward_sampling_owner"] == raw["reverse_h_recompute_gpu_id"] == 0)
    case["row"]["checks"]["replay_work"] = (
        raw["replay_steps"] == 241 and raw["checkpoint_count"] == 8
        and raw["h_recompute_steps"] == raw["ode_solves"]["recompute_h"]
        == sum(s["recompute_intervals"] for s in segments) == (120 if label == HOST else 234))
    case["row"]["timing"].update({k: raw["timing"][k] for k in
                                  ("time_evo_s", "h_recompute_gpu_s", "h2d_copy_gpu_s", "checkpoint_encode_s")})
    case["row"].update(allocator_peaks_bytes=memory["all_phases_peaks"],
                       allocator_phase_endpoints=memory["phase_endpoints"], transfers=raw["transfers"],
                       original_checkpoint_bytes=raw["checkpoint_cpu_bytes"], ode_solves=raw["ode_solves"],
                       derivative_cache_hits=raw["derivative_cache_hits"])
    return case, cfg, raw, segments


def per_run_comparison(base, candidate, atol, baseline_repeat=False):
    a, ac, ar, seg_a = base
    b, bc, br, seg_b = candidate
    source_diff = sorted(k for k in ac["sources"].keys() | bc["sources"].keys()
                         if ac["sources"].get(k) != bc["sources"].get(k))
    env_diff = sorted(k for k in ac["environment"].keys() | bc["environment"].keys()
                      if ac["environment"].get(k) != bc["environment"].get(k))
    controls_diff = [k for k in a["controls"] if k not in ("sources", "environment")
                     and a["controls"][k] != b["controls"][k]]
    work_keys = set(summarize.RESULT_WORK) - {"h_recompute_steps", "derivative_cache_hits", "nfe", "ode_solves"}
    work_diff = [k for k in sorted(work_keys) if ar[k] != br[k]]
    for k in ("nfe", "ode_solves", "derivative_cache_hits"):
        if {x:y for x,y in ar[k].items() if x != "recompute_h"} != {x:y for x,y in br[k].items() if x != "recompute_h"}:
            work_diff.append(k)
    for key in ("forward_eta", "reverse_eta"):
        if a["work"][key] != b["work"][key]:
            work_diff.append(key)
    segment_keys = [k for k in summarize.SEGMENT_WORK if k not in ("recompute_intervals", "recompute_nfe")]
    changed_segments = [i for i, (left, right) in enumerate(zip(seg_a, seg_b))
                        if any(left[k] != right[k] for k in segment_keys)]
    arrays = summarize.compare_arrays(a, b, atol)
    reduced = {k: br["transfers"][k] - br["transfers"].get("host_anchor_" + k, 0)
               for k in ("h2d_bytes", "d2h_bytes")}
    # After removing the additional H archive, original transfers still match for every category.
    expected_transfers = {k: reduced.get(k, br["transfers"].get(k)) for k in ar["transfers"]}
    config_ok = not source_diff and not env_diff if baseline_repeat else (
        source_diff == sorted((PIPELINE, HELPER)) and env_diff == [STRIDE_ENV]
        and ac["environment"].get(STRIDE_ENV, "0") == "0" and bc["environment"].get(STRIDE_ENV) == "2"
        and ac["sources"].get(PIPELINE) == BASE_SHA and bc["sources"].get(PIPELINE) == HOST_SHA
        and bc["sources"].get(HELPER) == hashlib.sha256(
            Path(__file__).with_name("host_anchor_candidate.py").read_bytes()).hexdigest())
    checks = dict(only_intended_source_and_env=config_ok, same_controls=not controls_diff,
                  same_endpoint_and_eta_work=not work_diff, same_reverse_interval_decisions=not changed_segments,
                  original_transfers_equal=expected_transfers == ar["transfers"],
                  seven_arrays_pass=all(v["passed"] for v in arrays.values()))
    if baseline_repeat:
        checks["same_original_recompute"] = a["work"] == b["work"]
    return dict(passed=all(checks.values()), checks=checks, arrays=arrays,
                all_bitwise=all(v["bitwise"] for v in arrays.values()), source_diff=source_diff,
                env_diff=env_diff, controls_diff=controls_diff, work_diff=work_diff,
                changed_segment_indices=changed_segments, transfers_without_auxiliary_archive=expected_transfers)


def load_sidecar(root, name, required=True):
    for p in (root / name, root.parent / name):
        if p.is_file():
            return summarize.read(p), str(p)
    if required:
        raise FileNotFoundError(f"{name} missing from {root} and its parent")
    return {}, None


def host_accounting(host, resources):
    _, cfg, result, segments = host
    aux = result["forward_eta_metrics"]["host_anchor_archive"]
    trs = result["transfers"]
    frames = [len([i for i in range(s["start_step"] + 1, s["end_step"]) if i % 2 == 0]) for s in segments]
    actual_frames = [s["host_anchor_restores"] for s in segments]
    seed_bytes, rem = divmod(aux["retained_host_bytes"] - 114 * H_BYTES, 114)
    frame_bytes = H_BYTES + seed_bytes
    checks = dict(frames=actual_frames == frames and sum(frames) == 114
                  and aux["retained_frames"] == aux["restored_frames"] == 114 and aux["discarded_terminal"] == 0,
                  original_interiors_per_segment=all(s["recompute_intervals"] + n == s["end_step"] - s["start_step"] - 1
                                                     for s, n in zip(segments, frames)),
                  stride_and_seed=aux["stride"] == 2 and aux["boundary_stride"] == 40
                  and aux["seed_policy"] == "forward_last_dt_and_recompute_f0"
                  and rem == 0 and seed_bytes == 8,
                  transfers=all(s["host_anchor_h2d_bytes"] == frame_bytes*n for s,n in zip(segments, frames))
                  and aux["captured_bytes"] == aux["retained_host_bytes"] == aux["restored_bytes"]
                  == trs["host_anchor_d2h_bytes"] == trs["host_anchor_h2d_bytes"]
                  == sum(s["host_anchor_h2d_bytes"] for s in segments),
                  archive_timing=aux["h_prepare_timing_includes_auxiliary_h2d"] is True
                  and math.isclose(sum(s["host_anchor_h2d_gpu_s"] for s in segments), aux["h2d_gpu_s"])
                  and aux["h2d_gpu_s"] > 0 and aux["d2h_blocking_wall_s"] > 0,
                  process_rss=resources["solver_pid"] == cfg["solver_pid"] and resources["exit_code"] == 0
                  and resources["solver_max_rss_kib"] > 0 and resources["expected_host_h_bytes"] == 114*H_BYTES)
    return dict(checks=checks, archive=aux, per_segment_restores=actual_frames, step_seed_bytes_per_frame=seed_bytes,
                independently_computed_h_tensor_bytes=114*H_BYTES, host_resources=resources)


def verify(root, atol):
    runs = {label: load_run(root, label) for label in (*A_LABELS, HOST)}
    resources, rss_path = load_sidecar(root, "host_resources.json")
    rss_a, sampled_path = load_sidecar(root, "sampled_rss.json", required=False)
    accounting = host_accounting(runs[HOST], resources)
    comparisons = {f"{label}/{HOST}": per_run_comparison(runs[label], runs[HOST], atol) for label in A_LABELS}
    for label in A_LABELS[1:]:
        comparisons[f"a1/{label}"] = per_run_comparison(runs["a1"], runs[label], atol, baseline_repeat=True)
    rows = {label: run[0]["row"] for label,run in runs.items()}
    for label in A_LABELS:
        rss = rss_a.get(label)
        if rss is not None:
            rows[label]["checks"]["rss_identity"] = (
                rss["case"] == label and rss["solver_pid"] == runs[label][1]["solver_pid"] and rss["max_rss_kib"] > 0)
        rows[label]["sampled_rss_hwm"] = rss
    timing = {}
    for key,value in rows[HOST]["timing"].items():
        baseline_values = [rows[k]["timing"][key] for k in A_LABELS]
        median = statistics.median(baseline_values)
        timing[key] = dict(a_runs=baseline_values, a_median=median, host2=value, host2_minus_a_median=value-median,
                           host2_reduction_pct=100*(median-value)/median if median else None)
    work = {label: dict(h_rebuild_solves=run[2]["h_recompute_steps"], h_rebuild_nfe=run[2]["nfe"]["recompute_h"],
                        h_rebuild_fsal_hits=run[2]["derivative_cache_hits"]["recompute_h"],
                        segment_h_solves=[s["recompute_intervals"] for s in run[3]],
                        segment_h_nfe=[s["recompute_nfe"] for s in run[3]],
                        h2d_bytes=run[2]["transfers"]["h2d_bytes"],
                        aux_h2d_bytes=run[2]["transfers"].get("host_anchor_h2d_bytes", 0))
            for label,run in runs.items()}
    valid = all(all(r["checks"].values()) for r in rows.values())
    return dict(passed=valid and all(accounting["checks"].values()) and all(c["passed"] for c in comparisons.values()),
                rows=rows, comparisons=comparisons, timing=timing, recompute_work=work, host_accounting=accounting,
                host_resources_path=rss_path, sampled_reference_rss_path=sampled_path,
                policy=dict(atol=atol, rtol=0, exact_arrays=sorted(summarize.EXACT_ARRAYS),
                            comparison="One host2 versus median of three A runs. Each array is independently checked against each A.",
                            host_memory="Linux wait4 solver high-water RSS includes warmup. A samples, when available, are procfs high-water lower bounds.",
                            forward_work="Forward trial totals and FSAL are archived; reverse trial decisions and per-rank NFE are checked interval by interval.",
                            timing="H rebuild timing includes restored anchors. Auxiliary H2D GPU and blocking D2H wall times are separately reported."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    try:
        report = verify(args.results, args.atol)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        report = {"passed": False, "error_type": type(exc).__name__, "error": str(exc)}
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
    raise SystemExit(0 if report["passed"] else 1)
