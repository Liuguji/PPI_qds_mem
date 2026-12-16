"""Compare synchronized full-solver timings and seven outputs from run_case.py."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from run_case import ARRAY_KEYS, COUNTS, write_json


def load_run(directory):
    return (json.loads((directory / "config.json").read_text()),
            json.loads((directory / "result.json").read_text()))


def common_settings(config):
    varied = {"gpu_ids", "operator_counts", "segment_slots", "max_segment_slots", "forward_executor"}
    return {k: v for k, v in config["settings"].items() if k not in varied}


def compare_arrays(directory, reference, atol):
    errors = {}
    equal = {}
    valid = True
    with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
        if set(arrays) != set(ARRAY_KEYS) or set(reference) != set(ARRAY_KEYS):
            raise ValueError("Expected all seven observables, grid and site IDs")
        for name in ARRAY_KEYS:
            actual, expected = arrays[name], reference[name]
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError(f"{directory}: {name} has a different shape or dtype")
            exact = np.array_equal(actual, expected)
            equal[name] = bool(exact)
            # Subtract in a wide type so small differences remain visible.
            dtype = np.complex128 if np.iscomplexobj(expected) else np.float64
            diff = float(np.abs(actual.astype(dtype) - expected.astype(dtype)).max())
            errors[name] = diff
            valid &= exact if name in {"operator_site_ids", "dl_list"} else diff <= atol
    return errors, equal, bool(valid)


def per_rank(result, gpus, key):
    counts = result[key]
    for phase in ("forward_joint", "backward_joint"):
        if counts[phase] % gpus:
            raise ValueError(f"Unequal per-rank {phase} count for {key}")
    return dict(forward_joint=counts["forward_joint"] // gpus, recompute_h=counts["recompute_h"],
                backward_joint=counts["backward_joint"] // gpus)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="Complete one-GPU reference for the same prefix or full solve")
    p.add_argument("cases", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--atol", type=float, default=1e-5)
    args = p.parse_args()
    ref_cfg, ref = load_run(args.reference)
    if ref_cfg["settings"]["gpu_ids"] != [0] or not ref["valid"]:
        p.error("The reference must be a validated single-GPU solve")
    runs = []
    with np.load(args.reference / "arrays.npz", allow_pickle=False) as arrays:
        for directory in dict.fromkeys([args.reference, *args.cases]):
            cfg, data = load_run(directory)
            gpus = len(cfg["settings"]["gpu_ids"])
            if cfg["settings"]["operator_counts"] != COUNTS[gpus] or cfg["settings"]["gpu_ids"] != list(range(gpus)):
                raise ValueError(f"{directory}: unexpected device or shard mapping")
            for key in ("sources", "runner_sha256", "stage", "model", "intervals", "torch_version", "cuda_version",
                        "allocator", "tf32", "cpu_threads"):
                if cfg[key] != ref_cfg[key]:
                    raise ValueError(f"{directory}: {key} differs from the reference")
            if common_settings(cfg) != common_settings(ref_cfg):
                raise ValueError(f"{directory}: numerical or execution settings differ from the reference")
            errors, bits, passed = compare_arrays(directory, arrays, args.atol)
            nfe = per_rank(data, gpus, "nfe")
            solves = per_rank(data, gpus, "ode_solves")
            conditions = dict(case_validated=data["valid"], arrays=passed, nfe=nfe == ref["nfe"],
                              solves=solves == ref["ode_solves"], same_stop=all(
                                  data[k] == ref[k] for k in ("steps_evolved", "flow_time_reached",
                                                              "flow_termination_reason", "converged")))
            if "reverse_nfe_by_rank" in data:
                conditions["reverse_nfe_each_rank"] = data["reverse_nfe_by_rank"] == [ref["nfe"]["backward_joint"]] * gpus
            if data["forward_process_workers"]:
                conditions["forward_nfe_each_worker"] = all(
                    row["nfe"] == ref["nfe"]["forward_joint"] for row in data["forward_process_workers"].values())
            phases = data["timing"]
            runs.append(dict(path=str(directory), gpus=gpus, executor=data["forward_executor"],
                slots=cfg["settings"]["segment_slots"], wall_s=data["wall_s"], forward_s=phases["forward_joint_s"],
                reverse_s=phases["backward_pipeline_s"], other_wall_s=data["wall_s"] - phases["forward_joint_s"]
                - phases["backward_pipeline_s"], worker_startup_s=data["forward_process_startup_s"],
                worker_handoff_s=data["forward_process_handoff_s"], physical_device_order=cfg["visible"],
                peak_inflight=data["peak_inflight"], steps=data["steps_evolved"], nfe_per_rank=nfe,
                steady_segment_median_s=data.get("steady_segment_median_s"),
                solve_counts_per_rank=solves, h_recompute_event_s=phases["h_recompute_gpu_s"],
                d2d_event_s=phases["d2d_copy_gpu_s"], array_max_abs=errors, array_exact=bits,
                checks=conditions, passed=all(conditions.values())))
    groups = {}
    for row in runs:
        name = f"{row['gpus']}gpu_{row['executor']}_slots{row['slots']}"
        groups.setdefault(name, []).append(row)
    base_name = f"1gpu_thread_slots{ref_cfg['settings']['segment_slots']}"
    one = statistics.median(r["wall_s"] for r in groups[base_name])
    summary = {}
    for name, rows in groups.items():
        medians = {key: statistics.median(r[key] for r in rows)
                   for key in ("wall_s", "forward_s", "reverse_s", "other_wall_s")}
        summary[name] = dict(samples=len(rows), median=medians, speedup_vs_single=one / medians["wall_s"],
                             efficiency=one / (rows[0]["gpus"] * medians["wall_s"]),
                             passed=all(r["passed"] for r in rows))
    report = dict(reference=str(args.reference), atol=args.atol, groups=summary, runs=runs,
                  wall_scope="solver entry through final GPU synchronization, including child startup and endpoint handoff",
                  slots_note="Single and four GPU slot counts are listed separately in each group.",
                  count_scope="Forward/backward joint counts are totals divided by active GPU count. H recompute uses the unscaled shared count.")
    write_json(args.output, report)
    print(json.dumps(summary, indent=2))
    if not all(r["passed"] for r in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
