"""Summarize converged runs and compare every output with the common one-GPU reference."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, help="Contains r1_g1,...,r2_g4")
    p.add_argument("--fine", type=Path, help="Existing 10,000-point single-GPU complete run")
    p.add_argument("--window", type=int, help="Expected number of nonconverged intervals in the separate short-window experiment")
    args = p.parse_args()
    reference_dir = next((args.raw / k for k in ("r1_g1", "r2_g1") if
                          (args.raw / k / "arrays.npz").exists() and
                          (args.raw / k / "result.json").exists()), None)
    if reference_dir is None:
        raise SystemExit("No completed one-GPU reference; individual exit codes and logs retain failed outcomes.")
    reference = np.load(reference_dir / "arrays.npz")
    if (args.fine is None) == (args.window is None):
        p.error("specify either --fine for the full study, or --window for the short-window study")
    fine = np.load(args.fine / "arrays.npz") if args.fine is not None else None
    reference_config = load(reference_dir / "config.json")
    expected_settings = dict(reference_config["settings"])
    expected_settings.pop("gpu_ids")
    expected_settings.pop("operator_counts",None)
    rows = []
    missing = []
    for cycle, order in ((1,(1,2,4)),(2,(4,2,1))):
        for gpus in order:
            path = args.raw / f"r{cycle}_g{gpus}"
            if not (path / "result.json").exists():
                exit_file = args.raw / f"{path.name}.exit"
                missing.append(dict(case=path.name, exit_code=int(exit_file.read_text()) if exit_file.exists() else None,
                                    log=path.name+".log"))
                continue
            cfg = load(path / "config.json")
            a = np.load(path / "arrays.npz")
            v = load(path / "result.json")
            settings = dict(cfg["settings"])
            assert settings.pop("gpu_ids") == list(range(gpus))
            counts = settings.pop("operator_counts", v["forward_batch_sizes"])
            assert sum(counts) == cfg["n"] and max(counts) - min(counts) <= 1
            assert int(v["forward_sampling_owner"]) == 0
            assert settings == expected_settings
            assert cfg["sources"] == reference_config["sources"]
            assert cfg["runner_sha256"] == reference_config["runner_sha256"]
            assert cfg["n"] == reference_config["n"] and cfg["hamiltonian"] == reference_config["hamiltonian"]
            if args.window is None:
                assert v["converged"] and v["flow_termination_reason"] == "h2_cutoff"
            else:
                assert not v["converged"] and v["steps_evolved"] == args.window
            grid_matches = np.array_equal(a["dl_list"], reference["dl_list"])
            row = dict(round=cycle, gpus=gpus, outer_intervals=v["steps_evolved"], flow_end=v["flow_time_reached"],
                       h2_offdiag=v["H2_offdiag_max"], checkpoints=v["checkpoint_count"],
                       checkpoint_bytes=v["checkpoint_cpu_bytes"], wall_s=v["wall_s"],
                       forward_s=v["timing"]["forward_joint_s"], reverse_s=v["timing"]["backward_pipeline_s"],
                       h_recompute_s=v["timing"]["h_recompute_gpu_s"], d2d_s=v["timing"]["d2d_copy_gpu_s"],
                       peak_allocated_bytes=max(v["peak_allocated_bytes"]), peak_reserved_bytes=max(v["peak_reserved_bytes"]))
            for name in reference.files:
                row[name+"_max_abs_vs_1"] = (float(np.max(np.abs(a[name]-reference[name])))
                                             if a[name].shape == reference[name].shape else None)
                if fine is not None and name in fine:
                    row[name+"_max_abs_vs_fine"] = float(np.max(np.abs(a[name]-fine[name])))
            row["same_grid"] = bool(grid_matches)
            row["numerical_pass"] = bool(grid_matches and all(
                row[name+"_max_abs_vs_1"] is not None and row[name+"_max_abs_vs_1"] <= 1e-5
                for name in reference.files) and v.get("validation_passed",True))
            rows.append(row)
    with (args.raw / "summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    aggregates = []
    baseline = statistics.median(r["wall_s"] for r in rows if r["gpus"] == 1)
    for gpus in (1,2,4):
        group = [r for r in rows if r["gpus"] == gpus]
        if not group:
            continue
        middle = statistics.median(r["wall_s"] for r in group)
        aggregates.append(dict(gpus=gpus,wall_seconds=[r["wall_s"] for r in group],median_wall_s=middle,
                          speedup=baseline/middle, efficiency=baseline/(middle*gpus),
                          numerical_pass=all(r["numerical_pass"] for r in group),
                          max_reserved_bytes=max(r["peak_reserved_bytes"] for r in group),
                          density_error_max=max(r["Density_max_abs_vs_1"] for r in group),
                          imbalance_error_max=max(r["Imbalance_max_abs_vs_1"] for r in group)))
    summary = dict(aggregates=aggregates, rows=rows, missing=missing, reference=reference_dir.name)
    if args.fine:
        fine_record = load(args.fine / "result.json")
        summary.update(fine_grid_outer_intervals=fine_record["steps_evolved"],fine_grid_flow_end=fine_record["flow_time_reached"])
    (args.raw/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(aggregates,indent=2))


if __name__=="__main__":
    main()
