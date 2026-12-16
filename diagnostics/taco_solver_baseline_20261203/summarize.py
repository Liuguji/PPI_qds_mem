"""Validate the paired case archives and summarize full-solve runtime, memory and output drift."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def compare_arrays(left, right):
    comparisons = {}
    with np.load(left, allow_pickle=False) as first, np.load(right, allow_pickle=False) as second:
        assert set(first.files) == set(second.files)
        for key in first.files:
            a, b = first[key], second[key]
            assert np.isfinite(a).all() and np.isfinite(b).all()
            same = a.shape == b.shape
            comparisons[key] = dict(
                shapes=[list(a.shape), list(b.shape)], bitwise_equal=same and a.dtype==b.dtype and a.tobytes()==b.tobytes(),
                max_abs_diff=float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) if same else None,
            )
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory with standard1, optimized1, optimized2, standard2")
    args = parser.parse_args()
    order = ("standard1", "optimized1", "optimized2", "standard2")
    configs = {case: json.loads((args.root / case / "config.json").read_text()) for case in order}
    results = {case: json.loads((args.root / case / "result.json").read_text()) for case in order}
    outputs = {case: args.root / case / "arrays.npz" for case in order}
    base = configs[order[0]]
    matched = ("n", "hamiltonian", "settings", "visible_uuids", "hardware", "sources",
               "torchdiffeq_source_sha256", "runner_sha256", "python", "torch_version", "cuda_version",
               "torchdiffeq", "tf32", "cpu_threads", "allocator")
    for case in order:
        assert all(configs[case][k] == base[k] for k in matched), f"Settings mismatch: {case}"
        assert case.startswith(configs[case]["variant"]), case
    pairs = {}
    for i in (1, 2):
        a,b = f"standard{i}",f"optimized{i}"
        paired = compare_arrays(outputs[a], outputs[b])
        pairs[str(i)] = dict(
            wall_speedup=results[a]["wall_s"]/results[b]["wall_s"],
            allocated_ratio=results[a]["peak_allocated_bytes"]/results[b]["peak_allocated_bytes"],
            common_flow_endpoint=results[a]["flow_time_reached"]==results[b]["flow_time_reached"],
            outputs=paired,
        )
    for method in ("standard","optimized"):
        within=compare_arrays(outputs[method+"1"],outputs[method+"2"])
        pairs[f"{method}_repeat"]=within
    fields = ("ode_backend","rhs_backend","wall_s","peak_allocated_bytes","peak_reserved_bytes","steps_evolved",
              "flow_time_reached","flow_termination_reason","H2_offdiag_max","H4_offdiag_max","nfe","ode_solves",
              "checkpoint_count","checkpoint_cpu_bytes","imbalance")
    metrics = {case:{key:results[case][key] for key in fields} for case in order}
    summary=dict(
        case_order=order, matched_settings=base["settings"], hamiltonian=base["hamiltonian"],
        metrics=metrics, comparisons=pairs,
        median_paired_speedup=median(pairs[str(i)]["wall_speedup"] for i in (1,2)),
        median_paired_wall_reduction_percent=median((1.-1./pairs[str(i)]["wall_speedup"])*100 for i in (1,2)),
    )
    (args.root/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for case,r in metrics.items():
        print(case,round(r["wall_s"],3),r["peak_allocated_bytes"],r["peak_reserved_bytes"],r["steps_evolved"],r["nfe"])
    print("paired speedup",summary["median_paired_speedup"],"density diff",pairs["1"]["outputs"]["Density"])


if __name__=="__main__":
    main()
