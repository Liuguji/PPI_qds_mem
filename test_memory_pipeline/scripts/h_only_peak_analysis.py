#!/usr/bin/env python3
"""Model dense H checkpoint + one replay-segment payload after H converges.

This standard-library-only analysis does not run a solver or save checkpoints.
The interval count must come from an actually converged H-only run. The result
is a storage model, not a measured GPU allocation peak. For m > 0, checkpoint
intervals are searched over 1 <= k <= m. Ordinary segments retain k points;
the final segment also retains the final H endpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping
import csv
import json
from math import isqrt
from pathlib import Path
import re

GIB = 2 ** 30
SCOPE = (
    "Dense H2+H4 checkpoint payload plus one retained dense replay segment, "
    "calculated from the actual converged interval count. Not a measured GPU "
    "memory peak and not evidence that optimal checkpoints were saved. "
    "Excludes solver workspaces, stack copies, staging, metadata and operators."
)


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _ceil_sqrt(value):
    root = isqrt(value)
    return root + int(root * root != value)


def optimal_peak_record(n, intervals_m, dtype_bytes=4):
    """Return the exact optimal dense-H single-segment model for actual m.

    With Q=m+1 and A=dtype_bytes*(n**2+n**4), the objective for m>0 is
    K+S = k+floor(m/k)+2. One exact optimum is k=isqrt(Q), with objective
    ceil(2*sqrt(Q))+1. All minimizing k form an inclusive integer interval;
    reporting its bounds avoids enumerating even extremely long runs.

    m=0 has one initial H, no replay segment, and no checkpoint interval.
    """
    n = _integer("n", n, 1)
    m = _integer("intervals_m", intervals_m, 0)
    dtype_bytes = _integer("dtype_bytes", dtype_bytes, 1)
    q = m + 1
    a = dtype_bytes * (n * n + n ** 4)
    if m == 0:
        k, checkpoints, segment, total = None, 1, 0, 1
        k_min = k_max = None
        k_count, ranges = 0, []
    else:
        k = isqrt(q)
        checkpoints = (m + k - 1) // k + 1
        segment = k + int(m % k == 0)
        total = checkpoints + segment
        t = _ceil_sqrt(4 * q)
        if total != t + 1:
            raise AssertionError("selected interval does not attain the exact minimum")
        # k*(t-k) >= Q describes every minimizer. Since 2*k-t is an
        # integer, replacing sqrt(discriminant) by isqrt is exact here.
        discriminant_root = isqrt(t * t - 4 * q)
        k_min = max(1, (t - discriminant_root + 1) // 2)
        k_max = min(m, (t + discriminant_root) // 2)
        k_count, ranges = k_max - k_min + 1, [[k_min, k_max]]
        if not k_min <= k <= k_max:
            raise AssertionError("selected interval is outside the minimizing range")

    full = q * a
    checkpoint_bytes, segment_bytes = checkpoints * a, segment * a
    peak = total * a
    return {
        "n": n,
        "intervals_m": m,
        "trajectory_points_Q": q,
        "dtype_bytes": dtype_bytes,
        "dense_H_bytes": a,
        "optimal_k": k,
        "optimal_k_min": k_min,
        "optimal_k_max": k_max,
        "optimal_k_count": k_count,
        "optimal_k_ranges": ranges,
        "checkpoint_count_K": checkpoints,
        "max_single_segment_points": segment,
        "peak_snapshot_count": total,
        "full_dense_bytes": full,
        "checkpoint_dense_bytes": checkpoint_bytes,
        "single_segment_dense_bytes": segment_bytes,
        "single_segment_peak_bytes": peak,
        "full_dense_GiB": full / GIB,
        "checkpoint_dense_GiB": checkpoint_bytes / GIB,
        "single_segment_dense_GiB": segment_bytes / GIB,
        "single_segment_peak_GiB": peak / GIB,
        "saving_pct": 100 * ((q - total) / q),
        "degenerate": m == 0,
    }


MODEL_FIELDS = tuple(optimal_peak_record(1, 0))


def aggregate(rows: Iterable[Mapping], dtype_bytes=4):
    """Summarize raw run documents without treating partial runs as converged.

    Input items contain ``n``, ``state`` and ``result``. A usable document has
    state='converged', result.steps_evolved, and result.trajectory_points_Q.
    Optional source_file/error fields are retained. Failed, pending, cancelled
    or malformed items remain in the output with all model values unset.
    Return a JSON-serializable dictionary with metadata, counts and ``rows``.
    """
    _integer("dtype_bytes", dtype_bytes, 1)
    output = []
    for document in rows:
        if not isinstance(document, Mapping):
            document = {"state": "invalid", "error": "run document must be an object"}
        result = document.get("result")
        result = result if isinstance(result, Mapping) else {}
        n = document.get("n", result.get("n"))
        state = document.get("state", document.get("status", "unknown"))
        state = state if isinstance(state, str) else "unknown"
        row = dict.fromkeys(MODEL_FIELDS)
        row.update(n=n, state=state, model_available=False,
                   source_file=document.get("source_file"),
                   error=document.get("error"), validation_error=None)
        if state == "converged":
            try:
                n = _integer("n", n, 1)
                m = _integer("result.steps_evolved", result.get("steps_evolved"), 0)
                q = _integer("result.trajectory_points_Q",
                             result.get("trajectory_points_Q"), 1)
                if q != m + 1:
                    raise ValueError("trajectory_points_Q must equal steps_evolved + 1")
                if result.get("n", n) != n:
                    raise ValueError("document n and result n disagree")
                if any(result.get(flag) is False for flag in ("converged", "h2_converged")):
                    raise ValueError("converged state disagrees with result convergence flag")
                row.update(optimal_peak_record(n, m, dtype_bytes))
                row["model_available"] = True
            except (ValueError, TypeError) as error:
                row["validation_error"] = str(error)
        output.append(row)
    output.sort(key=lambda row: (not isinstance(row["n"], int),
                                 row["n"] if isinstance(row["n"], int) else 0,
                                 str(row["source_file"] or "")))
    model_count = sum(row["model_available"] for row in output)
    return {
        "schema_version": 1,
        "scope": SCOPE,
        "unit": "GiB = bytes / 2^30",
        "checkpoint_interval_domain": "1 <= k <= m; no interval when m=0",
        "optimal_k_ranges_semantics": "inclusive integer ranges; every minimizing k is represented",
        "definition": "A=dtype_bytes*(n^2+n^4); Q=m+1; peak=(K+Smax)*A",
        "optimality": "m>0: k=isqrt(Q), minimum K+Smax=ceil(2*sqrt(Q))+1",
        "state": "converged" if output and model_count == len(output) else "incomplete",
        "case_count": len(output),
        "model_count": model_count,
        "state_counts": dict(sorted(Counter(row["state"] for row in output).items())),
        "rows": output,
    }


def _read_document(path):
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("run document must be an object")
        return document
    except (OSError, ValueError) as error:
        return {"state": "unreadable", "error": str(error)}


def load_run_documents(directory):
    """Read immediate n*/result.json cases, retaining folders without results."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"results directory does not exist: {directory}")
    cases = sorted(p for p in directory.glob("n*") if p.is_dir())
    documents = []
    for case in cases:
        match = re.match(r"n(\d+)(?:\D|$)", case.name)
        if match is None:
            continue
        result_path = case / "result.json"
        if result_path.exists():
            document = _read_document(result_path)
        else:
            status_path = case / "status.json"
            document = (_read_document(status_path) if status_path.exists()
                        else {"state": "pending"})
            # A status marker cannot substitute for missing final results.
            if document.get("state", document.get("status")) == "converged":
                document["state"] = "missing_result"
        document.setdefault("n", int(match.group(1)))
        document["source_file"] = str(result_path.resolve())
        documents.append(document)
    return documents


def write_summary(directory, summary):
    """Atomically write summary.json and summary.csv, including empty suites."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "summary.json"
    temporary = directory / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(json_path)
    fields = ["n", "state", "model_available"] + [key for key in MODEL_FIELDS if key != "n"]
    fields += ["source_file", "error", "validation_error"]
    csv_path = directory / "summary.csv"
    temporary = directory / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            item = dict(row)
            if item["optimal_k_ranges"] is not None:
                item["optimal_k_ranges"] = json.dumps(item["optimal_k_ranges"])
            writer.writerow(item)
    temporary.replace(csv_path)
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing n*/result.json")
    parser.add_argument("--output-dir", type=Path, help="defaults to the input directory")
    parser.add_argument("--dtype-bytes", type=int, default=4)
    args = parser.parse_args()
    try:
        summary = aggregate(load_run_documents(args.directory), args.dtype_bytes)
        paths = write_summary(args.output_dir or args.directory, summary)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"state": summary["state"], "cases": summary["case_count"],
                      "models": summary["model_count"],
                      "outputs": [str(path.resolve()) for path in paths]}))


if __name__ == "__main__":
    main()
