#!/usr/bin/env python3
"""Deterministic CPU paper experiment plan and audited historical reuse.

This module uses only the standard library. It never executes an experiment,
copies a backup, or treats an old timing measurement as a current-version run.
All artifact paths are relative to project_root so a caller can package exactly
the files in ``reused[*].artifacts`` and verify them on the remote host.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile


SCHEMA_VERSION = 1
AUDIT_SCHEMA_VERSION = 1
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/cpu_paper_suite_20261102.json"
PHYSICAL_FIELDS = (
    "n", "dim", "dis_type", "d", "J", "delta", "seed", "t_val", "cutoff",
    "h_rtol", "h_atol", "o_rtol", "o_atol", "physical_cores",
)
PROTOCOL_FIELDS = ("until_converged", "stop_at_cutoff", "extension_step", "return_operators")
LIMITATIONS = [
    "Historical measurements may share host resources with other CPU/GPU work; exclusivity is not established.",
    "One historical measurement per case; no independent-repeat variance or confidence interval is claimed.",
    "Convergence is H2-only; H4 off-diagonal terms need not satisfy the H2 cutoff.",
    "Historical source snapshots and environments are recorded; these are not reruns of the current code.",
    "Historical full O2/O4 operators were not saved; E obtains new operators at a common endpoint.",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _merge(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def load_config(config=None):
    result = _json(DEFAULT_CONFIG)
    if config is not None:
        _merge(result, _json(config) if isinstance(config, (str, Path)) else config)
    return result


def physical_key(case, include_protocol=True):
    """Full physical/numerical/output key, not merely n/disorder/seed.

    ``include_protocol=False`` is only for finding already-audited historical
    prefixes, never for treating finite/unlimited new runs as duplicates.
    """
    value = {field: case[field] for field in PHYSICAL_FIELDS}
    value["sites"] = list(case["sites"])
    value["grid"] = case["grid"]
    value["backend"] = "jax_cpu"
    value["h_dtype"] = "float32"
    value["operator_h_mode"] = "fixed_left_endpoint"
    if include_protocol:
        value.update({field: case[field] for field in PROTOCOL_FIELDS})
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _relative(root, path):
    # resolve also rejects symlinks that would escape a packaged project.
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def _artifact(root, path, kind):
    path = Path(path)
    return {"kind": kind, "path": _relative(root, path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size}


def _npz_metadata(path, required):
    """Check archive CRCs, .npy headers, and required shapes without NumPy."""
    metadata = {}
    with zipfile.ZipFile(path) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt NPZ member: {path}: {corrupt}")
        for name, expected_shape in required.items():
            with archive.open(name + ".npy") as stream:
                if stream.read(6) != b"\x93NUMPY":
                    raise ValueError(f"Invalid NPY magic: {path}: {name}")
                version = tuple(stream.read(2))
                if version == (1, 0):
                    header_len = struct.unpack("<H", stream.read(2))[0]
                elif version in ((2, 0), (3, 0)):
                    header_len = struct.unpack("<I", stream.read(4))[0]
                else:
                    raise ValueError(f"Unsupported NPY version: {version}")
                if header_len > 65536:
                    raise ValueError("Unexpectedly large NPY header")
                header = ast.literal_eval(stream.read(header_len).decode("utf-8"))
                shape = tuple(header["shape"])
                if expected_shape is not None and shape != tuple(expected_shape):
                    raise ValueError(f"Wrong shape in {path}: {name}: {shape}")
                if header["descr"] not in ("<f4", "<f8", "|f4", "|f8", "<c8", "<c16"):
                    raise ValueError(f"Unexpected array dtype in {path}: {name}")
                expected_bytes = math.prod(shape) * int(header["descr"][2:])
                if archive.getinfo(name + ".npy").file_size - stream.tell() != expected_bytes:
                    raise ValueError(f"Truncated/oversized array payload in {path}: {name}")
                metadata[name] = {"shape": list(shape), "dtype": header["descr"]}
    return metadata


def audit_historical_result(project_root, result_path, expected_case, source_root=None, source_files=()):
    """Audit identity, completion, saved arrays and provenance of one old run.

    A successful finite run can supply a historical unlimited-protocol result
    only when H2 converged strictly before the common original grid endpoint.
    This prefix compatibility does *not* establish current-code equivalence.
    """
    root = Path(project_root).resolve()
    result_path = Path(result_path)
    if not result_path.is_absolute():
        result_path = root / result_path
    result = _json(result_path)
    identity = result.get("identity", {})
    old_config = identity.get("config", {})
    expected = expected_case
    if result.get("status") not in ("complete", "partial_sites_completed"):
        raise ValueError(f"Historical result did not finish requested sites: {result_path}")
    if not result.get("converged") or result.get("stop_reason") != "h2_cutoff":
        raise ValueError(f"Historical result is not H2-converged: {result_path}")
    if result.get("n") != expected["n"] or identity.get("n") != expected["n"]:
        raise ValueError(f"Historical n mismatch: {result_path}")
    for field in PHYSICAL_FIELDS:
        if field == "n":
            continue
        if old_config.get(field) != expected[field]:
            raise ValueError(f"Historical {field} mismatch: {result_path}")
    if result.get("t_val") != expected["t_val"] or result.get("h2_cutoff") != expected["cutoff"]:
        raise ValueError(f"Historical result/config mismatch: {result_path}")
    if result.get("sites") != expected["sites"]:
        raise ValueError(f"Historical sites mismatch: {result_path}")
    density = result.get("density", [])
    if len(density) != expected["n"] or any(
        not isinstance(density[site], (int, float)) or not math.isfinite(density[site])
        for site in expected["sites"]
    ):
        raise ValueError(f"Historical density missing/nonfinite: {result_path}")
    offdiag = result.get("H2_offdiag_max")
    if not isinstance(offdiag, (int, float)) or not math.isfinite(offdiag) or offdiag > expected["cutoff"]:
        raise ValueError(f"Historical cutoff criterion not met: {result_path}")
    if any(old_config.get("optimizations", {}).values()):
        raise ValueError(f"Historical optimization flags are not baseline: {result_path}")
    old_grid = old_config.get("grid", {})
    for field in ("points", "log10_min", "log10_max"):
        if old_grid.get(field) != expected["grid"][field]:
            raise ValueError(f"Historical grid {field} mismatch: {result_path}")
    if not old_grid.get("initial_zero") or expected["grid"]["refinement"] != 0:
        raise ValueError(f"Historical grid protocol mismatch: {result_path}")
    numerical = result.get("numerical", {})
    for field, value in {"backend": "jax_cpu", "h_dtype": "float32",
                         "operator_h_mode": "fixed_left_endpoint", "normal_ordering": False}.items():
        if numerical.get(field) != value:
            raise ValueError(f"Historical numerical {field} mismatch: {result_path}")
    for field in ("h_rtol", "h_atol", "o_rtol", "o_atol"):
        if numerical.get(field) != expected[field]:
            raise ValueError(f"Historical numerical {field} mismatch: {result_path}")
    end = result.get("flow_time_reached")
    if not isinstance(end, (int, float)) or not math.isfinite(end) or end <= 0:
        raise ValueError(f"Invalid historical flow endpoint: {result_path}")
    if end >= 10.0 ** old_grid["log10_max"]:
        raise ValueError(f"Historical convergence not strictly before grid endpoint: {result_path}")
    if expected["return_operators"]:
        raise ValueError("Historical density-only outputs cannot supply E full operators")
    inputs_path = result_path.parent / "inputs.npz"
    arrays_path = result_path.parent / result.get("arrays_file", "final_arrays.npz")
    n = expected["n"]
    inputs = _npz_metadata(inputs_path, {"H2": (n, n), "H4": (n,) * 4,
                                         "dl_list": (old_grid["points"],)})
    arrays = _npz_metadata(arrays_path, {"H0_diag": (n, n), "Hint_diag": (n,) * 4,
                                         "dl_list": (result["steps_evolved"] + 1,)})
    artifacts = [_artifact(root, result_path, "result"), _artifact(root, inputs_path, "inputs"),
                 _artifact(root, arrays_path, "arrays")]
    evidence = {
        "id": "history_" + expected["id"], "evidence_id": "history_" + expected["id"],
        "available": True, "source_path": _relative(root, result_path),
        "result_path": _relative(root, result_path), "inputs_path": _relative(root, inputs_path),
        "arrays_path": _relative(root, arrays_path), "artifacts": artifacts,
        "identity": identity, "groups": list(expected["groups"]),
        "compatibility": "historical_result_not_current_version_rerun",
        "reason": "Reuse completed historical baseline with matching physical inputs, numerical settings, and requested sites.",
        "provenance_limitations": list(LIMITATIONS),
        "audit": {"schema_version": AUDIT_SCHEMA_VERSION,
                  "status": "verified", "historical_result_schema": old_config.get("schema_version"),
                  "physical_key": physical_key(expected, include_protocol=False),
                  "finite_prefix_converged": True, "flow_time_reached": end,
                  "original_grid_endpoint": 10.0 ** old_grid["log10_max"],
                  "unlimited_prefix_compatible": bool(expected["until_converged"]),
                  "input_arrays": inputs, "output_arrays": arrays,
                  "source_hashes": {}, "current_source_hashes": {}, "source_comparison": {}},
    }
    if expected["until_converged"]:
        evidence["reason"] += " The finite original G0 prefix reached H2 cutoff before 1000; no extension was needed."
    for name in ("measurement", "environment", "case", "execution_policy"):
        path = result_path.parent / (name + ".json")
        if path.exists():
            artifacts.append(_artifact(root, path, name))
            evidence[name + "_path"] = _relative(root, path)
    if source_root:
        source_root = Path(source_root)
        for relative in source_files:
            source = source_root / relative
            if source.is_file():
                artifact = _artifact(root, source, "source")
                artifact["source_relative_path"] = relative
                artifacts.append(artifact)
                evidence["audit"]["source_hashes"][relative] = artifact["sha256"]
                current = root / relative
                if current.is_file():
                    current_hash = sha256_file(current)
                    evidence["audit"]["current_source_hashes"][relative] = current_hash
                    evidence["audit"]["source_comparison"][relative] = (
                        "identical" if current_hash == artifact["sha256"] else "different")
    if not evidence["audit"]["source_hashes"]:
        evidence["provenance_limitations"].append("Historical source snapshot was not available with this artifact.")
    return evidence


def verify_evidence(project_root, evidence):
    """Return a list of missing/modified artifacts; an empty list means valid."""
    root = Path(project_root).resolve()
    errors = []
    for artifact in evidence.get("artifacts", []):
        path = root / artifact["path"]
        try:
            _relative(root, path)
            if not path.is_file():
                errors.append("missing: " + artifact["path"])
            elif path.stat().st_size != artifact["bytes"] or sha256_file(path) != artifact["sha256"]:
                errors.append("changed: " + artifact["path"])
        except (OSError, ValueError) as exc:
            errors.append(f"invalid: {artifact['path']}: {exc}")
    if not evidence.get("artifacts"):
        errors.append("no artifact manifest")
    return errors


def _history_candidates(root, config, case):
    n, disorder = case["n"], case["dis_type"]
    L = math.isqrt(n)
    if disorder == "linear":
        if n < 25:
            name, local, tail = ("ppi_cpu_baseline_20261020_now", "cpu_baseline_lab_20261020_now",
                                 f"results/L{L}_n{n}/run1_full")
        else:
            name, local, tail = ("ppi_cpu_baseline_20261021_10sites", "cpu_baseline_lab_20261021_10sites",
                                 f"results/L{L}_n{n}/run1_site_count")
        source_name = name
    else:
        name = "ppi_random_baseline_20261025" if n == 4 else "ppi_random_baseline_resume_20261025"
        local = name.removeprefix("ppi_")
        tail = f"cpu_full/L{L}_n{n}/run1_full"
        source_name = "ppi_random_baseline_20261025"
    for backup in sorted(root.glob(config["history"]["backup_glob"]), reverse=True):
        yield backup / name / tail / "result.json", backup / source_name / "sources"
    local_root = root / "test_imb/results" / local
    yield local_root / tail / "result.json", local_root / "sources"


def _historical(root, config, case):
    errors = []
    for result_path, source_root in _history_candidates(root, config, case):
        if not result_path.is_file():
            continue
        try:
            return audit_historical_result(root, result_path, case, source_root,
                                           config["history"]["source_files"])
        except (ValueError, OSError, KeyError, zipfile.BadZipFile, struct.error) as exc:
            errors.append(f"{result_path}: {exc}")
    message = f"No verified historical evidence for {case['id']}"
    if errors:
        message += "; " + "; ".join(errors)
    raise ValueError(message)


def _number(value):
    return format(float(value), ".8g").replace("-", "m").replace(".", "p").replace("+", "")


def _case(config, case_id, group, n, dis_type="linear", d=1.0, **updates):
    defaults = config["defaults"]
    case = {key: copy.deepcopy(defaults[key]) for key in PHYSICAL_FIELDS if key not in ("n", "dis_type", "d")}
    case.update({"id": case_id, "groups": [group], "action": "run", "n": n,
                 "dis_type": dis_type, "d": float(d),
                 "sites": list(range(min(n, defaults["large_n_site_count"]) if n >= defaults["large_n_threshold"] else n)),
                 "until_converged": False, "stop_at_cutoff": True,
                 "extension_step": defaults["extension_step"], "return_operators": False,
                 "grid": {**copy.deepcopy(defaults["grid"]), "refinement": 0, "anchor_case_id": None},
                 "depends_on": []})
    case.update(updates)
    return case


def _validate_config(config):
    defaults = config["defaults"]
    if config["enabled_groups"] != ["A", "D", "E", "C"] or not config["A"]["reuse_only"]:
        raise ValueError("This approved suite runs A(reuse), D, E, C only, in that order")
    if defaults["physical_cores"] != 64 or defaults["dim"] != 2:
        raise ValueError("The approved CPU baseline requires dim=2 and 64 physical cores")
    if any(defaults["optimizations"].values()):
        raise ValueError("CPU baseline optimization flags must remain disabled")
    if defaults["backend"] != "jax_cpu" or defaults["h_dtype"] != "float32":
        raise ValueError("This is the original CPU FP32 baseline")
    if defaults["grid"] != {"points": 10000, "log10_min": -3.0, "log10_max": 3.0, "initial_zero": True}:
        raise ValueError("G0 must be [0] + logspace(-3, 3, 9999)")
    if not config["C"]["until_converged"] or any(config["C"].get(k) is not None for k in ("max_steps", "max_flow_time", "wall_timeout_s")):
        raise ValueError("C must have no step, flow-time, or wall-time cap")
    if not config["E"]["return_operators"] or config["E"]["common_endpoint_policy"] != "base_used_grid":
        raise ValueError("E requires saved full operators and a shared base endpoint")
    if any(defaults[k] <= 0 for k in ("h_rtol", "h_atol", "o_rtol", "o_atol", "extension_step")):
        raise ValueError("Tolerances and extension_step must be positive")


def build_plan(project_root, config=None):
    """Return a deterministic, portable plan; fail closed on missing A history."""
    root = Path(project_root).resolve()
    config = load_config(config)
    _validate_config(config)
    cases, reused, reference_groups = [], [], []
    historical_by_key = {}

    def add_reuse(case, required):
        try:
            evidence = _historical(root, config, case)
        except ValueError:
            if required or config["history"]["strict"]:
                raise
            return False
        case["action"] = "reuse"
        case["evidence_id"] = evidence["id"]
        case["reason"] = evidence["reason"]
        cases.append(case)
        reused.append(evidence)
        historical_by_key[physical_key(case, include_protocol=False)] = case
        return True

    for n in config["A"]["n_values"]:
        case = _case(config, f"A_linear_n{n}", "A", n, config["A"]["dis_type"], config["A"]["d"])
        add_reuse(case, required=True)
    for n in (4, 9):
        case = _case(config, f"C_random_n{n}_d1_seed42", "C", n, "random", 1, until_converged=True)
        add_reuse(case, required=False)

    # Delta and physical time are separate one-factor sweeps. The shared
    # delta=.1,t=10 point occurs once and can use historical density output.
    for n in config["D"]["n_values"]:
        for model in config["D"]["models"]:
            values = [(delta, config["defaults"]["t_val"]) for delta in config["D"]["delta_values"]]
            values += [(config["defaults"]["delta"], t) for t in config["D"]["time_values"]]
            seen = set()
            for delta, t in values:
                case = _case(config, f"D_{model['dis_type']}_n{n}_delta{_number(delta)}_t{_number(t)}", "D", n,
                             model["dis_type"], model["d"], delta=delta, t_val=t)
                key = physical_key(case, include_protocol=False)
                if key in seen:
                    continue
                seen.add(key)
                if key in historical_by_key:
                    history_case = historical_by_key[key]
                    if "D" not in history_case["groups"]:
                        history_case["groups"].append("D")
                    next(e for e in reused if e["id"] == history_case["evidence_id"])["groups"] = list(history_case["groups"])
                else:
                    cases.append(case)

    for n in config["E"]["n_values"]:
        for model in config["E"]["models"]:
            prefix = f"E_{model['dis_type']}_n{n}"
            base = _case(config, prefix + "_base", "E", n, model["dis_type"], model["d"], return_operators=True)
            base["reason"] = "Supplemental full O2/O4 capture for E; the ordinary density/timing baseline may already exist."
            base["comparison_kind"] = "base"
            cases.append(base)
            group = {"id": prefix, "n": n, "dis_type": model["dis_type"],
                     "base_case_id": base["id"], "variations": [],
                     "comparison_policy": "same_endpoint_for_tolerance_and_grid; independent_endpoints_for_cutoff"}
            reference_groups.append(group)
            for tolerance in config["E"]["tolerance_values"]:
                if tolerance == base["h_rtol"]:
                    continue
                variant = copy.deepcopy(base)
                variant.update({"id": prefix + "_tol" + _number(tolerance), "stop_at_cutoff": False,
                                "depends_on": [base["id"]], "comparison_kind": "tolerance",
                                "reason": "All H/O relative and absolute tolerances change together at the base used-grid endpoint."})
                variant.update({field: tolerance for field in ("h_rtol", "h_atol", "o_rtol", "o_atol")})
                variant["grid"]["anchor_case_id"] = base["id"]
                cases.append(variant)
                group["variations"].append({"case_id": variant["id"], "comparison_kind": "tolerance"})
            for refinement in config["E"]["grid_refinements"]:
                if refinement == 0:
                    continue
                variant = copy.deepcopy(base)
                variant.update({"id": prefix + f"_grid_refine{refinement}", "stop_at_cutoff": False,
                                "depends_on": [base["id"]], "comparison_kind": "grid",
                                "reason": "Nested midpoint refinement of every interval in base used_grid, including the initial interval."})
                variant["grid"].update({"refinement": refinement, "anchor_case_id": base["id"]})
                cases.append(variant)
                group["variations"].append({"case_id": variant["id"], "comparison_kind": "grid"})
            for cutoff in config["E"]["cutoff_values"]:
                if cutoff == base["cutoff"]:
                    continue
                variant = copy.deepcopy(base)
                variant.update({"id": prefix + "_cutoff" + _number(cutoff), "cutoff": cutoff,
                                "comparison_kind": "cutoff",
                                "reason": "Independent G0 convergence run; endpoint may differ. Compare cutoff sensitivity after execution."})
                cases.append(variant)
                group["variations"].append({"case_id": variant["id"], "comparison_kind": "cutoff"})

    random_cases = [(n, d, seed) for n in config["C"]["small_n_values"]
                    for d in config["C"]["small_d_values"] for seed in config["C"]["small_seeds"]]
    random_cases += [(n, d, seed) for n in config["C"]["large_n_values"]
                     for d in config["C"]["large_d_values"] for seed in config["C"]["large_seeds"]]
    # Strong disorder/smaller systems first; known difficult weak-disorder
    # n16 is deliberately last, after all independent finite protocols.
    random_cases.sort(key=lambda item: (-item[1], item[0], item[2]))
    random_cases += [(item["n"], item["d"], item["seed"]) for item in config["C"]["difficult_last"]]
    for n, d, seed in random_cases:
        case = _case(config, f"C_random_n{n}_d{_number(d)}_seed{seed}", "C", n, "random", d,
                     seed=seed, until_converged=True)
        if physical_key(case, include_protocol=False) in historical_by_key:
            continue
        case["reason"] = "Continue H2 flow until cutoff; no step, flow-time, or wall-time ceiling. Resource and numerical errors remain terminal for this case."
        cases.append(case)

    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs in experiment axes")
    keys = [physical_key(case) for case in cases]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate full physical/numerical/protocol/output key")
    seen_ids = set()
    for case in cases:
        if not set(case["depends_on"]) <= seen_ids:
            raise ValueError("Cases are not topologically ordered")
        seen_ids.add(case["id"])
    summary = {"total_cases": len(cases), "run_cases": sum(c["action"] == "run" for c in cases),
               "reuse_cases": len(reused),
               "groups": {group: {"total": sum(group in c["groups"] for c in cases),
                                    "run": sum(group in c["groups"] and c["action"] == "run" for c in cases),
                                    "reuse": sum(group in c["groups"] and c["action"] == "reuse" for c in cases)}
                          for group in config["enabled_groups"]}}
    return {"schema_version": SCHEMA_VERSION, "suite_id": config["suite_id"],
            "defaults": copy.deepcopy(config["defaults"]), "cases": cases, "reused": reused,
            "reference_groups": reference_groups, "summary": summary,
            "config": config,
            "reuse_policy": "Audited historical results only; no claim of current-version or exclusive-host reruns."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = build_plan(args.project_root, args.config)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan["summary"], ensure_ascii=False))
    else:
        print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
