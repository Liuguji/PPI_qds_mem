#!/usr/bin/env python3
"""CPU paper suite: explicit evidence reuse and fail-independent subprocesses.

Preparation never starts scientific work. --execute runs a frozen manifest;
--smoke executes only a tiny integration/extension check. No remote commands.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"completed", "sampled_completed", "reused", "failed",
            "not_converged", "memory_limit", "memory_preflight_rejected",
            "disk_limit", "blocked_dependency", "interrupted"}


def now():
    return datetime.now(timezone.utc).isoformat()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if hasattr(value, "tolist"):
        return safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(safe(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inside_root(relative):
    p = (ROOT / relative).resolve()
    p.relative_to(ROOT)
    return p


def source_files():
    files = set((ROOT / "code").rglob("*.py"))
    scripts = ROOT / "test_imb/scripts"
    files.update(scripts.glob("*cpu_paper*.py"))
    files.update((ROOT / "test_imb/configs").glob("cpu_baseline*.json"))
    for name in ("run_cpu_baseline.py", "cpu_baseline_supervisor.py",
                 "test_cpu_baseline_harness.py", "test_cpu_baseline_numerics.py"):
        files.add(scripts / name)
    files.add(ROOT / "test_memory_pipeline/scripts/validate_random_full_experiment.py")
    for p in (ROOT / "test_imb/configs/cpu_paper_suite_20261102.json",
              ROOT / "test_imb/CPU_PAPER_SUITE_20261102.md"):
        if p.exists():
            files.add(p)
    return sorted(files)


def verify_sources(plan):
    for relative, expected in plan.get("source_sha256", {}).items():
        if digest(inside_root(relative)) != expected:
            raise ValueError("Frozen source changed: " + relative)


def prepare(output, package=None):
    from cpu_paper_plan import build_plan
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        raise FileExistsError("Choose a new preparation directory")
    plan = build_plan(ROOT)
    plan["prepared_at"] = now()
    plan["source_sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in source_files()}
    save(path, plan)
    if package:
        artifacts = set(plan["source_sha256"])
        for evidence in plan.get("reused", []):
            for artifact in evidence.get("artifacts", []):
                artifacts.add(artifact["path"])
        with tarfile.open(package, "w:gz") as archive:
            archive.add(path, arcname="manifest.json")
            for relative in sorted(artifacts):
                p = inside_root(relative)
                if not p.is_file():
                    raise ValueError("Not a file: " + relative)
                archive.add(p, arcname="sources/" + relative)
        save(output / "package.json", dict(path=str(Path(package).resolve()),
             sha256=digest(package), bytes=Path(package).stat().st_size))
    print(json.dumps(dict(manifest=str(path), cases=len(plan["cases"]),
          actions=dict(Counter(c["action"] for c in plan["cases"])), package=package)))
    return plan


def estimate_ten_sites(result):
    """No cross-size fitting; preserve the first site's compilation only once."""
    sites = result.get("sites", [])
    rows = result.get("timing", {}).get("sites", [])
    if result.get("completed"):
        return None
    if len(sites) != 10 or len(rows) != 10 or sites != list(range(10)):
        return dict(status="insufficient_completed_sites", full_total_s=None)
    times = [float(row["total_s"]) for row in rows]
    if [r["site"] for r in rows] != sites or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Invalid complete-site timings")
    h = float(result["timing"]["hamiltonian_s"])
    n = int(result["n"])
    return dict(status="estimated", is_estimate=True, sampled_sites=sites,
        formula="H_s + site0_s + (n-1)*mean(site1_s,...,site9_s)",
        full_total_s=h + times[0] + (n-1)*sum(times[1:])/9,
        sensitivity_low_s=h + times[0] + (n-1)*min(times[1:]),
        sensitivity_high_s=h + times[0] + (n-1)*max(times[1:]),
        sensitivity_is_confidence_interval=False, timing_scope="solver_only")


def make_grid(case, output):
    import numpy as np
    spec = case["grid"]
    anchor = spec.get("anchor_case_id")
    if anchor:
        path = Path(output) / "cases" / anchor / "final_arrays.npz"
        with np.load(path, allow_pickle=False) as z:
            grid = np.array(z["dl_list"], dtype=np.float64)
    elif "values" in spec:
        grid = np.asarray(spec["values"], dtype=np.float64)
    else:
        grid = np.concatenate(([0.], np.logspace(spec["log10_min"],
                              spec["log10_max"], spec["points"] - 1)))
    for _ in range(int(spec.get("refinement", 0))):
        refined = np.empty(max(1, 2*len(grid)-1), dtype=np.float64)
        refined[::2] = grid
        refined[1::2] = grid[:-1] + np.diff(grid)/2
        grid = refined
    return grid


class NotConverged(RuntimeError):
    pass


class DiskLimit(RuntimeError):
    pass


def disk_guard(output, floor_gib=20):
    import shutil
    if shutil.disk_usage(output).free < floor_gib * 2**30:
        raise DiskLimit("Output filesystem below %.1f GiB free" % floor_gib)
    if sys.platform.startswith("linux") and shutil.disk_usage("/").free < 2*2**30:
        raise DiskLimit("System filesystem below 2 GiB free")


def worker(case_path):
    context = read(case_path)
    case = context["case"]
    folder = Path(case_path).parent
    started = time.perf_counter()
    progress = dict(phase="startup", sites_completed=[], density_completed={},
                    started_at=now(), case_id=case["id"])
    last_written = 0.
    try:
        # The controller sets these before process startup; repeat before imports
        # for direct --worker invocation as well.
        from run_cpu_baseline import environment, build_model
        controlled = environment(case.get("physical_cores", 64))
        for key in ("TMPDIR", "XDG_CACHE_HOME"):
            if key in os.environ:
                controlled[key] = os.environ[key]
        os.environ.clear()
        os.environ.update(controlled)
        os.sched_setaffinity(0, context["affinity"])
        import numpy as np
        import jax
        import psutil
        import importlib.metadata as md
        sys.path.insert(0, str(ROOT / "code"))
        from core.cpu_baseline import run_original_cpu, _runtime
        from cpu_paper_reference import evaluate_reference
        _runtime()
        if jax.config.jax_enable_x64 or any(d.platform != "cpu" for d in jax.devices()):
            raise RuntimeError("Unexpected precision or device")
        save(folder / "environment.json", dict(python=sys.version,
            affinity=sorted(os.sched_getaffinity(0)),
            versions={p: md.version(p) for p in ("jax","jaxlib","numpy","scipy","psutil")},
            env={k:v for k,v in os.environ.items() if k.startswith(
                ("JAX_","XLA_","OMP_","MKL_","OPENBLAS_","NUMBA_","TF_","PYFLOW_"))
                 or k in ("TMPDIR","XDG_CACHE_HOME","CUDA_VISIBLE_DEVICES")},
            memory_available_bytes=psutil.virtual_memory().available,
            source_sha256=context.get("source_sha256", {})))
        import_s = time.perf_counter() - started
        ham = build_model(case, round(math.sqrt(case["n"])))
        grid = make_grid(case, context["output"])
        np.savez(folder / "inputs.npz", H2=ham.H2_spinless, H4=ham.H4_spinless, dl_list=grid)

        def emit(event):
            nonlocal last_written
            stamp = time.monotonic()
            progress.update(phase=event["phase"], site=event.get("site"),
                last_event=event, updated_at=now(), worker_elapsed_s=time.perf_counter()-started)
            if event["phase"] == "site" and event["event"] == "complete":
                progress["sites_completed"].append(event["site"])
                progress["density_completed"][str(event["site"])] = event["density"]
            if event["phase"] == "hamiltonian" and event["event"] == "complete":
                progress["hamiltonian_complete"] = event
            if event["event"] != "step" or stamp-last_written >= 2:
                disk_guard(folder, context["disk_floor_gib"])
                save(folder / "progress.json", progress)
                with (folder / "progress.jsonl").open("a") as f:
                    f.write(json.dumps(safe(event), allow_nan=False)+"\n")
                last_written = stamp
            if (event["phase"] == "hamiltonian" and event["event"] == "complete"
                    and case["stop_at_cutoff"] and not event["converged"]):
                raise NotConverged("H exhausted its prescribed finite grid")

        result = run_original_cpu(case["n"], ham, grid, case["cutoff"],
            t_val=case["t_val"], h_rtol=case["h_rtol"], h_atol=case["h_atol"],
            o_rtol=case["o_rtol"], o_atol=case["o_atol"], sites=case["sites"],
            progress_callback=emit, return_operators=case["return_operators"],
            until_converged=case["until_converged"], stop_at_cutoff=case["stop_at_cutoff"],
            extension_step=case.get("extension_step", .1),
            trajectory_memory_limit_bytes=int(context["memory_limit_bytes"]*.8),
            trajectory_block_points=128)
        result["estimate"] = estimate_ten_sites(result)
        result["case_id"] = case["id"]
        result["case"] = case
        result["import_s"] = import_s
        result["reference"] = evaluate_reference(ham.H2_spinless, ham.H4_spinless,
                                                result, result.get("operators"))
        arrays = result.pop("arrays")
        np.savez(folder / "final_arrays.npz", **arrays)
        operators = result.pop("operators", None)
        if operators is not None:
            np.savez(folder / "operators.npz", **operators)
            result["operators_file"] = "operators.npz"
        result["arrays_file"] = "final_arrays.npz"
        result["worker_wall_s"] = time.perf_counter()-started
        result["kernel_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        result["finished_at"] = now()
        save(folder / "result.json", result)
        return 0
    except Exception as exc:
        classification = ("not_converged" if isinstance(exc, NotConverged) else
                          "disk_limit" if isinstance(exc, DiskLimit) else
                          "memory_limit" if isinstance(exc, MemoryError) else "failed")
        save(folder / "result.json", dict(status=classification, case_id=case["id"],
            error=type(exc).__name__+": "+str(exc), traceback=traceback.format_exc(),
            progress=progress, finished_at=now(), worker_wall_s=time.perf_counter()-started))
        return 1


def load_outputs(folder):
    import numpy as np
    folder = Path(folder)
    result = read(folder / "result.json", {})
    with np.load(folder / "final_arrays.npz", allow_pickle=False) as z:
        result["arrays"] = {k: z[k] for k in z.files}
    ops = None
    if (folder / "operators.npz").exists():
        with np.load(folder / "operators.npz", allow_pickle=False) as z:
            ops = {k:z[k] for k in z.files}
    return result, ops


def update_comparisons(plan, output, outcomes):
    from cpu_paper_reference import compare_outputs
    compared = []
    pairs = {}
    for group in plan.get("reference_groups", []):
        for variation in group["variations"]:
            pairs[variation["case_id"]] = (group["base_case_id"], variation["comparison_kind"])
    for case in plan["cases"]:
        if case.get("grid", {}).get("anchor_case_id"):
            pairs.setdefault(case["id"], (case["grid"]["anchor_case_id"], "common_endpoint"))
    for cid, (anchor, kind) in pairs.items():
        if (outcomes.get(cid, {}).get("status") not in ("completed","sampled_completed")
                or outcomes.get(anchor, {}).get("status") not in ("completed","sampled_completed")):
            continue
        try:
            reference, rops = load_outputs(Path(output)/"cases"/anchor)
            actual, aops = load_outputs(Path(output)/"cases"/cid)
            comparison = compare_outputs(reference, rops, actual, aops)
            compared.append(dict(case_id=cid, reference_id=anchor, comparison_kind=kind,
                interpretation=("Cutoff sensitivity uses different stopping endpoints; passed is not an equivalence gate"
                    if not comparison.get("same_flow_endpoint") else "Common endpoint comparison"), comparison=comparison))
        except Exception as exc:
            compared.append(dict(case_id=cid, reference_id=anchor, comparison_kind=kind, error=str(exc)))
    save(Path(output)/"e_comparisons.json", compared)


def write_report(plan, output, outcomes, status, active=None):
    import csv
    output = Path(output)
    rows = []
    for case in plan["cases"]:
        state = outcomes.get(case["id"], {})
        result = read(output/"cases"/case["id"]/"result.json", {})
        m = state.get("measurement", {})
        rows.append(dict(case_id=case["id"], groups=",".join(case["groups"]),
            n=case["n"], model=case["dis_type"], d=case["d"], seed=case["seed"],
            delta=case["delta"], t=case["t_val"], status=state.get("status","pending"),
            sites=len(case["sites"]), worker_wall_s=m.get("wall_s",result.get("worker_wall_s")),
            measurement_is_historical=state.get("measurement_is_historical",False),
            solver_s=result.get("timing",{}).get("total_s"),
            rss_peak_bytes=m.get("peak_rss_bytes"), H2=result.get("H2_offdiag_max"),
            H4=result.get("H4_offdiag_max"),
            converged=result.get("converged"), stop_reason=result.get("stop_reason"),
            flow_time=result.get("flow_time_reached"), steps=result.get("steps_evolved"),
            cpu_s=m.get("cpu_s"), effective_cores=m.get("effective_cpu_cores"),
            mechanism_checks_passed=result.get("reference",{}).get("mechanism_checks_passed"),
            all_recorded_values_finite=result.get("reference",{}).get("all_recorded_values_finite"),
            reference_error=result.get("reference",{}).get("reference_error"),
            physical_accuracy_certified=result.get("reference",{}).get("physical_accuracy_certified"),
            error=state.get("error")))
    save(output/"summary.json", dict(status=status, updated_at=now(), active_case=active,
        counts=dict(Counter(r["status"] for r in rows)), cases=rows))
    if rows:
        with (output/"summary.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines=["# CPU 论文实验运行报告", "", "本报告由队列实时生成；pending/running 不是完成结果。",
           "", "状态：`%s`；更新时间（UTC）：%s。"%(status,now()),
           "", "CPU 固定 64 物理核；n≤16 全站点，n≥25 仅 10 个完整算符。",
           "C 组无总步数/流时间/墙钟上限；明确失败后继续；未报错的不收敛实例可能持续运行。",
           "历史结果单独标 reused，不声称本次重跑、当前版本认证或独占测量。",
           "执行完成、H2 达标、物理精度达标是不同判据。", "",
           "| Case | 组 | n | 势 | d | seed | Δ | t | 状态 |", "|---|---|---:|---|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append("| {case_id} | {groups} | {n} | {model} | {d} | {seed} | {delta} | {t} | {status} |".format(**r))
    (output/"REPORT.md").write_text("\n".join(lines)+"\n")


def run_queue(plan, output, execute_case, *, cancelled=lambda:False, on_update=lambda *x:None):
    """Fail-independent queue, dependency checks and durable terminal outcomes."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    outcomes=read(output/"outcomes.json", {})
    for case in plan["cases"]:
        cid=case["id"]
        if cancelled():
            on_update(outcomes,"cancelled",None); return outcomes
        if outcomes.get(cid,{}).get("status") in TERMINAL:
            continue
        dependencies=case.get("depends_on",[])
        missing=[d for d in dependencies if outcomes.get(d,{}).get("status") not in
                 ("completed","sampled_completed","reused")]
        if missing:
            outcome=dict(status="blocked_dependency",error="Unavailable dependencies: "+",".join(missing))
        else:
            outcomes[cid]=dict(status="running",started_at=now())
            save(output/"outcomes.json",outcomes); on_update(outcomes,"running",cid)
            try:
                outcome=execute_case(case)
                if outcome.get("status") not in TERMINAL | {"cancelled"}:
                    raise ValueError("Invalid executor terminal status")
            except Exception as exc:
                outcome=dict(status="disk_limit" if isinstance(exc,DiskLimit) else "failed",
                             error=type(exc).__name__+": "+str(exc),
                             traceback=traceback.format_exc())
        outcome["finished_at"]=now(); outcomes[cid]=outcome
        save(output/"outcomes.json",outcomes)
        on_update(outcomes,"running",None)
        if outcome["status"]=="cancelled":
            on_update(outcomes,"cancelled",None); return outcomes
    on_update(outcomes,"finished",None)
    return outcomes


def run_suite(plan, output):
    import fcntl
    import psutil
    from cpu_baseline_supervisor import supervise
    from run_cpu_baseline import environment, physical_affinity, memory_estimate
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=True)
    with (output/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_sources(plan)
        manifest_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
        prior=read(output/"controller.json")
        if prior and prior.get("manifest_hash")!=manifest_hash:
            raise ValueError("Cannot resume with a different manifest")
        # A controller crash may leave its independently supervised child alive.
        # Never start a second case while an old worker still references this run.
        for proc in psutil.process_iter(["pid","cmdline"]):
            try:
                args=proc.info["cmdline"] or []
                if proc.pid!=os.getpid() and "--worker" in args and any(str(output) in a for a in args):
                    raise RuntimeError("Existing worker still active: PID %d"%proc.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
        outcomes=read(output/"outcomes.json",{})
        for cid, state in outcomes.items():
            if state.get("status")=="running":
                state.update(status="interrupted",error="Previous controller/worker stopped; numerical state is not resumable")
        save(output/"outcomes.json",outcomes)
        tmp=output.parent/"tmp"; cache=output.parent/"cache"
        tmp.mkdir(exist_ok=True); cache.mkdir(exist_ok=True)
        save(output/"manifest.json",plan)
        evidence={r.get("evidence_id",r.get("id")):r for r in plan.get("reused",[])}

        def execute(case):
            folder=output/"cases"/case["id"]; folder.mkdir(parents=True,exist_ok=True)
            if case["action"]=="reuse":
                record=evidence[case["evidence_id"]]
                for artifact in record["artifacts"]:
                    if digest(inside_root(artifact["path"]))!=artifact["sha256"]:
                        raise ValueError("Historical artifact hash mismatch")
                save(folder/"evidence.json",record)
                original=read(inside_root(record["result_path"]))
                save(folder/"result.json",dict(original, reuse_evidence=record,
                     execution_note="Historical result; not rerun or certified by this suite"))
                historical_measurement = (read(inside_root(record["measurement_path"]),{})
                    if record.get("measurement_path") else {})
                return dict(status="reused",evidence_id=case["evidence_id"],
                    measurement=historical_measurement,measurement_is_historical=True)
            disk_guard(output,20)
            affinity=physical_affinity(case.get("physical_cores",64))
            limit=min(int(psutil.virtual_memory().available*.7),350*2**30)
            points=case["grid"].get("points",10000)
            anchor=case["grid"].get("anchor_case_id")
            if anchor:
                import numpy as np
                with np.load(output/"cases"/anchor/"final_arrays.npz",allow_pickle=False) as z:
                    points=len(z["dl_list"])
            if "values" in case["grid"]:
                points=len(case["grid"]["values"])
            points=(points-1)*2**case["grid"].get("refinement",0)+1
            required=memory_estimate(case["n"],points)
            if required["preflight_bytes"]>limit:
                return dict(status="memory_preflight_rejected",required=required,memory_limit_bytes=limit)
            context=dict(case=case,output=str(output),affinity=affinity,
                         memory_limit_bytes=limit,disk_floor_gib=20,
                         source_sha256=plan.get("source_sha256",{}))
            save(folder/"case.json",context)
            env=environment(case.get("physical_cores",64))
            env.update(TMPDIR=str(tmp),XDG_CACHE_HOME=str(cache))
            measurement=supervise([sys.executable,str(Path(__file__).resolve()),"--worker",str(folder/"case.json")],
                 folder,timeout_s=None,memory_limit_bytes=limit,sample_interval_s=.5,env=env)
            save(folder/"measurement.json",measurement)
            result=read(folder/"result.json",{})
            if measurement["status"]!="completed":
                status=measurement["status"]
                if status not in TERMINAL|{"cancelled"}: status="failed"
                if result.get("status") in ("not_converged","memory_limit","disk_limit"):
                    status=result["status"]
                return dict(status=status,measurement=measurement,error=result.get("error",measurement["termination_reason"]))
            if result.get("status") not in ("complete","partial_sites_completed"):
                raise ValueError("Worker exit zero without valid scientific output")
            if result.get("sites")!=case["sites"]:
                raise ValueError("Incorrect completed site coverage")
            if not (folder/"final_arrays.npz").is_file():
                raise ValueError("Missing final arrays")
            return dict(status="completed" if result["completed"] else "sampled_completed",measurement=measurement)

        def update(outcomes,status,active):
            save(output/"controller.json",dict(pid=os.getpid(),manifest_hash=manifest_hash,
                status=status,active_case=active,updated_at=now(),outcomes=len(outcomes)))
            write_report(plan,output,outcomes,status,active)
            try:
                update_comparisons(plan,output,outcomes)
            except Exception as exc:
                save(output/"comparison_error.json",dict(error=str(exc),updated_at=now()))

        outcomes=run_queue(plan,output,execute,cancelled=lambda:(output/"CANCEL").exists(),on_update=update)
        return outcomes


def smoke_plan():
    common=dict(groups=["smoke"],action="run",n=4,dim=2,dis_type="linear",d=2.,J=.2,
        delta=.1,seed=42,t_val=0.,cutoff=.15,h_rtol=1e-6,h_atol=1e-6,o_rtol=1e-6,o_atol=1e-6,
        sites=list(range(4)),physical_cores=64,return_operators=True,extension_step=.01,
        until_converged=True,stop_at_cutoff=True,depends_on=[])
    first=dict(common,id="smoke_unlimited",grid=dict(values=[0.,.001],refinement=0,anchor_case_id=None))
    replay=dict(common,id="smoke_fixed_endpoint",until_converged=False,stop_at_cutoff=False,
        depends_on=[first["id"]],grid=dict(anchor_case_id=first["id"],refinement=0))
    return dict(schema_version=1,mode="smoke",cases=[first,replay],reused=[],
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in source_files()})


def validate_smoke(output, outcomes):
    output = Path(output)
    errors = []
    for cid in ("smoke_unlimited", "smoke_fixed_endpoint"):
        if outcomes.get(cid, {}).get("status") != "completed":
            errors.append(cid + " did not complete")
            continue
        result = read(output/"cases"/cid/"result.json", {})
        ref = result.get("reference", {})
        if ref.get("reference_error") or result.get("sites") != [0,1,2,3]:
            errors.append(cid + " missing valid complete reference/site coverage")
        if not ref.get("all_recorded_values_finite"):
            errors.append(cid + " contains nonfinite output")
        if ref.get("mechanism_checks_passed") is not True:
            errors.append(cid + " failed t=0 operator roundtrip")
        if ref.get("physical_accuracy_certified") is not True:
            errors.append(cid + " failed independent t=0 physical reference")
        if cid == "smoke_unlimited":
            if (result.get("steps_evolved", 0) <= 1 or not result.get("converged")
                    or result.get("flow_time_reached",0) <= .001
                    or result.get("stop_reason") != "h2_cutoff"
                    or result.get("H2_offdiag_max",float("inf")) > result.get("h2_cutoff",0)):
                errors.append("Unlimited run did not extend the initial grid and converge")
            if (result.get("numerical", {}).get("total_steps_cap") is not None
                    or result.get("numerical", {}).get("flow_time_cap") is not None):
                errors.append("Unlimited run unexpectedly has a step cap")
        elif result.get("stop_reason") != "fixed_endpoint":
            errors.append("Replay did not use the prescribed fixed endpoint")
    pairs = read(output/"e_comparisons.json", [])
    comparison = pairs[0].get("comparison", {}) if len(pairs)==1 else {}
    required = {"density","imbalance","H2","H4","forward2","forward4","backward2","backward4"}
    if (comparison.get("passed") is not True or comparison.get("skipped")
            or set(comparison.get("comparisons", {})) != required):
        errors.append("Unlimited and fixed endpoint replay do not agree")
    if all(outcomes.get(cid,{}).get("status")=="completed" for cid in
           ("smoke_unlimited","smoke_fixed_endpoint")):
        import numpy as np
        with np.load(output/"cases/smoke_unlimited/final_arrays.npz",allow_pickle=False) as a:
            with np.load(output/"cases/smoke_fixed_endpoint/final_arrays.npz",allow_pickle=False) as b:
                if not np.array_equal(a["dl_list"],b["dl_list"]):
                    errors.append("Replay grid differs from unlimited grid")
    save(output/"validation.json",dict(passed=not errors, errors=errors, checked_at=now()))
    return not errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--plan")
    parser.add_argument("--package")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if not args.output:
        parser.error("--output is required")
    if args.smoke:
        outcomes = run_suite(smoke_plan(),args.output)
        return 0 if validate_smoke(args.output, outcomes) else 1
    elif args.execute:
        if not args.plan: parser.error("--execute requires a frozen --plan")
        run_suite(read(args.plan),args.output)
    else:
        prepare(args.output,args.package)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
