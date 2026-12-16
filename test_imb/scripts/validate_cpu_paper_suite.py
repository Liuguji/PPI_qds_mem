#!/usr/bin/env python3
"""Server preflight gates. Deadlines apply ONLY to tests, never formal C cases."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    output = run/"validation"
    output.mkdir(parents=True, exist_ok=True)
    import psutil
    import importlib.metadata as md
    from run_cpu_paper_suite import save, verify_sources, read
    verify_sources(read(run/"manifest.json"))
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        env[key] = "1"
    env.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false", CUDA_VISIBLE_DEVICES="",
        USE_JIT_FLOW="0", TMPDIR=str(run/"tmp"), XDG_CACHE_HOME=str(run/"cache"),
        PYTHONPYCACHEPREFIX=str(run/"cache/pycache"))
    for key in list(env):
        if key.startswith("PYFLOW_"):
            del env[key]
    save(output/"environment.json",dict(hostname=platform.node(),platform=platform.platform(),
        python=sys.version,versions={p:md.version(p) for p in ("numpy","scipy","jax","jaxlib","numba","psutil")},
        cpu_topology=subprocess.check_output(["lscpu"],text=True),
        allowed_affinity=sorted(os.sched_getaffinity(0)),
        memory=dict(psutil.virtual_memory()._asdict()),
        disk={p:dict(shutil.disk_usage(p)._asdict()) for p in ("/",str(run))},
        checked_at=datetime.now(timezone.utc).isoformat()))
    scripts = ROOT/"test_imb/scripts"
    gates = [
        ("paper_unit", ["-m","unittest","discover","-s",str(scripts),"-p","test_cpu_paper_*.py","-v"],300),
        ("legacy_harness", [str(scripts/"test_cpu_baseline_harness.py"),"-v"],300),
        ("legacy_numerics", [str(scripts/"test_cpu_baseline_numerics.py"),"--metrics-json",
                             str(output/"numerical_gate_metrics.json"),"-v"],900),
        ("real_smoke", [str(scripts/"run_cpu_paper_suite.py"),"--smoke","--output",str(run/"smoke")],600),
    ]
    results = []
    for name, argv, timeout in gates:
        print("START", name, flush=True)
        started = time.monotonic()
        log = output/(name+".log")
        with log.open("w") as stream:
            child = subprocess.Popen([sys.executable]+argv,cwd=ROOT,env=env,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            timed_out = False
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                # Some tests create private worker groups; stop only descendants
                # of this test, including those in a different process group.
                tree = psutil.Process(child.pid).children(recursive=True)+[psutil.Process(child.pid)]
                for proc in reversed(tree):
                    try: proc.terminate()
                    except psutil.NoSuchProcess: pass
                _, alive = psutil.wait_procs(tree, timeout=5)
                for proc in alive:
                    try: proc.kill()
                    except psutil.NoSuchProcess: pass
                child.wait(timeout=10)
                code = child.returncode
        content = log.read_text(errors="replace")
        skipped = "skipped=" in content
        result=dict(gate=name,exit_code=code,wall_s=time.monotonic()-started,
                    timeout=timed_out,skipped_tests=skipped,log=str(log),passed=code==0 and not skipped)
        results.append(result)
        save(output/"validation.json",dict(passed=len(results)==len(gates) and all(x["passed"] for x in results),gates=results))
        print(json.dumps(result),flush=True)
        print(content[-5000:] if not result["passed"] else content[-450:],flush=True)
        if not result["passed"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
