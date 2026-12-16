"""Run three alternating n=64 shard pairs against the archived short-window driver."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


PREVIOUS = Path("/tmp/ppi-n64-eta-overlap.SGK7aNYj")
MONITOR = Path("/tmp/ppi-n64-eta-capacity.1XX7EWsJ/run.py")


def launch():
    work = Path(tempfile.mkdtemp(prefix="ppi-n64-shard-pair."))
    worker = work / "run_pairs.py"
    worker.write_bytes(Path(__file__).read_bytes())
    with (work / "queue.log").open("x") as log:
        job = subprocess.Popen([sys.executable, "-u", str(worker)], cwd=work,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    print(work, job.pid, flush=True)


def run(work):
    reference = json.loads((PREVIOUS / "results/shard15_off/config.json").read_text())
    source = Path(reference["source_directory"])
    bench = PREVIOUS / "bench.py"
    files = {source / path: digest for path, digest in reference["sources"].items()}
    files[bench] = reference["runner_sha256"]
    files[MONITOR] = reference["monitor_sha256"]
    files[source / "diagnostics/n49_scaling_opt_20261203/run_case.py"] = reference["settings_helper_sha256"]
    for path, digest in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Archived experiment source changed: {path}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QDS_", "TRITON_"))}
    env.update(reference["environment"], PPI_CAPACITY_DRIVER=str(MONITOR), PYTHONUNBUFFERED="1")
    results = work / "results"
    results.mkdir()
    for rep in range(1, 4):
        for variant, counts in (("a", "15,17,16,16"), ("b", "15,16,17,16")):
            label = f"{variant}{rep}"
            cmd = [sys.executable, str(bench), "run", "--source", str(source),
                   "--out", str(results / label), "--intervals", "241", "--k", "40",
                   "--counts", counts, "--lookahead", "off"]
            print("start", label, time.time(), flush=True)
            with (results / f"{label}.log").open("x") as log:
                status = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            status.check_returncode()
            print("finish", label, time.time(), flush=True)


if __name__ == "__main__":
    if "--launch" in sys.argv:
        launch()
    else:
        work = Path(__file__).resolve().parent
        try:
            run(work)
        except BaseException:
            (work / "status").write_text("failed\n")
            raise
        (work / "status").write_text("complete\n")
