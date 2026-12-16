"""Run the isolated host-anchor short window after the shard A/B queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def memory_available():
    info = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(row.split()[1] for row in info if row.startswith("MemAvailable:"))) * 1024
    for limit, current in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                           ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                            "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        if Path(limit).is_file() and Path(current).is_file():
            bound = Path(limit).read_text().strip()
            if bound.isdecimal():
                available = min(available, int(bound) - int(Path(current).read_text()))
    return available


def run(root):
    while not (root / "status").exists():
        time.sleep(10)
    if (root / "status").read_text().strip() != "complete":
        raise RuntimeError("Shard pair queue did not complete")
    reference = root / "results/a3"
    cfg = json.loads((reference / "config.json").read_text())
    previous = Path(cfg["source_directory"]).parent
    source = root / "host_source"
    subprocess.run([sys.executable, str(root / "host_anchor_candidate.py"),
                    "--source", cfg["source_directory"], "--dest", str(source)], check=True)
    # The probe archives only even interior points of each 40-interval block.
    # Allow room for the measured payload plus ordinary process / staging memory.
    frames = sum(step % 2 == 0 and step % 40 != 0 for step in range(1, 241))
    payload = frames * (64 ** 4 + 64 ** 2) * 4
    available = memory_available()
    if available < payload + 4 * 2**30:
        raise RuntimeError(f"Insufficient host headroom for {payload} archive bytes: {available} available")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QDS_", "TRITON_"))}
    env.update(cfg["environment"], QDS_N64_HOST_ANCHOR_STRIDE="2", PYTHONUNBUFFERED="1",
               PPI_CAPACITY_DRIVER="/tmp/ppi-n64-eta-capacity.1XX7EWsJ/run.py")
    out = root / "results/host2"
    cmd = [sys.executable, str(previous / "bench.py"), "run", "--source", str(source),
           "--out", str(out), "--intervals", "241", "--k", "40",
           "--counts", "15,17,16,16", "--lookahead", "off"]
    with (root / "results/host2.log").open("x") as log:
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    stats = dict(solver_pid=child.pid, exit_code=child.returncode, solver_max_rss_kib=usage.ru_maxrss,
                 available_host_bytes_before=available, expected_host_h_bytes=payload)
    (root / "host_resources.json").write_text(json.dumps(stats, indent=2) + "\n")
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, cmd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.launch:
        with (root / "host_queue.log").open("x") as log:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print("host probe queued", child.pid, flush=True)
    else:
        try:
            run(root)
        except BaseException:
            (root / "host_status").write_text("failed\n")
            raise
        (root / "host_status").write_text("complete\n")
