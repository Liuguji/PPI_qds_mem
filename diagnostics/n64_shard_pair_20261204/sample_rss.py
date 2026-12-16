"""Read the kernel RSS high-water mark for just the six shard test processes."""
import json
from pathlib import Path
import sys
import time


def sample(run, label):
    config = run / "config.json"
    if not config.exists() or (run / "exit").exists():
        return None
    pid = json.loads(config.read_text())["solver_pid"]
    proc = Path("/proc") / str(pid)
    try:
        argv = proc.joinpath("cmdline").read_bytes().decode().strip("\0").split("\0")
        if "--out" not in argv or argv[argv.index("--out") + 1] != str(run):
            return None
        values = [line for line in proc.joinpath("status").read_text().splitlines()
                  if line.startswith("VmHWM:")]
        if values:
            return dict(case=label, solver_pid=pid, max_rss_kib=int(values[0].split()[1]),
                        sample_time=time.time())
    except (FileNotFoundError, ProcessLookupError):
        return None


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    path = root / "sampled_rss.json"
    peaks = {}
    while not (root / "status").exists():
        for rep in range(1, 4):
            for variant in ("a", "b"):
                label = f"{variant}{rep}"
                point = sample(root / "results" / label, label)
                if point and point["max_rss_kib"] >= peaks.get(label, {}).get("max_rss_kib", 0):
                    peaks[label] = point
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(peaks, indent=2) + "\n")
        tmp.replace(path)
        time.sleep(5)
