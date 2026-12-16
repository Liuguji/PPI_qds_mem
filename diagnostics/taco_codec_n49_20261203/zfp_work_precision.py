"""Verify the caller-selected local-error bound with a wider ZFP transform workspace."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import zfpy

from bench import digest, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Contains bench.py capture-stage output")
    args = parser.parse_args()
    out = args.directory
    source = json.loads((out / "capture.json").read_text())
    dest = out / "zfp_work_precision.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows = []
    sites = np.arange(source["n"])
    i, j = sites[:, None], sites[None, :]
    for frame in source["rows"]:
        a = np.load(out / f"h4_{frame['step']}.npy", allow_pickle=False)
        assert a.dtype == np.float32 and digest(a.data) == frame["h4_sha256"]
        t0 = time.perf_counter()
        data = zfpy.compress_numpy(a.astype(np.float64), tolerance=1e-8, write_header=True)
        t1 = time.perf_counter()
        restored = zfpy.decompress_numpy(data).astype(np.float32)
        t2 = time.perf_counter()
        assert restored.shape == a.shape
        delta = np.abs(a.astype(np.float64) - restored)
        score = float(np.max(delta / (1e-8 + 1e-6 * np.abs(a.astype(np.float64)))))
        if not np.isfinite(score):
            raise ValueError(frame["step"])
        rows.append(dict(step=frame["step"], bytes=len(data)+frame["h2_bytes"],
                         max_abs=float(delta.max()), max_scaled=score,
                         max_protected_channel_abs=max(float(delta[i,i,j,j].max()),float(delta[i,j,j,i].max())),
                         encode_s=t1-t0, decode_s=t2-t1))
    summary = dict(method="ZFP-f64-abs-1e-08", tolerance=1e-8, checkpoints=len(rows),
                   bytes=sum(r["bytes"] for r in rows), max_abs=max(r["max_abs"] for r in rows),
                   max_scaled=max(r["max_scaled"] for r in rows),
                   max_protected_channel_abs=max(r["max_protected_channel_abs"] for r in rows),
                   n_pass=sum(r["max_scaled"] <= 1 for r in rows), encode_s=sum(r["encode_s"] for r in rows),
                   decode_s=sum(r["decode_s"] for r in rows))
    write_report(dest, dict(summary=summary, rows=rows))
    print("Wider transform complete:", summary, flush=True)


if __name__ == "__main__":
    main()
