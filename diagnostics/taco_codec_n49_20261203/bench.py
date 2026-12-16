"""Compare checkpoint footprints at n=49. The two stages share the same FP32 inputs."""
import argparse
import hashlib
import json
import platform
import sys
import time
import zlib
from pathlib import Path

import numpy as np


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def write_report(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def capture(project, out):
    import torch

    driver = project / "diagnostics"
    sys.path[:0] = [str(project), str(driver / "sampling_compression_validation_20261125"),
                    str(driver / "ppt_eval_20261202")]
    from common import setup_runtime, BASE_HAMILTONIAN
    from run_validation import collect_h_trajectory
    from flow_imb_optimized.checkpoint_compression import (
        CompressionOptions, PhaseCompressionState, encode_checkpoint, decode_checkpoint,
    )

    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("h4_*.npy")) or (out / "capture.json").exists():
        raise FileExistsError(f"Capture directory already contains frames: {out}")
    dev = setup_runtime()
    traj = collect_h_trajectory(49, BASE_HAMILTONIAN, ckpt_step=40, device=str(dev))
    if traj["steps_evolved"] != 6352 or len(traj["snapshots"]) != 160:
        raise ValueError("Unexpected stopping point or sample count")
    options = CompressionOptions(coo_encoding="sliced", phase_aware=True)
    state = PhaseCompressionState()
    rows = []
    with torch.no_grad():
        for step, h2, h4 in traj["snapshots"]:
            a = h4.contiguous().numpy()
            np.save(out / f"h4_{step}.npy", a, allow_pickle=False)
            x, y = h2.to(dev), h4.to(dev)
            packet = encode_checkpoint(x, y, step, options, state=state)
            rx, ry = decode_checkpoint(packet)
            assert torch.equal(rx, x)
            diff = (ry - y).abs()
            ae = float(diff.max())
            scaled = float((diff / (options.atol + options.rtol * y.abs())).max())
            if not 0 <= scaled <= 1:
                raise ValueError((step, scaled))
            rows.append(dict(step=step, h2_bytes=h2.numel()*h2.element_size(),
                             h2_sha256=digest(h2.contiguous().numpy().data),
                             h4_sha256=digest(a.data), h4_bytes=a.nbytes, size=packet.nbytes,
                             format=packet.kind, max_abs=ae, max_scaled=scaled))
    paths = ["flow_imb_optimized/checkpoint_compression.py",
             "flow_imb_optimized/ode_lowmem.py",
             "diagnostics/ppt_eval_20261202/common.py",
             "diagnostics/sampling_compression_validation_20261125/run_validation.py"]
    src = {p:digest((project/p).read_bytes()) for p in paths}
    write_report(out/"capture.json",dict(gpu=torch.cuda.get_device_name(dev), torch=str(torch.__version__),
                 tf32=torch.backends.cuda.matmul.allow_tf32, model=BASE_HAMILTONIAN, n=49,
                 intervals=traj["steps_evolved"], stride=40, sources=src, rows=rows))
    print("GPU capture complete:", len(rows), sum(i["size"] for i in rows), flush=True)


def external(out, tolerances):
    import zfpy
    import importlib.metadata

    captured = json.loads((out/"capture.json").read_text())
    if (out / "external.json").exists():
        raise FileExistsError(out / "external.json")
    sites = np.arange(captured["n"])
    i = sites[:, None]
    j = sites[None, :]
    policies = [("zlib-6", None), ("ZFP-reversible", None)]
    policies.extend((f"ZFP-abs-{tol:g}", tol) for tol in tolerances)
    rows = []
    for frame in captured["rows"]:
        a = np.load(out / f"h4_{frame['step']}.npy", allow_pickle=False)
        assert a.dtype == np.float32 and a.shape == (49,)*4 and digest(a.data)==frame["h4_sha256"]
        for label, tol in policies:
            t0 = time.perf_counter()
            if label.startswith("zlib"):
                packet = zlib.compress(a.data, level=int(label[-1]))
            else:
                packet = zfpy.compress_numpy(a, write_header=True, **({"tolerance":tol} if tol else {}))
            t1 = time.perf_counter()
            if label.startswith("zlib"):
                restored = np.frombuffer(zlib.decompress(packet), dtype=np.float32).reshape(a.shape)
            else:
                restored = zfpy.decompress_numpy(packet)
            t2 = time.perf_counter()
            assert restored.shape == a.shape and restored.dtype == a.dtype
            if tol is None and digest(restored.tobytes(order="C")) != frame["h4_sha256"]:
                raise ValueError(f"Lossless decode differed at {frame['step']}")
            delta = np.abs(restored - a)
            scaled = float(np.max(delta / (1e-8 + 1e-6*np.abs(a))))
            ae = float(delta.max())
            channel_error = max(float(delta[i,i,j,j].max()), float(delta[i,j,j,i].max()))
            rows.append(dict(step=frame["step"], method=label,
                             bytes=len(packet)+frame["h2_bytes"], max_abs=ae, max_scaled=scaled,
                             max_protected_channel_abs=channel_error, encode_s=t1-t0, decode_s=t2-t1))
        if len(rows) % (20 * len(policies)) == 0:
            print("External codecs:", len(rows)//len(policies), "frames",flush=True)
    sums = []
    for label, tol in policies:
        group = [r for r in rows if r["method"]==label]
        sums.append(dict(method=label, tolerance=tol, checkpoints=len(group), bytes=sum(r["bytes"] for r in group),
                    max_abs=max(r["max_abs"] for r in group), max_scaled=max(r["max_scaled"] for r in group),
                    max_protected_channel_abs=max(r["max_protected_channel_abs"] for r in group),
                    n_pass=sum(r["max_scaled"] <= 1 for r in group), encode_s=sum(r["encode_s"] for r in group),
                    decode_s=sum(r["decode_s"] for r in group)))
    write_report(out/"external.json",dict(zfpy=importlib.metadata.version("zfpy"), zlib=zlib.ZLIB_RUNTIME_VERSION,
                 numpy=np.__version__, python=platform.python_version(), method_order=[l for l,_ in policies],
                 summary=sums, rows=rows))
    print("Done", sums, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["capture","external"])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--project",type=Path)
    p.add_argument("--tolerances",type=float,nargs="+",default=[1e-8,1e-6])
    args=p.parse_args()
    if args.stage=="capture":
        capture(args.project.resolve(),args.output)
    else:
        external(args.output,args.tolerances)
