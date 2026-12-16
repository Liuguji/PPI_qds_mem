"""Encode full H2+H4 anchors into framed streams and replay from the bytes on disk.

Each frame is little endian: step u32, n u16, kind u16, payload length u64,
then n*n FP32 H2 values and a kind-specific H4 representation.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import struct
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import zfpy
from flow_imb_optimized.checkpoint_compression import (
    Checkpoint, CompressionOptions, decode_checkpoint, encode_checkpoint,
)
from flow_imb_optimized.forward_snapshot import ForwardSnapshot, save_forward_snapshot

FRAME = struct.Struct('<IHHQ')
KINDS = ['dense', 'coo', 'coo_sliced', 'zfp', 'zlib']
TOLERANCES = {'zfp8': 1e-8, 'zfp6': 1e-6, 'zfp64_8': 1e-8}
POLICIES = ['dense', 'sliced', 'zlib', 'zfprev', *TOLERANCES]
GATE = 1e-6


def sha(data):
    return hashlib.sha256(data).hexdigest()


def timed(times, key, fn, gpu=False):
    if gpu:
        torch.cuda.synchronize()
    t = time.perf_counter()
    result = fn()
    if gpu:
        torch.cuda.synchronize()
    times[key] += time.perf_counter() - t
    return result


def tensor(arr):
    return torch.from_numpy(arr.copy())


def encode(h2, h4, step, method, times):
    if method == 'sliced':
        gd = timed(times, 'input_h2d_s', lambda: [x.cuda() for x in (h2, h4)], True)
        opts = CompressionOptions(mode='coo', coo_encoding='sliced', min_savings=0.,
                                  coo_eps=1e-8, atol=1e-8, rtol=1e-6)
        pkt = timed(times, 'codec_encode_s', lambda: encode_checkpoint(*gd, step, opts), True)
        parts = timed(times, 'encoded_d2h_s', lambda: [x.cpu() for x in pkt.tensors], True)
        data = b''.join(x.numpy().tobytes() for x in parts)
        assert len(data) == pkt.nbytes
        return pkt.kind, data
    a = h4.numpy()
    assert a.flags.c_contiguous and a.dtype == np.dtype('<f4')
    if method == 'dense':
        h4_stream = a.tobytes()
        kind = 'dense'
    elif method == 'zlib':
        h4_stream = timed(times, 'codec_encode_s',
                          lambda: zlib.compress(memoryview(a).cast('B'), level=6))
        kind = 'zlib'
    elif method == 'zfprev':
        h4_stream = timed(times, 'codec_encode_s',
                          lambda: zfpy.compress_numpy(a, write_header=True))
        assert zfpy.header(h4_stream)['mode'] == 'reversible'
        kind = 'zfp'
    elif method == 'zfp64_8':
        h4_stream = timed(times, 'codec_encode_s', lambda: zfpy.compress_numpy(
            a.astype(np.float64), tolerance=TOLERANCES[method], write_header=True))
        assert zfpy.header(h4_stream)['type'] == np.float64
        kind = 'zfp'
    else:
        h4_stream = timed(times, 'codec_encode_s', lambda: zfpy.compress_numpy(
            a, tolerance=TOLERANCES[method], write_header=True))
        kind = 'zfp'
    return kind, h2.numpy().tobytes() + h4_stream


def decode(payload, n, step, kind, gpu_method, times):
    h2b = n*n*4
    h2 = tensor(np.frombuffer(payload[:h2b], '<f4').reshape(n, n))
    h4b = payload[h2b:]
    if gpu_method:
        if kind == 'coo':
            assert len(h4b) % 8 == 0
            split = len(h4b)//2
            parts = [np.frombuffer(h4b[:split], '<i4'), np.frombuffer(h4b[split:], '<f4')]
        elif kind == 'coo_sliced':
            split = 4*(n*n+1)
            ptr = np.frombuffer(h4b[:split], '<i4')
            count = int(ptr[-1])
            width = 1 if n <= 16 else 2
            end = split + count*width
            assert end+count*4 == len(h4b)
            coords = np.frombuffer(h4b[split:end], np.uint8)
            if width == 2:
                coords = coords.reshape(count, 2)
            parts = [ptr, coords, np.frombuffer(h4b[end:], '<f4')]
        else:
            assert kind == 'dense'
            parts = [np.frombuffer(h4b, '<f4').reshape((n,)*4)]
        parts = [h2] + [tensor(p) for p in parts]
        gd = timed(times, 'encoded_h2d_s', lambda: [p.cuda() for p in parts], True)
        pkt = Checkpoint(step, n, kind, tuple(gd))
        hh = timed(times, 'codec_decode_s', lambda: decode_checkpoint(pkt), True)
        return timed(times, 'restored_d2h_s', lambda: tuple(p.cpu() for p in hh), True)
    if kind == 'zfp':
        arr = timed(times, 'codec_decode_s', lambda: zfpy.decompress_numpy(h4b).astype(np.float32,copy=False))
    else:
        raw = timed(times, 'codec_decode_s', lambda: zlib.decompress(h4b)) if kind == 'zlib' else h4b
        arr = np.frombuffer(raw, '<f4').reshape((n,)*4)
    assert arr.shape == (n,)*4 and arr.dtype == np.float32
    return h2, tensor(arr)


def run(path, method):
    snap = ForwardSnapshot(path/'base')
    records = snap.load_checkpoints()
    states = snap.load_states([torch.device('cpu')], snap.ranges)
    dest = path/f'{method}.bin'
    times = Counter()
    kind_counts = Counter()
    details = []
    src = hashlib.sha256()
    restored = hashlib.sha256()
    dense_payload = 0
    # Single unrecorded encode+decode to initialize the selected backend.
    w2, w4 = records[0].tensors
    wk, wb = encode(w2, w4, 0, method, Counter())
    decode(wb, snap.n, 0, wk, method == 'sliced', Counter())
    with dest.open('wb') as stream:
        for rec in records:
            assert rec.kind == 'dense'
            h2, h4 = rec.tensors
            dense_payload += rec.nbytes
            kind, data = encode(h2, h4, rec.step, method, times)
            header = FRAME.pack(rec.step, snap.n, KINDS.index(kind), len(data))
            stream.write(header)
            stream.write(data)
            kind_counts[kind] += 1
    new_records = []
    with dest.open('rb') as stream:
        for rec in records:
            step, n, tag, size = FRAME.unpack(stream.read(FRAME.size))
            assert (step, n) == (rec.step, snap.n)
            buf = stream.read(size)
            assert len(buf) == size
            h2, h4 = rec.tensors
            act2, act4 = decode(buf, n, step, KINDS[tag], method == 'sliced', times)
            base2, base4 = h2.numpy(), h4.numpy()
            assert act2.numpy().tobytes() == base2.tobytes()
            for digest, arr in ((src, base4), (restored, act4.numpy())):
                digest.update(base2.tobytes())
                digest.update(arr.tobytes())
            diff = np.abs(base4.astype(np.float64) - act4.numpy())
            assert np.isfinite(diff).all()
            details.append(dict(step=step, kind=KINDS[tag], wire_bytes=FRAME.size+size,
                                h2_bytes=base2.nbytes, h4_stream_bytes=size-base2.nbytes,
                                effective_density=float(np.mean(np.abs(base4) >= 1e-8)),
                                h4_max_abs=float(diff.max()), h4_scaled_max=float(
                                    (diff/(1e-8+1e-6*np.abs(base4.astype(np.float64)))).max()),
                                h4_rel_fro=float(np.linalg.norm(diff.ravel()) /
                                    max(1e-30, np.linalg.norm(base4.astype(np.float64).ravel())))))
            new_records.append(Checkpoint(step, snap.n, 'dense', (act2, act4)))
        assert stream.read(1) == b''
    byte_count = dest.stat().st_size
    assert byte_count == sum(x['wire_bytes'] for x in details)
    if method in ('dense', 'zlib', 'zfprev'):
        assert src.digest() == restored.digest(), 'bitwise mismatch'
    if method not in ('dense','zfprev'):
        save_forward_snapshot(path/f'{method}.snapshot', n=snap.n, grid=snap.grid, states=states,
                              ranges=snap.ranges, checkpoints=new_records, metadata=snap.metadata)
    metadata = dict(method=method, tolerance=TOLERANCES.get(method), terminal_gate=GATE,
                    source_anchors_sha256=src.hexdigest(), decoded_anchors_sha256=restored.hexdigest(),
                    stream_sha256=sha(dest.read_bytes()), base_manifest_sha256=sha((path/'base'/'manifest.json').read_bytes()),
                    snapshot_manifest_sha256=sha((path/(f'{method}.snapshot' if method not in ('dense','zfprev') else 'base')/'manifest.json').read_bytes()),
                    codecs={'zfpy':importlib.metadata.version('zfpy'), 'zlib':zlib.ZLIB_RUNTIME_VERSION},
                    packages={'numpy':np.__version__, 'torch':torch.__version__},
                    zfpy_binary_sha256=sha(Path(zfpy.__file__).read_bytes()),
                    n=snap.n, anchors=len(records), kind_counts=kind_counts, dense_payload=dense_payload,
                    h2_total=sum(d['h2_bytes'] for d in details),
                    h4_stream_total=sum(d['h4_stream_bytes'] for d in details),
                    common_framing_bytes=FRAME.size*len(records), wire_bytes=byte_count,
                    timings_s=times, frames=details, gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                    decoder_host_byteorder='little', warmup_anchors=1)
    (path/f'{method}.codec.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(method, n, len(details), byte_count, dict(kind_counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('methods', nargs='+', choices=POLICIES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for m in args.methods:
        run(args.directory, m)
