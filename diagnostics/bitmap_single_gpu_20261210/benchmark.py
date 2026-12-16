"""Single-GPU H checkpoint bitmap benchmark. Run from the project root."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import checkpoint_compression as codec

ROOT = Path(codec.__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'diagnostics/ppt_eval_20261202'))
sys.path.insert(0, str(ROOT / 'diagnostics/sampling_compression_validation_20261125'))
sys.path.insert(0, str(ROOT / 'diagnostics/h4_sparsity_20261119'))
from common import BASE_HAMILTONIAN, setup_runtime
from run_validation import collect_h_trajectory

COO = codec.CompressionOptions(mode='coo', coo_encoding='sliced', min_savings=0)
DENSE = codec.CompressionOptions(mode='dense')
REPEATS = 3


def unpack(packet, shifts):
    h2, bits, values = packet
    shape = (h2.shape[0],) * 4
    flags = ((bits[:, None] >> shifts) & 1).flatten()[:math.prod(shape)].bool()
    restored = values.new_zeros(shape)
    restored.masked_scatter_(flags.view(shape), values)
    return h2, restored


def encode_bitmap(h2, h4, shifts):
    if not bool(torch.isfinite(h2).all()) or not bool(torch.isfinite(h4).all()):
        raise ValueError('nonfinite input')
    keep = codec._build_coo_keep_mask(h4, COO).flatten()
    values = h4.flatten()[keep]
    if keep.numel() % 8:
        keep = F.pad(keep, (0, -keep.numel() % 8))
    bits = (keep.view(-1, 8).to(torch.uint8) << shifts).sum(1, dtype=torch.uint8)
    packet = h2, bits, values
    absolute, scaled, _ = codec._error_metrics(h4, unpack(packet, shifts)[1], COO)
    if not math.isfinite(scaled) or scaled > 1:
        raise ValueError(f'bitmap failed error check: {scaled}')
    return packet, absolute, scaled


def timed(op):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = op()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


@torch.no_grad()
def measure_case(name, snapshots, info):
    shifts = torch.arange(8, dtype=torch.uint8, device='cuda')
    rows = []
    for ordinal, (step, h2, h4) in enumerate(snapshots):
        h2, h4 = h2.cuda(), h4.cuda()
        if h4.dtype != torch.float32 or h4.shape != (64,) * 4:
            raise ValueError('expected real FP32 n=64 snapshot')
        row = dict(checkpoint=ordinal, step=step,
                   threshold_nnz=int((h4.abs() >= COO.coo_eps).sum()))
        encoders = [lambda: encode_bitmap(h2, h4, shifts),
                    lambda: codec.encode_checkpoint(h2, h4, ordinal, COO),
                    lambda: codec.encode_checkpoint(h2, h4, ordinal, DENSE)]
        methods = ['bitmap', 'coo', 'dense']
        samples = {method: [[], []] for method in methods}
        for repeat in range(-int(ordinal == 0), REPEATS):
            for j in range(3):
                i = (ordinal + repeat + j) % 3
                method = methods[i]
                encoded, enc_ms = timed(encoders[i])
                if method == 'bitmap':
                    packet, absolute, scaled = encoded
                    restored, dec_ms = timed(lambda: unpack(packet, shifts))
                    size = codec.tensor_bytes(packet)
                    kind = 'bitmap'
                    nnz = packet[2].numel()
                    if size != h2.numel()*4 + (h4.numel()+7)//8 + nnz*4:
                        raise AssertionError('unexpected packed length')
                    row['nnz'] = nnz
                else:
                    restored, dec_ms = timed(lambda: codec.decode_checkpoint(encoded))
                    kind, size = encoded.kind, encoded.nbytes
                    absolute, scaled = encoded.max_abs_error, encoded.max_scaled_error
                if repeat == 0:
                    if not torch.equal(restored[0], h2):
                        raise AssertionError('H2 differs')
                    if method == 'bitmap' or kind.startswith('coo'):
                        keep = codec._build_coo_keep_mask(h4, COO)
                        if not torch.equal(restored[1], torch.where(keep, h4, 0.)):
                            raise AssertionError('retained values or zero fill differ')
                    elif not torch.equal(restored[1], h4):
                        raise AssertionError('dense roundtrip differs')
                    if not math.isfinite(scaled) or scaled > 1:
                        raise AssertionError('error tolerance exceeded')
                    row.update({method+'_kind': kind, method+'_bytes': size,
                                method+'_max_abs': absolute, method+'_max_scaled': scaled})
                if repeat >= 0:
                    samples[method][0].append(enc_ms)
                    samples[method][1].append(dec_ms)
                del encoded, restored
                if method == 'bitmap':
                    del packet
        for method, (enc, dec) in samples.items():
            row[method+'_encode_ms'] = median(enc)
            row[method+'_decode_ms'] = median(dec)
        rows.append(row)
        if (ordinal + 1) % 40 == 0:
            print(name, ordinal + 1, flush=True)
    path = Path('results')
    path.mkdir(exist_ok=True)
    with (path / (name + '.csv')).open('w') as handle:
        fields = list(rows[0])
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    info.update(checkpoints=len(rows), gpu=torch.cuda.get_device_name(),
                visible=os.getenv('CUDA_VISIBLE_DEVICES'), torch=str(torch.__version__),
                repeats=REPEATS, codec_sha256=hashlib.sha256(Path(codec.__file__).read_bytes()).hexdigest(),
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
    (path / (name + '.json')).write_text(json.dumps(info, indent=2) + '\n')
    print(name, 'complete', flush=True)


def run_baseline(t):
    measure_case('baseline', t['snapshots'], dict(hamiltonian=BASE_HAMILTONIAN, steps=t['steps_evolved'],
                 ckpt_step=40, evolve_s=t['evolve_s']))


@torch.no_grad()
def window_snapshots(model):
    # Same windows, integrator, RHS and onsite potential as the archived sparsity study.
    import measure as ref
    from torchdiffeq import odeint
    n = 64
    device = torch.device('cuda:0')
    onsite = ref.onsite_potential(model, n)
    state = ref.build_gpu_hamiltonian(n, dict(dim=2, d=1., J=1., delta=.1, seed=ref.SEED,
                                     onsite=onsite.tolist()), device)[:2]
    ex, no = ref._ex_helper_torch(n, device), ref._no_helper_torch(n, device)
    def rhs(_, values):
        return ref.h_optimized_fused(*values, ex, no)[2:]
    yield 0, *state
    for begin in range(0, len(ref.CHECKPOINTS)-1, 16):
        window = ref.CHECKPOINTS[begin:begin + 17]
        times = torch.tensor([v for _, v in window], device=device, dtype=torch.float64)
        path = odeint(rhs, state, times, method='dopri5', rtol=1e-7, atol=1e-9,
                      options={'norm': ref.hamiltonian_norm})
        for i, (step, _) in enumerate(window[1:], start=1):
            yield step, path[0][i], path[1][i]
        state = path[0][-1].clone(), path[1][-1].clone()
        del path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases', nargs='+', choices=['baseline', 'linear', 'random', 'quasiperiodic'])
    args = p.parse_args()
    setup_runtime()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('set CUDA_VISIBLE_DEVICES to one GPU')
    for case in args.cases:
        torch.cuda.reset_peak_memory_stats()
        if case == 'baseline':
            run_baseline(collect_h_trajectory(64, BASE_HAMILTONIAN))
        else:
            measure_case(case, window_snapshots(case), dict(model=case, flow_end=10, rtol=1e-7, atol=1e-9))
