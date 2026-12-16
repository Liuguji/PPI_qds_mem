"""End-to-end A/B on the short production pipeline (the dl_list=9 / n=49 preset scaled down)."""
import argparse
import gc
import json
import os
import sys
import hashlib
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--source', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--n', default='36')
parser.add_argument('--points', default='9')
parser.add_argument('--reps', default='2')
args = parser.parse_args()
sys.path.insert(0, args.source)
import torch
from flow_imb_optimized import flow_imb_memory_pipeline

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

KEYS = ('H0_diag', 'Hint', 'Density', 'Imbalance')


def solve(n, points, legacy):
    os.environ['QDS_T7_LEGACY'] = '1' if legacy else '0'
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = flow_imb_memory_pipeline(
        n=n,
        hamiltonian=dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42),
        dl_list=np.linspace(0, .016, points), cutoff=0., t_val=10., ckpt_step=4,
        gpu_ids='0', rtol=1e-6, atol=1e-6, checkpoint_compression='dense',
        prefetch=False, adaptive_scheduling=False, segment_slots=1,
        diagnostics=True, return_operators=True)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    arrays = {key: np.array(result[key]) for key in KEYS}
    arrays.update({'operator_' + key: np.array(value)
                   for key, value in result['operators'].items()})
    arrays = {key: value for key, value in arrays.items()}
    row = dict(wall_s=wall, allocated=torch.cuda.max_memory_allocated(),
               reserved=torch.cuda.max_memory_reserved(),
               nfe=result['nfe'], solves=result['ode_solves'],
               cache_hits=result['derivative_cache_hits'],
               flow_time=float(result.get('flow_time_reached', float('nan'))),
               arrays=arrays)
    del result, arrays
    return row


def digest(value):
    raw = np.ascontiguousarray(value)
    return dict(dtype=str(raw.dtype), shape=list(raw.shape),
                sha256=hashlib.sha256(raw.tobytes()).hexdigest())


def diff(a, b):
    rows = []
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        rows.append(dict(key=key, numel=int(x.size), **digest_pair(x, y)))
        del x, y
    return rows


def digest_pair(x, y):
    # H is complex; compare real and imaginary parts without discarding either.
    parts = ((x.real, y.real), (x.imag, y.imag)) if np.iscomplexobj(x) else ((x, y),)
    error = diff_sq = ref_sq = 0.
    for xr, yr in parts:
        xr = xr.astype(np.float64).reshape(-1)
        yr = yr.astype(np.float64).reshape(-1)
        delta = xr - yr
        error = max(error, float(np.abs(delta).max()) if delta.size else 0.)
        diff_sq += float((delta * delta).sum())
        ref_sq += float((yr * yr).sum())
    return dict(max_abs=error,
                relative_l2=(diff_sq / ref_sq) ** .5 if ref_sq else 0.,
                bitwise_equal=bool(np.array_equal(x, y)),
                sha256=[digest(x)['sha256'], digest(y)['sha256']])


n = int(args.n)
points = int(args.points)
reps = int(args.reps)
out = dict(gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, n=n,
           points=points, runs=[])
# Warm up both Triton launches and the allocator on a cheap shape first.
for legacy in (True, False):
    solve(36, 2, legacy)
out['warmup'] = 'n=36 points=2 both modes'

stored = {}
for rep in range(reps):
    order = (True, False) if rep % 2 == 0 else (False, True)
    for legacy in order:
        row = solve(n, points, legacy)
        tag = 'legacy' if legacy else 'optimized'
        out['runs'].append(dict(rep=rep, mode=tag, wall_s=row['wall_s'],
                                allocated=row['allocated'], reserved=row['reserved'],
                                nfe=row['nfe'], solves=row['solves'],
                                cache_hits=row['cache_hits'], flow_time=row['flow_time']))
        stored.setdefault(tag, row['arrays'])
        open(args.output, 'w').write(json.dumps(out, indent=2, default=float) + '\n')
        print(rep, tag, round(row['wall_s'], 2), row['allocated'] / 2**30, flush=True)
        del row
        gc.collect()
        torch.cuda.empty_cache()

out['array_diff'] = diff(stored['optimized'], stored['legacy'])
walls = {tag: [run['wall_s'] for run in out['runs'] if run['mode'] == tag] for tag in ('legacy', 'optimized')}
out['median_wall_s'] = {tag: float(np.median(v)) for tag, v in walls.items()}
out['speedup'] = out['median_wall_s']['legacy'] / out['median_wall_s']['optimized']
out['status'] = 'passed'
open(args.output, 'w').write(json.dumps(out, indent=2, default=float) + '\n')
print('speedup', round(out['speedup'], 3), flush=True)
