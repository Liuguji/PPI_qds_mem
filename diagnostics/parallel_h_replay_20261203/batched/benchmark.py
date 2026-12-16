"""Measure independent k=2 replay intervals on one GPU and check every lane."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from batched_h import trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('frames', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    repo, frames_file, out = args.repo, args.frames, args.out
    sys.path.insert(0, str(repo))
    from flow_imb_optimized.ode_lowmem import solve_endpoint, hamiltonian_norm
    from flow_imb_optimized.rhs_kernels import get_kernels
    from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = torch.load(frames_file, map_location='cpu', weights_only=True)
    grid = saved['grid']
    states = {s: tuple(v.cuda() for v in pair) for s, pair in saved['states'].items()}
    n = next(iter(states.values()))[0].shape[-1]
    windows = [[start + offset for offset in reversed(range(0, 16, 2))]
               for start in sorted(saved.get('starts', [6144, 3072, 256]), reverse=True)]
    starts = sum(windows, [])
    kernel = get_kernels('axis_tail_k')[2]
    ex, no = _ex_helper_torch(n, 'cuda'), _no_helper_torch(n, 'cuda')
    deadlines = {s: torch.tensor([0., grid[s+1] - grid[s]], dtype=torch.float64, device='cuda')
                 for s in starts}
    def scalar(step):
        t = deadlines[step]
        calls = 0
        def func(_, ys):
            nonlocal calls
            calls += 1
            return kernel(*ys, ex, no)[2:]
        endpoint, _ = solve_endpoint(func, states[step], t, rtol=1e-6, atol=1e-6,
            options=dict(step_t=t[1:], norm=hamiltonian_norm, first_step=t[-1], max_num_steps=10000),
            hamiltonian_only=True, return_metadata=True, return_f1=True, autonomous=True)
        return endpoint, calls

    def run(mode):
        width = mode if isinstance(mode, int) else 1
        ends, counts, errors = {}, {}, []
        for window in windows:
            for offset in range(0, len(window), width):
                group = window[offset:offset+width]
                if mode == 1:
                    step = group[0]
                    ends[step], counts[step] = scalar(step)
                else:
                    h2, h4 = (torch.stack(items) for items in zip(*(states[s] for s in group)))
                    dt = torch.stack([deadlines[s][1] for s in group])
                    result2, result4, error = trial(h2, h4, dt, ex, no)
                    ratios = error.tolist()
                    errors.extend(ratios)
                    for i, s in enumerate(group):
                        if ratios[i] <= 1:
                            ends[s] = result2[i], result4[i]
                            counts[s] = 7
                        else:
                            ends[s], fallback_calls = scalar(s)
                            counts[s] = 7 + fallback_calls
        return ends, counts, errors

    # Validate the originally archived replay counts independently of this trial script.
    prior = json.loads((args.reference or repo/'n25_dense_host_stride2/result.json').read_text())
    original_nfe = {r['start_step']: r['recompute_nfe'] for r in prior['reverse_segment_records']}
    reference, counts, _ = run(1)
    assert all(counts[s] == original_nfe[s] == 7 for s in starts)
    meta = {}
    methods = (1,'single_trial',2,4,8)
    for width in methods:
        result, nfe, ratios = run(width)
        err = [max(float((result[s][j]-reference[s][j]).abs().max()) for s in starts)
               for j in (0,1)]
        physical = [max(float((result[s][j]-states[s+1][j]).abs().max()) for s in starts)
                    for j in (0,1)]
        assert nfe == counts and sum(nfe.values()) == 7 * len(starts)
        assert all(torch.allclose(result[s][j], reference[s][j], rtol=1e-6, atol=1e-6)
                   for s in starts for j in (0,1))
        meta[width] = dict(max_abs_vs_serial=err, max_abs_vs_saved_forward=physical,
                           nfe=sum(nfe.values()), max_ratio=max(ratios,default=None), samples=[])
        print('validated', width, meta[width], flush=True)
        del result
    del reference
    for r in range(8):
        ordering = methods if r % 2 == 0 else reversed(methods)
        for width in ordering:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial_bytes = torch.cuda.memory_allocated()
            t0 = perf_counter()
            run(width)
            torch.cuda.synchronize()
            meta[width]['samples'].append(perf_counter()-t0)
            meta[width]['peak_additional_bytes'] = max(
                meta[width].get('peak_additional_bytes', 0),
                torch.cuda.max_memory_allocated() - initial_bytes)
    for width in meta:
        meta[width]['median_s'] = median(meta[width]['samples'])
    summary = dict(n=n, k=2, windows=windows, runs=meta, units=f'seconds for {len(starts)} H-only recomputations',
                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print({k:v['median_s'] for k,v in meta.items()}, flush=True)


if __name__ == '__main__':
    with torch.no_grad():
        main()
