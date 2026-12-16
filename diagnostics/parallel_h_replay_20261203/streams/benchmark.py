"""Measure independent production H-only ODE solves scheduled on 1, 2 or 4 CUDA streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import threading
import time

import numpy as np
import torch
from flow_imb_optimized import OptimizationOptions, ode_lowmem
from flow_imb_optimized.rhs_kernels import get_kernels
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

from collect import COUNT, WINDOWS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('reference', type=Path, help='original full k=2 result.json')
    parser.add_argument('grid', type=Path, help='arrays.npz for the same full fine grid')
    parser.add_argument('output', type=Path)
    parser.add_argument('--edges-only', action='store_true',
                        help='audit full-interval and carried seeds around the large first grid interval')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    device = torch.device('cuda:0')
    ex, no = _ex_helper_torch(25, device), _no_helper_torch(25, device)
    h_kernel = get_kernels('axis_tail_k')[2]
    opts = OptimizationOptions()
    grid = np.load(args.grid)['dl_list']
    reference = json.loads(args.reference.read_text())
    production_nfe = {r['start_step']: r['recompute_nfe'] for r in reference['reverse_segment_records']}
    first_replay = max(step for step, nfe in production_nfe.items() if nfe > 0)
    streams = [torch.cuda.Stream(device=device) for _ in range(4)]
    pools = [ThreadPoolExecutor(max_workers=1) for _ in streams]
    report = dict(gpu=str(torch.cuda.get_device_properties(device)), torch_version=str(torch.__version__),
                  sampling='16 adjacent k=2 anchors, decreasing left index in each window',
                  seed='Independent outer interval width, except default estimator at first full replay',
                  rounds=12, order='all six permutations of 1, 2 and 4 streams, twice',
                  results={})

    def solve(step, h, seed):
        calls = 0
        def rhs(t, state):
            nonlocal calls
            calls += 1
            return h_kernel(*state, ex, no)[2:]
        times = torch.tensor([0.0, grid[step+1] - grid[step]], dtype=torch.float64, device=device)
        options = dict(max_num_steps=10000, step_t=times[1:], norm=ode_lowmem.hamiltonian_norm)
        if seed is not None:
            options['first_step'] = seed
        out, meta = ode_lowmem.solve_endpoint(rhs, h, times, rtol=1e-6, atol=1e-6,
            options=options, hamiltonian_only=True, optimizations=opts, return_metadata=True,
            initial_f0=None, return_f1=True, autonomous=True)
        return out, calls, meta['last_dt']

    def maxdiff(a, b):
        return [max(float((v[i]-b[s][i]).abs().max()) for s, v in a.items()) for i in range(2)]

    def load(i):
        return tuple(t.to(device) for t in torch.load(args.frames/f'{i}.pt', weights_only=True))

    try:
        if args.edges_only:
            rows = []
            seed = grid[5]-grid[4]
            for i in (4, 2, 0):
                h = load(i)
                right = load(i+1)
                with torch.no_grad():
                    a, nfe_a, seed = solve(i, h, seed)
                    b, nfe_b, _ = solve(i, h, grid[i+1]-grid[i])
                assert nfe_a == production_nfe[i], (i, nfe_a, production_nfe[i])
                rows.append(dict(step=i, carried_nfe=nfe_a, independent_nfe=nfe_b,
                    h2_h4_abs_vs_carried=maxdiff({i:b}, {i:a}),
                    carried_abs_vs_forward=maxdiff({i:a}, {i:right}),
                    independent_abs_vs_forward=maxdiff({i:b}, {i:right})))
            args.output.write_text(json.dumps(rows, indent=2) + '\n')
            return

        for left in WINDOWS:
            order = list(reversed(range(left, left + 2*COUNT, 2)))
            states = {i: load(i) for i in order}
            forward_right = {i: load(i+1) for i in order}
            torch.cuda.synchronize()
            seeds = {i: None if i == first_replay else float(grid[i+1]-grid[i]) for i in order}

            # Serial adaptive reference in the window: carry the suggested dt across anchors,
            # clearing first derivative at every new checkpoint exactly as the pipeline does.
            serial_ref = {}
            seed = seeds[order[0]]
            with torch.no_grad():
                for i in order:
                    serial_ref[i], calls, seed = solve(i, states[i], seed)
                    assert calls == production_nfe[i], (i, calls, production_nfe[i])
            torch.cuda.synchronize()

            def lane(ids, stream, barrier):
                with torch.cuda.device(device), torch.cuda.stream(stream), torch.no_grad():
                    if barrier is not None:
                        barrier.wait()
                    output = {}
                    counts = {}
                    for i in ids:
                        output[i], counts[i], _ = solve(i, states[i], seeds[i])
                    return output, counts

            def run(width):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                barrier = threading.Barrier(width) if width > 1 else None
                work = [pools[j].submit(lane, order[j::width], streams[j], barrier)
                        for j in range(width)]
                results = [task.result() for task in work]
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                output = {i: v for batch, _ in results for i, v in batch.items()}
                counts = {i: v for _, batch in results for i, v in batch.items()}
                assert counts == {i: production_nfe[i] for i in order}
                assert maxdiff(output, serial_ref) == [0.0, 0.0]
                return 1000*seconds, torch.cuda.max_memory_allocated()

            ms = {w: [] for w in (1, 2, 4)}
            peak = {w: 0 for w in ms}
            for w in ms:
                run(w)
            for widths in list(permutations((1, 2, 4))) * 2:
                for w in widths:
                    dt, nbytes = run(w)
                    ms[w].append(dt)
                    peak[w] = max(peak[w], nbytes)
            report['results'][str(left)] = dict(order=order, production_nfe=[production_nfe[i] for i in order],
                sample_nfe_total=sum(production_nfe[i] for i in order),
                median_ms={w: median(v) for w,v in ms.items()}, wall_samples_ms=ms, peak_allocated_bytes=peak,
                max_abs_h2_h4_vs_forward_right=maxdiff(serial_ref, forward_right), max_abs_vs_serial=[0.0, 0.0])
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(left, report['results'][str(left)]['median_ms'], flush=True)
    finally:
        for pool in pools:
            pool.shutdown()


if __name__ == '__main__':
    main()
