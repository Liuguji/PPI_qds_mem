#!/usr/bin/env python3
"""Measure the reverse joint flow and the H-only recompute together under nsys.

The point is to keep the *production computation* untouched and only change the
scheduling: each chain calls ``ode_lowmem.solve_endpoint`` with the production
settings (dopri5, ``step_t``, rtol=atol=1e-6, Hamiltonian error norm,
first-step reuse; the H chain also reuses the accepted endpoint derivative
inside an arm, as ``_solve(..., 'recompute_h')`` does inside a segment).  The
RHS functions are the production kernels: ``backward_axis_tail_k`` for the six
component reverse flow and ``h_optimized_fused`` (components 2:4) for the H
recompute.

Arms, repeated ``--rounds`` times and all inside one nsys capture:

``o-alone``     reverse joint flow, ``--o-intervals`` intervals
``h-alone``     H-only recompute, ``--h-intervals`` intervals
``concurrent``  both, one host thread and one CUDA stream each, started together

The O stream is created with high priority, matching the intended E3 layout.
Per-interval CUDA events give the contention number; the nsys kernel timeline
shows whether the two streams actually interleave.

Capture only the measured arms::

    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \\
        --cuda-event-trace=false --capture-range=cudaProfilerApi \\
        --capture-range-end=stop -o h_o_concurrency \\
        python bench_h_o_concurrency_gpu.py --json h_o_concurrency.json

A quick smoke run (seconds, no nsys)::

    python bench_h_o_concurrency_gpu.py --o-intervals 1 --h-intervals 2 \\
        --rounds 1 --no-capture --json smoke.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import threading
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
# The six-component stage buffer is ~16 GiB; keep one driver pool reusable.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch  # noqa: E402

ROOT = os.environ.get('QDS_PKG', str(__file__.rsplit('/diagnostics/', 1)[0]))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from flow_imb_optimized import OptimizationOptions  # noqa: E402
from flow_imb_optimized import ode_lowmem as lowmem  # noqa: E402
from flow_imb_optimized import rhs_kernels  # noqa: E402
from flow_imb_optimized.torch_flow import (  # noqa: E402
    _ex_helper_torch, _no_helper_torch)

GIB = float(1 << 30)


# --------------------------------------------------------------------------- utils
@contextlib.contextmanager
def nvtx(name):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def cuda_profiler(start):
    try:
        cudart = torch.cuda.cudart()
        if start:
            cudart.cudaProfilerStart()
        else:
            cudart.cudaProfilerStop()
    except Exception as exc:  # noqa: BLE001 - profiling is optional
        print(f'[warn] cudaProfiler {"start" if start else "stop"} failed: {exc}',
              file=sys.stderr)


def ms(samples):
    return [start.elapsed_time(end) / 1000.0 for start, end in samples]


# --------------------------------------------------------------------------- state
def build_state(n, batch, device, seed=934):
    """Synthetic production-shape state: dense H2/H4 plus six-component O.

    Shapes and magnitudes follow ``profile_intervals.build_state`` so the
    kernel mix matches the archived nsys report.  The H tensors are the same
    values the reverse chain integrates.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    h2 = torch.randn(n, n, generator=generator, device=device, dtype=torch.float32) * .01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device=device))

    def rnd(shape):
        return torch.randn(shape, generator=generator, device=device,
                           dtype=torch.float32) * .001

    return (h2, rnd((n,) * 4), rnd((batch, n, n)), rnd((batch,) + (n,) * 4),
            rnd((batch, n, n)), rnd((batch,) + (n,) * 4))


# --------------------------------------------------------------------------- chain
class Chain:
    """One production solve loop: one ``solve_endpoint`` per outer interval."""

    def __init__(self, name, rhs, state, times, stream, solver_options, optimizations, *,
                 reuse_derivative, rtol, atol):
        self.name, self.rhs, self.state = name, rhs, state
        self.times, self.stream = times, stream
        self.solver_options, self.optimizations = solver_options, optimizations
        self.reuse_derivative, self.rtol, self.atol = reuse_derivative, rtol, atol
        self.first_step = None
        self.f0 = None
        self.nfe = 0
        self.intervals = 0
        # Count RHS calls while preserving the production call signature: the
        # solver passes ``out=`` only when the wrapped RHS advertises it.
        supports_out = bool(getattr(rhs, 'supports_out', False))

        def counted(t, y, *extra, **kwargs):
            self.nfe += 1
            return self.rhs(t, y, *extra, **kwargs)

        counted.supports_out = supports_out
        self.callable = counted

    def step(self):
        options = dict(self.solver_options)
        if self.first_step is not None:
            options['first_step'] = self.first_step
        with torch.no_grad():
            endpoint, metadata = lowmem.solve_endpoint(
                self.callable, self.state, self.times,
                rtol=self.rtol, atol=self.atol, options=options,
                hamiltonian_only=True, optimizations=self.optimizations,
                return_metadata=True,
                initial_f0=self.f0 if self.reuse_derivative else None,
                return_f1=self.reuse_derivative,
                autonomous=self.reuse_derivative)
        if self.reuse_derivative:
            self.f0 = metadata.pop('accepted_f1')
        if metadata.get('last_dt') is not None:
            self.first_step = metadata['last_dt']
        self.state = endpoint
        self.intervals += 1


def run_chain(chain, count, tag):
    """Submit ``count`` intervals on the chain's own stream; return event pairs."""
    samples = []
    with torch.cuda.stream(chain.stream):
        for index in range(count):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with nvtx(f'{tag}/{index}'):
                start.record(chain.stream)
                chain.step()
                end.record(chain.stream)
            samples.append((start, end))
    return samples


# --------------------------------------------------------------------------- arms
def arm_alone(chain, count, tag, round_index):
    torch.cuda.synchronize()
    nfe_before = chain.nfe
    started = time.perf_counter()
    with nvtx(f'arm/{tag}/{round_index}'):
        samples = run_chain(chain, count, f'{tag}/{round_index}')
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    return {'arm': tag, 'round': round_index, 'intervals': count,
            'wall_s': wall, 'times_s': ms(samples), 'nfe': chain.nfe - nfe_before}


def arm_concurrent(h_chain, o_chain, h_count, o_count, round_index):
    """Run both chains from two threads; each thread owns its stream."""
    barrier = threading.Barrier(2)
    results, errors = {}, []

    def worker(chain, count, tag):
        try:
            barrier.wait(timeout=30)
            with nvtx(f'arm/concurrent/{round_index}/{tag}'):
                results[tag] = run_chain(chain, count,
                                         f'concurrent/{round_index}/{tag}')
        except BaseException as exc:  # noqa: BLE001 - surface in the main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(h_chain, h_count, 'h'), daemon=True),
               threading.Thread(target=worker, args=(o_chain, o_count, 'o'), daemon=True)]
    torch.cuda.synchronize()
    h_nfe_before, o_nfe_before = h_chain.nfe, o_chain.nfe
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    if errors:
        raise RuntimeError(f'concurrent arm failed: {errors[0]!r}')
    return {'arm': 'concurrent', 'round': round_index,
            'h_intervals': h_count, 'o_intervals': o_count,
            'wall_s': wall,
            'h_times_s': ms(results['h']), 'o_times_s': ms(results['o']),
            'h_nfe': h_chain.nfe - h_nfe_before,
            'o_nfe': o_chain.nfe - o_nfe_before}


def arm_serial(h_chain, o_chain, h_count, o_count, round_index):
    """Production order: one thread, one stream, H submitted before O.

    ``_producer`` drops the endpoint-derivative cache at the start of every
    segment (``previous_derivatives.pop(('recompute_h', ...))``), so each round
    starts the H chain with ``f0=None``; ``first_step`` keeps crossing segments.
    """
    torch.cuda.synchronize()
    h_chain.f0 = None
    h_nfe_before, o_nfe_before = h_chain.nfe, o_chain.nfe
    started = time.perf_counter()
    with nvtx(f'arm/serial/{round_index}'):
        h_started = time.perf_counter()
        h_samples = run_chain(h_chain, h_count, f'serial/{round_index}/h')
        h_wall = time.perf_counter() - h_started
        o_samples = run_chain(o_chain, o_count, f'serial/{round_index}/o')
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    return {'arm': 'serial', 'round': round_index,
            'h_intervals': h_count, 'o_intervals': o_count,
            'wall_s': wall, 'h_submit_wall_s': h_wall,
            'h_times_s': ms(h_samples), 'o_times_s': ms(o_samples),
            'h_nfe': h_chain.nfe - h_nfe_before,
            'o_nfe': o_chain.nfe - o_nfe_before}


# --------------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--batch', type=int, default=49)
    parser.add_argument('--delta', type=float, default=0.001)
    parser.add_argument('--rtol', type=float, default=1e-6)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--o-intervals', type=int, default=6)
    parser.add_argument('--h-intervals', type=int, default=39,
                        help='H intervals per segment in production (40 points)')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--warmup-o', type=int, default=1)
    parser.add_argument('--warmup-h', type=int, default=2)
    parser.add_argument('--no-capture', action='store_true',
                        help='run without cudaProfilerStart/Stop (smoke test)')
    parser.add_argument('--o-priority', type=int, default=-1,
                        help='CUDA stream priority for the O chain (-1 high, 0 default)')
    parser.add_argument('--mode', choices=('combined', 'serial'), default='combined',
                        help='combined: alone+concurrent arms; serial: production order')
    parser.add_argument('--json', default=None)
    parser.add_argument('--seed', type=int, default=934)
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    n, batch = args.n, args.batch

    options = OptimizationOptions()
    forward_kernel, backward_kernel, h_kernel = rhs_kernels.get_kernels('axis_tail_k')
    del forward_kernel
    ex, no = _ex_helper_torch(n, device), _no_helper_torch(n, device)
    times = torch.tensor([0.0, args.delta], dtype=torch.float64, device=device)
    base_options = {'max_num_steps': 10000, 'step_t': times[1:],
                    'norm': lowmem.hamiltonian_norm}

    state = build_state(n, batch, device, args.seed)

    def o_rhs(t, y, out=None):
        if out is not None and getattr(backward_kernel, 'supports_out', False):
            return backward_kernel(y, ex, no, out=out)
        return backward_kernel(y, ex, no)
    o_rhs.supports_out = True

    def h_rhs(t, y):
        values = h_kernel(y[0], y[1], ex, no)
        return values[2], values[3]

    # combined: O gets the high-priority stream and H the default one, as
    # planned for E3.  serial: both share one stream, exactly like _producer.
    if args.mode == 'serial':
        stream_serial = torch.cuda.Stream(device=device)
        stream_o = stream_h = stream_serial
    else:
        stream_o = torch.cuda.Stream(device=device, priority=args.o_priority)
        stream_h = torch.cuda.Stream(device=device)

    o_chain = Chain('o', o_rhs, state, times, stream_o, base_options, options,
                    reuse_derivative=False, rtol=args.rtol, atol=args.atol)
    h_chain = Chain('h', h_rhs, (state[0], state[1]), times, stream_h, base_options,
                    options, reuse_derivative=True, rtol=args.rtol, atol=args.atol)

    # Warm up inside each chain's own stream so the caching allocator creates
    # the per-stream pools before capture; nothing measured is paid here.
    run_chain(o_chain, args.warmup_o, 'warmup/o')
    run_chain(h_chain, args.warmup_h, 'warmup/h')
    torch.cuda.synchronize()

    capture = not args.no_capture
    if capture:
        cuda_profiler(True)

    records = []
    try:
        for round_index in range(args.rounds):
            if args.mode == 'serial':
                records.append(arm_serial(h_chain, o_chain, args.h_intervals,
                                          args.o_intervals, round_index))
            else:
                records.append(arm_alone(o_chain, args.o_intervals, 'o-alone', round_index))
                records.append(arm_alone(h_chain, args.h_intervals, 'h-alone', round_index))
                records.append(arm_concurrent(h_chain, o_chain,
                                              args.h_intervals, args.o_intervals,
                                              round_index))
    finally:
        if capture:
            cuda_profiler(False)

    if args.mode == 'serial':
        summary = {
            'serial_wall_s': [row['wall_s'] for row in records],
            'h_submit_wall_s': [row['h_submit_wall_s'] for row in records],
            'h_times_s': [t for row in records for t in row['h_times_s']],
            'o_times_s': [t for row in records for t in row['o_times_s']],
            'h_total_s': statistics.median(
                [sum(row['h_times_s']) for row in records]),
            'o_total_s': statistics.median(
                [sum(row['o_times_s']) for row in records]),
        }
    else:
        o_alone = [t for row in records if row['arm'] == 'o-alone' for t in row['times_s']]
        o_concurrent = [t for row in records if row['arm'] == 'concurrent'
                        for t in row['o_times_s']]
        h_alone = [t for row in records if row['arm'] == 'h-alone' for t in row['times_s']]
        h_concurrent = [t for row in records if row['arm'] == 'concurrent'
                        for t in row['h_times_s']]
        o_base = statistics.median(o_alone)
        o_mixed = statistics.median(o_concurrent)
        h_base = statistics.median(h_alone)
        delta_o = o_mixed - o_base
        summary = {
            'o_alone_median_s': o_base,
            'o_concurrent_median_s': o_mixed,
            'delta_o_s': delta_o,
            'delta_o_frac': delta_o / o_base,
            'h_alone_median_s': h_base,
            'h_concurrent_median_s': statistics.median(h_concurrent) if h_concurrent else None,
            'h_total_s': h_base * args.h_intervals,
            'k_delta_o_over_h': delta_o / h_base,
            'saving_estimate_s': h_base * args.h_intervals - delta_o * args.o_intervals,
        }
    result = {
        'mode': args.mode,
        'gpu': torch.cuda.get_device_name(device),
        'torch': torch.__version__,
        'n': n, 'batch': batch, 'delta': args.delta,
        'rtol': args.rtol, 'atol': args.atol,
        'o_intervals': args.o_intervals, 'h_intervals': args.h_intervals,
        'rounds': args.rounds, 'o_priority': args.o_priority,
        'optimizations': options.to_dict(),
        'peak_alloc_gib': torch.cuda.max_memory_allocated() / GIB,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / GIB,
        'state_gib': sum(v.numel() * v.element_size() for v in state) / GIB,
        'records': records,
        'summary': summary,
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as handle:
            handle.write(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
