"""Operator / full-RHS / one-interval A/B at the largest batch that fits 16 GiB."""
import argparse
import gc
import json
import os
import statistics
import sys
from contextlib import contextmanager

parser = argparse.ArgumentParser()
parser.add_argument('--source', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--sizes', default='33,36')
parser.add_argument('--endpoint', default='33,36')
args = parser.parse_args()
sys.path.insert(0, args.source)
import torch
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized import ode_lowmem
from flow_imb_optimized.kernels import triton_tail as tail
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@contextmanager
def mode(legacy):
    old = os.environ.get('QDS_T7_LEGACY')
    os.environ['QDS_T7_LEGACY'] = '1' if legacy else '0'
    try:
        yield
    finally:
        if old is None:
            os.environ.pop('QDS_T7_LEGACY', None)
        else:
            os.environ['QDS_T7_LEGACY'] = old


def inputs(n, b, seed=934):
    torch.manual_seed(seed)
    h2 = torch.randn(n, n, device='cuda') * .01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device='cuda'))
    h4 = torch.randn((n,) * 4, device='cuda') * .001
    state = (h2, h4, torch.randn(b, n, n, device='cuda') * .01,
             torch.randn((b,) + (n,) * 4, device='cuda') * .001,
             torch.randn(b, n, n, device='cuda') * .001,
             torch.randn((b,) + (n,) * 4, device='cuda') * .0001)
    return state, _ex_helper_torch(n, 'cuda'), _no_helper_torch(n, 'cuda')


def compare(a, b):
    if isinstance(a, torch.Tensor):
        a, b = (a,), (b,)
    result = []
    for x, y in zip(a, b):
        xf, yf = x.reshape(-1), y.reshape(-1)
        error = diff_sq = ref_sq = 0.
        equal = True
        for start in range(0, xf.numel(), 1 << 20):
            xx, yy = xf[start:start + (1 << 20)], yf[start:start + (1 << 20)]
            assert bool(torch.isfinite(xx).all() and torch.isfinite(yy).all())
            delta = xx.double() - yy.double()
            error = max(error, delta.abs().max().item())
            diff_sq += delta.square().sum().item()
            ref_sq += yy.double().square().sum().item()
            equal = equal and torch.equal(xx, yy)
            torch.testing.assert_close(xx, yy, atol=2e-7, rtol=3e-5)
        rel = (diff_sq / ref_sq) ** .5 if ref_sq else 0.
        result.append(dict(max_abs=error, relative_l2=rel, bitwise_equal=equal))
    return result


def paired(fn, reps):
    for _ in range(2):
        for legacy in (True, False):
            with mode(legacy):
                fn()
    torch.cuda.synchronize()
    rows = []
    for i in range(reps):
        row = {}
        for legacy in ((True, False) if i % 2 == 0 else (False, True)):
            with mode(legacy):
                torch.cuda.reset_peak_memory_stats()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                value = fn()
                end.record()
                end.synchronize()
                row['legacy' if legacy else 'optimized'] = dict(
                    ms=begin.elapsed_time(end),
                    allocated_peak=torch.cuda.max_memory_allocated())
                del value
        rows.append(row)
    med = {name: statistics.median(row[name]['ms'] for row in rows)
           for name in ('legacy', 'optimized')}
    return dict(samples=rows, median_ms=med, speedup=med['legacy'] / med['optimized'])


class RHS:
    supports_out = True

    def __init__(self, state, ex, no):
        self.ex, self.no = ex, no
        self.reset()

    def reset(self):
        self.nfe = self.accepted = self.rejected = 0

    def __call__(self, t, state, out=None):
        self.nfe += 1
        return kernels.backward_axis_tail_k(state, self.ex, self.no, out=out)

    def callback_accept_step(self, t, y, dt):
        self.accepted += 1

    def callback_reject_step(self, t, y, dt):
        self.rejected += 1

    def counts(self):
        return dict(nfe=self.nfe, accepted=self.accepted, rejected=self.rejected)


def run_endpoint(n, b, delta=.002, first_step=.001, reps=3):
    state, ex, no = inputs(n, b)
    rhs = RHS(state, ex, no)
    times = torch.tensor([0., delta], dtype=torch.float64, device='cuda')
    config = OptimizationOptions()

    def solve():
        rhs.reset()
        return ode_lowmem.solve_endpoint(rhs, state, times, rtol=1e-6, atol=1e-8,
                                         options={'first_step': first_step,
                                                  'max_step': first_step,
                                                  'step_t': times[1:],
                                                  'norm': ode_lowmem.hamiltonian_norm},
                                         hamiltonian_only=True, optimizations=config)

    values, counts = [], []
    for legacy in (True, False):
        with mode(legacy):
            values.append(tuple(v.clone() for v in solve()))
        counts.append(rhs.counts())
    assert counts[0] == counts[1], counts
    comparison = compare(values[1], values[0])
    del values
    gc.collect()
    torch.cuda.empty_cache()
    timing = paired(solve, reps)
    return dict(n=n, batch=b, delta=delta, first_step=first_step, counts=counts,
                comparison=comparison, timing=timing)


def run_shape(n, b):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    state, ex, no = inputs(n, b)
    eta2, eta4, _, _ = kernels.h_optimized(state[0], state[1], ex, no)
    out = torch.empty_like(state[3])

    def operator():
        return kernels.operator_axis_tail_k(eta2, eta4, state[2], state[3], no, out=out)

    values = []
    for legacy in (True, False):
        with mode(legacy):
            values.append(tuple(v.clone() for v in operator()))
    operator_compare = compare(values[1], values[0])
    del values
    operator_time = paired(operator, 6)
    del eta2, eta4, operator
    gc.collect()
    torch.cuda.empty_cache()

    dest = tuple(torch.empty_like(v) for v in state)

    def rhs():
        return kernels.backward_axis_tail_k(state, ex, no, out=dest)

    values = []
    for legacy in (True, False):
        with mode(legacy):
            values.append(tuple(v.clone() for v in rhs()))
    rhs_compare = compare(values[1], values[0])
    del values
    rhs_time = paired(rhs, 6)
    peak = torch.cuda.max_memory_allocated()
    del state, ex, no, out, dest, rhs
    gc.collect()
    torch.cuda.empty_cache()
    return dict(n=n, batch=b, operator_comparison=operator_compare,
                operator_timing=operator_time, rhs_comparison=rhs_compare,
                rhs_timing=rhs_time, study_peak_allocated=peak)


sizes = [int(s) for s in args.sizes.split(',') if s]
endpoints = {int(s) for s in args.endpoint.split(',') if s}
result = dict(gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
              capability=list(torch.cuda.get_device_capability()),
              rows=[], endpoints=[])
for n in sizes:
    assert tail._use_tiled_t7(torch.empty(n, n, device='cuda')) is True
    result['rows'].append(run_shape(n, n))
    open(args.output, 'w').write(json.dumps(result, indent=2) + '\n')
    print('shape', n, result['rows'][-1]['rhs_timing']['median_ms'], flush=True)
for n in sizes:
    if n not in endpoints:
        continue
    result['endpoints'].append(run_endpoint(n, n))
    open(args.output, 'w').write(json.dumps(result, indent=2) + '\n')
    print('endpoint', n, result['endpoints'][-1]['timing']['median_ms'], flush=True)
result['status'] = 'passed'
open(args.output, 'w').write(json.dumps(result, indent=2) + '\n')
print('done')
