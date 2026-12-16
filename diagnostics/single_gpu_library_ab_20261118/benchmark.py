"""Compare the production single-GPU compute paths on controlled n=49 inputs."""
import argparse
from contextlib import contextmanager, nullcontext
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch
import torchdiffeq
import triton

source = os.environ.get('QDS_BENCH_SOURCE')
sys.path.insert(0, source or str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import ode_lowmem as ode, rhs_kernels as rhs
from flow_imb_optimized.kernels import perm_accum, stage_reduce, triton_eta, triton_tail
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


VARIANTS = {
    'production': (False, False),
    'blas_tail': (True, False),
    'pytorch_rk': (False, True),
    'pytorch_all': (True, True),
}


def tail_unavailable(*_):
    return False


@contextmanager
def implementation(name):
    disable_tail, _ = VARIANTS[name]
    tail = patch.object(triton_tail, 'available_for', new=tail_unavailable) if disable_tail else nullcontext()
    env = patch.dict(os.environ, {'QDS_DISABLE_TRITON': '1', 'QDS_PERM_ACCUM': '0'}) \
        if name == 'pytorch_all' else nullcontext()
    with tail, env:
        yield


def inputs(n, batch):
    generator = torch.Generator(device='cuda').manual_seed(934)
    h2 = torch.randn(n, n, device='cuda', generator=generator).mul_(0.01)
    h2 = ((h2 + h2.T) * 0.5).contiguous()
    h2.diagonal().copy_(torch.linspace(-1, 1, n, device='cuda'))
    h4 = torch.randn((n,) * 4, device='cuda', generator=generator).mul_(0.001)

    def operator(shape, scale):
        full = torch.randn((49,) + shape, device='cuda', generator=generator).mul_(scale)
        return full if batch == 49 else full[:batch].clone()

    return h2, h4, operator((n, n), 0.01), operator((n,) * 4, 0.001), \
        operator((n, n), 0.005), operator((n,) * 4, 0.0005)


def measure(calls, rounds, repeats=1, reset=None):
    samples = {name: {'event_ms': [], 'wall_ms': []} for name in calls}
    names = list(calls)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for round_number in range(-2, rounds):
        offset = round_number % len(names)
        for name in names[offset:] + names[:offset]:
            gc.collect()
            with implementation(name):
                if reset is not None:
                    reset()
                torch.cuda.synchronize()
                wall_start = time.perf_counter()
                start.record()
                for _ in range(repeats):
                    call_result = calls[name]()
                    del call_result
                end.record()
                end.synchronize()
                wall_ms = (time.perf_counter() - wall_start) * 1000 / repeats
                if round_number >= 0:
                    samples[name]['wall_ms'].append(wall_ms)
                    samples[name]['event_ms'].append(start.elapsed_time(end) / repeats)
    for timing in samples.values():
        for key, values in list(timing.items()):
            timing['median_' + key] = statistics.median(values)
    return samples


def compare(reference, actual):
    return [
        {'bitwise': torch.equal(expected, observed),
         'max_abs': (expected - observed).abs().max().item()}
        for expected, observed in zip(reference, actual, strict=True)
    ]


def stage_tail(eta2, o4, out, mask, fused):
    if fused:
        triton_tail.mode_contracts(o4, eta2, out, mask, apply_mask=True)
        return
    batch, n = o4.shape[:2]
    for leading, width, left, sign in (
        (batch * n, n * n, eta2.T, -1), (batch, n**3, eta2, 1)
    ):
        destination = out.reshape(leading, n, width)
        torch.baddbmm(destination, left.expand(leading, -1, -1),
                      o4.reshape(leading, n, width), beta=1, alpha=sign, out=destination)
    out.mul_(mask.reshape(1, n, n, n, n))


class Interval:
    def __init__(self, rhs_function, state, ex, mask, use_rk_fusion):
        self.rhs = rhs_function
        self.state = state
        self.ex = ex
        self.mask = mask
        self.settings = OptimizationOptions(stage_sum_fused=use_rk_fusion)
        dt = 0.001
        self.times = torch.tensor([0., dt], device='cuda', dtype=torch.float64)
        self.options = {'first_step': dt, 'max_step': dt, 'step_t': self.times[1:],
                        'norm': ode.hamiltonian_norm}
        self.nfe = 0
        self.accepted = 0
        self.rejected = 0

    def evaluate_rhs(self, t, state, out=None):
        self.nfe += 1
        return self.rhs(state, self.ex, self.mask, out=out)

    def accept(self, t, state, dt):
        self.accepted += 1

    def reject(self, t, state, dt):
        self.rejected += 1

    def run(self):
        self.nfe = self.accepted = self.rejected = 0

        def evaluate(t, state, out=None):
            return self.evaluate_rhs(t, state, out)

        evaluate.supports_out = True
        evaluate.callback_accept_step = self.accept
        evaluate.callback_reject_step = self.reject
        endpoint = ode.solve_endpoint(evaluate, self.state, self.times,
                                      rtol=1e-6, atol=1e-6, options=self.options,
                                      hamiltonian_only=True, optimizations=self.settings)
        return endpoint

    def step_counts(self):
        return {'nfe': self.nfe, 'accepted': self.accepted, 'rejected': self.rejected}


def compare_calls(calls, variants):
    with implementation('production'):
        reference = calls['production']()
    comparisons = {}
    for name in variants:
        with implementation(name):
            candidate = calls[name]()
            comparisons[name] = compare(reference, candidate)
            if any(not math.isfinite(row['max_abs']) or row['max_abs'] > 1e-7
                   for row in comparisons[name]):
                raise RuntimeError(f'Numerical comparison failed for {name}: {comparisons[name]}')
            del candidate
    return comparisons


@torch.no_grad()
def case(n, batch, micro_rounds, interval_rounds):
    state = inputs(n, batch)
    h2, h4, o2, o4 = state[:4]
    ex, mask = _ex_helper_torch(n, 'cuda'), _no_helper_torch(n, 'cuda')
    eta2, eta4 = rhs.build_eta_fused(h2, h4, ex, mask)
    if not triton_tail.available_for(o4, eta2, mask):
        raise RuntimeError('Triton tail does not support the current inputs')

    results = {'batch': batch}
    for label, call in {
        'eta': lambda: rhs.build_eta_fused(h2, h4, ex, mask),
        'hamiltonian_rhs': lambda: rhs.h_optimized_fused(h2, h4, ex, mask, reverse=True),
        'operator': lambda: rhs.operator_axis_tail_k(eta2, eta4, o2, o4, mask),
        'reverse_rhs': lambda: rhs.backward_axis_tail_k(state, ex, mask),
    }.items():
        variants = ['pytorch_all'] if label in ('eta', 'hamiltonian_rhs') else ['blas_tail', 'pytorch_all']
        calls = dict.fromkeys(['production', *variants], call)
        results[label] = measure(calls, micro_rounds, repeats=3)
        results[label + '_numerics'] = compare_calls(calls, variants)

    base = o4.clone()
    out = torch.empty_like(o4)
    tail_calls = {
        'production': lambda: stage_tail(eta2, o4, out, mask, True),
        'blas_tail': lambda: stage_tail(eta2, o4, out, mask, False),
    }
    results['tail_with_mask'] = measure(tail_calls, micro_rounds, reset=lambda: out.copy_(base))
    del base, out, eta2, eta4
    torch.cuda.empty_cache()

    for label, function, input_state in (
        ('forward_interval', rhs.forward_axis_tail_k, state[:4]),
        ('reverse_interval', rhs.backward_axis_tail_k, state),
    ):
        runners = {name: Interval(function, input_state, ex, mask, not flags[1])
                   for name, flags in VARIANTS.items()}
        calls = {name: runner.run for name, runner in runners.items()}
        results[label] = measure(calls, interval_rounds)
        results[label + '_numerics'] = compare_calls(calls, list(VARIANTS)[1:])
        counts = {name: runner.step_counts() for name, runner in runners.items()}
        if any(count != counts['production'] for count in counts.values()):
            raise RuntimeError(f'Step count changed in {label}: {counts}')
        results[label + '_steps'] = counts
        del calls, runners
        torch.cuda.empty_cache()

    state_size = sum(t.numel() for t in state)
    del state, input_state, h2, h4, o2, o4, ex, mask
    torch.cuda.empty_cache()
    rows = torch.zeros((6, state_size), device='cuda', dtype=torch.float32)
    base = torch.ones(state_size, device='cuda', dtype=torch.float32)
    weights = torch.full((6,), 0.125, device='cuda', dtype=torch.float32)
    if not stage_reduce.available_for(rows, weights, base):
        raise RuntimeError('Fused RK sum does not support the current inputs')
    results['rk_weighted_sum_rows6'] = measure({
        'production': lambda: ode._weighted(rows, weights, base, stage_major=True, fused=True),
        'pytorch_rk': lambda: ode._weighted(rows, weights, base, stage_major=True, fused=False),
    }, micro_rounds)
    if triton_eta._DISABLED or triton_tail._DISABLED or perm_accum._FAILED or stage_reduce._FAILED:
        raise RuntimeError('A production Triton kernel fell back after a launch failure')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', nargs='+', type=int, default=[12, 13, 49])
    parser.add_argument('--micro-rounds', type=int, default=7)
    parser.add_argument('--interval-rounds', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit('Expose exactly one CUDA device before running this benchmark.')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'triton': triton.__version__,
        'torchdiffeq': torchdiffeq.__version__, 'n': 49, 'seed': 934,
        'tf32': False, 'micro_rounds': args.micro_rounds,
        'interval_rounds': args.interval_rounds, 'cases': [],
    }
    for batch in args.batch:
        print(f'Benchmarking n=49, batch={batch}', flush=True)
        result['cases'].append(case(49, batch, args.micro_rounds, args.interval_rounds))
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(args.output)
        print(f'Completed batch={batch}', flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
