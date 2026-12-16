"""Independent n=49 H replay on the four-GPU solver's first device.

Use the production flow grid, forward H controller, checkpoint codec and serial
H solver. Time only the two decoded segments starting at steps 80 and 40.
Batching covers whole H trajectories. It does not batch consecutive ODE steps.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / 'diagnostics/scaling_20261215/n49_reference.json'
config = json.loads(CFG.read_text())
settings = config['settings']
os.environ.update(CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0],
                  PYTORCH_CUDA_ALLOC_CONF=config['allocator'], OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
import torch
import triton
import triton.language as tl
# Keep stdlib code.py ahead of the project's code/ when torch imports pdb.
sys.path.append(str(ROOT))
sys.path.insert(0, str(ROOT / 'diagnostics/parallel_h_replay_20261203/batched'))
from batched_h import weights, _combine, rhs as old_rhs
from flow_imb_optimized.checkpoint_compression import CheckpointWriter, CompressionOptions, decode_checkpoint
from flow_imb_optimized.kernels.triton_eta import _diag_action, _eta_hint_vint_kernel
from flow_imb_optimized.operators import _init_flow_imb_memory_gpu_state
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.pipeline import _make_interval_solver
from flow_imb_optimized.rhs_kernels import get_kernels
from flow_imb_optimized.stage_eta import produce_forward_eta_interval
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

N, K = config['n'], settings['ckpt_step']
assert (N, K, settings['operator_counts']) == (49, 40, [11, 12, 13, 13])
assert settings['h_recompute_policy'] == 'current' and settings['forward_executor'] == 'eta'
assert settings['solver'] == 'dopri5' and settings['ode_error_control'] == 'hamiltonian'
assert config['tf32'] is False
STARTS = (80, 40)
DEVICE = torch.device('cuda:0')
OPT = OptimizationOptions()
RTOL, ATOL = settings['rtol'], settings['atol']


@triton.jit
def _hint_batch(h4, ex, no, energies, hint, vint, size, n: tl.constexpr, block: tl.constexpr):
    lane = tl.program_id(1)
    offset = lane * n * n * n * n
    _eta_hint_vint_kernel(h4 + offset, ex, no, energies + lane*n, hint + offset,
                          vint + offset, size, n, block, False)


@triton.jit
def _diag_batch(hint, v2, vint, n: tl.constexpr, block: tl.constexpr):
    lane = tl.program_id(1)
    offset = lane * n * n * n * n
    _diag_action(hint + offset, v2 + lane*n*n, vint + offset, n, block)


def contract(a, b, no, separate=False):
    """Lift the production _con42_axis from [N,N,N,N] to [B,N,N,N,N]."""
    batch, n = b.shape[:2]
    result = torch.bmm(a.view(batch, n**3, n), b).view_as(a)
    for count, width, left, sign in ((n*n, n, b, -1), (n, n*n, b.transpose(1, 2), 1)):
        if separate:
            # Keep the broadcast factor a zero-stride view. Only these two
            # middle contractions are issued separately for each trajectory.
            for lane in range(batch):
                dest = result[lane].view(count,n,width)
                torch.baddbmm(dest,left[lane].expand(count,n,n),a[lane].view(count,n,width),
                              beta=1, alpha=sign, out=dest)
            continue
        target = result.view(batch*count, n, width)
        # Flattening the first two dimensions can materialize an expanded
        # factor for B>1. Its time and allocation count towards the result.
        factor = left[:, None].expand(batch, count, n, n).reshape(batch*count, n, n)
        torch.baddbmm(target, factor, a.view(batch*count, n, width),
                      beta=1, alpha=sign, out=target)
    target = result.view(batch, n, n**3)
    torch.baddbmm(target, b, a.view_as(target), beta=1, alpha=-1, out=target)
    return result.mul_(no.view((n,)*4))


def axis_rhs(h2, h4, ex, no, separate=False):
    """Run a single batched RHS. Each lane has a separate eta, H and step."""
    batch, n = h2.shape[:2]
    energy = h2.diagonal(dim1=1, dim2=2).contiguous()
    eta2 = (energy[:, :, None] - energy[:, None, :]) * h2
    v2 = h2.clone()
    v2.diagonal(dim1=1, dim2=2).zero_()
    hint, eta4 = torch.empty_like(h4), torch.empty_like(h4)
    _hint_batch[(triton.cdiv(n**4, 1024), batch)](
        h4, ex, no, energy, hint, eta4, n**4, n, 1024, num_warps=4)
    _diag_batch[(triton.cdiv(n**3, 256), batch)](
        hint, v2, eta4, n, 256, enable_fp_fusion=False)
    del hint, v2
    return (torch.bmm(eta2, h2) - torch.bmm(h2, eta2),
            contract(eta4, h2, no, separate).sub_(contract(h4, eta2, no, separate)))


def checkpoints(grid, masks):
    """H evolves independently of O. Discard eta packets after H acceptance."""
    initial = _init_flow_imb_memory_gpu_state(N, config['model'], grid, len(grid),
        settings['cutoff'], settings['t_val'], DEVICE)
    state = initial['H2'], initial['H4']
    history, calls = None, 0
    options = CompressionOptions(mode=settings['checkpoint_compression'],
        coo_encoding=settings['compression_coo_encoding'], phase_aware=settings['compression_phase_aware'])
    raw = {}
    with CheckpointWriter(options, DEVICE, DEVICE, placement=settings['compression_device'],
                          asynchronous=settings['async_checkpoint_d2h']) as writer:
        writer.add(0, *state)
        for step in range(1, 121):
            state, history, nfe = produce_forward_eta_interval(
                state, masks, grid[step]-grid[step-1], history,
                rtol=RTOL, atol=ATOL, optimizations=OPT, emit=lambda *args: None)
            calls += nfe
            if step % K == 0:
                writer.add(step, *state)
                raw[step] = state
        packets = writer.finish()
    anchors, report = {}, {}
    for packet in packets:
        if packet.step == 0:
            continue
        state = decode_checkpoint(packet.with_tensors(t.to(DEVICE) for t in packet.tensors))
        anchors[packet.step] = state
        report[packet.step] = dict(kind=packet.kind, bytes=packet.nbytes,
            max_abs_vs_uncompressed=[float((x-y).abs().max()) for x, y in zip(state, raw[packet.step])])
    assert set(anchors) == {40, 80, 120}
    return anchors, dict(forward_nfe=calls, checkpoints=report)


def production(starts, anchors, grid, masks, seed):
    phase = 'recompute_h'
    key = (phase, str(DEVICE))
    steps = {} if seed is None else {key: seed}
    cache, hits, solves = {}, {phase: 0}, {phase: 0}
    solve = _make_interval_solver(solver='dopri5', substeps=32, ode_backend='lowmem',
        ode_error_control='hamiltonian', rtol=RTOL, atol=ATOL, optimization_settings=OPT,
        check_operator_finite=True, solves=solves, previous_first_steps=steps,
        previous_derivatives=cache, derivative_cache_hits=hits)
    kernel = get_kernels(OPT.rhs_backend)[2]
    calls = 0

    def rhs(_, state):
        nonlocal calls
        calls += 1
        return kernel(*state, *masks)[2:]

    paths = []
    counts = []
    for start in starts:
        cache.pop(key, None)
        before = calls
        state = anchors[start]
        path = tuple(x.new_empty((K, *x.shape)) for x in state)
        for dest, value in zip(path, state):
            dest[0].copy_(value)
        for mesh in range(start, start+K-1):
            state = solve(rhs, state, grid[mesh+1]-grid[mesh], phase)
            for dest, value in zip(path, state):
                dest[mesh+1-start].copy_(value)
        paths.append(path)
        counts.append(calls-before)
    return paths, dict(nfe_by_segment=counts, fsal_hits=hits[phase], intervals=solves[phase]), steps[key]


def tensor_replay(width, rhs, anchors, grid, masks, previous_dt):
    """A guarded one-trial specialization for this measured pair, not a general solver."""
    coeffs = weights(DEVICE)
    paths, counts, maxima = [], [], []
    fsal_hits = 0
    for first in range(0, len(STARTS), width):
        starts = STARTS[first:first+width]
        state = tuple(torch.stack(xs) for xs in zip(*(anchors[s] for s in starts)))
        out = tuple(x.new_empty((width, K, *x.shape[1:])) for x in state)
        stages = tuple(x.new_empty((7, *x.shape)) for x in state)
        for dest, value in zip(out, state):
            dest[:, 0].copy_(value)
        calls = 0
        dt_next = [previous_dt]*width
        max_ratio = [0.]*width
        for j in range(K-1):
            lengths = [grid[s+j+1] - grid[s+j] for s in starts]
            if any(dt < length for dt, length in zip(dt_next, lengths)):
                raise ValueError('An adaptive substep is required, trial-only timing invalid')
            dt = torch.tensor(lengths, dtype=torch.float64, device=DEVICE)
            if j == 0:
                for k, value in zip(stages, rhs(*state, *masks)):
                    k[0].copy_(value)
                del value
                calls += 1
            else:
                for k in stages:
                    k[0].copy_(k[-1])
                fsal_hits += width
            for i, beta in enumerate(coeffs[:-1]):
                end = tuple(_combine(k, y, beta, dt, True) for k, y in zip(stages, state))
                for k, value in zip(stages, rhs(*end, *masks)):
                    k[i+1].copy_(value)
                del value
                calls += 1
            norms = []
            for k, begin, final in zip(stages, state, end):
                error = _combine(k, begin, coeffs[-1], dt, False)
                scale = torch.maximum(begin.abs(), final.abs()).mul_(RTOL).add_(ATOL)
                norms.append(error.div_(scale).square_().flatten(1).mean(dim=1).sqrt_())
                del scale, error
            ratios = torch.maximum(*norms).tolist()
            for lane, ratio in enumerate(ratios):
                if not math.isfinite(ratio) or ratio >= .99:
                    raise ValueError(f'Lane {lane} needs adaptive fallback at {starts[lane]+j}')
                max_ratio[lane] = max(max_ratio[lane], ratio)
                factor = 10.0 if not ratio else min(10., max(1., .9/ratio**.2))
                dt_next[lane] = lengths[lane]*factor
            state = end
            for dest, value in zip(out, state):
                dest[:, j+1].copy_(value)
        # When lanes are paired the second start does not have the first
        # lane's dt yet. Check afterwards that serial clipping is identical.
        if len(starts) > 1 and dt_next[0] < grid[starts[1]+1] - grid[starts[1]]:
            raise ValueError('Paired first-step assumption violated')
        previous_dt = dt_next[-1]
        counts.extend([calls]*width)
        maxima.extend(max_ratio)
        for lane in range(width):
            paths.append(tuple(value[lane] for value in out))
        del stages, k, state, end, begin, final
    return paths, dict(nfe_by_segment=counts, fsal_hits=fsal_hits, intervals=len(STARTS)*(K-1),
                       max_error_ratio_by_segment=maxima, rhs_launch_groups=sum(counts)//width), previous_dt


def compare(paths, references):
    records = []
    for start, path, ref in zip(STARTS, paths, references, strict=True):
        max_abs, max_scaled, exact = [], [], []
        for x, y in zip(path, ref):
            assert x.shape == y.shape and x.shape[0] == K
            # Bound validation memory, including for all 78 interior H4 states.
            abs_errors, scaled_errors = [], []
            for a, b in zip(x.split(2), y.split(2)):
                diff = (a-b).abs()
                abs_errors.append(diff.amax())
                scaled_errors.append((diff / (ATOL + RTOL*b.abs())).amax())
            max_abs.append(float(torch.stack(abs_errors).amax()))
            max_scaled.append(float(torch.stack(scaled_errors).amax()))
            exact.append(torch.equal(x.view(torch.int32), y.view(torch.int32)))
        records.append(dict(start=start, max_abs_h2_h4=max_abs, max_scaled_h2_h4=max_scaled,
                            bit_equal_h2_h4=exact, within_tolerance=all(v<=1 for v in max_scaled)))
    return records


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--extra', action='store_true', help='Include unexpanded contraction and CUDA streams')
    parser.add_argument('--also-einsum', action='store_true', help='Include the earlier dense RHS')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('Use a positive repeat count')
    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    grid = [0.] + np.logspace(np.log10(settings['flow_lmin']), np.log10(settings['flow_lmax']),
                              settings['flow_grid_size']-1).tolist()
    masks = _ex_helper_torch(N, DEVICE), _no_helper_torch(N, DEVICE)
    anchors, capture = checkpoints(grid, masks)
    # Use the preceding segment only to provide a realistic inherited dt.
    warm, presolve, seed = production((120,), anchors, grid, masks, None)
    del warm
    dt = float(seed)
    assert all(dt >= grid[s+1]-grid[s] for s in STARTS)
    print('generated checkpoints', capture, 'seed', dt, flush=True)
    modes = {'production': lambda: production(STARTS, anchors, grid, masks, seed)}
    for variant, rhs in [('axis', axis_rhs)] + ([('einsum', old_rhs)] if args.also_einsum else []):
        for width in (1, 2):
            modes[f'{variant}_b{width}'] = lambda w=width, f=rhs: tensor_replay(
                w, f, anchors, grid, masks, dt)
    if args.extra:
        from concurrent.futures import ThreadPoolExecutor
        import functools
        axis_split=functools.partial(axis_rhs, separate=True)
        modes['split_b2']=lambda: tensor_replay(2, axis_split, anchors, grid, masks, dt)
        pool=ThreadPoolExecutor(max_workers=1)
        side=torch.cuda.Stream(device=DEVICE)
        @torch.no_grad()
        def second():
            with torch.cuda.device(DEVICE), torch.cuda.stream(side):
                return production((40,), anchors, grid, masks, seed)
        def two_streams():
            current=torch.cuda.current_stream()
            side.wait_stream(current)
            fut=pool.submit(second)
            a,am,suggestion=production((80,), anchors, grid, masks, seed)
            b,bm,last=fut.result()
            current.wait_stream(side)
            if not float(suggestion)>grid[41]-grid[40]:
                raise ValueError('First step not covered for second trajectory')
            for x in b[0]:
                x.record_stream(current)
            return a+b, {k:am[k]+bm[k] for k in am},last
        modes['dual_stream']=two_streams
    runs = {}
    reference, control, _ = modes['production']()
    assert control == dict(nfe_by_segment=[235, 235], fsal_hits=76, intervals=78), control
    for name, execute in modes.items():
        paths, data, _ = execute()
        assert all(data[k] == v for k, v in control.items()), data
        check = compare(paths, reference)
        runs[name] = dict(data, accuracy=check, wall_ms=[], peak_extra_bytes=[])
        print('validated', name, check, flush=True)
        del paths
    del reference
    torch.cuda.synchronize()
    for repeat in range(args.repeats):
        order = list(modes)
        if repeat % 2:
            order.reverse()
        for name in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial = torch.cuda.memory_allocated()
            start = perf_counter()
            paths, data, _ = modes[name]()
            torch.cuda.synchronize()
            elapsed = 1e3*(perf_counter() - start)
            peak = torch.cuda.max_memory_allocated() - initial
            del paths
            assert all(data[k] == v for k, v in control.items())
            runs[name]['wall_ms'].append(elapsed)
            runs[name]['peak_extra_bytes'].append(peak)
            print('timed', repeat, name, round(elapsed, 3), peak, flush=True)
    for name, data in runs.items():
        data['median_wall_ms'] = median(data['wall_ms'])
        data['peak_extra_GiB'] = max(data['peak_extra_bytes'])/2**30
        data['within_tolerance'] = all(x['within_tolerance'] for x in data['accuracy'])
    for name, data in runs.items():
        data['speedup_vs_production'] = runs['production']['median_wall_ms']/data['median_wall_ms']
        if name.endswith('b2') and name[:-1]+'1' in runs:
            data['speedup_vs_b1'] = runs[name[:-1]+'1']['median_wall_ms']/data['median_wall_ms']
    if args.extra:
        pool.shutdown()
    result = dict(n=N, k=K, left_anchors=STARTS, model=config['model'], capture=capture,
        seed_at_step_80=dt, seed_segment=presolve, device=os.environ['CUDA_VISIBLE_DEVICES'],
        device_name=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
        python=sys.version, rtol=RTOL, atol=ATOL, tf32=False, repeats=args.repeats,
        output_bytes=2*K*(N**2+N**4)*4, config_sha256=hashlib.sha256(CFG.read_bytes()).hexdigest(),
        scope='Decoded GPU anchors through two retained H paths, excluding forward, codec, O, peers and queueing',
        runs=runs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print({k: (v['median_wall_ms'], v['peak_extra_GiB'], v['within_tolerance']) for k,v in runs.items()},
          flush=True)


if __name__ == '__main__':
    main()
