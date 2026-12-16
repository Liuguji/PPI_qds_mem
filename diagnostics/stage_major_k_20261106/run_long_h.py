"""Long H-only trajectory check for the integrated stage-major switch."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torchdiffeq import odeint


def find_root(start):
    for candidate in (start, *start.parents):
        if (candidate / 'flow_imb_optimized' / '__init__.py').exists():
            return candidate
    raise SystemExit(f'flow_imb_optimized not found above {start}')


ROOT = find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT))

from flow_imb_optimized import OptimizationOptions, ode_lowmem
from flow_imb_optimized.rhs_kernels import h_optimized
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


def build_h(n, dtype):
    torch.manual_seed(934)
    h2 = torch.randn(n, n, device='cuda', dtype=dtype) * 0.01
    h2 = (h2 + h2.T) / 2 + torch.diag(torch.linspace(-1, 1, n, device='cuda', dtype=dtype))
    h4 = torch.randn((n,) * 4, device='cuda', dtype=dtype) * 0.001
    return h2, h4


def run_variant(n, steps, stage_major):
    config = OptimizationOptions(stage_major_k=stage_major)
    method = ode_lowmem.register_lowmem_dopri5(config)
    h2, h4 = build_h(n, torch.float32)
    ex = _ex_helper_torch(n, 'cuda')
    no = _no_helper_torch(n, 'cuda')
    times = torch.linspace(0., 1., 11, dtype=torch.float64, device='cuda')
    max_step = 1.0 / steps
    options = {'first_step': max_step, 'max_step': max_step, 'step_t': times[1:]}
    calls = [0]

    def rhs(t, state):
        calls[0] += 1
        h2_now, h4_now = state
        return h_optimized(h2_now, h4_now, ex, no)[2:]

    torch.cuda.empty_cache()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    with torch.no_grad():
        trajectory = odeint(rhs, (h2, h4), times, method=method,
                            rtol=1e-6, atol=1e-8, options=options)
    end.record()
    torch.cuda.synchronize()
    h2_trajectory = trajectory[0].detach().cpu()
    elapsed_ms = begin.elapsed_time(end)
    del trajectory, h2, h4
    torch.cuda.empty_cache()
    return h2_trajectory, calls[0], elapsed_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')

    reference, ref_calls, ref_ms = run_variant(args.n, args.steps, False)
    candidate, cand_calls, cand_ms = run_variant(args.n, args.steps, True)
    difference = candidate - reference
    max_abs = float(difference.abs().max())
    relative_l2 = float(difference.square().sum().sqrt() /
                        torch.clamp(reference.square().sum().sqrt(), min=1e-30))
    result = dict(
        status='ok', n=args.n, steps=args.steps,
        rtol=1e-6, atol=1e-8, max_step=1.0 / args.steps,
        output_times=11, compared_component='H2',
        reference=dict(nfe=ref_calls, gpu_ms=ref_ms,
                       final_max_abs=float(reference[-1].abs().max())),
        candidate=dict(nfe=cand_calls, gpu_ms=cand_ms,
                       final_max_abs=float(candidate[-1].abs().max())),
        max_abs=max_abs, relative_l2=relative_l2,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
