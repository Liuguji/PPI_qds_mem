"""Small, single-interval reverse ODE example; never runs a full pipeline."""
import argparse
import json
from pathlib import Path
import sys
import torch
# Direct script execution works without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import OptimizationOptions, solve_interval
from flow_imb_optimized.rhs_kernels import get_kernels
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Explicitly run the small example')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda:0'))
    parser.add_argument('--optimizations', default='on', choices=('on', 'off'))
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    config = OptimizationOptions.from_value(args.optimizations == 'on')
    n, batch = 4, 2
    generator = torch.Generator().manual_seed(20261105)
    state = tuple((torch.randn(shape, generator=generator) * .01).to(args.device) for shape in
                  ((n,n), (n,)*4, (batch,n,n), (batch,)+(n,)*4,
                   (batch,n,n), (batch,)+(n,)*4))
    ex, no = _ex_helper_torch(n, args.device), _no_helper_torch(n, args.device)
    backward = get_kernels(config.rhs_backend)[1]
    with torch.no_grad():
        result = solve_interval(lambda t, y: backward(y, ex, no), state, .01,
                                optimizations=config)
    print(json.dumps(dict(n=n, batch=batch, components=len(result),
        finite=all(bool(torch.isfinite(part).all()) for part in result),
        max_abs=[float(part.abs().max()) for part in result])))


if __name__ == '__main__':
    main()
