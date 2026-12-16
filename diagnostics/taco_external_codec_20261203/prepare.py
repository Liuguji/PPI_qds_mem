"""Generate the standard-grid, lossless n-site forward boundary once per model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from flow_imb_optimized.pipeline import flow_imb_memory_pipeline

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
parser.add_argument('model', choices=['random', 'linear'])
parser.add_argument('--n', type=int, default=16)
parser.add_argument('--grid', type=int, default=10000)
args = parser.parse_args()
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg = dict(dim=2, d=1.0, J=1.0, delta=0.1, seed=42)
if args.model == 'random':
    cfg['onsite'] = np.random.RandomState(42).uniform(-1, 1, args.n).tolist()
else:
    cfg['dis_type'] = 'linear'
base = args.directory / 'base'
args.directory.mkdir(parents=True, exist_ok=True)
if base.exists():
    raise FileExistsError(base)
out = flow_imb_memory_pipeline(
    args.n, cfg, cutoff=1e-3, t_val=10., ckpt_step=40, gpu_ids='0',
    flow_grid_size=args.grid, flow_lmin=1e-3, flow_lmax=1000.,
    rtol=1e-6, atol=1e-6, ode_error_control='hamiltonian',
    check_operator_finite=True, prefetch=True, async_checkpoint_d2h=True,
    checkpoint_compression='dense', adaptive_checkpoint=False,
    optimizations=True, forward_only=True, save_forward_to=str(base),
)
report = dict(model=args.model, n=args.n, grid=args.grid, config=cfg,
              steps=int(out['steps_evolved']), converged=bool(out['converged']),
              elapsed_s=float(out['elapsed_s']))
(args.directory / 'prepare.json').write_text(json.dumps(report, indent=2))
print(report, flush=True)
