"""Collect small, separated windows of real H states from the original forward solver."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--grid', type=Path)
    parser.add_argument('--starts', nargs='+', type=int, default=[256, 3072, 6144])
    args = parser.parse_args()
    repo, output = args.repo, args.output
    sys.path.insert(0, str(repo))
    from flow_imb_optimized.checkpoint_compression import CheckpointWriter
    from flow_imb_optimized.pipeline import flow_imb_memory_pipeline

    config = json.loads((args.config or repo / 'n25/config.json').read_text())
    grid = np.load(args.grid or repo / 'n25_dense_host_1/full/arrays.npz')['dl_list']
    used = {i for start in args.starts for i in range(start, start + 16)}
    states = {}

    class Sampled(Exception):
        pass

    def collect(self, step, h2, h4):
        if step in used:
            states[step] = (h2.detach().cpu(), h4.detach().cpu())
        if step == max(used):
            torch.save(dict(grid=grid.tolist(), states=states, starts=args.starts), output)
            raise Sampled

    CheckpointWriter.add = collect
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        flow_imb_memory_pipeline(config['n'], config['model'], **dict(
            config['settings'], qmax=len(grid), ckpt_step=1, checkpoint_compression='dense'))
    except Sampled:
        assert set(states) == used
        print(f'Saved {len(states)} original-grid H states', flush=True)


if __name__ == '__main__':
    main()
