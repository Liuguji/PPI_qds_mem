"""Collect exact FP32 forward H in three windows using the frozen 25-site model."""
import argparse
import json
from pathlib import Path

import torch
from flow_imb_optimized import flow_imb_memory_pipeline
from flow_imb_optimized.checkpoint_compression import CheckpointWriter


WINDOWS = (16, 3060, 6144)
COUNT = 16


class Collected(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--edges-only', action='store_true')
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True)
    config = json.loads(args.config.read_text())
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    wanted = set(range(6)) if args.edges_only else {
        step for left in WINDOWS for step in range(left, left + 2*COUNT)}

    def collect(writer, step, h2, h4):
        if step in wanted:
            states = tuple(tensor.detach().to('cpu', copy=True).contiguous() for tensor in (h2, h4))
            torch.save(states, args.directory / f'{step}.pt')
        if step == max(wanted):
            raise Collected()

    CheckpointWriter.add = collect
    try:
        flow_imb_memory_pipeline(config['n'], config['model'], **dict(config['settings'], ckpt_step=1))
    except Collected:
        assert all((args.directory / f'{step}.pt').exists() for step in wanted)
        print('Captured', len(wanted), 'forward frames', flush=True)
    else:
        raise RuntimeError('Forward run missed the final sample')


if __name__ == '__main__':
    main()
