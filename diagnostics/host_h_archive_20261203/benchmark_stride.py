"""Compare a dense archive at a fixed stride with the full, per-grid dense archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_k1 import progress
from benchmark import baseline_kwargs, differences, flow_imb_memory_pipeline, run_case, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stride', type=int, default=2)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('--stride must be at least one')
    config = json.loads(args.config.read_text())
    reference = json.loads((args.baseline / 'result.json').read_text())
    intervals = reference['ode_solves']['forward_joint']
    settings = dict(baseline_kwargs(args.stride), checkpoint_compression='dense')
    assert settings == dict(reference['settings'], ckpt_step=args.stride)
    assert config['settings']['gpu_ids'] == [0] and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    warmup = dict(config['settings'], dl_list=[0., .0005, .001, .0015, .002])
    flow_imb_memory_pipeline(config['n'], config['model'], **warmup)
    config['settings']['progress_callback'] = progress
    result, arrays = run_case(config, intervals, settings, args.output)
    expected_steps = sorted(set(range(0, intervals + 1, args.stride)) | {intervals})
    rebuilds = intervals - len(expected_steps) + 1
    frame_bytes = 4 * (config['n']**2 + config['n']**4)
    assert result['checkpoint_steps'] == expected_steps
    assert result['checkpoint_cpu_bytes'] == len(expected_steps) * frame_bytes
    assert result['ode_solves'] == dict(forward_joint=intervals, recompute_h=rebuilds,
                                       backward_joint=intervals)
    assert result['converged'] == reference['converged']
    assert result['flow_time_reached'] == reference['flow_time_reached']
    with np.load(args.baseline / 'arrays.npz') as saved:
        delta = differences(saved, arrays)
    keys = ('settings', 'checkpoint_count', 'checkpoint_cpu_bytes', 'nfe', 'ode_solves',
            'timing', 'converged', 'flow_time_reached', 'peak_allocated_bytes', 'pinned_staging_bytes')
    save_json(args.output / 'comparison.json', dict(
        baseline={k: reference[k] for k in keys}, candidate={k: result[k] for k in keys},
        max_abs=delta, dense_frame_bytes=frame_bytes))


if __name__ == '__main__':
    main()
