"""Measure per-grid dense H checkpoints against the existing n25 fine-grid runs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ppt_checkpoint_schedule_20261203'))
from benchmark import baseline_kwargs, differences, flow_imb_memory_pipeline, run_case, save_json


def progress(event):
    index = event.get('step', event.get('completed_segments', 0))
    if index % 1000 == 0 or event['phase'] == 'forward_complete':
        print(f"{event['phase']} {index} {event['elapsed_s']:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference-only', action='store_true',
                        help='repeat the full k=41 reference on the same GPU')
    args = parser.parse_args()
    config = json.loads((args.baseline / 'config.json').read_text())
    assert torch.cuda.device_count() == 1 and config['settings']['gpu_ids'] == [0]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True)
    warmup = dict(config['settings'], dl_list=[0., .0005, .001, .0015, .002])
    flow_imb_memory_pipeline(config['n'], config['model'], **warmup)
    config['settings']['progress_callback'] = progress
    if args.reference_only:
        original = json.loads((args.baseline / 'full_ppt' / 'result.json').read_text())
        intervals = original['ode_solves']['forward_joint']
        result, arrays = run_case(config, intervals, original['settings'], args.output / 'reference')
        with np.load(args.baseline / 'full_ppt' / 'arrays.npz') as archived:
            delta = differences(archived, arrays)
        assert result['ode_solves'] == original['ode_solves'] and result['nfe'] == original['nfe']
        assert result['converged']
        save_json(args.output / 'comparison.json', dict(timing=result['timing'], max_abs=delta))
        return

    settings = dict(baseline_kwargs(1), checkpoint_compression='dense')
    cases = [('short', 'k40'), ('full', 'full_ppt')]
    for label, reference_dir in cases:
        reference = args.baseline / reference_dir
        previous = json.loads((reference / 'result.json').read_text())
        intervals = previous['ode_solves']['forward_joint']
        result, arrays = run_case(config, intervals, settings, args.output / label)
        assert result['checkpoint_count'] == intervals + 1
        assert result['ode_solves'] == dict(forward_joint=intervals, recompute_h=0, backward_joint=intervals)
        assert result['nfe']['forward_joint'] == previous['nfe']['forward_joint']
        assert result['converged'] == previous['converged']
        with np.load(reference / 'arrays.npz') as baseline_arrays:
            delta = differences(baseline_arrays, arrays)
        save_json(args.output / f'{label}_comparison.json', dict(reference=reference_dir,
                  reference_timing=previous['timing'], archive_timing=result['timing'],
                  reference_nfe=previous['nfe'], archive_nfe=result['nfe'], max_abs=delta,
                  checkpoint_cpu_bytes=result['checkpoint_cpu_bytes'], count=result['checkpoint_count'],
                  gpu=torch.cuda.get_device_name(), converged=result['converged']))


if __name__ == '__main__':
    main()
