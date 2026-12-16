"""Validate a static split across the available cards at the same 400-interval workload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'multi'))
from validate import benchmark, compare_arrays, dump, restore


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('two_card_forecast', type=Path)
    cli.add_argument('--physical', required=True, type=int, nargs='+')
    args = cli.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from flow_imb_optimized import pipeline

    plan = restore(args.two_card_forecast)
    picks = plan['picks']['400']
    candidate = picks[str(2**30)]
    small_archive = picks[str(128 * 2**20)]
    args.output.mkdir(exist_ok=False)
    cards = len(args.physical)
    assert cards == torch.cuda.device_count() and cards in (3, 4)
    partitions = ([[8,8,9], [7,9,9]] if cards == 3 else [[6,6,6,7], [4,7,7,7]])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = restore(args.source/'n25/config.json')
    settings = dict(config['settings'], gpu_ids=list(range(cards)), operator_counts=partitions[0],
                    segment_slots=2, max_segment_slots=2, multigpu_trial_graph=False)
    pipeline.flow_imb_memory_pipeline(25, config['model'], qmax=8, **settings)
    # Hold GPU count constant while changing producer load or memory placement.
    alt = small_archive if small_archive != candidate else ('dense1' if candidate != 'dense1' else 'auto40_gpu')
    candidates = [(candidate, partitions[0]), (candidate, partitions[1]), (alt, partitions[0])]
    forecasts = {}
    def run(case, shards, length, name):
        return benchmark(args, case, length, name, ranks=cards, shards=shards,
                         physical=args.physical, multigpu_trial_graph=False)

    for i, (case, counts) in enumerate(candidates):
        small = run(case, counts, 80, f'cal_80_{i}')
        large = run(case, counts, 160, f'cal_160_{i}')
        forecast = {}
        for phase in ('forward_joint_s', 'backward_pipeline_s'):
            slope = (large['timing'][phase] - small['timing'][phase]) / 80
            forecast[phase] = large['timing'][phase] + (400 - 160) * slope
        overhead = sum(row['wall_s'] - row['timing']['forward_joint_s'] -
                       row['timing']['backward_pipeline_s'] for row in (small, large)) / 2
        forecasts[str(i)] = dict(case=case, shards=counts, phases=forecast,
                                 wall_s=sum(forecast.values())+overhead)
    frozen = dict(candidate_from_two_card_calibration=candidate, physical=args.physical,
                  cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], target_intervals=400,
                  two_card_forecast_sha256=hashlib.sha256(args.two_card_forecast.read_bytes()).hexdigest(),
                  predictions=forecasts, pick=min(forecasts, key=lambda s: forecasts[s]['wall_s']))
    dump(args.output/'frozen.json', frozen)
    print('FROZEN', hashlib.sha256((args.output/'frozen.json').read_bytes()).hexdigest(), frozen, flush=True)
    samples = {str(i):[] for i in range(len(candidates))}
    delta = {}
    for rep, order in enumerate((reversed(range(len(candidates))), range(len(candidates)))):
        for i in order:
            case, counts = candidates[i]
            label = f'hold_{i}_rep{rep}'
            row = run(case, counts, 400, label)
            samples[str(i)].append(row['wall_s'])
    for rep in range(2):
        for i in range(len(candidates)):
            label = f'hold_{i}_rep{rep}'
            delta[label] = compare_arrays(args.output/'hold_0_rep0.npz', args.output/f'{label}.npz')
    observed = {k:median(v) for k,v in samples.items()}
    dump(args.output/'summary.json', dict(predictions=forecasts, observed=observed, samples=samples,
         selected=frozen['pick'], fastest=min(observed, key=observed.get),
         regret_pct=100*(observed[frozen['pick']]/min(observed.values())-1),
         abs_max_vs_other_shards=delta))


if __name__ == '__main__':
    main()
