"""Calibrate the slide's k formula and exercise bounded reverse prefetch on A100."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import dense_hamiltonian_bytes, flow_imb_memory_pipeline, plan_ppt_checkpoint_schedule


MIB = 1024**2


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def run_case(config, intervals, kwargs, folder):
    settings = dict(config['settings'], **kwargs)
    folder.mkdir()
    print(f'{folder.name} M={intervals} k={settings["ckpt_step"]} '
          f'ahead={settings["checkpoint_prefetch_ahead"]}', flush=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    result = flow_imb_memory_pipeline(config['n'], config['model'], qmax=intervals + 1, **settings)
    torch.cuda.synchronize()
    assert result['steps_evolved'] == intervals
    keys = ('converged', 'flow_time_reached', 'ode_solves', 'nfe', 'timing', 'checkpoint_steps',
            'checkpoint_count', 'checkpoint_cpu_bytes', 'checkpoint_compression_records',
            'gpu_staging_bytes', 'pinned_staging_bytes', 'segment_trajectory_max_bytes',
            'H2_offdiag_max', 'reverse_segment_records')
    row = {key: result[key] for key in keys}
    row.update(settings=kwargs, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),
               peak_ready=result['telemetry']['checkpoint_prefetch_peak_ready'])
    assert row['peak_ready'] <= kwargs['checkpoint_prefetch_ahead'] + 1
    arrays = {key: np.asarray(result[key]) for key in ('Density', 'Imbalance', 'dl_list', 'Hint', 'H0_diag')}
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(folder/'arrays.npz', **arrays)
    save_json(folder/'result.json', row)
    print(f'{folder.name}: {row["timing"]["total_s"]:.3f} s, '
          f'{row["checkpoint_count"]} checkpoints, {row["peak_ready"]} queued', flush=True)
    return row, arrays


def calibration(row, intervals):
    records = row['reverse_segment_records']
    assert len(records) == len(row['checkpoint_steps']) - 1
    reconstruct_count = sum(record['recompute_intervals'] for record in records)
    t_h = sum(record['h_recompute_gpu_s'] for record in records) / reconstruct_count
    stage = [record['checkpoint_prepare_h2d_s'] for record in records]
    slack_per_step = [max(0.0, later['producer_started_s'] - earlier['h_submitted_s']) /
                      max(1, earlier['end_step'] - earlier['start_step'])
                      for earlier, later in zip(records, records[1:])]
    timing = row['timing']
    encode_and_d2h = (timing['checkpoint_encode_s'] + timing['checkpoint_d2h_gpu_s']) / row['checkpoint_count']
    decode_and_stage = sum(record['checkpoint_decode_gpu_s'] + value
                           for record, value in zip(records, stage)) / len(records)
    return dict(t_recompute_step_s=t_h, t_checkpoint_s=encode_and_d2h + decode_and_stage,
                t_prefetch_p95_s=float(np.percentile(stage, 95)),
                t_prefetch_slack_per_step_s=(float(np.percentile(slack_per_step, 5))
                                             if slack_per_step else 0.0),
                t_reverse_step_s=timing['backward_pipeline_s']/intervals,
                encode_and_d2h_s=encode_and_d2h, decode_and_stage_s=decode_and_stage)


def baseline_kwargs(k, ahead=1):
    return dict(ckpt_step=k, segment_slots=1, max_segment_slots=1, prefetch=True,
                checkpoint_prefetch_ahead=ahead, checkpoint_prefetch_slots=max(2, ahead+1),
                adaptive_checkpoint=False)


def differences(reference, candidate):
    assert np.array_equal(reference['dl_list'], candidate['dl_list'])
    return {key: float(np.max(np.abs(reference[key].astype('float64') - candidate[key])))
            for key in candidate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--intervals', type=int, required=True)
    parser.add_argument('--host-mib', type=int, required=True)
    parser.add_argument('--gpu-buffer-mib', type=int, required=True)
    parser.add_argument('--full-host-mib', type=int, help='also run the stored full fine-grid workload')
    args = parser.parse_args()
    config = json.loads((args.baseline/'config.json').read_text())
    assert config['settings']['gpu_ids'] == [0] and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True)
    config['hardware'] = torch.cuda.get_device_name()
    save_json(args.output/'config.json', config)
    warmup = dict(config['settings'], dl_list=[0., .0005, .001, .0015, .002])
    flow_imb_memory_pipeline(config['n'], config['model'], **warmup)
    fixed, reference = run_case(config, args.intervals, baseline_kwargs(40), args.output/'k40')
    calibration_data = calibration(fixed, args.intervals)
    save_json(args.output/'calibration.json', calibration_data)
    frame = dense_hamiltonian_bytes(config['n'])
    assert max(r['bytes'] for r in fixed['checkpoint_compression_records']) <= frame

    def make_plan(intervals, host_mib):
        timings = {key: calibration_data[key] for key in ('t_recompute_step_s', 't_checkpoint_s',
                   't_prefetch_p95_s', 't_reverse_step_s', 't_prefetch_slack_per_step_s')}
        return plan_ppt_checkpoint_schedule(n=config['n'], total_steps=intervals,
            cpu_memory_budget_bytes=host_mib*MIB, gpu_buffer_budget_bytes=args.gpu_buffer_mib*MIB,
            archive_bytes_per_checkpoint=frame, max_staged_checkpoint_bytes=frame, **timings)

    plan = make_plan(args.intervals, args.host_mib)
    save_json(args.output/'plan.json', plan)
    k = plan['k']
    cases = [('ppt', plan['pipeline_kwargs']), ('k20', baseline_kwargs(20)), ('k80', baseline_kwargs(80)),
             ('ppt_no_ahead', baseline_kwargs(k, 0)), ('ppt_ahead1', baseline_kwargs(k)),
             ('ppt_ahead3', baseline_kwargs(k, 3))]
    seen = {(40, 1)}
    summary = []
    for label, settings in cases:
        key = settings['ckpt_step'], settings['checkpoint_prefetch_ahead']
        if key not in seen:
            measured, candidate = run_case(config, args.intervals, settings, args.output/label)
            seen.add(key)
        elif key == (40, 1) and label == 'ppt':
            measured, candidate = fixed, reference
        else:
            continue
        if label == 'ppt':
            assert measured['checkpoint_count'] == plan['checkpoint_count']
            assert measured['ode_solves']['recompute_h'] == plan['h_recompute_intervals']
            assert measured['checkpoint_cpu_bytes'] + measured['pinned_staging_bytes'] <= args.host_mib * MIB
        summary.append(dict(case=label, k=key[0], ahead=key[1], peak_ready=measured['peak_ready'],
                            timing=measured['timing'], count=measured['checkpoint_count'],
                            modeled_s=(args.intervals - measured['checkpoint_count'] + 1 + key[0]) *
                            calibration_data['t_recompute_step_s'] + (measured['checkpoint_count'] - 1) *
                            calibration_data['t_checkpoint_s'], max_abs=differences(reference, candidate)))
        save_json(args.output/'summary.json', summary)

    if args.full_host_mib is not None:
        baseline = json.loads((args.baseline/'fine/result.json').read_text())
        intervals = baseline['steps_evolved']
        full_plan = make_plan(intervals, args.full_host_mib)
        save_json(args.output/'full_plan.json', full_plan)
        measured, candidate = run_case(config, intervals, full_plan['pipeline_kwargs'], args.output/'full_ppt')
        with np.load(args.baseline/'fine/arrays.npz') as full_reference:
            delta = differences(full_reference, candidate)
        assert measured['checkpoint_count'] == full_plan['checkpoint_count']
        assert measured['ode_solves']['recompute_h'] == full_plan['h_recompute_intervals']
        save_json(args.output/'full_comparison.json', dict(eager_k40_s=baseline['wall_s'],
            ppt_s=measured['timing']['total_s'], max_abs=delta, converged=measured['converged']))


if __name__ == '__main__':
    main()
