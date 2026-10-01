"""Measure steady reverse-stage compute-stream gaps without a CPU baseline."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
flow = importlib.import_module('core.diag_routines.spinless_fermion copy')


def run_case(n, gpu_ids, slots, adaptive=True, grid_size=13):
    model = dict(dim=2, dis_type='linear', d=1.0, J=1.0,
                 delta=0.1, x=0.0, seed=42)
    grid = np.r_[0.0, np.logspace(-3, np.log10(0.05), grid_size - 1)]
    started = time.perf_counter()
    result = flow.flow_imb_memory_pipeline(
        n, model, grid, len(grid), 1e-12, t_val=0.3,
        gpu_ids=gpu_ids, ckpt_step=2, checkpoint_compression='auto',
        segment_slots=slots, max_segment_slots=max(slots, 4),
        adaptive_scheduling=adaptive, adaptive_window=2,
        diagnostics=False, return_operators=False,
    )
    rows = result['reverse_segment_records']
    steady = rows[1:-1]
    h_rank = result['reverse_h_recompute_gpu_rank']
    r_work = sum(row['h_gpu_cycle_s'] for row in steady)
    r_gap = sum(row['r_between_segments_gpu_s'] for row in steady)
    remote = []
    for rank, gpu_id in enumerate(result['reverse_operator_gpu_ids']):
        if rank == h_rank:
            continue
        work = sum(row['consumer_gpu_compute_s'][rank] for row in steady)
        between = sum(row['consumer_gpu_between_segments_gpu_s'][rank]
                      for row in steady)
        data_wait = sum(row['consumer_gpu_data_wait_s'][rank] for row in steady)
        remote.append(dict(gpu_id=gpu_id, operator_work_s=work,
                           between_segments_s=between, data_wait_s=data_wait,
                           gap_fraction=(between + data_wait) /
                           max(work + between + data_wait, 1e-12)))
    return dict(
        n=n, gpu_ids=list(gpu_ids), slots_requested=slots,
        grid_size=grid_size, converged=result['converged'],
        flow_time_reached=result['flow_time_reached'],
        adaptive_scheduling=adaptive,
        wall_s=time.perf_counter() - started,
        reverse_wall_s=result['timing']['backward_pipeline_s'],
        d2d_gpu_s=result['timing']['d2d_copy_gpu_s'],
        h2d_gpu_s=result['timing']['h2d_copy_gpu_s'],
        segment_count=len(rows), steady_segment_count=len(steady),
        reverse_batch_sizes=result['reverse_batch_sizes'],
        rebalance_history=result['reverse_operator_rebalance_history'],
        r_gpu_id=result['reverse_h_recompute_gpu_id'],
        r_work_s=r_work, r_between_segments_s=r_gap,
        r_gap_fraction=r_gap / max(r_work + r_gap, 1e-12),
        r_post_h_gap_s=sum(row['r_post_h_gpu_gap_s'] for row in steady),
        r_checkpoint_host_wait_s=sum(row['checkpoint_prefetch_host_wait_s']
                                     for row in steady),
        r_checkpoint_not_ready_count=sum(
            row['checkpoint_ready_before_recompute'] is False for row in steady),
        r_credit_host_wait_s=sum(row['producer_credit_wait_s'] for row in steady),
        d2d_submit_host_s=sum(row['d2d_submit_wall_s'] for row in steady),
        remote=remote,
        slot_initial=result['segment_slots_initial'],
        slot_final=result['segment_slots'],
        slot_max=result['segment_slots_max'],
        slot_changes=result['telemetry']['segment_slot_changes'],
        rebalance_rendezvous=result['telemetry']['rebalance_rendezvous'],
        steady_rows=[dict(index=row['index'],
                          h_gpu_cycle_s=row['h_gpu_cycle_s'],
                          r_between_segments_gpu_s=row['r_between_segments_gpu_s'],
                          r_post_h_gpu_gap_s=row['r_post_h_gpu_gap_s'],
                          checkpoint_ready_before_recompute=row['checkpoint_ready_before_recompute'],
                          checkpoint_prefetch_host_wait_s=row['checkpoint_prefetch_host_wait_s'],
                          producer_credit_wait_s=row['producer_credit_wait_s'],
                          operator_batch_sizes=row['operator_batch_sizes'],
                          remote_between_s=row['consumer_gpu_between_segments_gpu_s'],
                          remote_data_wait_s=row['consumer_gpu_data_wait_s'])
                     for row in steady],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-index', type=int,
                        help='run one case from the built-in comparison set')
    parser.add_argument('--grid-size', type=int, default=13)
    args = parser.parse_args()
    if args.grid_size < 5:
        parser.error('grid-size must be at least five')
    torch.set_num_threads(1)
    if torch.cuda.device_count() < 4:
        parser.error('this probe requires four visible GPUs')
    cases = ((16, (0, 1), 2, True), (16, (0, 1, 2, 3), 2, True),
             (25, (0, 1), 2, True), (25, (0, 1, 2, 3), 2, True),
             (25, (0, 1, 2, 3), 3, True),
             (25, (0, 1), 2, False), (25, (0, 1, 2, 3), 2, False),
             (36, (0, 1, 2, 3), 2, True), (36, (0, 1, 2, 3), 3, True))
    if args.case_index is not None:
        if not 0 <= args.case_index < len(cases):
            parser.error(f'case-index must be between 0 and {len(cases) - 1}')
        cases = (cases[args.case_index],)
    report = []
    for n, ids, slots, adaptive in cases:
        print(f'RUN n={n}, GPUs={ids}, initial slots={slots}, adaptive={adaptive}', flush=True)
        item = run_case(n, ids, slots, adaptive, args.grid_size)
        report.append(item)
        print(json.dumps({key: item[key] for key in
                          ('wall_s', 'reverse_wall_s', 'r_between_segments_s', 'r_gap_fraction',
                           'r_credit_host_wait_s', 'remote', 'slot_changes')}), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(cases=report), indent=2) + '\n')
    print(f'WROTE {args.output}', flush=True)


if __name__ == '__main__':
    main()
