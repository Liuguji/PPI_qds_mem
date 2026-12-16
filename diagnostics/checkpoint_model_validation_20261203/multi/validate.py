"""Prospectively validate a two-GPU checkpoint cost model on the original n25 grid."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch


CASES = {
    'dense1': (1, 'dense', 'gpu'),
    'dense2': (2, 'dense', 'gpu'),
    'auto40_gpu': (40, 'auto', 'gpu'),
    'auto40_cpu': (40, 'auto', 'cpu'),
}
TRAIN = (80, 160)
HOLDOUT = 400
FULL = 6177
FRAME = 4 * (25**2 + 25**4)
GPU_CAP = 36 * 2**30
PHYSICAL = ['Density', 'Imbalance', 'dl_list', 'Hint', 'H0_diag']


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def restore(path):
    return json.loads(path.read_text())


def usage():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


def sync_all():
    for rank in range(torch.cuda.device_count()):
        torch.cuda.synchronize(rank)


def benchmark(args, case, m, ident, ranks=2, *, shards=None, physical=None,
              multigpu_trial_graph=False):
    from flow_imb_optimized import pipeline

    k, fmt, placement = CASES[case]
    if shards is None:
        shards = [12, 13] if ranks == 2 else [25]
    if physical is None:
        physical = list(range(ranks))
    assert len(shards) == len(physical) == ranks and sum(shards) == 25
    assert len(set(physical)) == ranks
    cfg = restore(args.source / 'n25/config.json')
    settings = dict(cfg['settings'], gpu_ids=list(range(ranks)), ckpt_step=k,
        operator_counts=shards, max_segment_slots=2, segment_slots=2,
        checkpoint_prefetch_slots=2, checkpoint_prefetch_ahead=1, checkpoint_compression=fmt,
        compression_device=placement, multigpu_trial_graph=multigpu_trial_graph)
    sync_all()
    torch.cuda.empty_cache()
    for rank in range(ranks):
        torch.cuda.reset_peak_memory_stats(rank)
    util_path = args.output / (ident + '_load.csv')
    with util_path.open('w') as fh:
        monitor = subprocess.Popen(['nvidia-smi','-i',','.join(map(str,physical)),
            '--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw',
            '--format=csv,noheader,nounits','--loop-ms=500'], stdout=fh)
        cpu0, start = usage(), time.perf_counter()
        try:
            ret = pipeline.flow_imb_memory_pipeline(cfg['n'], cfg['model'], qmax=m+1, **settings)
            sync_all()
            wall, cpu = time.perf_counter()-start, usage()-cpu0
        finally:
            monitor.terminate()
            monitor.wait()
    util = [[] for _ in range(ranks)]
    for line in util_path.read_text().splitlines():
        fields = line.split(',')
        if len(fields) == 5:
            rank, gpu, mem, vram, power = map(float,fields)
            util[physical.index(int(rank))].append([gpu,mem,vram,power])
    assert all(util)
    row = {key:ret[key] for key in ('nfe','ode_solves','steps_evolved','converged','flow_time_reached',
        'timing','checkpoint_count','checkpoint_cpu_bytes','checkpoint_pinned_staging_bytes',
        'pinned_staging_bytes','transfers','static_schedule','forward_batch_sizes','forward_gpu_ids',
        'reverse_operator_gpu_ids','segment_trajectory_max_bytes')}
    records = ret['reverse_segment_records']
    row.update(case=case, intervals=m, ranks=ranks, physical_gpu_ids=physical,
        multigpu_trial_graph=multigpu_trial_graph, active_trial_graph_ranks=ret['joint_trial_graph_ranks'],
        wall_s=wall, cpu_process_s=cpu,
        cpu_cores_avg=cpu/wall, peak_allocated=[torch.cuda.max_memory_allocated(i) for i in range(ranks)],
        peak_reserved=[torch.cuda.max_memory_reserved(i) for i in range(ranks)],
        gpu_sample_means=np.asarray([np.mean(samples,axis=0) for samples in util]).tolist(),
        gpu_sample_count=[len(x) for x in util],
        consumer_compute_s=[sum(x['consumer_gpu_compute_s'][i] for x in records) for i in range(ranks)],
        exposed_h2d_s=sum(x['checkpoint_exposed_wait_gpu_s'] for x in records),
        compression_cpu_pending_peak_bytes=ret.get('compression_cpu_pending_peak_bytes'),
        compression_devices=sorted({x['device'] for x in ret['checkpoint_compression_records']}),
        host_archive_and_pinned=ret['checkpoint_cpu_bytes']+
            max(ret['pinned_staging_bytes'],ret['checkpoint_pinned_staging_bytes']),
        compressed_format=fmt, compression_placement=placement)
    assert ret['steps_evolved']==m and ret['checkpoint_count']==math.ceil(m/k)+1
    assert ret['ode_solves']['recompute_h']==m-math.ceil(m/k)
    assert ret['forward_batch_sizes']==settings['operator_counts']
    assert ret['forward_gpu_ids']==ret['reverse_operator_gpu_ids']==settings['gpu_ids']
    assert row['ode_solves']['forward_joint']==row['ode_solves']['backward_joint']==ranks*m
    if ranks > 1:
        assert ret['transfers']['d2d_bytes']>0
    out_arrays = {key:np.asarray(ret[key]) for key in PHYSICAL}
    assert all(np.isfinite(x).all() for x in out_arrays.values())
    np.savez_compressed(args.output/(ident+'.npz'), **out_arrays)
    dump(args.output/(ident+'.json'), row)
    print(ident, f'{wall:.4f}s, CPU cores {cpu/wall:.2f}', flush=True)
    return row


def warmup(args, ranks):
    from flow_imb_optimized import pipeline
    cfg=restore(args.source/'n25/config.json')
    opts=dict(cfg['settings'],gpu_ids=list(range(ranks)),operator_counts=[12,13] if ranks==2 else [25],
              ckpt_step=2,checkpoint_compression='dense',segment_slots=2,max_segment_slots=2,
              multigpu_trial_graph=False)
    pipeline.flow_imb_memory_pipeline(25,cfg['model'],qmax=8,**opts)
    sync_all()


def readtime(row,key):
    if key=='other':
        return row['wall_s']-row['timing']['forward_joint_s']-row['timing']['backward_pipeline_s']
    return row['timing'][key]


def frozen(args):
    # Identical candidate set and model for all cases. Fit each phase separately;
    # setup and scalar output construction share a length-independent residual.
    cal = {case:{m:[restore(args.output/f'cal_{m}_{rep}_{case}.json') for rep in (0,1)]
                 for m in TRAIN} for case in CASES}
    pred = {}
    for m in (HOLDOUT,FULL):
        pred[m] = {}
        for case,(k,fmt,_) in CASES.items():
            a,b=TRAIN
            values={}
            for key in ('forward_joint_s','backward_pipeline_s','other'):
                va=median(readtime(row,key) for row in cal[case][a])
                vb=median(readtime(row,key) for row in cal[case][b])
                values[key]= (vb+(m-b)*(vb-va)/(b-a)) if key!='other' else median([va,vb])
            pred[m][case]=dict(phases=values, wall_s=sum(values.values()),
                archive_upper_plus_pinned=(1+math.ceil(m/k)+2)*FRAME,
                gpu_peak_calibration=max(max(row['peak_allocated']) for spec in cal[case].values() for row in spec),
                archive_fit_bytes=(1+math.ceil(m/k))*median(
                    row['checkpoint_cpu_bytes']/row['checkpoint_count'] for row in cal[case][b]))
    budgets={HOLDOUT:[2**30,450*2**20,128*2**20],FULL:[12*2**30,5*2**30,512*2**20]}
    picks={m:{cap:min((case for case,v in pred[m].items() if
          v['archive_upper_plus_pinned']<=cap and v['gpu_peak_calibration']<=GPU_CAP),
          key=lambda case:pred[m][case]['wall_s']) for cap in ls} for m,ls in budgets.items()}
    saved=dict(calib_intervals=TRAIN,calib_reps=2,holdout=HOLDOUT,full=FULL,budgets=budgets,
        gpu_allocated_cap_per_card=GPU_CAP,plans=pred,picks=picks)
    out=args.output/'forecast.json'
    assert not out.exists()
    dump(out,saved)
    print('FROZEN',hashlib.sha256(out.read_bytes()).hexdigest(),saved['picks'],flush=True)
    return saved


def compare_arrays(ref,other):
    with np.load(ref) as a, np.load(other) as b:
        assert np.array_equal(a['dl_list'],b['dl_list'])
        delta={key:float(np.max(abs(a[key].astype('float64')-b[key]))) for key in PHYSICAL}
        assert all(v<1e-5 for v in delta.values()),delta
        return delta


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('stage',choices=['run','full','single'])
    args=parser.parse_args()
    sys.path.insert(0,str(args.source.resolve()))
    ranks=1 if args.stage=='single' else 2
    assert torch.cuda.device_count()==ranks
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(exist_ok=True,parents=True)
    warmup(args,ranks)
    if args.stage=='run':
        order=list(CASES)
        for seq,(m,rep) in enumerate([(80,0),(160,0),(160,1),(80,1)]):
            for case in (order if seq in (0,2) else order[::-1]):
                name=f'cal_{m}_{rep}_{case}'
                if not (args.output/(name+'.json')).exists():
                    benchmark(args,case,m,name)
        plan=frozen(args)
        rows={}
        for case in [order[i] for i in (2,0,3,1)]:
            rows[case]=benchmark(args,case,HOLDOUT,f'hold_{case}')
        accuracy={case:compare_arrays(args.output/'hold_dense1.npz',args.output/f'hold_{case}.npz') for case in order}
        report={'accuracy':accuracy,'results':{}}
        for case,row in rows.items():
            expected=plan['plans'][HOLDOUT][case]['wall_s']
            report['results'][case]=dict(predicted=expected, observed=row['wall_s'],
                relative_error=expected/row['wall_s']-1, total_bytes=row['host_archive_and_pinned'])
        report['best_measured']=min(rows,key=lambda k:rows[k]['wall_s'])
        report['rank_predicted']=sorted(rows,key=lambda k:plan['plans'][HOLDOUT][k]['wall_s'])
        report['rank_observed']=sorted(rows,key=lambda k:rows[k]['wall_s'])
        dump(args.output/'holdout_summary.json',report)
        print('HOLDOUT:',report,flush=True)
    elif args.stage=='full':
        p=restore(args.output/'forecast.json')
        case=p['picks'][str(FULL)][str(12*2**30)]
        benchmark(args,case,FULL,f'full_{case}')
    else:
        case=restore(args.output/'forecast.json')['picks'][str(HOLDOUT)][str(2**30)]
        benchmark(args,case,HOLDOUT,f'single_{case}',ranks=1)
        dump(args.output/'single_delta.json',compare_arrays(args.output/f'hold_{case}.npz',args.output/f'single_{case}.npz'))


if __name__=='__main__':
    main()
