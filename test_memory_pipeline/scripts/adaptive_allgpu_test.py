"""Deterministic policy checks and optional real CUDA migration/recovery checks."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from core.memory_pipeline_scheduling import ReverseLoadBalancer


def observe(policy, segment, counts, speed=None, work=80):
    speed = speed or [1.] * len(counts)
    compute = [(1.+.9*n)*v*work/80 for n,v in zip(counts,speed)]
    policy.observe(segment=segment, counts=counts, compute_s=compute,
        nfe=[8*work]*len(counts), intervals=work,
        h_recompute_s=2.*work/80, h_nfe=8*work, h_intervals=work,
        decode_s=0., copy_s=.001*work/80, copy_bytes=1024*work)


def policy_checks():
    # Compare integer minimax against exhaustive enumeration, including limits
    # and a nonzero cost even on an empty GPU (the current code still solves H).
    for total in range(1, 8):
        fixed, slopes, caps = [3.,1.,1.5], [.8,1.2,.7], [3,4,5]
        old = [total,0,0]
        target = ReverseLoadBalancer._partition(total,fixed,slopes,caps,old)
        all_splits = [c for c in itertools.product(*(range(v+1) for v in caps)) if sum(c)==total]
        cost = lambda c: max(a+b*n for a,b,n in zip(fixed,slopes,c))
        assert abs(cost(target)-min(map(cost,all_splits))) < 1e-8
        assert sum(target)==total and all(a<=b for a,b in zip(target,caps))

    policy=ReverseLoadBalancer(4,0,operator_bytes=1000)
    counts=[7,10,9,10]
    changes=[]
    for segment in range(36):
        speed=[1.,4. if 6<=segment<18 else 1.,1.,1.]
        observe(policy,segment,counts,speed)
        record=policy.decide(boundary=segment,remaining=[(80,80)]*(36-segment-1),
                             completed=[segment]*4)
        if record and record['migration_requested']:
            apply=policy.decide(boundary=segment,remaining=[(80,80)]*(36-segment-1),
                                completed=[segment]*4,apply=True)
            assert apply['migration_requested']
            changes.append(dict(segment=segment+1,before=counts.copy(),after=apply['target_counts']))
            counts=apply['target_counts']
            policy.migrated(segment,.001)
    slow=[e for e in changes if 7<=e['segment']<=18]
    recovered=[e for e in changes if 19<=e['segment']<=22]
    assert slow and min(e['after'][1] for e in slow)<5, changes
    assert recovered and max(e['after'][1] for e in recovered)>=8, changes
    assert any(e['after'][2]>e['before'][2] or e['after'][3]>e['before'][3] for e in slow)

    # Same work per RHS, irregular segment lengths: no false drift/migration.
    balanced=ReverseLoadBalancer(3,0)
    for segment,work in enumerate([80,40,160,80,20,80]):
        observe(balanced,segment,[7,9,9],work=work)
        record=balanced.decide(boundary=segment,remaining=[(80,80)]*20,completed=[segment]*3)
        assert not record['migration_requested'], record

    # One outlier is ignored; repeated fast samples must allow recovery.
    spike=ReverseLoadBalancer(3,0)
    for segment in range(6):
        observe(spike,segment,[7,9,9],[1.,5. if segment==2 else 1.,1.])
        record=spike.decide(boundary=segment,remaining=[(80,80)]*20,completed=[segment]*3)
        assert not record['migration_requested'], record

    # Even an empty device is observed and can receive work again.
    empty=ReverseLoadBalancer(3,0)
    for segment in range(2):
        observe(empty,segment,[12,0,13])
    decision=empty.decide(boundary=1,remaining=[(80,80)]*20,completed=[1]*3)
    assert decision['migration_requested'] and decision['target_counts'][1]>0, decision
    queued=empty.decide(boundary=5,remaining=[(80,80)]*20,completed=[4,5,1])
    assert queued['migration_requested']
    assert queued['estimated_boundary_wait_s']>queued['estimated_drain_s']
    limited=empty.decide(boundary=1,remaining=[(80,80)]*20,completed=[1]*3,caps=[12,0,13])
    assert limited['target_counts'][1]==0

    # Refuse a move whose rebuild cost exceeds its bounded future savings.
    empty.migration_submit_s=1000.
    late=empty.decide(boundary=1,remaining=[(80,80)],completed=[1]*3)
    assert not late['migration_requested'] and late['reason']=='migration_will_not_pay_back'
    print('PASS policy: minimax, all-GPU slowdown/recovery, work normalization, spike, empty GPU, caps, payback',flush=True)
    return dict(passed=True,slowdown_and_recovery=changes)


def gpu_checks():
    from smoke_test import flow, make_hamiltonian, np, torch
    torch.set_num_threads(1)
    common=dict(n=9,hamiltonian=make_hamiltonian(9),
        dl_list=np.linspace(0,.08,81),cutoff=1e-12,t_val=.3,ckpt_step=2,
        gpu_ids=(0,1,2,3),rtol=2e-7,atol=2e-8,return_operators=True,
        checkpoint_compression='dense',segment_slots=2,max_segment_slots=4)
    reference=flow.flow_imb_memory_pipeline(**common,adaptive_scheduling=False)
    real_odeint=flow.torch_odeint
    calls={}
    # Impose a known fixed + marginal workload on all GPUs, with a temporary
    # speed reduction on NON-R GPU1. This avoids a tiny tensor/host-launch
    # dominated case where giving extra rows changes almost no computation.
    # There are 80 reverse intervals; slowdown occupies only the middle phase.
    # This is a scheduler fault-injection test, not a performance benchmark.
    def slow_then_recover(rhs,state,*args,**kwargs):
        name=threading.current_thread().name
        if len(state)==6 and (name=='memory-flow-recompute' or name.startswith('memory-flow-operator-')):
            rank=0 if name=='memory-flow-recompute' else int(name.rsplit('-',1)[1])
            calls[rank]=calls.get(rank,0)+1
            factor=6. if rank==1 and 17<=calls[rank]<=40 else 1.
            torch.cuda._sleep(int(150_000_000*(1.+.9*int(state[2].shape[0]))*factor))
        return real_odeint(rhs,state,*args,**kwargs)
    with patch.object(flow,'torch_odeint',slow_then_recover):
        result=flow.flow_imb_memory_pipeline(**common,adaptive_scheduling=True,check_backward_h=True)
    for key in ('backward2','backward4'):
        np.testing.assert_allclose(result['operators'][key],reference['operators'][key],rtol=5e-5,atol=3e-5)
    np.testing.assert_allclose(result['Density'],reference['Density'],rtol=5e-5,atol=3e-5)
    assert abs(result['Imbalance']-reference['Imbalance'])<3e-5
    rows=result['reverse_segment_records']
    assert len(rows)==40
    assert sorted(sum(result['reverse_batch_site_ids'],[]))==list(range(9))
    for row in rows:
        assert sum(row['operator_batch_sizes'])==9
        assert len(row['consumer_gpu_nfe'])==4 and min(row['consumer_gpu_nfe'])>0
    assert sum(row['recompute_nfe'] for row in rows)==result['nfe']['recompute_h']
    assert sum(sum(row['consumer_gpu_nfe']) for row in rows)==result['nfe']['backward_joint']
    moves=[v for v in result['reverse_operator_rebalance_history'] if v['moved']]
    debug=ROOT/'.scratch/reverse-adaptive-allgpu/cuda_observations.json'
    debug.parent.mkdir(parents=True,exist_ok=True)
    debug.write_text(json.dumps(dict(records=rows,history=result['reverse_operator_rebalance_history'],
        timing=result['timing'],rendezvous=result['telemetry']['rebalance_rendezvous']),indent=2)+'\n')
    reductions=[v for v in moves if v['target_counts'][1]<v['counts_before'][1] and v['segment']<23]
    additions=[v for v in moves if v['target_counts'][1]>v['counts_before'][1] and v['segment']>=21]
    assert reductions, [(v['segment'],v['counts_before'],v['target_counts']) for v in moves]
    assert additions, [(v['segment'],v['counts_before'],v['target_counts']) for v in moves]
    assert not [t.name for t in threading.enumerate() if t.name.startswith('memory-flow-')]
    print('PASS CUDA: remote slowdown AND recovery, numerical/site conservation, per-GPU RHS accounting',flush=True)
    return dict(passed=True,injected_delay=True,reference_timing=reference['timing'],
        timing=result['timing'],moves=moves,records=rows,
        rebalance_history=result['reverse_operator_rebalance_history'],
        rendezvous=result['telemetry']['rebalance_rendezvous'],
        density_max_error=float(np.max(np.abs(result['Density']-reference['Density']))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'test_memory_pipeline/results/adaptive_allgpu.json')
    args=parser.parse_args()
    report=dict(policy=policy_checks())
    if args.gpu:
        report['gpu']=gpu_checks()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
