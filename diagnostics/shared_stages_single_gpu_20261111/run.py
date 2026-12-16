"""Single GPU gates for H-stage generation and O-only replay."""
import argparse,gc,hashlib,json,os,statistics,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.extend([str(ROOT), str(ROOT / 'diagnostics/single_gpu_followup_20261110')])
import torch
import run_candidate as harness
from flow_imb_optimized.torch_flow import _ex_helper_torch,_no_helper_torch
import prototype as P


def dump(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def validate_case(n,b,seed,delta=.001,first=.001):
    state=harness.make_state(torch,n,b,'backward',seed)
    ex,no=_ex_helper_torch(n,'cuda'),_no_helper_torch(n,'cuda')
    saved=[v.clone() for v in state]
    joint=P.Recorder();end,md,nfe=P.solve(state,ex,no,delta=delta,first_step=first,recorder=joint)
    replay,ncalls=P.replay(state[2:],joint,no)
    row={'n':n,'batch':b,'seed':seed,'delta':delta,'first_step':first,
         'captured_replay':P.difference(end[2:],replay), 'joint':joint.summary(),
         'joint_nfe':nfe,'logical_o_calls':ncalls}
    del replay
    hp=P.Recorder();h,hm,hnfe=P.solve(state,ex,no,delta=delta,first_step=first,recorder=hp,h_only=True)
    row['plan_comparison']=P.compare_plans(joint,hp)
    row['h_endpoint']=P.difference(end[:2],h)
    row['next_dt_equal']=torch.equal(md['last_dt'],hm['last_dt'])
    row['h_only']=hp.summary()
    candidate,logical=P.replay(state[2:],hp,no)
    row['independent_h_replay']=P.difference(end[2:],candidate)
    row['input_unchanged']=P.difference(state,saved)['bitwise']
    row['passed']=all([row['captured_replay']['bitwise'],row['h_endpoint']['bitwise'],
        row['independent_h_replay']['bitwise'],row['input_unchanged'],row['next_dt_equal'],
        *row['plan_comparison'].values()])
    if delta>.1:row['rejection_exercised']=joint.summary()['rejected']>0
    return row


def timing(fn):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(True),torch.cuda.Event(True)
    st=time.perf_counter();a.record();value=fn();b.record();b.synchronize()
    return value,{'wall_ms':(time.perf_counter()-st)*1000,'event_ms':a.elapsed_time(b),
                  'peak_allocated':torch.cuda.max_memory_allocated()}


def benchmark(n,b):
    state=harness.make_state(torch,n,b,'backward',934)
    ex,no=_ex_helper_torch(n,'cuda'),_no_helper_torch(n,'cuda')
    data={'n':n,'batch':b,'samples':{k:[] for k in ['joint','h_plan','o_replay','split']}}
    # All state/eta allocations below are charged. No inter-GPU transfer is
    # simulated; split is an implementation measurement on this one GPU.
    for rep in range(10):
        order=['joint','split'] if rep%2==0 else ['split','joint']
        for arm in order:
            if arm=='joint':
                value,t=timing(lambda:P.solve(state,ex,no));del value
                if rep>=2:data['samples']['joint'].append(t)
            else:
                plan=P.Recorder(detailed=False)
                start=time.perf_counter()
                h,ht=timing(lambda:P.solve(state,ex,no,recorder=plan,h_only=True))
                o,ot=timing(lambda:P.replay(state[2:],plan,no))
                wall=(time.perf_counter()-start)*1000
                if rep>=2:
                    data['samples']['h_plan'].append(ht);data['samples']['o_replay'].append(ot)
                    data['samples']['split'].append({'wall_ms':wall,'event_ms':ht['event_ms']+ot['event_ms'],
                        'peak_allocated':max(ht['peak_allocated'],ot['peak_allocated']),
                        'plan':plan.summary()})
                del h,o,plan
        gc.collect()
    data['median']={name:{key:statistics.median(x[key] for x in values)
                         for key in ['wall_ms','event_ms','peak_allocated']}
                    for name,values in data['samples'].items()}
    return data


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['smoke','validate','benchmark'],default='smoke')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    result={'mode':args.mode,'status':'running','rows':[]}
    try:
        if args.mode=='smoke':cases=[(8,3,934,.001,.001),(36,17,934,.001,.001),(49,12,934,.001,.001)]
        elif args.mode=='validate':
            cases=[(n,b,s,.001,.001) for n,b in [(30,8),(36,17),(49,12),(49,13)] for s in [11,23,934]]
            cases += [(36,3,934,.5,.5),(36,3,934,.01,.002),(49,12,934,.001,None)]
        else:cases=[]
        for case in cases:
            row=validate_case(*case);result['rows'].append(row);dump(args.output,result)
            print(json.dumps(row),flush=True);gc.collect();torch.cuda.empty_cache()
        if args.mode=='benchmark':
            for b in [12,13]:
                result['rows'].append(benchmark(49,b));dump(args.output,result)
                gc.collect();torch.cuda.empty_cache()
        result['status']='completed'
        result['all_passed']=all(r.get('passed',True) for r in result['rows'])
        dump(args.output,result)
    except Exception:
        result.update(status='failed',traceback=traceback.format_exc());dump(args.output,result);raise


if __name__=='__main__':main()
