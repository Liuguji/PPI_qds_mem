"""Score frozen predictions without changing fitted parameters."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import median

from forecast import phases,rank_budget


def actual_metrics(row):
    res=phases(row)
    res.update(wall=row['wall_s'],archive_bytes=row['checkpoint_cpu_bytes'],
               host_working_set=row['checkpoint_cpu_bytes']+row['pinned_staging_bytes'],
               gpu_peak_allocated=row.get('gpu_peak_allocated',row.get('peak_allocated_bytes')))
    return res


def compare_size(rows, prediction, protocols):
    tags=list(rows)
    actual={tag:actual_metrics(row) for tag,row in rows.items()}
    est={tag:prediction[tag] for tag in tags}
    metrics=('wall','forward','reverse','archive_bytes','host_working_set','gpu_peak_allocated')
    errors={tag:{key:100*(est[tag][key]/actual[tag][key]-1) for key in metrics} for tag in tags}
    pair_rows=[]
    for a,b in combinations(tags,2):
        pairs=[(r[a]['wall'],r[b]['wall']) for r in (est,actual)]
        bt=[abs(x-y)/min(x,y)<=.02 for x,y in pairs]
        pair_rows.append(dict(tags=[a,b],predicted_tie=bt[0],measured_tie=bt[1],
                              strict_correct=(pairs[0][0]<pairs[0][1])==(pairs[1][0]<pairs[1][1])))
    budgets={}
    for profile in protocols['budget_profiles']:
        x=rank_budget(est,profile)
        y=rank_budget(actual,profile)
        chosen=x[0] if x else None
        regret=100*(actual[chosen]['wall']/actual[y[0]]['wall']-1) if chosen and chosen in y else None
        budgets[profile['name']]=dict(forecasted_feasible=x,measured_feasible=y,regret_pct=regret)
    return dict(predicted=est,measured=actual,errors_pct=errors,
        median_abs_wall_error_pct=median(abs(e['wall']) for e in errors.values()),
        max_abs_wall_error_pct=max(abs(e['wall']) for e in errors.values()),
        pair_rows=pair_rows,budget_selection=budgets)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('--archives',type=Path)
    args=cli.parse_args()
    root=args.root
    frozen=(root/'prediction.json').read_bytes()
    prediction=json.loads(frozen)
    protocol=json.loads(Path(__file__).with_name('protocol.json').read_text())
    committed= json.loads((root/'holdout/prediction_commit.json').read_text())
    assert hashlib.sha256(frozen).hexdigest()==committed['frozen_prediction_sha256']
    if args.archives:
        owner=args.archives/'diagnostics'
        files={'k1_group40':owner/'dense_host_blocks_20261203/full_blocks/result.json',
        'k2_batch8':owner/'parallel_h_replay_20261203/lab/full8_gpu3/result.json',
        'k40_auto':owner/'dense_host_blocks_20261203/full_baseline/result.json',
        'k40_dense':owner/'host_h_archive_20261203/stride/dense_k40/result.json'}
        rows={tag:json.loads(p.read_text()) for tag,p in files.items()}
        scores=compare_size(rows,prediction['predictions']['6177'],protocol)
        scores['historical_files']={tag:str(path.relative_to(args.archives)) for tag,path in files.items()}
        target=root/'historical_full_scores.json'
    else:
        import numpy as np
        n=protocol['prospective_intervals']
        gate=protocol['accuracy_gates']
        tags=protocol['candidates']
        results=root/'holdout'/str(n)
        rows={tag:json.loads((results/tag/'result.json').read_text()) for tag in tags}
        scores=compare_size(rows,prediction['predictions'][str(n)],protocol)
        scores['utilization']={tag:json.loads((results/tag/'utilization.json').read_text()) for tag in tags}
        metrics={}
        with np.load(results/'k1_group40/arrays.npz') as ref:
            for tag in tags:
                with np.load(results/tag/'arrays.npz') as cur:
                    delta={key:float(np.abs(ref[key].astype('float64')-cur[key]).max()) for key in gate}
                    assert all(delta[k]<=gate[k] for k in gate)
                    metrics[tag]=delta
                assert rows[tag]['nfe']['forward_joint']==rows['k1_group40']['nfe']['forward_joint']
                assert rows[tag]['nfe']['backward_joint']==rows['k1_group40']['nfe']['backward_joint']
        scores['numeric_max_abs_vs_k1']=metrics
        target=root/'prospective_scores.json'
    target.write_text(json.dumps(scores,indent=2)+'\n')
    print(target,scores['median_abs_wall_error_pct'],scores['budget_selection'],flush=True)


if __name__=='__main__':
    main()
