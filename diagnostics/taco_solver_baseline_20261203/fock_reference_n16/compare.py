"""Compare saved raw production observables with the number-sector reference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('reference',type=Path)
parser.add_argument('runs',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
ref=json.loads(args.reference.read_text())
d=ref['runs']['16']
truth=d['schedules'][d['reported_schedule_index']]['observables']
n=d['n']
density=np.array(truth['density'])
weights=(1-2*(np.arange(n)%2))*2/n
assert abs(truth['imbalance']-density@weights)<1e-13
results={}
raw_d={}
raw_i={}
for case in ('standard1','standard2','optimized1','optimized2'):
    path=args.runs/case
    cfg=json.loads((path/'config.json').read_text())
    recorded=json.loads((path/'result.json').read_text())
    assert cfg['n']==n and cfg['hamiltonian']==ref['parameters'] and cfg['settings']['t_val']==10.
    assert all(cfg['sources'][k]==v for k,v in ref['production_sources'].items())
    arrays=np.load(path/'arrays.npz')
    x=np.asarray(arrays['Density'],np.float64).ravel()
    ids=arrays['operator_site_ids'].ravel().tolist()
    # pipeline.py places rows into global site order by index_copy_ before emitting Density.
    assert sorted(ids)==list(range(n)) and x.size==n
    i=float(arrays['Imbalance'].item())
    assert abs(i-recorded['imbalance'])<1e-12 and abs(i-x@weights)<2e-7
    delta=x-density
    errors=np.abs(delta)
    worst=int(np.argmax(errors))
    results[case]=dict(max_abs_density=float(errors[worst]),max_error_site_zero_based=worst,
        rms_density=float(np.sqrt(np.mean(delta**2))),mean_abs_density=float(errors.mean()),
        particle_sum=float(x.sum()),particle_sum_error=float(abs(x.sum()-d['particles'])),
        imbalance=i,signed_imbalance_error=i-truth['imbalance'],
        abs_imbalance_error=abs(i-truth['imbalance']),site_density=x.tolist(),
        site_signed_density_error=delta.tolist(),physical_time=cfg['settings']['t_val'],
        flow_endpoint=recorded['flow_time_reached'],h2_cutoff=cfg['settings']['cutoff'],
        saved_npz_sha256=hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest())
    raw_d[case]=x
    raw_i[case]=i
for method in ['standard','optimized']:
    assert np.array_equal(raw_d[method+'1'],raw_d[method+'2'])
    assert raw_i[method+'1']==raw_i[method+'2']
cross=abs(raw_d['standard1']-raw_d['optimized1'])
cross_site=int(np.argmax(cross))
out=dict(reference_observables=truth,reference_n=n,reference_particles=d['particles'],
         reference_sector_dimension=d['sector_dimension'],comparison=results,
         site_of_largest_path_difference=cross_site,max_abs_density_standard_vs_optimized=float(cross[cross_site]),
         abs_imbalance_standard_vs_optimized=abs(raw_i['standard1']-raw_i['optimized1']),
         standard_closer_site_count=int(np.count_nonzero(
             abs(raw_d['standard1']-density)<abs(raw_d['optimized1']-density))),
         optimized_closer_site_count=int(np.count_nonzero(
             abs(raw_d['standard1']-density)>abs(raw_d['optimized1']-density))))
args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
