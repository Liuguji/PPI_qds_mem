"""Describe structural differences in restored tensors; no solver-failure attribution."""
import argparse
import json
from pathlib import Path
import numpy as np


def structural_checks(model, method):
    source=model/'base'
    target=model/f'{method}.snapshot'
    a=json.loads((source/'manifest.json').read_text())
    b=json.loads((target/'manifest.json').read_text())
    n=a['n']
    i,j,k,l=np.ogrid[:n,:n,:n,:n]
    masks=dict(direct_or_exchange=((i==j)&(k==l)) | ((i==l)&(j==k)), forbidden=((i==k)|(j==l)))
    sums={key:dict(test_entries=0,changed=0,zero_to_nonzero=0,max_abs=0.,frames_with_changes=0)
          for key in ['all',*masks]}
    all_mask=np.ones((n,)*4,dtype=bool)
    for r1,r2 in zip(a['checkpoints'],b['checkpoints'],strict=True):
        assert r1['step']==r2['step']
        orig=np.load(source/a['arrays'][r1['arrays'][1]]['file'])
        dec=np.load(target/b['arrays'][r2['arrays'][1]]['file'])
        for key,mask in dict(all=all_mask,**masks).items():
            x=orig[mask]; y=dec[mask]
            h=sums[key]
            changed=np.count_nonzero(x!=y)
            h['test_entries']+=x.size
            h['changed']+=int(changed)
            h['frames_with_changes']+=int(changed>0)
            h['zero_to_nonzero']+=int(np.count_nonzero((x==0)&(y!=0)))
            h['max_abs']=max(h['max_abs'],float(np.max(np.abs(x.astype(float)-y))))
    return sums


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result={m:{k:structural_checks(args.root/m,k) for k in ['sliced','zfp8','zfp6','zfp64_8','zlib']}
            for m in ['linear16','random16']}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
