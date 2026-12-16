"""Re-decode the identical ZFP8 stream and enforce ONLY the fixed forbidden zeros."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from encode import FRAME, KINDS, decode
from flow_imb_optimized.checkpoint_compression import Checkpoint
from flow_imb_optimized.forward_snapshot import ForwardSnapshot, save_forward_snapshot

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('model',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
torch.set_num_threads(1)
base=ForwardSnapshot(args.model/'base')
unrepaired=ForwardSnapshot(args.model/'zfp8.snapshot')
n=base.n
i,j,k,l=np.ogrid[:n,:n,:n,:n]
fixed=(i==k)|(j==l)
direct_exchange=((i==j)&(k==l))|((i==l)&(j==k))
recorded=[]
repaired=[]
fhash=hashlib.sha256()
expected_wire=json.loads((args.model/'zfp8.codec.json').read_text())['stream_sha256']
with (args.model/'zfp8.bin').open('rb') as stream:
    for src,orig in zip(base.load_checkpoints(),unrepaired.load_checkpoints(),strict=True):
        header=stream.read(FRAME.size)
        step,n2,tag,length=FRAME.unpack(header)
        payload=stream.read(length)
        assert (step,n2,KINDS[tag],len(payload))==(src.step,n,'zfp',length)
        fhash.update(header)
        fhash.update(payload)
        h2,h4=decode(payload,n,step,'zfp',False,Counter())
        orig_h2,orig_h4=orig.tensors
        orig_src=src.tensors[1].numpy()
        assert orig.step==step
        assert h2.numpy().tobytes()==orig_h2.numpy().tobytes()==src.tensors[0].numpy().tobytes()
        assert h4.numpy().tobytes()==orig_h4.numpy().tobytes()
        # This must pass for the full fixed physical mask at every step. No per-entry oracle.
        assert np.count_nonzero(orig_src[fixed])==0, f'nonzero physical input at step {step}'
        before=h4.numpy()
        after=before.copy()
        after[fixed]=np.float32(0.)
        assert after[~fixed].tobytes()==before[~fixed].tobytes()
        assert after[direct_exchange&~fixed].tobytes()==before[direct_exchange&~fixed].tobytes()
        assert np.count_nonzero(after[fixed])==0
        recorded.append(dict(step=step,positions=int(np.count_nonzero(fixed)),
            input_nonzeros=int(np.count_nonzero(orig_src[fixed])),
            decoded_nonzeros=int(np.count_nonzero(before[fixed])),
            max_abs_decoded_on_mask=float(np.abs(before[fixed]).max()),
            changed_outside_mask=0,projected_overlap_nonzeros=int(np.count_nonzero(before[fixed&direct_exchange]))))
        repaired.append(Checkpoint(step,n,'dense',(h2,torch.from_numpy(after))))
    assert stream.read(1)==b''
assert fhash.hexdigest()==expected_wire
states=base.load_states([torch.device('cpu')],base.ranges)
args.output.mkdir(exist_ok=True)
save_forward_snapshot(args.output/'projected.snapshot',n=n,grid=base.grid,states=states,
                      ranges=base.ranges,checkpoints=repaired,metadata=base.metadata)
report=dict(mask='i==k or j==l',shape=[n]*4,wire_sha256=fhash.hexdigest(),
            stream_bytes=(args.model/'zfp8.bin').stat().st_size,mask_payload_bytes=0,
            decoder_convention='fixed in advance for this spinless-fermion workload; no per-frame flags',
            n_anchors=len(recorded),entries_per_frame=int(fixed.sum()),
            intersection_with_direct_exchange_per_frame=int((fixed&direct_exchange).sum()),
            total_orig_nonzero=sum(r['input_nonzeros'] for r in recorded),
            total_decoded_nonzero=sum(r['decoded_nonzeros'] for r in recorded),
            max_on_mask=max(r['max_abs_decoded_on_mask'] for r in recorded),frames=recorded)
(args.output/'projection.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['n_anchors'],report['total_orig_nonzero'],report['total_decoded_nonzero'],flush=True)
