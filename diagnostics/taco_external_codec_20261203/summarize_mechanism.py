"""Summarize the pre-specified, same-GPU forbidden-zero experiment from raw records."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def audit(results):
    directory = results/'mechanism'
    reference = read(directory/'dense.reverse.json')
    projection = read(directory/'projection.json')
    original_codec = read(results/'random16/zfp8.codec.json')
    assert projection['wire_sha256'] == original_codec['stream_sha256']
    assert projection['stream_bytes'] == original_codec['wire_bytes']
    assert projection['total_orig_nonzero'] == 0
    assert all(f['input_nonzeros']==0 and f['changed_outside_mask']==0 for f in projection['frames'])
    reference0 = read(results/'random16/dense.reverse.json')
    assert reference['source_sha256']==reference0['source_sha256']
    assert reference['frozen_config']==reference0['frozen_config']
    rows = {}
    for name in ['native','projected']:
        x = read(directory/f'{name}.reverse.json')
        if x.get('status')=='failed':
            log_text = (directory/f'{name}.log').read_text()
            assert 'AssertionError: underflow in dt' in log_text
            rows[name] = dict(finite=False,passed=False,cause=x['cause'],density_err=None,imbalance_err=None)
        else:
            assert x['gpu'] == reference['gpu'] and x['source_sha256']==reference['source_sha256']
            assert x['frozen_config'] == reference['frozen_config'] and x['steps'] == reference['steps']
            d = max(abs(v-w) for v,w in zip(x['density'],reference['density']))
            i = abs(x['imbalance']-reference['imbalance'])
            rows[name] = dict(finite=True,passed=d<=1e-6 and i<=1e-6,density_err=d,imbalance_err=i,
                              wall_s=x['wall_s'],nfe=x['nfe'])
    return dict(card=reference['gpu'],base_steps=reference['steps'],reference_nfe=reference['nfe'],
                reference_imbalance=reference['imbalance'],old_card_reference_density_maxdiff=
                    max(abs(v-w) for v,w in zip(reference['density'],reference0['density'])),
                stream_sha256=projection['wire_sha256'],stream_bytes=projection['stream_bytes'],
                mask_payload_bytes=projection['mask_payload_bytes'],fixed_mask_positions_per_frame=projection['entries_per_frame'],
                original_nonzeros_on_mask=0,changed_outside_mask=0,decoded_nonzeros_on_mask=projection['total_decoded_nonzero'],
                interventions=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(audit(args.results),indent=2)+'\n')
