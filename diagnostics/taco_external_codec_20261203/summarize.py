"""Audit all externally encoded streams, compare complete physical replays, write a ledger."""
import argparse
import json
import math
from pathlib import Path

GATE = 1e-6
METHODS = ['dense', 'sliced', 'zlib', 'zfp8', 'zfp6']


def read(path):
    return json.loads(path.read_text())


def audit(path):
    baseline = read(path/'dense.reverse.json')
    dense = read(path/'dense.codec.json')
    base_frames = dense['frames']
    grid_steps = [r['step'] for r in base_frames]
    assert grid_steps[0] == 0 and grid_steps[-1] == baseline['steps']
    rows = []
    replayed_methods = list(METHODS)
    if (path/'zfp64_8.reverse.json').exists():
        replayed_methods.append('zfp64_8')
    for method in replayed_methods:
        codec = read(path/f'{method}.codec.json')
        output = read(path/f'{method}.reverse.json')
        failed = output.get('status') == 'failed'
        if failed:
            assert method.startswith('zfp') and not output['finite_terminal']
            log_name = Path(output['log']).name
            log_path = path/log_name
            if not log_path.exists():  # Remote flat runner logs are one level above the model.
                log_path = path.parent/log_name
            assert 'AssertionError: underflow in dt' in log_path.read_text()
            density_err = imbalance_err = None
        else:
            assert output['frozen_config'] == baseline['frozen_config']
            assert output['source_sha256'] == baseline['source_sha256']
            assert output['steps'] == baseline['steps'] and output['gpu'] == baseline['gpu']
            assert len(output['density']) == len(baseline['density']) == dense['n']
            density_err = max(abs(a-b) for a,b in zip(output['density'], baseline['density']))
            imbalance_err = abs(output['imbalance']-baseline['imbalance'])
            assert math.isfinite(density_err) and math.isfinite(imbalance_err)
        assert codec['base_manifest_sha256'] == dense['base_manifest_sha256']
        assert codec['source_anchors_sha256'] == dense['source_anchors_sha256']
        assert [r['step'] for r in codec['frames']] == grid_steps
        assert codec['h2_total'] + codec['h4_stream_total'] + codec['common_framing_bytes'] == codec['wire_bytes']
        if method in ('dense','zlib'):
            assert codec['decoded_anchors_sha256'] == codec['source_anchors_sha256']
        rows.append(dict(method=method, stream=codec['wire_bytes'], payload=codec['wire_bytes']-codec['common_framing_bytes'],
                         bytes_per_dense_wire=codec['wire_bytes']/dense['wire_bytes'],
                         ratio=dense['wire_bytes']/codec['wire_bytes'],
                         h4_max_abs=max(r['h4_max_abs'] for r in codec['frames']),
                         h4_max_rel_fro=max(r['h4_rel_fro'] for r in codec['frames']),
                         h4_scaled_max=max(r['h4_scaled_max'] for r in codec['frames']),
                         density_err=density_err, imbalance_err=imbalance_err, gate=GATE,
                         passed=not failed and density_err<=GATE and imbalance_err<=GATE, failure=output.get('cause'),
                         kinds=codec['kind_counts'], times_s=codec['timings_s'], replay_wall_s=output.get('wall_s')))
    split = {}
    sliced = read(path/'sliced.codec.json')['frames']
    for name, select in [('at_most_20pct', lambda f: f['effective_density'] <= .2),
                         ('above_20pct', lambda f: f['effective_density'] > .2)]:
        eligible = [j for j, f in enumerate(sliced) if select(f)]
        split[name] = {'count':len(eligible), 'streams':{}}
        for method in METHODS + ['zfprev', 'zfp64_8']:
            frames = read(path/f'{method}.codec.json')['frames']
            split[name]['streams'][method] = dict(
                wire_bytes=sum(frames[j]['wire_bytes'] for j in eligible),
                sliced_strictly_smaller=sum(sliced[j]['wire_bytes'] < frames[j]['wire_bytes'] for j in eligible))
    reversible = read(path/'zfprev.codec.json')
    assert reversible['source_anchors_sha256'] == reversible['decoded_anchors_sha256'] == dense['source_anchors_sha256']
    assert reversible['base_manifest_sha256'] == dense['base_manifest_sha256']
    assert [r['step'] for r in reversible['frames']] == grid_steps
    assert max(r['h4_max_abs'] for r in reversible['frames']) == 0
    assert reversible['h2_total'] + reversible['h4_stream_total'] + reversible['common_framing_bytes'] == reversible['wire_bytes']
    reversible_report = dict(stream=reversible['wire_bytes'],
        ratio=dense['wire_bytes']/reversible['wire_bytes'], hash_matches=True,
        codec_times=reversible['timings_s'], independently_replayed=False)
    wide = read(path/'zfp64_8.codec.json')
    assert wide['source_anchors_sha256'] == dense['source_anchors_sha256']
    assert wide['base_manifest_sha256'] == dense['base_manifest_sha256']
    wide_report = dict(stream=wide['wire_bytes'], h4_max=max(f['h4_max_abs'] for f in wide['frames']),
                       scaled_max=max(f['h4_scaled_max'] for f in wide['frames']),
                       pointwise_pass_frames=sum(f['h4_scaled_max'] <= 1 for f in wide['frames']),
                       codec_times=wide['timings_s'], independently_replayed='zfp64_8' in replayed_methods)
    best = min((r for r in rows if r['passed']),key=lambda r:r['stream'])
    return dict(model=read(path/'prepare.json'), n=dense['n'], anchors=len(base_frames), same_card=baseline['gpu'],
                density_range=[min(x['effective_density'] for x in base_frames),max(x['effective_density'] for x in base_frames)],
                high_density_frames=sum(x['effective_density'] >= .5 for x in base_frames),
                h2_total=dense['h2_total'], header_total=dense['common_framing_bytes'], by_effective_density=split,
                h2_offdiag=baseline['h2_offdiag'], h4_offdiag=baseline['h4_offdiag'],
                winner_among_replayed_passing=best['method'],rows=rows, zfp_reversible_bitwise_only=reversible_report, zfp_fp64_workspace=wide_report)


if __name__ =='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=[audit(args.results/d) for d in ['random16','linear16']]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for data in result:
        print(data['model']['model'],data['anchors'],data['density_range'],data['high_density_frames'])
        for r in data['rows']:
            print(f"{r['method']:7s} {r['stream']:10d} {r['ratio']:6.3f} {r['h4_max_abs']:.3e} "
                  f"{r['density_err']} {r['imbalance_err']} {r['passed']} {r['replay_wall_s']}")
