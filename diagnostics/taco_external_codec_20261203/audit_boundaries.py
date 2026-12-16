"""Independently verify immutable state/grid, raw H2 on disk, and all stream hashes."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def audit(model):
    base = json.loads((model/'base'/'manifest.json').read_text())
    immutable_arrays = [key for key in base['arrays'] if not key.startswith('checkpoint_')]
    h2_arrays = [frame['arrays'][0] for frame in base['checkpoints']]
    results = {}
    arrays = immutable_arrays + h2_arrays
    for method in ['dense','sliced','zfp8','zfp6','zlib','zfprev','zfp64_8']:
        actual = digest(model/f'{method}.bin')
        codec = json.loads((model/f'{method}.codec.json').read_text())
        assert actual == codec['stream_sha256']
        dest = model/(f'{method}.snapshot' if method not in ['dense','zfprev'] else 'base')
        m = json.loads((dest/'manifest.json').read_text())
        assert m['metadata'] == base['metadata'] and m['batches'] == base['batches']
        assert [r['step'] for r in m['checkpoints']] == [r['step'] for r in base['checkpoints']]
        checked = arrays if method != 'zlib' else list(base['arrays'])
        for key in checked:
            r = m['arrays'][key]
            assert digest(dest/r['file']) == r['sha256'] == base['arrays'][key]['sha256']
        results[method] = dict(actual_wire_sha256=actual, checked_grid_and_boundary_arrays=len(immutable_arrays),
                               checked_h2_arrays=len(h2_arrays), checked_total_arrays=len(checked),
                               independently_persisted_derived_boundary=method not in ['dense','zfprev'])
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    result = {x:audit(args.root/x) for x in ['random16','linear16']}
    args.output.write_text(json.dumps(result, indent=2)+'\n')
