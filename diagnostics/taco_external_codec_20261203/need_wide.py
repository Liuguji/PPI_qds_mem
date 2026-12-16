"""Print YES only when neither FP32 fixed-accuracy mode passed both terminal metrics."""
import json
import sys
from pathlib import Path

model = Path(sys.argv[1])
def read(name):
    return json.loads((model/f'{name}.reverse.json').read_text())
ref = read('dense')
passed = False
for name in ['zfp8','zfp6']:
    x=read(name)
    if x.get('status') == 'failed':
        continue
    d=max(abs(a-b) for a,b in zip(ref['density'],x['density'],strict=True))
    i=abs(ref['imbalance'] - x['imbalance'])
    passed |= d<=1e-6 and i<=1e-6
print('NO' if passed else 'YES')
