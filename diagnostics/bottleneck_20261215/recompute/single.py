"""Single-device counterpart. Keep O and H serialized, then vary only H reconstruction."""
from pathlib import Path
import sys

import run as pair

# Same controller, graph flags and per-segment H code as the four-card test.
# Make the eager serial boundary explicit at each GROUP, not between its two H lanes.
def install():
    src=Path(pair.__file__).read_text()
    def change(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    change('if cards != 4:', 'if cards != 1:')
    change('requires four GPUs','requires one GPU')
    change('reverse_eta_broadcast and overlap_h and prefetch',
           'reverse_eta_broadcast and not overlap_h and len(reverse_devices)==1 and prefetch')
    change('ctx = _pair_context(torch=torch,', '''def wait_prior(pos):
                    with h_compute_condition:
                        while h_compute_progress['submitted'] < pos - 1 and not stop.is_set():
                            h_compute_condition.wait(timeout=0.1)
                        if stop.is_set():
                            raise RuntimeError("Cancelled prior to H reconstruction")
                ctx = _pair_context(wait_prior=wait_prior, torch=torch,''')
    change('                tasks = []','''                ctx.wait_prior(indices[0])
                tasks = []''')
    change('                    future = pool.submit(lane,',
           '''                    side.wait_stream(ctx.stream)
                    future = pool.submit(lane,''')
    change('sha256=hashlib.sha256(here.read_bytes()).hexdigest()',
           'sha256=hashlib.sha256(here.read_bytes()).hexdigest(), paired_sha256=pair_sha256')
    return src


if __name__=='__main__':
    import hashlib
    source=install()
    exec(compile(source,pair.__file__,'exec'),dict(
        __file__=str(Path(__file__).resolve()), __name__='__main__',
        pair_sha256=hashlib.sha256(Path(pair.__file__).read_bytes()).hexdigest()))
