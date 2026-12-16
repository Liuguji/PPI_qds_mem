"""Repeated H pairs at the same reverse boundary. The whole call is deliberately untimed."""
from pathlib import Path
import hashlib
import textwrap
import single

source = single.install()
start = source.index('                t0 = time.perf_counter()')
end = source.index('                seed = results[-1].seed', start)
block = source[start:end]
probe = '''                repeats = []
                original_parallel = parallel
                order = [parallel]
                if len(tasks)==2:
                    assert parallel and ctx.stream is not None
                    order = [True,False]+[False,True,True,False]*3+[True]
                for iteration,parallel in enumerate(order):
                    if len(tasks)==2:
                        ctx.stream.synchronize()
                        side.synchronize()
''' + textwrap.indent(block,'    ') + '''                    if len(tasks)==2:
                        ctx.stream.synchronize()
                        side.synchronize()
                        span = time.perf_counter()-t0
                        assert discarded==0 and [r.nfe for r in results]==[235,235]
                        repeats.append(dict(parallel=parallel,wall_ms=span*1000,
                                            warmup=iteration<2, used=iteration==len(order)-1))
                        print("INNER",iteration,parallel,round(span*1000,3),flush=True)
                    if iteration!=len(order)-1:
                        del results, primary
                parallel=original_parallel
'''
source = source[:start]+probe+source[end:]
source = source.replace('row = dict(indices=indices,','row = dict(probes=repeats, indices=indices,')
if __name__=='__main__':
    exec(compile(source,'paired_probe','exec'),dict(
        __file__=str(Path(__file__).resolve()), __name__='__main__',
        pair_sha256=hashlib.sha256(Path(single.pair.__file__).read_bytes()).hexdigest()))
