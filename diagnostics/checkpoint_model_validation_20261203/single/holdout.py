"""Collect utilization outside the solver and run the untouched holdout order."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main(root):
    script=Path(__file__).resolve().parent
    plan=json.loads((script/'protocol.json').read_text())
    frozen=root/'prediction.json'
    before=hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert not (root/'holdout').exists()
    (root/'holdout').mkdir()
    (root/'holdout'/'prediction_commit.json').write_text(json.dumps(dict(
        time_utc=datetime.now(timezone.utc).isoformat(),frozen_prediction_sha256=before),indent=2)+'\n')
    m=plan['prospective_intervals']
    for idx in (2,4,0,3,1):
        tag=plan['candidates'][idx]
        paths=root/'holdout'/str(m)
        paths.mkdir(exist_ok=True)
        sample_path=paths/(tag+'_gpu.csv')
        query=['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
               '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw',
               '--format=csv,noheader,nounits','--loop-ms=500']
        with sample_path.open('w') as stream:
            sampler=subprocess.Popen(query,stdout=stream)
            try:
                subprocess.run([sys.executable,'-u',str(script/'measure.py'),tag,str(m),str(paths/tag),
                                '--root','/tmp/ppi-ppt-checkpoint.asG7FRqW','--blocks',str(root/'diagnostics/dense_host_blocks_20261203/benchmark.py')],
                               check=True)
            finally:
                sampler.terminate()
                sampler.wait()
        row=json.loads((paths/tag/'result.json').read_text())
        selected=[]
        with sample_path.open() as stream:
            for parts in csv.reader(stream):
                if len(parts)!=5:
                    continue
                ts=datetime.strptime(parts[0].strip(),'%Y/%m/%d %H:%M:%S.%f').timestamp()
                if row['interval_start_epoch']<=ts<=row['interval_end_epoch']:
                    selected.append([float(s.strip()) for s in parts[1:]])
        assert selected, tag
        metrics={'samples':len(selected),'gpu_busy_pct_mean':sum(s[0] for s in selected)/len(selected),
             'gpu_memory_busy_pct_mean':sum(s[1] for s in selected)/len(selected),
             'sampled_gpu_used_MiB_max':max(s[2] for s in selected),'gpu_power_W_mean':sum(s[3] for s in selected)/len(selected),
             'process_cpu_core_equivalents':row['process_cpu_s']/row['wall_s']}
        (paths/tag/'utilization.json').write_text(json.dumps(metrics,indent=2)+'\n')
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==before


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
