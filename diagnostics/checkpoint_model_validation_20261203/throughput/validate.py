"""Compare serial and concurrent scheduling of three independent one-GPU trajectories."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
from statistics import mean
import subprocess
import sys
import time
import traceback


CASES = [
    (0, '0', 0.95),
    (1, '1', 1.00),
    (3, '3', 1.05),
]
ARRAYS = ('Density', 'Imbalance', 'Hint', 'H0_diag', 'dl_list')
INTERVALS = 400


def cpu_seconds():
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    return cpu.ru_utime + cpu.ru_stime


def worker(pipe, source, case):
    try:
        physical, uuid, disorder = case
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid
        import numpy as np
        import torch
        sys.path.insert(0, str(source.resolve()))
        from flow_imb_optimized.pipeline import flow_imb_memory_pipeline

        assert torch.cuda.device_count() == 1
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cfg = json.loads((source/'n25/config.json').read_text())
        model = dict(cfg['model'], d=disorder)
        opts = dict(cfg['settings'], gpu_ids=[0], operator_counts=[25], ckpt_step=1,
                    max_segment_slots=2, segment_slots=2, checkpoint_prefetch_slots=2,
                    checkpoint_prefetch_ahead=1, checkpoint_compression='dense',
                    compression_device='gpu', multigpu_trial_graph=False)
        # Each worker warms on its own physical card and maintains persistent CUDA context.
        flow_imb_memory_pipeline(25, model, qmax=9, **opts)
        torch.cuda.synchronize()
        pipe.send(('ready', physical))
        saved = {}
        result = None
        while True:
            action = pipe.recv()
            if action == 'reset':
                result = None
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                pipe.send(('ready', physical))
            elif action in ('serial', 'concurrent'):
                cpu0, start = cpu_seconds(), time.perf_counter()
                result = flow_imb_memory_pipeline(25, model, qmax=INTERVALS+1, **opts)
                torch.cuda.synchronize()
                stop = time.perf_counter()
                cpu = cpu_seconds() - cpu0
                # One small acknowledgement is the only IPC in the timed region after dispatch.
                pipe.send(('complete', physical))
                # Retain CPU arrays for exact pairwise verification; no disk IO between solves.
                arrays = {k: np.asarray(result[k]) for k in ARRAYS}
                keys = ('nfe','ode_solves','steps_evolved','flow_time_reached','converged',
                        'checkpoint_count','checkpoint_cpu_bytes','timing','static_schedule')
                row = {k:result[k] for k in keys}
                row.update(start_s=start, end_s=stop, wall_s=stop-start, cpu_s=cpu,
                           cpu_cores_avg=cpu/(stop-start), gpu_peak_allocated=int(torch.cuda.max_memory_allocated()))
                assert row['steps_evolved'] == INTERVALS
                assert row['checkpoint_count'] == INTERVALS+1
                assert row['ode_solves'] == dict(forward_joint=INTERVALS,recompute_h=0,backward_joint=INTERVALS)
                assert all(np.isfinite(v).all() for v in arrays.values())
                saved[action]=(row,arrays)
            elif action == 'report':
                ser, a = saved['serial']
                con, b = saved['concurrent']
                for key in ('nfe','ode_solves','steps_evolved','converged','flow_time_reached',
                            'checkpoint_count','checkpoint_cpu_bytes','static_schedule'):
                    assert ser[key] == con[key], key
                delta={k:float(np.max(np.abs(a[k].astype(np.float64)-b[k].astype(np.float64)))) for k in a}
                signatures = {phase:{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in vals.items()}
                              for phase,(_r,vals) in saved.items()}
                assert all(x < 1e-5 for x in delta.values())
                pipe.send(('report',dict(physical_gpu=physical,uuid=uuid,d=disorder,model=model,
                    serial=ser,concurrent=con,max_abs=delta,arrays_sha256=signatures)))
            elif action == 'stop':
                break
            else:
                raise ValueError(action)
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


def expect(pipe, tag):
    got, data = pipe.recv()
    if got == 'error':
        raise RuntimeError(data)
    if got != tag:
        raise RuntimeError((tag, got, data))
    return data


def command_all(channels, action, response):
    for channel in channels:
        channel.send(action)
    return [expect(channel, response) for channel in channels]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    ctx = mp.get_context('spawn')
    channels = []
    jobs = []
    try:
        for case in CASES:
            receive, send = ctx.Pipe()
            process = ctx.Process(target=worker,args=(send,args.source,case))
            process.start()
            send.close()
            channels.append(receive)
            jobs.append(process)
        for channel in channels:
            expect(channel,'ready')
        measured = {}
        for phase in ('serial','concurrent'):
            command_all(channels, 'reset','ready')
            with (args.output/(phase+'_gpu.csv')).open('w') as csv:
                monitor=subprocess.Popen(['nvidia-smi','-i','0,1,3','--query-gpu=index,utilization.gpu,memory.used,power.draw',
                    '--format=csv,noheader,nounits','--loop-ms=500'],stdout=csv)
                try:
                    start=time.perf_counter()
                    if phase=='serial':
                        for channel in channels:
                            channel.send(phase)
                            expect(channel,'complete')
                    else:
                        command_all(channels,phase,'complete')
                    measured[phase]=time.perf_counter()-start
                finally:
                    monitor.terminate()
                    monitor.wait()
            print(phase,measured[phase],flush=True)
        rows=command_all(channels,'report','report')
        assert len({r['arrays_sha256']['serial']['H0_diag'] for r in rows}) == len(CASES)
        active_window_s={phase:max(x[phase]['end_s'] for x in rows)-min(x[phase]['start_s'] for x in rows)
                         for phase in measured}
        for phase in measured:
            assert abs(active_window_s[phase]-measured[phase]) < .5
        group=dict(intervals_per_trajectory=INTERVALS, serial_order=[x[0] for x in CASES],
            order=['serial','concurrent'], group_wall_s=measured, worker_window_s=active_window_s,
            speedup=measured['serial']/measured['concurrent'],
            trajectories_per_hour={ph:3*3600/v for ph,v in measured.items()},runs=rows)
        group['gpu_busy_mean_pct']={}
        for phase in measured:
            samples={p:[] for p, _, _ in CASES}
            for line in (args.output/(phase+'_gpu.csv')).read_text().splitlines():
                fields=line.split(',')
                if len(fields)==4:
                    samples[int(fields[0])].append(float(fields[1]))
            group['gpu_busy_mean_pct'][phase]={p:mean(x) for p,x in samples.items()}
        (args.output/'result.json').write_text(json.dumps(group,indent=2)+'\n')
    finally:
        for channel in channels:
            try:
                channel.send('stop')
            except OSError:
                pass
        for process in jobs:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__=='__main__':
    main()
