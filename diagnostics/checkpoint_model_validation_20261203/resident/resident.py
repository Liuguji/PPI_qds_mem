"""n25 sensitivity test: retain FP32 H2/H4 on the solving card and reuse views."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch


GPU1 = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
SOURCE_HASH = '5bbdb23f7e9ed8af92ac4e981baffdf777ed0938abd53e5fd0ad88ae10f1f21e'
CAP = 12 * 2**30


def install_resident(pipeline):
    from flow_imb_optimized.checkpoint_compression import Checkpoint, CheckpointWriter, CompressionOptions

    class ResidentWriter(CheckpointWriter):
        def __init__(self, length, width, n, device):
            super().__init__(CompressionOptions(mode='dense'), device, device, asynchronous=False)
            self.frames = 0
            self.width = width
            self.n = n
            if length * 4 * (n**2 + n**4) + 2 * 2**30 > CAP:
                raise ValueError('Archive exceeds the diagnostic cap with solver headroom')
            self.archive = tuple(torch.empty((length,) + shape, device=device, dtype=torch.float32)
                                 for shape in ((n, n), (n,) * 4))

        def add(self, step, h2, h4):
            assert step == self.frames
            for target, value in zip(self.archive, (h2, h4)):
                assert target.device == value.device and value.dtype == torch.float32
                target[step].copy_(value)
            self.frames += 1

        def finish(self):
            last = self.frames - 1
            boundaries = sorted(set(range(0, self.frames, self.width)) | {last})
            return [Checkpoint(step, self.n, 'dense', tuple(a[step] for a in self.archive))
                    for step in boundaries]

        def view(self, plan):
            lo = plan['start']
            hi = lo + plan['points']
            assert 0 <= lo < hi <= self.frames
            return tuple(a[lo:hi] for a in self.archive)

    content = Path(pipeline.__file__).read_bytes()
    assert hashlib.sha256(content).hexdigest() == SOURCE_HASH
    source = content.decode()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1
        source = source.replace(old, new)

    replace('''with CheckpointWriter(
            compression_options, forward_owner_device, device_h, placement=compression_device,
            asynchronous=async_checkpoint_d2h, queue_size=compression_queue_size,
        ) as checkpoint_writer:''', '''with ResidentWriter(len(grid), ckpt_step, n, forward_owner_device) as checkpoint_writer:''')
    replace('''                if final_step % ckpt_step == 0:
                    checkpoint_writer.add(final_step, owner_h2, owner_h4)''',
            '''                checkpoint_writer.add(final_step, owner_h2, owner_h4)''')
    replace('''            if final_step and final_step % ckpt_step:
                checkpoint_writer.add(final_step, owner_h2, owner_h4)
''', '')
    start = source.index("                        if prefetch:\n                            slot, prefetch_wait_s")
    end = source.index("                        done.record(stream_h)", start)
    source = source[:start] + '''                        assert not prefetch and len(reverse_devices) == 1
                        # Forward was synchronized before reverse starts. The immutable
                        # archive remains alive until the reverse workers have joined.
                        checkpoint_on_compute = prepare_begin
                        begin = torch.cuda.Event(enable_timing=True)
                        done = torch.cuda.Event(enable_timing=True)
                        begin.record(stream_h)
                        recompute_nfe_before = nfe['recompute_h']
                        segment_h = checkpoint_writer.view(plan)
                        checkpoint_ready = True
''' + source[end:]
    replace("'recompute_intervals': max(0, plan['end'] - plan['start'] - 1)",
            "'recompute_intervals': 0")
    replace("'checkpoint_cpu_bytes': sum(c.nbytes for c in checkpoints)", "'checkpoint_cpu_bytes': 0")
    replace("'checkpoint_gpu_bytes': sum(tensor_bytes((t,)) for c in checkpoints for t in c.tensors if t.is_cuda)",
            "'checkpoint_gpu_bytes': checkpoint_writer.frames * per_h")
    pipeline.ResidentWriter = ResidentWriter
    exec(compile(source, pipeline.__file__, 'exec'), pipeline.__dict__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--host-driver', type=Path, required=True)
    parser.add_argument('--mode', choices=('host', 'resident'), required=True)
    parser.add_argument('--intervals', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(CAP / gpu.total_memory, device=0)
    sys.path.insert(0, str(args.root.resolve()))
    from flow_imb_optimized import pipeline
    config = json.loads((args.root/'n25/config.json').read_text())
    if args.mode == 'resident':
        install_resident(pipeline)
    else:
        import importlib.util
        spec = importlib.util.spec_from_file_location('prior_host_blocks', args.host_driver)
        host = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host)
        host.install_archive(pipeline)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = dict(config['settings'], ckpt_step=40, segment_slots=1, max_segment_slots=1,
                    prefetch=args.mode == 'host', checkpoint_prefetch_slots=2, checkpoint_prefetch_ahead=1)
    assert config['n'] == 25 and settings['gpu_ids'] == [0]
    fn = pipeline.flow_imb_memory_pipeline
    fn(25, config['model'], **dict(settings, dl_list=[0., .0005, .001, .0015, .002]))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    args.out.mkdir(exist_ok=False)
    measuring = args.out/'measuring'
    measuring.touch()
    start_cpu = time.process_time()
    start = time.perf_counter()
    result = fn(25, config['model'], qmax=args.intervals+1, **settings)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    process_cpu_s = time.process_time() - start_cpu
    measuring.unlink()
    frames = args.intervals + 1
    payload = frames * 4 * (25**2 + 25**4)
    expected_solves = dict(forward_joint=args.intervals, recompute_h=0, backward_joint=args.intervals)
    assert result['steps_evolved'] == args.intervals and result['ode_solves'] == expected_solves
    assert result['nfe']['recompute_h'] == 0 and torch.cuda.max_memory_reserved() <= CAP
    if args.mode == 'resident':
        assert result['checkpoint_gpu_bytes'] == payload
        for key in ('checkpoint_cpu_bytes', 'checkpoint_d2h_bytes', 'pinned_staging_bytes', 'gpu_staging_bytes'):
            assert result[key] == 0, key
        assert result['transfers']['h2d_bytes'] == result['transfers']['d2d_bytes'] == 0
    else:
        assert result['checkpoint_cpu_bytes'] == result['checkpoint_d2h_bytes'] == payload
        assert result['transfers']['h2d_bytes'] == payload
    keys = ('converged', 'steps_evolved','flow_time_reached','H2_offdiag_max','ode_solves','nfe',
            'checkpoint_d2h_bytes','checkpoint_cpu_bytes','checkpoint_gpu_bytes','transfers',
            'pinned_staging_bytes','gpu_staging_bytes','timing','checkpoint_count')
    summary = {k:result[k] for k in keys}
    summary.update(wall_s=wall, mode=args.mode, frames=frames, work_segments=len(result['reverse_segment_records']),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   process_cpu_s=process_cpu_s, process_peak_rss_linux_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   gpu=GPU1, measured_gpu_name=gpu.name, torch_version=str(torch.__version__), allocator_cap=CAP)
    out = args.out
    arrays = {k:np.asarray(result[k]) for k in ('dl_list','Density','Imbalance','Hint','H0_diag')}
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(out/'arrays.npz', **arrays)
    (out/'result.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(args.out.name, summary['wall_s'], summary['peak_allocated_bytes'], flush=True)


if __name__ == '__main__':
    main()
