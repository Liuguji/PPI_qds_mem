"""Single-GPU diagnostic. Patch the verified pipeline in memory in this process only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def install_archive(pipeline):
    from flow_imb_optimized.checkpoint_compression import Checkpoint, CheckpointWriter, CompressionOptions

    class BlockWriter(CheckpointWriter):
        """Store each FP32 frame once in pageable RAM; amortize D2H over width frames."""
        def __init__(self, length, width, n, device):
            super().__init__(CompressionOptions(mode='dense'), device, device, asynchronous=False)
            self.width = width
            self.n = n
            self.frames = 0
            self.flushed = 0
            shapes = [(n, n), (n,) * 4]
            self.archive = [torch.empty((length, *s), dtype=torch.float32) for s in shapes]
            self.block = [torch.empty((width, *s), device=device, dtype=torch.float32) for s in shapes]

        def add(self, step, h2, h4):
            assert step == self.frames
            for target, value in zip(self.block, (h2, h4)):
                assert value.dtype == torch.float32
                target[step % self.width].copy_(value)
            self.frames += 1
            if self.frames % self.width == 0:
                self.flush()

        def flush(self):
            count = self.frames - self.flushed
            if count:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                for dst, src in zip(self.archive, self.block):
                    dst[self.flushed:self.frames].copy_(src[:count], non_blocking=False)
                    self.d2h_bytes += count * src[0].numel() * src.element_size()
                end.record()
                self.events.append((begin, end))
                self.flushed = self.frames

        def finish(self):
            self.flush()
            self.block.clear()
            boundaries = sorted(set(range(0, self.frames, self.width)) | {self.frames - 1})
            return [Checkpoint(step, self.n, 'dense', tuple(tensor[step] for tensor in self.archive))
                    for step in boundaries]

        def segment(self, plan):
            start = plan['start']
            end = start + plan['points']
            assert 0 <= start < end <= self.frames
            return Checkpoint(start, self.n, 'dense', tuple(x[start:end] for x in self.archive))

    source = Path(pipeline.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != '5bbdb23f7e9ed8af92ac4e981baffdf777ed0938abd53e5fd0ad88ae10f1f21e':
        raise RuntimeError('Pipeline revision differs from the validated diagnostic')
    source = source.decode()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    replace('''with CheckpointWriter(
            compression_options, forward_owner_device, device_h, placement=compression_device,
            asynchronous=async_checkpoint_d2h, queue_size=compression_queue_size,
        ) as checkpoint_writer:''', '''with BlockWriter(len(grid), ckpt_step, n, forward_owner_device) as checkpoint_writer:''')
    replace('''                if final_step % ckpt_step == 0:
                    checkpoint_writer.add(final_step, owner_h2, owner_h4)''',
            '''                checkpoint_writer.add(final_step, owner_h2, owner_h4)''')
    replace('''            if final_step and final_step % ckpt_step:
                checkpoint_writer.add(final_step, owner_h2, owner_h4)
''', '')
    replace('checkpoint = checkpoints[segments[pos]]', 'checkpoint = checkpoint_writer.segment(segment_plans[pos])')
    start = source.index('                            h2, h4 = decode_checkpoint(slot[\'gpu\'])')
    end = source.index('                        done.record(stream_h)', start)
    source = source[:start] + '''                            segment_h = slot['gpu'].tensors
                        else:
                            raise AssertionError('benchmark requires checkpoint prefetch')
                        begin = torch.cuda.Event(enable_timing=True)
                        done = torch.cuda.Event(enable_timing=True)
                        begin.record(stream_h)
                        recompute_nfe_before = nfe['recompute_h']
''' + source[end:]
    replace("'recompute_intervals': max(0, plan['end'] - plan['start'] - 1)", "'recompute_intervals': 0")
    replace("'checkpoint_bytes': int(checkpoints[checkpoint_idx].nbytes)", "'checkpoint_bytes': plan['points'] * per_h")
    replace("'checkpoint_cpu_bytes': sum(c.nbytes for c in checkpoints)", "'checkpoint_cpu_bytes': checkpoint_writer.frames * per_h")
    pipeline.BlockWriter = BlockWriter
    exec(compile(source, pipeline.__file__, 'exec'), pipeline.__dict__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='frozen repository')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('blocks', 'baseline'), required=True)
    parser.add_argument('--intervals', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    sys.path.insert(0, str(args.root.resolve()))
    from flow_imb_optimized import pipeline
    config = json.loads((args.root/'n25/config.json').read_text())
    if args.mode == 'blocks':
        install_archive(pipeline)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    settings = dict(config['settings'], segment_slots=1, max_segment_slots=1,
                    ckpt_step=40, checkpoint_prefetch_slots=2, checkpoint_prefetch_ahead=1)
    assert settings['gpu_ids'] == [0] and torch.cuda.device_count() == 1
    pipeline.flow_imb_memory_pipeline(config['n'], config['model'],
        **dict(settings, dl_list=[0., .0005, .001, .0015, .002]))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    def progress(event):
        if event['phase'] == 'forward_complete' or (
                event['phase'] == 'forward' and event['step'] % 1000 == 0):
            print(event, flush=True)
    start = time.perf_counter()
    result = pipeline.flow_imb_memory_pipeline(config['n'], config['model'],
        **settings, qmax=args.intervals + 1, progress_callback=progress)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    assert result['steps_evolved'] == args.intervals
    if args.mode == 'blocks':
        assert result['ode_solves']['recompute_h'] == 0
        assert result['nfe']['recompute_h'] == 0
        assert result['checkpoint_cpu_bytes'] == (args.intervals + 1) * (25**4 + 25**2) * 4
        assert result['checkpoint_cpu_bytes'] == result['checkpoint_d2h_bytes'] == result['transfers']['h2d_bytes']
    arrays = {key: np.asarray(result[key]) for key in ('Density', 'Imbalance', 'dl_list', 'Hint', 'H0_diag')}
    assert all(np.isfinite(value).all() for value in arrays.values())
    np.savez_compressed(args.output/'arrays.npz', **arrays)
    keys = ('converged', 'flow_time_reached', 'H2_offdiag_max', 'steps_evolved', 'ode_solves', 'nfe',
            'timing', 'checkpoint_cpu_bytes', 'checkpoint_d2h_bytes', 'checkpoint_count', 'transfers',
            'gpu_staging_bytes', 'pinned_staging_bytes', 'segment_trajectory_max_bytes')
    row = {key: result[key] for key in keys}
    row.update(mode=args.mode, wall_s=wall, archive_frames=args.intervals + 1 if args.mode=='blocks' else result['checkpoint_count'],
               work_segments=len(result['reverse_segment_records']), settings=settings,
               h2d_exposed_s=sum(r['checkpoint_exposed_wait_gpu_s'] for r in result['reverse_segment_records']),
               torch=str(torch.__version__), visible=os.environ['CUDA_VISIBLE_DEVICES'],
               peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    (args.output/'result.json').write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
    print(json.dumps(row['timing']), flush=True)


if __name__ == '__main__':
    main()
