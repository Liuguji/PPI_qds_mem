"""Install the auxiliary H archive into a new frozen benchmark source tree.

python host_anchor_candidate.py --source FROZEN --dest NEW_COPY
Run the usual bench.py with QDS_N64_HOST_ANCHOR_STRIDE=0, 1, or 2.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile
import time


BASES = {
    "ad43cb6dba63ee6d62af56c654be28a55a026f86893407deb6503da2723593b1",
    "635178d68056793783c3eb772aacbbbc365c7380e4041e857ec3cb4f08dd85d9",
}


class HostAnchors:
    """Pageable CPU snapshots of selected *interior* fine-grid H states."""

    def __init__(self, stride, boundary_stride, grid_last):
        self.stride = stride
        self.boundary_stride = boundary_stride
        self.grid_last = grid_last
        self.frames = {}
        self.d2h_bytes = 0
        self.retained_bytes = 0
        self.d2h_wall_s = 0.
        self.discarded_terminal = 0
        self.restored = 0
        self.h2d_bytes = 0
        self.h2d_gpu_s = 0.

    def wanted(self, step):
        return 0 < step < self.grid_last and step % self.stride == 0 and step % self.boundary_stride != 0

    @staticmethod
    def size(frame):
        return sum(v.numel() * v.element_size() for v in frame)

    def capture(self, step, h, last_dt):
        # advance() returns H and its accepted-step history on the caller's
        # stream. Blocking copies own independent CPU storage before we return.
        start = time.perf_counter()
        if step in self.frames or not self.wanted(step):
            raise RuntimeError(f"Unexpected duplicate or boundary H snapshot at {step}")
        frame = tuple(value.detach().to("cpu", copy=True) for value in (*h, last_dt))
        seed = float(frame[-1])
        if not math.isfinite(seed) or seed <= 0:
            raise ValueError(f"Invalid forward H step seed at {step}: {seed}")
        size = self.size(frame)
        self.frames[step] = frame
        self.d2h_bytes += size
        self.retained_bytes += size
        self.d2h_wall_s += time.perf_counter() - start

    def finish_capture(self, final_step):
        # An unanticipated convergence endpoint becomes a real checkpoint.
        # It must never replace the baseline's existing final-H handling.
        frame = self.frames.pop(final_step, None)
        if frame is not None:
            self.retained_bytes -= self.size(frame)
            self.discarded_terminal += 1

    def restore(self, step, dest, step_key, derivatives, first_steps):
        frame = self.frames[step]
        for target, source in zip(dest, frame[:2]):
            target.copy_(source, non_blocking=True)
        # Discard FSAL computed from another state. Keep the *step proposal*
        # of the recorded H endpoint, including any rejection/short final step.
        derivatives.pop(step_key, None)
        first_steps[step_key] = frame[2].to(dest[0].device, non_blocking=True)
        self.restored += 1
        self.h2d_bytes += self.size(frame)
        return dest

    def metrics(self):
        if self.restored != len(self.frames) or self.h2d_bytes != self.retained_bytes:
            raise AssertionError("Not every saved interior H anchor was consumed once")
        return dict(stride=self.stride, boundary_stride=self.boundary_stride,
                    retained_frames=len(self.frames), discarded_terminal=self.discarded_terminal,
                    retained_host_bytes=self.retained_bytes, captured_bytes=self.d2h_bytes,
                    restored_frames=self.restored, restored_bytes=self.h2d_bytes,
                    d2h_blocking_wall_s=self.d2h_wall_s, h2d_gpu_s=self.h2d_gpu_s,
                    seed_policy="forward_last_dt_and_recompute_f0",
                    h_prepare_timing_includes_auxiliary_h2d=True)


def patch_pipeline(raw):
    if hashlib.sha256(raw).hexdigest() not in BASES:
        raise ValueError("Unrecognized baseline pipeline")
    source = raw.decode()

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Nonunique patch location: {old[:65]}")
        source = source.replace(old, new)

    replace("    forward_worker_metrics = {}",
            """    from ._host_anchor_candidate import HostAnchors
    aux_stride = int(os.environ.get('QDS_N64_HOST_ANCHOR_STRIDE', '0'))
    if aux_stride not in (0, 1, 2):
        raise ValueError('QDS_N64_HOST_ANCHOR_STRIDE must be 0, 1, or 2')
    aux_h = None
    if aux_stride:
        if (not eta_forward or not reverse_eta_broadcast or reverse_max_step is not None
                or adaptive_checkpoint or forward_checkpoint_end_step is not None
                or save_forward_to is not None or not optimization_settings.preallocate_replay):
            raise ValueError('Auxiliary H archive requires fine-grid eta, fixed checkpoints and preallocated replay')
        aux_h = HostAnchors(aux_stride, ckpt_step, len(grid) - 1)
    forward_worker_metrics = {}""")
    replace("                final_step = end\n                if final_step % ckpt_step == 0:",
            """                final_step = end
                if aux_h is not None and aux_h.wanted(final_step):
                    aux_h.capture(final_step, (owner_h2, owner_h4), forward_pool.history.last_dt)
                if final_step % ckpt_step == 0:""")
    replace("            checkpoints = checkpoint_writer.finish()",
            """            if aux_h is not None:
                aux_h.finish_capture(final_step)
            checkpoints = checkpoint_writer.finish()""")
    replace("                        recompute_nfe_before = nfe['recompute_h']",
            """                        recompute_nfe_before = nfe['recompute_h']
                        recompute_solves_before = solves['recompute_h']
                        aux_events = []
                        aux_bytes_before = aux_h.h2d_bytes if aux_h is not None else 0""")
    replace("""                        for mesh in range(plan['start'], plan['end'] - 1):
                            h2, h4 = _solve""",
            """                        for mesh in range(plan['start'], plan['end'] - 1):
                            if aux_h is not None and mesh + 1 in aux_h.frames:
                                point = mesh + 1 - plan['start']
                                target = (segment_h[0][point], segment_h[1][point])
                                before = torch.cuda.Event(enable_timing=True)
                                after = torch.cuda.Event(enable_timing=True)
                                before.record(stream_h)
                                h2, h4 = aux_h.restore(mesh + 1, target,
                                    ('recompute_h', str(producer_device)),
                                    previous_derivatives, previous_first_steps)
                                after.record(stream_h)
                                aux_events.append((before, after))
                                del target
                                continue
                            h2, h4 = _solve""")
    replace("                        'recompute_intervals': max(0, plan['end'] - plan['start'] - 1),",
            """                        'recompute_intervals': solves['recompute_h'] - recompute_solves_before,
                        'host_anchor_restores': len(aux_events),
                        'host_anchor_h2d_bytes': aux_h.h2d_bytes - aux_bytes_before if aux_h is not None else 0,
                        '_host_anchor_events': aux_events,""")
    replace("        measurements = [result[6] for result in results]",
            """        aux_events = producer_record.pop('_host_anchor_events')
        restore_s = sum(before.elapsed_time(after) for before, after in aux_events) / 1000.
        producer_record['host_anchor_h2d_gpu_s'] = restore_s
        if aux_h is not None:
            aux_h.h2d_gpu_s += restore_s
        measurements = [result[6] for result in results]""")
    replace("    transfer_stats['imbalance_d2d_bytes'] = int(imbalance_d2d_bytes)",
            """    transfer_stats['imbalance_d2d_bytes'] = int(imbalance_d2d_bytes)
    if aux_h is not None:
        forward_eta_metrics['host_anchor_archive'] = aux_h.metrics()
        transfer_stats['host_anchor_d2h_bytes'] = aux_h.d2h_bytes
        transfer_stats['host_anchor_h2d_bytes'] = aux_h.h2d_bytes
        transfer_stats['d2h_bytes'] += aux_h.d2h_bytes
        transfer_stats['h2d_bytes'] += aux_h.h2d_bytes""")
    compile(source, "pipeline.py", "exec")
    return source.encode()


def install(source, dest):
    """Copy only the frozen solver package and the settings helper used by bench.py."""
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if dest.exists() or dest.is_relative_to(source):
        raise ValueError("Destination must be a new directory outside the source")
    package = Path("flow_imb_optimized")
    helper = Path("diagnostics/n49_scaling_opt_20261203/run_case.py")
    pipeline = package / "pipeline.py"
    patched = patch_pipeline((source / pipeline).read_bytes())
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "src"
        shutil.copytree(source / package, stage / package, ignore=shutil.ignore_patterns("__pycache__"))
        (stage / helper).parent.mkdir(parents=True)
        shutil.copy2(source / helper, stage / helper)
        (stage / pipeline).write_bytes(patched)
        shutil.copy2(__file__, stage / package / "_host_anchor_candidate.py")
        stage.rename(dest)
    return hashlib.sha256(patched).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    print("pipeline.py", install(args.source, args.dest))
