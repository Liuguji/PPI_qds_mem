"""Break down the current bitmap decoder on three real n=64 snapshots."""
import json
import math
from pathlib import Path
from statistics import median

import torch

from benchmark import COO, codec, encode_bitmap, setup_runtime, timed, unpack, window_snapshots

STAGES = ('expand_flags', 'zero_output', 'masked_scatter')
STEPS = (1280, 3480, 5120)
REPEATS = 40


def expand(bits, shifts, shape):
    return ((bits[:, None] >> shifts) & 1).flatten()[:math.prod(shape)].bool()


@torch.no_grad()
def profile(step, h2, h4):
    shifts = torch.arange(8, dtype=torch.uint8, device=h4.device)
    packet, _, _ = encode_bitmap(h2, h4, shifts)
    _, bits, values = packet
    shape = h4.shape
    for _ in range(8):
        unpack(packet, shifts)
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for event in events:
        event.record()
    torch.cuda.synchronize()

    samples = {stage: [] for stage in STAGES}
    whole_gpu, wall = [], []
    for _ in range(REPEATS):
        events[0].record()
        flags = expand(bits, shifts, shape)
        events[1].record()
        output = values.new_zeros(shape)
        events[2].record()
        output.masked_scatter_(flags.view(shape), values)
        events[3].record()
        events[3].synchronize()
        for index, stage in enumerate(STAGES):
            samples[stage].append(events[index].elapsed_time(events[index+1]))
        whole_gpu.append(events[0].elapsed_time(events[-1]))
        del flags, output
        decoded, ms = timed(lambda: unpack(packet, shifts))
        wall.append(ms)
        del decoded

    base = torch.cuda.memory_allocated()
    peaks = {}
    torch.cuda.reset_peak_memory_stats()
    flags = expand(bits, shifts, shape)
    peaks['expand_flags'] = torch.cuda.max_memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    output = values.new_zeros(shape)
    peaks['zero_output'] = torch.cuda.max_memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    output.masked_scatter_(flags.view(shape), values)
    torch.cuda.synchronize()
    peaks['masked_scatter'] = torch.cuda.max_memory_allocated() - base
    keep = codec._build_coo_keep_mask(h4, COO)
    assert torch.equal(output, torch.where(keep, h4, 0.))
    return dict(step=step, nnz=values.numel(), payload_bits=bits.numel(),
                medians_ms={k: median(v) for k,v in samples.items()},
                gpu_total_median_ms=median(whole_gpu), wall_median_ms=median(wall),
                peak_extra_bytes_from_before_unpack=peaks,
                incremental_live_output_bytes=h4.numel()*h4.element_size())


def main():
    if torch.cuda.device_count() != 1:
        raise ValueError('select one GPU')
    setup_runtime()
    rows = []
    for step, h2, h4 in window_snapshots('quasiperiodic'):
        if step in STEPS:
            row = profile(step, h2, h4)
            print(row, flush=True)
            rows.append(row)
        if step == STEPS[-1]:
            break
    assert len(rows) == len(STEPS)
    path = Path('results/decode_profile.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(model='quasiperiodic', n=64, repeats=REPEATS,
                               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                               rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
