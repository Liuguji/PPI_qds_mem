"""Compare the prefetch worker's tensor transfers with packing checkpoint groups."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized.checkpoint_compression import CompressionOptions, encode_checkpoint
from flow_imb_optimized.memory_pipeline_devices import build_gpu_hamiltonian


def pin_tensors(tensors):
    return [torch.empty(t.shape, dtype=t.dtype, pin_memory=True).copy_(t) for t in tensors]


def packing_layout(tensors):
    end = 0
    spans = []
    for tensor in tensors:
        alignment = tensor.element_size()
        start = (end + alignment - 1) // alignment * alignment
        end = start + tensor.numel() * alignment
        spans.append((start, end))
    return spans, end


def pin_packed(tensors, spans, total):
    packed = torch.empty(total, dtype=torch.uint8, pin_memory=True)
    for tensor, (start, stop) in zip(tensors, spans):
        packed[start:stop].copy_(tensor.reshape(-1).view(torch.uint8))
    return packed


def benchmark(record, count, repeats):
    # Separate pageable buffers model distinct records with the same real layout.
    groups = [tuple(t.contiguous().clone() for t in record.tensors) for _ in range(count)]
    tensors = [tensor for group in groups for tensor in group]
    spans, packed_bytes = packing_layout(tensors)
    pinned = pin_tensors(tensors)
    packed = pin_packed(tensors, spans, packed_bytes)
    stream = torch.cuda.Stream()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with torch.cuda.stream(stream):
        separate_dst = [torch.empty_like(t, device='cuda') for t in pinned]
        packed_dst = torch.empty_like(packed, device='cuda')
        packed_dst.copy_(packed, non_blocking=True)
    stream.synchronize()
    for tensor, (start, stop) in zip(tensors, spans):
        view = packed_dst[start:stop].view(tensor.dtype).reshape(tensor.shape)
        assert torch.equal(tensor, view.cpu()), 'packed round trip changed a payload tensor'

    def sample(method, include_staging):
        held = []
        started = perf_counter()
        with torch.cuda.stream(stream):
            if include_staging:
                if method == 'packed':
                    slab = pin_packed(tensors, spans, packed_bytes)
                    held.append(slab.to('cuda', non_blocking=True))
                else:
                    for group in groups:
                        buffers = pin_tensors(group)
                        held.extend(buffers)
                        held.extend(t.to('cuda', non_blocking=True) for t in buffers)
            else:
                begin.record(stream)
                if method == 'packed':
                    packed_dst.copy_(packed, non_blocking=True)
                else:
                    for dst, src in zip(separate_dst, pinned):
                        dst.copy_(src, non_blocking=True)
            end.record(stream)
        end.synchronize()
        return (perf_counter() - started) * 1e6 if include_staging else begin.elapsed_time(end) * 1e3

    output = dict(count=count, payload_bytes=count*record.nbytes, packed_bytes=packed_bytes)
    for kind, staging in (('copy_event_us', False), ('packed_or_staged_wall_us', True)):
        measurements = {'separate': [], 'packed': []}
        for i in range(repeats + 8):
            order = ('separate', 'packed') if i % 2 == 0 else ('packed', 'separate')
            for method in order:
                value = sample(method, staging)
                if i >= 8:
                    measurements[method].append(value)
        output[kind] = {method: median(values) for method, values in measurements.items()}
    return output


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, type=Path, help='completed 25/36/49 GPU case directory')
    parser.add_argument('--archive', type=Path, required=True, help='stored converged H2/H4')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = json.loads((args.case/'config.json').read_text())
    n = model['n']
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(args.archive) as archive:
        prefix = 'result__' if 'result__H0_diag' in archive else ''
        terminal = tuple(torch.from_numpy(archive[prefix + k]).cuda() for k in ('H0_diag', 'Hint'))
    initial = build_gpu_hamiltonian(n, model['model'], torch.device('cuda'))[:2]
    options = CompressionOptions(mode='auto', coo_encoding='sliced', phase_aware=True)
    rows = []
    for phase, h in [('initial', initial), ('cutoff_archive', terminal)]:
        record = encode_checkpoint(*h, 0, options)
        record = record.with_tensors(t.cpu() for t in record.tensors)
        for count in (1, 2, 4, 8):
            row = benchmark(record, count, args.repeats)
            row.update(n=n, phase=phase, codec=record.kind, tensors_per_checkpoint=len(record.tensors))
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), repeats=args.repeats,
                                           rows=rows), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
