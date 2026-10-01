"""CUDA regression and local timing for batched real/imag physical evolution."""
import argparse
import json
from pathlib import Path
import time

from smoke_test import flow, torch


def inputs(n, batch, device, degenerate=False):
    generator = torch.Generator(device=device).manual_seed(73)
    h2 = torch.randn((n, n), generator=generator, device=device)
    if degenerate and n > 1:
        h2[1, 1] = h2[0, 0]
    h4 = .1 * torch.randn((n,) * 4, generator=generator, device=device)
    o2 = torch.randn((batch, n, n), generator=generator, device=device)
    o4 = torch.randn((batch,) + (n,) * 4, generator=generator, device=device)
    return o2, o4, h2, h4


def legacy(o2, o4, h2, h4, t):
    rows = [flow._time_evolve_n2_n4_torch(a, b, h2, h4, t, h2.shape[0])
            for a, b in zip(o2, o4)]
    return torch.stack([row[0] for row in rows]), torch.stack([row[1] for row in rows])


def run_case(n, batch, device, t, degenerate):
    o2, o4, h2, h4 = inputs(n, batch, device, degenerate)
    original2, original4 = o2.clone(), o4.clone()
    original_h2, original_h4 = h2.clone(), h4.clone()
    expected2, expected4 = legacy(o2, o4, h2, h4, t)
    pointers = (o2.data_ptr(), o4.data_ptr())
    actual = flow._time_evolve_memory_batch_real(o2, o4, h2, h4, t)
    assert all(value.dtype == torch.float32 and value.device == device for value in actual)
    assert tuple(value.data_ptr() for value in actual[:2]) == pointers
    torch.testing.assert_close(h2, original_h2, rtol=0, atol=0)
    torch.testing.assert_close(h4, original_h4, rtol=0, atol=0)
    pairs = ((actual[0], expected2.real), (actual[1], expected4.real),
             (actual[2], expected2.imag), (actual[3], expected4.imag))
    for value, expected in pairs:
        torch.testing.assert_close(value, expected, rtol=3e-6, atol=3e-6)
    if t == 0:
        torch.testing.assert_close(actual[0], original2, rtol=0, atol=0)
        torch.testing.assert_close(actual[1], original4, rtol=0, atol=0)
        assert not torch.count_nonzero(actual[2]) and not torch.count_nonzero(actual[3])
    return dict(n=n, batch=batch, t=t, degenerate=degenerate,
                max_abs_error=max(float((value - expected).abs().max())
                                  for value, expected in pairs))


def measure(n, batch, device):
    o2, o4, h2, h4 = inputs(n, batch, device)

    def measure_call(batched):
        # Both inputs are cloned outside the timing/memory measurement because
        # the batched helper deliberately reuses the real output storage.
        a, b = o2.clone(), o4.clone()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        initial_bytes = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        if batched:
            result = flow._time_evolve_memory_batch_real(a, b, h2, h4, .3)
        else:
            # Match the old pipeline: copy each complex result into real/imag
            # buffers immediately and release it, rather than keeping a list
            # of all complex operators alive during the memory measurement.
            ai, bi = torch.zeros_like(a), torch.zeros_like(b)
            for site in range(batch):
                e2, e4 = flow._time_evolve_n2_n4_torch(
                    a[site], b[site], h2, h4, .3, n)
                a[site], b[site] = e2.real, e4.real
                ai[site], bi[site] = e2.imag, e4.imag
                del e2, e4
            result = a, b, ai, bi
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        extra_bytes = torch.cuda.max_memory_allocated(device) - initial_bytes
        del result
        return elapsed, extra_bytes

    # Warm both paths, then measure synchronous end-to-end helper latency.
    measure_call(False)
    measure_call(True)
    old_samples = [measure_call(False) for _ in range(3)]
    old_s = sorted(row[0] for row in old_samples)[len(old_samples) // 2]
    old_bytes = max(row[1] for row in old_samples)
    samples = [measure_call(True) for _ in range(5)]
    new_s = sorted(row[0] for row in samples)[len(samples) // 2]
    return dict(n=n, batch=batch, legacy_median_s=old_s, batched_median_s=new_s,
                legacy_repeats=len(old_samples), batched_repeats=len(samples),
                helper_speedup=old_s / new_s,
                legacy_peak_extra_bytes=old_bytes,
                batched_peak_extra_bytes=max(row[1] for row in samples),
                scope='physical helper only; not full simulation speedup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--output', default='test_memory_pipeline/results/physical_time_batch.json')
    args = parser.parse_args()
    device = torch.device(f'cuda:{args.gpu_id}')
    torch.cuda.set_device(device)
    cases = []
    for n, batch in ((1, 1), (4, 1), (4, 3), (9, 2)):
        for t in (0., .3, -.4):
            for degenerate in (False, True):
                cases.append(run_case(n, batch, device, t, degenerate))
        print('PASS physical batch', n, batch, flush=True)
    timings = [measure(n, batch, device) for n, batch in ((4, 4), (9, 3), (16, 4))]
    report = dict(passed=True, gpu_id=args.gpu_id, cases=cases, timings=timings)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
