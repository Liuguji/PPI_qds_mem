"""Summarize archived JSON without CUDA or numpy."""
import json
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    run = read(HERE/'runs/full/result.json')
    heldout = read(HERE/'runs/verification.json')
    assert heldout['phases']['wall_s']['observed_s'] == run['wall_s']
    sampling = read(HERE/'runs/full/gpu_samples.json')
    series = {k:[row[i] for row in sampling['rows']] for i,k in enumerate(sampling['columns'])}
    path = HERE.parents[1]/'checkpoint_span_large_20261203/lab_20261203_125019/n25_graph_full'
    graph = read(path/'graph/result.json')
    eager = read(HERE.parent/'resident/runs/full/result.json')
    summary = dict(
        benchmark=dict(wall_s=run['wall_s'], process_cpu_cores_average=run['process_cpu_s']/run['wall_s'],
                       process_rss_peak_gib=run['process_peak_rss_linux_bytes']/2**30,
                       gpu=run['gpu'], samples=len(sampling['rows']),
                       telemetry={key:dict(median=statistics.median(vals), mean=statistics.mean(vals),
                                           max=max(vals)) for key,vals in series.items()}),
        solved_accuracy=heldout, relative_to={},
    )
    intervals = run['steps_evolved']
    assert intervals == 6177
    for name,ref,gpu,checkpoint in (
            ('resident_eager_same_gpu', eager, run['gpu'], 1),
            ('original_graph_other_gpu', graph, read(path/'config.json')['visible'],40)):
        assert ref['steps_evolved'] == intervals
        summary['relative_to'][name] = dict(reference_wall_s=ref['wall_s'], reference_gpu=gpu,
            reference_k=checkpoint, speedup=ref['wall_s']/run['wall_s'],
            time_reduction_percent=100*(1-run['wall_s']/ref['wall_s']))
    output = HERE/'results.json'
    output.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
