"""Summarize the completed prospective GPU-resident validation with the stored controls."""
from pathlib import Path
import json
import statistics
import zipfile


HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
DIAGNOSTICS = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    full = read(RUNS/'full/result.json')
    control_dir = DIAGNOSTICS/'dense_host_blocks_20261203/full_blocks'
    control = read(control_dir/'result.json')
    assert full['gpu'] != control['visible']
    assert full['frames'] == control['archive_frames'] == 6178
    assert full['work_segments'] == control['work_segments'] == 155
    for key in ('nfe','ode_solves','flow_time_reached','H2_offdiag_max'):
        assert full[key] == control[key]
    with zipfile.ZipFile(RUNS/'full/arrays.npz') as resident, zipfile.ZipFile(control_dir/'arrays.npz') as host:
        assert set(resident.namelist()) == set(host.namelist())
        exact = {k: resident.read(k) == host.read(k) for k in resident.namelist()}
    assert all(exact.values())
    results = read(RUNS/'verification.json')
    memory = read(RUNS/'capacity_forecast.json')
    short_resident = statistics.median(read(RUNS/name/'result.json')['wall_s'] for name in ('r241a','r241b'))
    short_host = read(RUNS/'h241/result.json')['wall_s']
    with (RUNS/'full/gpu_samples.json').open() as f:
        samples = json.load(f)
    gpu_stats = {name:{'median':statistics.median(values),'mean':statistics.mean(values),'max':max(values)}
                 for name,values in zip(samples['columns'],zip(*samples['rows']))}
    comparison = dict(
        prospective_validation=results,
        peak_allocated_prediction_bytes=memory['predicted_peak_allocated_bytes'],
        peak_allocated_actual_bytes=full['peak_allocated_bytes'],
        peak_reserved_bytes=full['peak_reserved_bytes'],
        resource_samples=gpu_stats, sample_count=len(samples['rows']),
        mean_busy_cpu_cores=full['process_cpu_s']/full['wall_s'],
        process_lifetime_rss_peak_bytes=full['process_peak_rss_linux_bytes'],
        full_host_gpu3_archive_bytes=control['checkpoint_cpu_bytes'],
        full_host_gpu3_each_way_bytes=control['checkpoint_d2h_bytes'],
        full_resident_gpu1_archive_bytes=full['checkpoint_gpu_bytes'],
        full_resident_gpu1_h2d=full['transfers']['h2d_bytes'],
        full_resident_gpu1_d2h=full['checkpoint_d2h_bytes'],
        full_host_gpu3_wall_s=control['wall_s'], full_resident_gpu1_wall_s=full['wall_s'],
        full_cross_device_five_outputs_bitwise_equal=exact,
        same_card_241_host_wall_s=short_host, same_card_241_resident_median_wall_s=short_resident,
        same_card_241_saved_fraction=1-short_resident/short_host)
    (HERE/'results.json').write_text(json.dumps(comparison, indent=2)+'\n')


if __name__ == '__main__':
    main()
