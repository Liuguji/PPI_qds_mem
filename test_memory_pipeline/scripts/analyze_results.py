"""Summarize measured peaks, wall time and transfer time without inferring overlap."""
import json
import sys
from pathlib import Path

for name in sys.argv[1:]:
    data = json.loads(Path(name).read_text())
    print(f'[{name}]')
    for row in data.get('results', []):
        peak_mib = {gpu: round(value / 2**20, 2) for gpu, value in row['peak_allocated_bytes'].items()}
        print(f"{row['implementation']} repeat={row['repeat']} wall={row['wall_s']:.3f}s "
              f"steps={row['steps_evolved']} converged={row['converged']} "
              f"CPU_ckpt={row['checkpoint_cpu_bytes']} GPU_ckpt={row['checkpoint_gpu_bytes']} "
              f"peak_MiB={peak_mib} I(t)={row['imbalance']:.8f}")
        timing = row['timing']
        if 'forward_joint_s' in timing:
            print('  ' + ' '.join(f'{key}={timing[key]:.6f}s' for key in
                  ('forward_joint_s', 'backward_pipeline_s', 'h_recompute_gpu_s',
                   'h2d_copy_gpu_s', 'd2d_copy_gpu_s', 'segment_wait_s')))
            print(f"  replay_steps={row.get('replay_steps')} H_check={row.get('backward_h_check_passed')} "
                  f"H_roundtrip={row.get('h_step_roundtrip_max_abs')} "
                  f"operator_roundtrip={(row.get('diagnostics') or {}).get('operator_roundtrip_max_abs')}")
    if 'original_imbalance_abs_difference' in data:
        print(f"original_imbalance_abs_difference={data['original_imbalance_abs_difference']:.6g}")
