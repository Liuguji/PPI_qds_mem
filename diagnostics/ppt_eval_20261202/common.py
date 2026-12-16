"""Shared configuration and measurement helpers for ppt_eval_20261202."""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

BASE_HAMILTONIAN = dict(dim=2, dis_type='linear', d=1.0, J=1.0, delta=0.1, seed=42)

BASE_PIPELINE_KWARGS = dict(
    cutoff=1e-3,
    t_val=10.0,
    gpu_ids='0',
    rtol=1e-6,
    atol=1e-6,
    ode_error_control='hamiltonian',
    check_operator_finite=True,
    check_backward_h=False,
    prefetch=True,
    async_checkpoint_d2h=True,
    diagnostics=True,
    return_operators=False,
    solver='dopri5',
    flow_lmin=1e-3,
    flow_lmax=1000.0,
    flow_grid_size=10000,
    checkpoint_compression='auto',
    compression_coo_encoding='sliced',
    compression_phase_aware=True,
    segment_slots=1,
    max_segment_slots=1,
    adaptive_scheduling=False,
    retry_joint_on_failure=False,
)


def setup_runtime(device_index: int = 0):
    """Enforce deterministic FP32 without TF32 and single-thread CPU host."""
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(device_index)
    return torch.device(f'cuda:{device_index}')


def get_peak_rss_bytes() -> int:
    """Return high-water mark RSS in bytes (Linux /proc/self/status preferred)."""
    status_path = Path('/proc/self/status')
    if status_path.is_file():
        for line in status_path.read_text(encoding='utf-8', errors='ignore').splitlines():
            if line.startswith('VmHWM:'):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    return int(rss if sys.platform == 'darwin' else rss * 1024)


def sanitize_json(obj):
    try:
        import numpy as np
    except ImportError:
        np = None
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if np is not None and isinstance(obj, np.ndarray):
        return dict(shape=list(obj.shape), dtype=str(obj.dtype))
    if np is not None and isinstance(obj, np.generic):
        return sanitize_json(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(sanitize_json(data), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                   encoding='utf-8')
    tmp.replace(path)


def package_sha256() -> dict[str, str]:
    pkg_dir = ROOT / 'flow_imb_optimized'
    hashes = {}
    for p in sorted(pkg_dir.rglob('*.py')):
        h = hashlib.sha256()
        h.update(p.read_bytes())
        hashes[str(p.relative_to(ROOT))] = h.hexdigest()
    return hashes
