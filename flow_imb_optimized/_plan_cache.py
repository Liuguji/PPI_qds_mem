"""CPU-only cache of one static operator partition and its per-device peaks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def _digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def _check_json_keys(value):
    # json.dumps silently converts numeric keys to strings, aliasing distinct inputs.
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError('JSON object keys must be strings')
        value = value.values()
    elif not isinstance(value, (list, tuple)):
        return
    for item in value:
        _check_json_keys(item)


def plan_key(n, device_ids, settings, *, runtime, source) -> str:
    """Fingerprint the full request in active GPU order.

    Supply stable device identifiers, all solver/settings fields, runtime and
    topology information, and a source hash or manifest. Dictionary key order
    is immaterial. The shape prefix lets readers check partition dimensions.
    """
    if type(n) is not int or n <= 0:
        raise ValueError('n must be a positive integer')
    if (not isinstance(device_ids, (list, tuple)) or not 1 <= len(device_ids) <= n
            or any(not isinstance(d, str) or not d or d.strip() != d for d in device_ids)
            or len(set(device_ids)) != len(device_ids)):
        raise ValueError('Provide 1 to n unique nonempty GPU identifiers in rank order')
    for name, context in [('settings', settings), ('runtime', runtime), ('source', source)]:
        if name == 'source' and isinstance(source, str) and source.strip():
            continue
        if not isinstance(context, dict) or not context:
            raise ValueError(f'{name} must be a nonempty JSON object or, for source, a hash')
    request = dict(n=n, device_ids=device_ids, settings=settings, runtime=runtime, source=source)
    try:
        _check_json_keys(request)
        digest = _digest(request)
    except (TypeError, RecursionError, ValueError) as exc:
        raise ValueError('Cache inputs must be finite JSON with string object keys') from exc
    return f'v1-{n}-{len(device_ids)}-{digest}'


def _shape(key):
    pattern = r'v1-([1-9][0-9]*)-([1-9][0-9]*)-[0-9a-f]{64}'
    match = isinstance(key, str) and re.fullmatch(pattern, key)
    if not match or int(match[2]) > int(match[1]):
        raise ValueError('Expected a key returned by plan_key')
    return int(match[1]), int(match[2])


def _vector(values, size, name):
    if (not isinstance(values, (tuple, list)) or len(values) != size
            or any(type(x) is not int or x <= 0 for x in values)):
        raise ValueError(f'{name} requires one positive integer per GPU')
    return tuple(values)


def _partition(n, size, counts, peaks):
    counts = _vector(counts, size, 'counts')
    if sum(counts) != n:
        raise ValueError('Partition counts must sum to n')
    return counts, _vector(peaks, size, 'peaks')


def _path(path):
    try:
        path = os.fspath(path)
    except TypeError as exc:
        raise ValueError('Expected a cache file path') from exc
    if not isinstance(path, str) or not path or '\x00' in path:
        raise ValueError('Expected a nonempty cache file path')
    return Path(path)


def _unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError('Duplicate cache field')
    return record


def load_plan(path, key, gpu_budgets) -> tuple[int, ...] | None:
    """Return counts only for an intact matching plan within every byte budget.

    Missing or damaged records and stale plans are cache misses. Caller errors
    and other filesystem errors propagate so misconfiguration remains visible.
    """
    n, size = _shape(key)
    budgets = _vector(gpu_budgets, size, 'gpu_budgets')
    try:
        raw = _path(path).read_bytes()
    except FileNotFoundError:
        return None
    try:
        record = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_fields)
        if not isinstance(record, dict) or set(record) != {'key', 'counts', 'peaks', 'sha256'}:
            return None
        checksum = record.pop('sha256')
        if record['key'] != key or checksum != _digest(record):
            return None
        counts, peaks = _partition(n, size, record['counts'], record['peaks'])
    except (ValueError, RecursionError):
        return None
    return counts if all(peak <= cap for peak, cap in zip(peaks, budgets)) else None


def save_plan(path, key, counts, peaks) -> None:
    """Atomically replace one record. Peaks are worst-case bytes in rank order."""
    n, size = _shape(key)
    counts, peaks = _partition(n, size, counts, peaks)
    record = dict(key=key, counts=counts, peaks=peaks)
    record['sha256'] = _digest(record)
    path = _path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    try:
        with temp:
            json.dump(record, temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise
