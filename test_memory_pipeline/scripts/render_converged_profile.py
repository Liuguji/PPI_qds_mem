#!/usr/bin/env python3
"""Render an audited Chinese report from one saved pipeline profiling case.

This script reads JSON/JSONL/CSV only and never imports torch or runs a flow.
Unknown measurements stay unknown. Run with ``--input <case-directory>``.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import sys
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
MISSING = "未测"
GIB = 1024 ** 3


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def number(value: Any, digits: int = 6) -> str:
    if not finite(value):
        return MISSING
    return f"{value:.{digits}g}"


def cell(value: Any) -> str:
    if value is None:
        return MISSING
    if isinstance(value, bool):
        return "是" if value else "否"
    if finite(value):
        return number(value)
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def pick(*values: Any) -> Any:
    return next((v for v in values if v is not None), None)


def at(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def read_json(path: Path, errors: list[str]) -> dict:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            errors.append(f"{path.name} 不是 JSON 对象")
            return {}
        return value
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name} 读取失败：{exc}")
        return {}


def read_rows(path: Path, errors: list[str]) -> list[dict]:
    if not path.exists():
        return []
    try:
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as handle:
                raw = list(csv.DictReader(handle))
            rows = []
            for row in raw:
                result = {}
                for key, value in row.items():
                    if value is None or value == "":
                        result[key] = None
                    else:
                        try:
                            result[key] = float(value)
                        except ValueError:
                            result[key] = value
                rows.append(result)
            return rows
        return [item for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() for item in [json.loads(line)] if isinstance(item, dict)]
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name} 读取失败：{exc}")
        return []


def flatten(data: Any, prefix: str = "") -> dict:
    result = {}
    if not isinstance(data, dict):
        return result
    for key, value in data.items():
        label = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            result.update(flatten(value, label))
        elif not isinstance(value, list):
            result[label] = value
    return result


def table(lines: list[str], headers: list[str], rows: list[list[Any]]) -> None:
    lines.extend(["", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    lines.append("")


def heading(lines: list[str], title: str) -> None:
    lines.extend(["", f"## {title}", ""])


def measured_peak(rows: list[dict], key: str) -> Any:
    values = [r[key] for r in rows if finite(r.get(key))]
    return max(values) if values else None


def normalize_memory(rows: list[dict]) -> list[dict]:
    """Keep original fields and add a small stable plotting vocabulary."""
    output = []
    aliases = {
        "elapsed_s": ("elapsed_s", "time_s", "t_s", "wall_s", "monotonic_s", "t"),
        "cpu_rss_bytes": ("cpu_rss_bytes", "rss_bytes", "process_rss_bytes", "rss"),
        "cpu_vms_bytes": ("cpu_vms_bytes", "vms_bytes", "process_vms_bytes", "vms"),
        "cpu_h_payload_bytes": ("cpu_h_payload_bytes", "known_H_cpu_bytes", "h_cpu_bytes", "h_cpu_payload_bytes",
                                "checkpoint_cpu_bytes", "cpu_checkpoints_bytes"),
        "cpu_o_payload_bytes": ("cpu_o_payload_bytes", "known_O_cpu_bytes", "o_cpu_bytes", "o_cpu_payload_bytes"),
        "phase": ("phase", "stage"),
    }
    for original in rows:
        row = dict(original)
        flat = flatten(original)
        for key, choices in aliases.items():
            row[key] = pick(*(flat.get(k) for k in choices))
        if finite(original.get("gpu_id")):
            device = int(original["gpu_id"])
            for source, metric in (("allocated_bytes", "allocated_bytes"), ("reserved_bytes", "reserved_bytes"),
                                   ("peak_allocated_bytes", "peak_allocated_bytes"), ("peak_reserved_bytes", "peak_reserved_bytes"),
                                   ("known_H_gpu_bytes", "h_payload_bytes"), ("known_O_gpu_bytes", "o_payload_bytes"),
                                   ("unclassified_allocated_bytes", "unclassified_allocated_bytes")):
                row[f"gpu{device}_{metric}"] = original.get(source)
        # GPU fields may be flat CSV columns or nested JSON {gpus: {0: ...}}.
        for key, value in flat.items():
            match = re.match(r"(?:gpus?|cuda)[._]?(\d+)[._](.+)", key)
            if not match:
                continue
            device, metric = match.groups()
            metric = {"allocated": "allocated_bytes", "memory_allocated": "allocated_bytes",
                      "reserved": "reserved_bytes", "memory_reserved": "reserved_bytes",
                      "h_bytes": "h_payload_bytes", "h": "h_payload_bytes",
                      "o_bytes": "o_payload_bytes", "o": "o_payload_bytes",
                      "used_bytes": "nvml_used_bytes"}.get(metric, metric)
            row[f"gpu{device}_{metric}"] = value
        if finite(row.get("elapsed_s")):
            output.append(row)
    # The long CSV repeats CPU values once per GPU. Merge these rows rather
    # than summing them or plotting gaps at every alternate GPU sample.
    grouped = {}
    for row in output:
        target = grouped.setdefault(row["elapsed_s"], {})
        target.update({k: v for k, v in row.items() if v is not None})
    return [grouped[key] for key in sorted(grouped)]


def gpu_ids(rows: list[dict]) -> list[int]:
    return sorted({int(match.group(1)) for row in rows for key in row
                   if (match := re.match(r"gpu(\d+)_", key))})


def time_label(epoch: Any) -> str:
    if finite(epoch):
        return datetime.fromtimestamp(epoch, ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    if isinstance(epoch, str):
        try:
            return datetime.fromisoformat(epoch.replace("Z", "+00:00")).astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
        except ValueError:
            pass
    return cell(epoch)


def choose_font(plt: Any) -> None:
    from matplotlib import font_manager
    options = [Path.home() / ".cache/ppi-framework-fonts/NotoSansSC-variable.ttf",
               Path("/System/Library/Fonts/PingFang.ttc"),
               ROOT / "test_memory_pipeline/scripts/fonts/PPIFrameworkSC-Regular.ttf"]
    for path in options:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})


def plot_memory(rows: list[dict], output: Path, status: str, errors: list[str], device_rows: list[dict] | None = None,
                allocator_peaks: dict | None = None) -> bool:
    if not rows and not device_rows:
        return False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        choose_font(plt)
    except ImportError as exc:
        errors.append(f"内存曲线未生成：缺少 matplotlib（{exc}）")
        return False
    x = [r["elapsed_s"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
    colors = ["#3478ad", "#c46a26", "#518a62", "#916dad", "#4e9499", "#bb6c84"]

    def draw(axis, key, label, color, linestyle="-", steps=False):
        values = [r.get(key) / GIB if finite(r.get(key)) else float("nan") for r in rows]
        if all(math.isnan(v) for v in values):
            return False
        axis.plot(x, values, label=label, color=color, linestyle=linestyle, lw=1.35,
                  drawstyle="steps-post" if steps else "default")
        return True

    ids = gpu_ids(rows)
    for index, device in enumerate(ids):
        color = colors[index % len(colors)]
        draw(axes[0], f"gpu{device}_allocated_bytes", f"GPU{device} allocated", color)
        draw(axes[0], f"gpu{device}_reserved_bytes", f"GPU{device} reserved", color, "--")
        draw(axes[0], f"gpu{device}_nvml_used_bytes", f"GPU{device} NVML used", color, ":")
    physical_ids = sorted({int(r["physical_gpu_index"]) for r in (device_rows or []) if finite(r.get("physical_gpu_index"))})
    for index, device in enumerate(physical_ids):
        values = [r for r in device_rows if r.get("physical_gpu_index") == device
                  and finite(r.get("elapsed_s")) and finite(r.get("memory_used_mib"))]
        if values:
            axes[0].plot([r["elapsed_s"] for r in values], [r["memory_used_mib"] / 1024 for r in values],
                         label=f"Physical GPU{device} NVML (whole device)", color=colors[index % len(colors)], lw=1, linestyle=":")
    draw(axes[1], "cpu_rss_bytes", "Process RSS", colors[0])
    # CUDA virtual address reservations can dwarf resident RAM. Keep VMS in
    # the CSV rather than flattening the requested RSS curve on a shared axis.
    draw(axes[1], "cpu_h_payload_bytes", "CPU registered H (incl. checkpoints)", colors[1], steps=True)
    draw(axes[1], "cpu_o_payload_bytes", "CPU registered O", colors[2], steps=True)
    for index, device in enumerate(ids):
        color = colors[index % len(colors)]
        draw(axes[2], f"gpu{device}_h_payload_bytes", f"GPU{device} registered H", color, steps=True)
        draw(axes[2], f"gpu{device}_o_payload_bytes", f"GPU{device} registered O", color, "--", steps=True)
        draw(axes[2], f"gpu{device}_unclassified_allocated_bytes", f"GPU{device} unclassified allocated", color, ":")
    labels = ["Device memory (GiB)", "CPU memory (GiB)", "Registered H / O (GiB)"]
    previous = None
    transitions = []
    for row in rows:
        phase = row.get("phase")
        if phase is not None and phase != previous:
            transitions.append((row["elapsed_s"], str(phase)))
            previous = phase
    batch_transitions = []
    previous_batch = None
    for row in rows:
        batch = pick(row.get("batch_index"), row.get("operator_batch_index"))
        if finite(batch) and batch != previous_batch:
            batch_transitions.append((row["elapsed_s"], int(batch)))
            previous_batch = batch
    # Dense short-lived instrumentation phases remain in raw data; annotate
    # the figure only when it will stay legible.
    for axis, label in zip(axes, labels):
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        handles, labels_found = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels_found, loc="upper left", ncol=2, fontsize=8)
        else:
            axis.text(.5, .5, "Not measured: no corresponding samples", transform=axis.transAxes, ha="center", va="center")
        axis.set_xlim(left=0)
        if 1 < len(transitions) <= 100:
            for when, _ in transitions[1:]:
                axis.axvline(when, color="#a7afb9", lw=.7, alpha=.6)
        for when, _ in batch_transitions[1:]:
            axis.axvline(when, color="#384451", lw=.9, linestyle="--", alpha=.7)
    if len(transitions) <= 12:
        for index, (when, phase) in enumerate(transitions):
            axes[0].text(when, 1.02 + .045 * (index % 2), phase,
                         transform=axes[0].get_xaxis_transform(), fontsize=7, rotation=20)
    elif len(batch_transitions) <= 20:
        for when, batch in batch_transitions:
            axes[0].text(when, 1.02, f"batch {batch + 1}", transform=axes[0].get_xaxis_transform(), fontsize=7)
    peak_labels = []
    for device, values in (allocator_peaks or {}).items():
        allocated, reserved = values.get("peak_allocated_bytes"), values.get("peak_reserved_bytes")
        if finite(allocated) and finite(reserved):
            peak_labels.append(f"GPU{device} allocator high-water: allocated {allocated / GIB:.2f}, reserved {reserved / GIB:.2f} GiB")
    if peak_labels:
        axes[0].text(.99, .02, "\n".join(peak_labels) + "\nPeak timestamp unavailable; annotation only",
                     ha="right", va="bottom", transform=axes[0].transAxes, fontsize=8, color="black",
                     bbox=dict(boxstyle="round", facecolor="white", alpha=.85, edgecolor="#bbbbbb"))
    axes[-1].set_xlabel("Elapsed since harness start (s); phase markers use first observed sample")
    plot_status = "Capacity probe FAILED; formal run incomplete" if "探测失败" in status else (
        "Capacity probe only; no formal convergence measurement" if "探测" in status else (
            "Full converged run" if status == "完整收敛" else "Incomplete run; convergence unconfirmed"))
    fig.suptitle(f"flow_imb_memory_pipeline | {plot_status}\n{len(rows)} memory timestamps; H/O registered storage; workspaces and cache unassigned", fontsize=11)
    try:
        for suffix in ("png", "svg"):
            fig.savefig(output / f"memory_timeline.{suffix}", dpi=180)
    finally:
        plt.close(fig)
    return True


STAGE_NAMES = {
    "total_s": "函数总墙钟", "elapsed_s": "函数总墙钟", "wall_s": "测试总墙钟",
    "forward_joint_s": "正向 H + O 联合流", "time_evo_s": "对角基物理时间演化",
    "backward_pipeline_s": "反向流水线墙钟", "backward_joint_s": "反向 O ODE 累计",
    "segment_wait_s": "反向段等待", "h_recompute_gpu_s": "反向 H 重算（GPU事件）",
    "h2d_copy_gpu_s": "checkpoint H2D（GPU事件）", "d2d_copy_gpu_s": "D2D（GPU事件）",
    "checkpoint_d2h_gpu_s": "checkpoint D2H（GPU事件）",
    "checkpoint_encode_s": "checkpoint 编码主机区间累计",
    "initialization_s": "初始化", "observables_s": "观测量汇总",
    "operator_batch_cleanup_s": "分批清理（overhead 的子集）",
    "operator_batch_overhead_s": "分批 wrapper 额外墙钟（含清理／合并／回调）",
}


def event_records(value: Any) -> list[tuple[str, dict]]:
    if isinstance(value, list):
        return [(str(pick(row.get("label"), row.get("name"), row.get("stage"), index)), row)
                for index, row in enumerate(value) if isinstance(row, dict)]
    if isinstance(value, dict):
        return [(str(key), row if isinstance(row, dict) else {"gpu_s": row}) for key, row in value.items()]
    return []


def checkpoint_records(profile: dict, result: dict) -> list[dict]:
    """Deduplicate telemetry captures inside a batch, never across batches."""
    records = []
    batches = result.get("operator_batch_records", [])
    for index, batch in enumerate(batches):
        for original in batch.get("checkpoint_compression_records", []):
            records.append(dict(original, batch_index=batch.get("batch_index", index)))
    for source in (result.get("checkpoint_compression_records"), at(profile, "compression", "records"),
                   at(profile, "instrumentation", "checkpoint_records_captured_on_close")):
        if isinstance(source, list):
            records.extend(source)
    deduplicated = {}
    for index, record in enumerate(records):
        # A missing batch index is valid for the old single-call format. A
        # batched collector must stamp it before records reach this renderer.
        key = (pick(record.get("batch_index"), 0), record.get("step", f"unindexed_{index}"))
        deduplicated[key] = record
    return list(deduplicated.values())


def compression_summary(profile: dict, result: dict) -> tuple[list[list], list[list], list[list]]:
    compression = pick(profile.get("compression"), profile.get("compression_summary"), {})
    if not isinstance(compression, dict):
        compression = {}
    instrumentation = profile.get("instrumentation", {})
    counts = pick(compression.get("formats"), compression.get("final_formats"), compression.get("actual_selected"),
                  result.get("checkpoint_formats"), instrumentation.get("checkpoint_formats_captured_on_close"), {})
    records = checkpoint_records(profile, result)
    # Successful wrapper output already sums every batch's actual saves. Its
    # total takes precedence over telemetry snapshots gathered during close.
    if result.get("checkpoint_formats") is not None:
        counts = result["checkpoint_formats"]
    elif records:
        counts = {kind: sum(row.get("format") == kind for row in records) for kind in ("dense", "coo", "rsvd")}
    candidate_counts = pick(compression.get("candidates"), compression.get("candidate_counts"), {})
    candidate_rows = []
    # Derived counts require explicit per-candidate evaluated/accepted flags;
    # absence of a candidate does not imply a skipped attempt.
    if records:
        buckets = {}
        for record in records:
            for item in record.get("candidates", []):
                if not isinstance(item, dict):
                    continue
                kind = pick(item.get("method"), item.get("format"))
                if kind is None:
                    continue
                bucket = buckets.setdefault(kind, {"attempts": 0, "accepted": 0, "skipped": 0,
                                                   "evaluated_known": True, "accepted_known": True,
                                                   "host_s": 0., "host_known": True})
                if item.get("evaluated") is True:
                    bucket["attempts"] += 1
                elif item.get("evaluated") is False:
                    bucket["skipped"] += 1
                else:
                    bucket["evaluated_known"] = False
                if item.get("accepted") is True:
                    bucket["accepted"] += 1
                elif item.get("accepted") is not False:
                    bucket["accepted_known"] = False
                if item.get("evaluated") is True:
                    if finite(item.get("elapsed_s")):
                        bucket["host_s"] += item["elapsed_s"]
                    else:
                        bucket["host_known"] = False
        candidate_counts = buckets
    for kind, row in event_records(candidate_counts):
        candidate_rows.append([kind,
            pick(row.get("attempts"), row.get("attempted"), row.get("evaluated")) if row.get("evaluated_known", True) else None,
            pick(row.get("accepted"), row.get("accepted_count")) if row.get("accepted_known", True) else None,
            pick(row.get("skipped"), row.get("skipped_count")) if row.get("evaluated_known", True) else None,
            pick(row.get("host_s"), row.get("elapsed_s"), row.get("wall_s")) if row.get("host_known", True) else None, row.get("gpu_s")])
    formats = [[kind, counts.get(kind, 0) if isinstance(counts, dict) and counts else None] for kind in ("dense", "coo", "rsvd")]
    ranks = pick(compression.get("rsvd_rank_calls"), profile.get("rsvd_rank_calls"), instrumentation.get("rsvd_rank_calls"), {})
    rank_totals = {}
    for label, row in event_records(ranks):
        rank = pick(row.get("rank"), label)
        counts = pick(row.get("calls"), row.get("count"), 1 if row.get("rank") is not None else None)
        host_s, gpu_s = pick(row.get("host_s"), row.get("wall_s")), row.get("gpu_s")
        bucket = rank_totals.setdefault(str(rank), [rank, 0, 0., 0., True, True, True])
        for index, value, valid_index in ((1, counts, 4), (2, host_s, 5), (3, gpu_s, 6)):
            if finite(value):
                bucket[index] += value
            else:
                bucket[valid_index] = False
    rank_rows = [[r[0], r[1] if r[4] else None, r[2] if r[5] else None, r[3] if r[6] else None]
                 for r in rank_totals.values()]
    return formats, candidate_rows, rank_rows


def plot_compression(formats: list[list], candidates: list[list], batches: list[dict], output: Path,
                     errors: list[str]) -> bool:
    if not any(finite(row[1]) for row in formats):
        return False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        choose_font(plt)
    except ImportError:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    colors = ["#a0a7b0", "#3478ad", "#c46a26"]
    kinds = [row[0] for row in formats]
    if len(batches) > 1:
        x = list(range(1, len(batches) + 1))
        bottom = [0] * len(batches)
        for kind, color in zip(kinds, colors):
            values = [at(batch, "checkpoint_formats", kind) for batch in batches]
            # A missing batch count must not silently become a zero-height bar.
            if all(finite(value) for value in values):
                axes[0].bar(x, values, bottom=bottom, label=kind, color=color)
                bottom = [a + b for a, b in zip(bottom, values)]
        axes[0].set_xlabel("Operator batch (1-based)")
        axes[0].set_ylabel("Checkpoints actually saved in this batch")
        axes[0].legend()
    else:
        x = list(range(len(formats)))
        values = [row[1] if finite(row[1]) else float("nan") for row in formats]
        axes[0].bar(x, values, color=colors)
        axes[0].set_xticks(x, kinds)
        axes[0].set_ylabel("Checkpoints actually saved")
        for index, value in enumerate(values):
            if finite(value):
                axes[0].annotate(str(int(value)), (index, value), xytext=(0, 3), textcoords="offset points", ha="center")
    axes[0].set_title("Actual saved formats (H4)")
    if candidates:
        x = list(range(len(candidates)))
        width = .24
        for offset, column, name, color in ((-width, 1, "evaluated", "#3478ad"),
                                             (0., 2, "accepted", "#518a62"),
                                             (width, 3, "explicitly skipped", "#a0a7b0")):
            axes[1].bar([value + offset for value in x],
                        [row[column] if finite(row[column]) else float("nan") for row in candidates],
                        width, label=name, color=color)
        axes[1].set_xticks(x, [row[0] for row in candidates])
        axes[1].legend(fontsize=8)
        axes[1].set_ylabel("Observed candidate decisions")
    else:
        axes[1].text(.5, .5, "Candidate decisions not measured", ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set_title("Candidate evaluation is separate from final save")
    for axis in axes:
        axis.grid(axis="y", alpha=.15)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Compression counts include every executed operator batch and repeated H flow", fontsize=11)
    try:
        for suffix in ("png", "svg"):
            fig.savefig(output / f"compression_formats.{suffix}", dpi=180)
    finally:
        plt.close(fig)
    return True


def plot_stages(timings: dict, batches: list[dict], output: Path) -> bool:
    keys = ["forward_joint_s", "time_evo_s", "backward_pipeline_s"]
    if not any(finite(timings.get(key)) for key in keys) and not any(
            finite(at(batch, "timing", key)) for batch in batches for key in keys):
        return False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        choose_font(plt)
    except ImportError:
        return False
    labels = ["Forward H + O", "Physical time", "Reverse pipeline"]
    colors = ["#3478ad", "#518a62", "#c46a26"]
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    if batches:
        x = list(range(1, len(batches) + 1))
        bottom = [0.] * len(batches)
        for key, label, color in zip(keys, labels, colors):
            values = [at(batch, "timing", key) for batch in batches]
            if all(finite(value) for value in values):
                axis.bar(x, values, bottom=bottom, color=color, label=label)
                bottom = [a + b for a, b in zip(bottom, values)]
        walls = [batch.get("batch_wall_s") for batch in batches]
        if all(finite(value) for value in walls):
            axis.plot(x, walls, "ko", ms=4, label="Batch wall (incl. cleanup / other)")
        axis.set_xlabel("Operator batch (1-based)")
        axis.legend(fontsize=9)
    else:
        x = list(range(len(keys)))
        axis.bar(x, [timings.get(key) if finite(timings.get(key)) else float("nan") for key in keys], color=colors)
        axis.set_xticks(x, labels)
    axis.set_ylabel("Measured host stage wall time (s)")
    axis.set_title("Recorded completed stages; GPU event service times are reported separately")
    axis.grid(axis="y", alpha=.15)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    try:
        for suffix in ("png", "svg"):
            fig.savefig(output / f"stage_timings.{suffix}", dpi=180)
    finally:
        plt.close(fig)
    return True


COMPUTE_NAMES = {
    "_h_rhs": "H RHS（含 ETA 与 H 导数）",
    "_operator_rhs": "O RHS（反向实／虚部分别调用）",
    "ode_solve": "ODE 完整区间（包含 H / O RHS）",
    "physical_evolution": "物理时间演化",
    "hamiltonian_initialization": "Hamiltonian 初始化",
    "density_contribution": "密度与局部不平衡度归约",
    "tensor_cpu_d2h": "CUDA Tensor.cpu 输出bulk D2H",
    "numpy_tensor_h2d": "NumPy→CUDA torch.tensor bulk H2D",
    "_ex_helper_torch": "exchange mask初始化（包含子H2D）",
    "_no_helper_torch": "normal-order mask初始化（包含子H2D）",
}


def aggregate_compute(rows: list[dict], by_batch: bool = False) -> list[dict]:
    """Sum service intervals across calls without adding parent/child scopes."""
    metrics = ("count", "host_s", "gpu_s", "completed_gpu_calls", "failed_function_calls", "incomplete")
    buckets = {}
    for row in rows:
        key = (row.get("batch_index") if by_batch else None, row.get("stage"), row.get("function"), row.get("gpu_id"))
        target = buckets.setdefault(key, {"batch_index": key[0], "stage": key[1], "function": key[2], "gpu_id": key[3],
                                          **{metric: 0 for metric in metrics}})
        for metric in metrics:
            value = row.get(metric)
            target[metric] = target[metric] + value if finite(target[metric]) and finite(value) else None
    return list(buckets.values())


def compute_remainders(rows: list[dict]) -> list[list]:
    """Subtract complete, matched child scopes only; do not extrapolate gaps."""
    groups = {}
    for row in aggregate_compute(rows, by_batch=True):
        if row.get("function") in ("ode_solve", "_h_rhs", "_operator_rhs"):
            key = (row.get("batch_index"), row.get("stage"), row.get("gpu_id"))
            groups.setdefault(key, {})[row["function"]] = row
    output = []
    for (batch, stage, gpu), items in groups.items():
        if "ode_solve" not in items:
            continue
        parent, h, o = items["ode_solve"], items.get("_h_rhs"), items.get("_operator_rhs")
        required = [parent, h] + ([o] if stage in ("forward_joint", "backward_joint") else [])
        complete = all(isinstance(row, dict) and row.get("incomplete") == 0 and row.get("failed_function_calls") == 0
                       and row.get("completed_gpu_calls") == row.get("count") for row in required)
        gpu_rest = host_rest = None
        description = "子区间或完成状态缺失，不推导"
        if complete:
            h_gpu, h_host = h.get("gpu_s"), h.get("host_s")
            o_gpu, o_host = (o.get("gpu_s"), o.get("host_s")) if o else (0., 0.)
            if all(finite(value) for value in (parent.get("gpu_s"), h_gpu, o_gpu)):
                gpu_rest = parent["gpu_s"] - h_gpu - o_gpu
            if all(finite(value) for value in (parent.get("host_s"), h_host, o_host)):
                host_rest = parent["host_s"] - h_host - o_host
            description = "ODE 除已测 H/O 后的其余区间（非纯 kernel）"
            if (finite(gpu_rest) and gpu_rest < 0) or (finite(host_rest) and host_rest < 0):
                description = "出现负差值，仅作测量差异，不解释为负耗时"
        output.append([batch if batch is not None else "单次调用", stage, gpu, gpu_rest, host_rest, description])
    return output


def render_full_compute(lines: list[str], instrumentation: dict, result: dict) -> None:
    rows = instrumentation.get("compute_stage_totals", [])
    if not rows:
        lines.append("全程 H RHS／O RHS／ODE 内部区间：未测。下方存在的细缩样本不能代替全程累计。")
        return
    lines.append("以下计数覆盖采集器实际进入的全部调用，包含所有算符批次重复执行的 H；不是前 N 次抽样，也未作外推。GPU 秒是设备事件区间累计，host 秒是对应主机调用区间累计。")

    def measurements(row, include_batch=False):
        values = [row.get("stage"), COMPUTE_NAMES.get(row.get("function"), row.get("function")), row.get("gpu_id"),
                  row.get("count"), row.get("host_s"), row.get("gpu_s"), row.get("completed_gpu_calls"),
                  row.get("failed_function_calls"), row.get("incomplete")]
        return [row.get("batch_index") if row.get("batch_index") is not None else "单次调用", *values] if include_batch else values

    columns = ["阶段", "完整计时区间", "GPU", "进入调用数", "主机秒累计", "GPU秒累计", "GPU完整区间数", "函数失败数", "未完成GPU区间数"]
    totals = aggregate_compute(rows)
    table(lines, columns, [measurements(row) for row in totals])
    batch_ids = {row.get("batch_index") for row in rows if row.get("batch_index") is not None}
    if len(batch_ids) > 1:
        table(lines, ["批次（从0）", *columns], [measurements(row, True) for row in aggregate_compute(rows, by_batch=True)])
    lines.append("ODE 区间包含其内部 H RHS 和 O RHS；H RHS 又包含 ETA 与 H 导数。父子区间不能再次相加。反向 O RHS 的实部和虚部分别调用，因此其调用数通常是反向 NFE 的 2 倍；前 16 次 ETA／收缩样本与这里的完整 RHS 区间重叠。未完成区间没有外推补齐，GPU 秒只能代表已完成事件。")
    if instrumentation.get("bulk_transfers"):
        lines.append("初始化 mask 的完整区间包含 NumPy→CUDA 的 H2D 子区间；bulk_transfers 中的同一传输也列在本表，属于同一批事件，不能重复加总。")
    remainders = compute_remainders(rows)
    if remainders:
        table(lines, ["批次（从0）", "阶段", "GPU", "ODE减已测H/O：GPU秒", "ODE减已测H/O：主机秒", "差值范围"], remainders)
        lines.append("差值仅在同一批次／阶段／GPU 的父子区间均完整时计算，包含积分器运算、状态复制、等待、主机提交间隙与计时开销等，不能称为纯积分 kernel 时间，也不能直接作为独立墙钟阶段与其他事件累计相加。")
    native_nfe, native_solves = result.get("nfe", {}), result.get("ode_solves", {})
    if native_nfe or native_solves:
        counts = {}
        for row in totals:
            if finite(row.get("count")):
                key = (row.get("stage"), row.get("function"))
                counts[key] = counts.get(key, 0) + row["count"]
        table(lines, ["阶段", "原 NFE", "实测 H RHS 次数", "预期 O RHS 次数", "实测 O RHS 次数", "原 solve 次数", "实测 ODE 次数"],
              [[stage, native_nfe.get(stage), counts.get((stage, "_h_rhs")),
                (native_nfe[stage] * (2 if stage == "backward_joint" else 1)) if stage in native_nfe and stage != "recompute_h" else "不适用",
                counts.get((stage, "_operator_rhs")) if stage != "recompute_h" else "不适用",
                native_solves.get(stage), counts.get((stage, "ode_solve"))]
               for stage in ("forward_joint", "recompute_h", "backward_joint") if stage in native_nfe or stage in native_solves])
    timer = instrumentation.get("compute_stage_timer", {})
    if timer:
        table(lines, ["完整区间计时器指标", "值"], [[key, value] for key, value in timer.items()])
        lines.append("事件池满时的 backpressure_host_s 是采集器引入并单独记录的主机等待；它已影响本次实测运行，不从总墙钟中事后扣除。事件池峰值是计时对象数量，不是 GPU tensor 显存字节。")


def status_description(doc: dict, status: dict, profile: dict, config: dict, result: dict) -> tuple[str, str]:
    state = str(pick(status.get("state"), doc.get("status"), doc.get("state"), profile.get("state"), "unknown"))
    mode = str(pick(profile.get("mode"), config.get("mode"), config.get("run_mode"), doc.get("mode"), "")).lower()
    capacity = "probe" in mode or "capacity" in mode or bool(pick(doc.get("capacity_probe"), config.get("probe"), config.get("capacity_probe"), profile.get("capacity_probe"), False))
    validation = bool(pick(config.get("validation_only"), config.get("smoke"), False))
    converged = pick(result.get("converged"), at(doc, "forward", "converged"), status.get("converged"))
    full = pick(doc.get("full_flow_completed"), doc.get("completed"), profile.get("full_flow_completed"),
                state == "complete" and result.get("converged") is True)
    if capacity:
        failed = state in ("failed", "error", "oom") or doc.get("completed") is False
        return "容量探测失败／正式实测未完成" if failed else "容量探测完成／非正式收敛测试", f"运行状态 `{state}`；只用于判断容量与启动条件，不能作为 n=49 完整收敛性能结论。"
    if validation:
        return "验证运行", f"运行状态 `{state}`；仅验证采集器或短流程，不能作为完整收敛性能结论。"
    if converged is True and full is True and state in ("complete", "completed", "success", "converged", "formal_converged_completed"):
        return "完整收敛", "本次已满足记录的非对角元收敛条件，并完成物理时间演化和反向阶段。"
    if state in ("failed", "error", "oom", "capacity_failed", "nonfinite_output") or status.get("error"):
        return "失败／未完成", f"运行状态 `{state}`；仅报告失败前实际取得的数据，未执行或未完成阶段标为“未测”。"
    if converged is True:
        return "正向已收敛／全流程待确认", f"运行状态 `{state}`；正向收敛已记录，物理演化及反向是否完成尚未证实。"
    return "未确认收敛／未完成", f"运行状态 `{state}`；不能把到达网格终点或流时间上限解释为非对角元达标。"


def render_reverse_batches(lines: list[str], config: dict, result: dict,
                           progress_events: list[dict]) -> None:
    """Separate persistent site coverage from the ODE's per-segment work size."""
    batch_size = pick(result.get("reverse_operator_batch_size"),
                      config.get("reverse_operator_batch_size"))
    if batch_size is None:
        return
    heading(lines, "反向检查点段内算符分批")
    table(lines, ["项目", "值"], [
        ["正向每卡完整 O 数", result.get("forward_batch_sizes")],
        ["正向 site 范围 [lo,hi)", result.get("forward_batch_ranges")],
        ["每次反向 ODE 的算符数上限", batch_size],
        ["每段实际 O 小批 site 范围 [lo,hi)", result.get("reverse_operator_batch_ranges")],
        ["每段 O 小批数", result.get("reverse_operator_batch_count")],
        ["反向执行顺序", result.get("reverse_operator_batch_policy")],
        ["反向 O 驻留位置", result.get("reverse_operator_storage")],
        ["O CPU 换入换出字节", result.get("operator_cpu_swap_bytes")],
        ["反向结束时每卡完整 O 数", result.get("reverse_batch_sizes")],
        ["反向结束时各卡 site 覆盖", result.get("reverse_batch_site_ids")],
        ["反向 H 端点检查启用", result.get("check_backward_h")],
        ["反向 H 端点检查范围", pick(result.get("backward_h_check_scope"),
                                        at(result, "diagnostics", "backward_h_check_scope"))],
    ])
    lines.append("该模式在重建一段 H 后，依次让各个 O 小批完成这一段，再处理下一段 H。"
                 "全部 O 状态常驻 GPU，正向流与 H 段重建由各小批共享；"
                 "每个小批在每个网格小步都从相同的 H 右端锚点开始。"
                 "完整 O 数记录覆盖范围，反向小批上限记录单次 ODE 的工作量。"
                 "反向 H/O 联合 RHS 会随小批分别执行，H 段重建本身不会按 O 小批重复。")
    observed = [row for row in progress_events if row.get("phase") in (
        "reverse_batch_start", "reverse_batch_complete")]
    if not observed:
        return
    first = observed[0]
    first_key = (first.get("batch_index"), first.get("segment_index"), first.get("gpu_id"))
    first_segment = [row for row in observed if
        (row.get("batch_index"), row.get("segment_index"), row.get("gpu_id")) == first_key]
    table(lines, ["首个观测 H 段", "O 小批（从0）", "回调", "O 数", "site", "流水线经过秒", "NFE", "GPU allocated / reserved / peak（bytes）"], [
        [row.get("segment_index"), row.get("reverse_batch_index"), row.get("phase"),
         row.get("reverse_batch_size"), row.get("reverse_batch_site_ids"), row.get("elapsed_s"),
         row.get("nfe"), row.get("gpu_memory_at_callback")]
        for row in first_segment])
    lines.append("上表来自首个观测 H 段的主机回调；complete 表示该小批的计算与写回已经提交，"
                 "不表示 CUDA 流已同步完成。回调显存读取不重置峰值。"
                 "完整段／小批记录见 progress.jsonl；memory_samples.csv 的 reverse_segment_index、"
                 "reverse_batch_index 与 reverse_batch_site_ids 可定位采样曲线中的工作范围。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One saved case directory (no GPU work)")
    parser.add_argument("--validation", type=Path, help="Optional explicit validation.json to include with its own scope")
    args = parser.parse_args()
    case = args.input.expanduser().resolve()
    if not case.is_dir():
        parser.error(f"input directory does not exist: {case}")
    errors: list[str] = []
    documents = {name: read_json(case / name, errors) for name in
                 ("result.json", "status.json", "config.json", "profile.json", "profiling.json", "manifest.json", "environment.json", "launch.json", "validation.json")}
    if args.validation:
        documents["validation.json"] = read_json(args.validation.expanduser().resolve(), errors)
    doc = documents["result.json"]
    result = doc.get("result", doc)
    if not isinstance(result, dict):
        result = {}
    profile = dict(doc)
    profile.update(pick(doc.get("profile"), documents["profile.json"] or None, documents["profiling.json"] or None, {}))
    saved_config = documents["config.json"]
    config = pick(doc.get("config"), saved_config.get("config"), saved_config or None, profile.get("config"), {})
    instrumentation = profile.get("instrumentation", {})
    batches = result.get("operator_batch_records", [])
    progress_events = (read_rows(case / "progress.jsonl", errors)
        if doc.get("completed") is False or pick(result.get("reverse_operator_batch_size"),
                                                config.get("reverse_operator_batch_size")) is not None
        else [])
    recovered_batches = False
    if not batches and doc.get("completed") is False and (case / "progress.jsonl").exists():
        captures = {}
        for event in progress_events:
            record = event.get("batch_record")
            if event.get("phase") == "operator_batch_complete" and isinstance(record, dict):
                captures[record.get("batch_index", event.get("batch_index"))] = record
        if captures:
            batches = [captures[key] for key in sorted(captures)]
            result = dict(result, operator_batch_records=batches)
            recovered_batches = True
    status = documents["status.json"]
    environment = dict(pick(profile.get("environment"), doc.get("environment"), documents["environment.json"] or None,
                       documents["manifest.json"].get("environment"), {}))
    for key in ("python", "python_version", "host", "platform", "versions", "cuda_runtime", "gpus", "solver", "effective_grid", "loaded_flow_file"):
        if key in profile:
            environment[key] = profile[key]
    raw_files = sorted(p for p in case.iterdir() if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".log", ".txt", ".npz"))
    memory = []
    memory_source = None
    for name in ("memory.csv", "memory_timeline.csv", "memory_samples.csv", "memory.jsonl", "memory_timeline.jsonl"):
        if (case / name).exists():
            memory_source = name
            memory = normalize_memory(read_rows(case / name, errors))
            break
    if not memory:
        rows = pick(profile.get("memory_samples"), profile.get("memory_timeline"), doc.get("memory_samples"), [])
        if isinstance(rows, list):
            memory = normalize_memory(rows)
    label, explanation = status_description(doc, status, profile, config, result)
    device_rows = read_rows(case / "device_samples.csv", errors)
    plotted = plot_memory(memory, case, label, errors, device_rows, doc.get("final_gpu_memory", {}))
    lines = ["# flow_imb_memory_pipeline 收敛与性能实测报告", "",
             f"状态：**{label}**。{explanation}", "",
             "本报告只汇总此目录的本次原始采集；没有执行新的模拟，也不混入历史运行。缺失数据写“未测”，实测为零才写 0。",
             "",
             f"报告生成时间：{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')}。",
             f"数据目录：`{case}`。"]
    heading(lines, "参数与停止条件")
    forward = doc.get("forward", {})
    model = pick(doc.get("effective_model"), config.get("model"), {})
    n = pick(config.get("n"), model.get("n"))
    inferred_L = math.isqrt(n) if isinstance(n, int) and n >= 0 and math.isqrt(n) ** 2 == n and config.get("dim") == 2 else None
    settings = [
        ["实现", pick(config.get("implementation"), "flow_imb_memory_pipeline")],
        ["L", pick(config.get("L"), config.get("lattice_L"), inferred_L)],
        ["n", n],
        ["物理时间 t", pick(config.get("t_val"), config.get("t"), model.get("t_val"))],
        ["实际流时间网格", doc.get("effective_grid")],
        ["GPU", pick(config.get("gpu_ids"), result.get("gpu_ids"))],
        ["模型与seed", pick(model or None, config.get("model_parameters"), config.get("hamiltonian"))],
        ["H2 非对角阈值", pick(result.get("h2_cutoff"), config.get("cutoff"), model.get("cutoff"))],
        ["H4 非对角阈值", pick(result.get("h4_cutoff"), config.get("h4_cutoff"))],
        ["H2 终值", pick(result.get("H2_offdiag_max"), forward.get("h2_offdiag_max"), at(doc, "latest_progress", "h2_offdiag_max"))],
        ["H4 终值", pick(result.get("H4_offdiag_max"), forward.get("h4_offdiag_max"), at(doc, "latest_progress", "h4_offdiag_max"))],
        ["实际收敛", pick(result.get("converged"), forward.get("converged"), at(doc, "latest_progress", "converged"), status.get("converged"))],
        ["停止原因", pick(result.get("flow_termination_reason"), forward.get("termination_reason"), at(doc, "latest_progress", "termination_reason"), status.get("reason"))],
        ["终点流时间 l", pick(result.get("flow_time_reached"), forward.get("flow_time"), at(doc, "latest_progress", "flow_time"))],
        ["已执行网格区间", pick(result.get("steps_evolved"), forward.get("step"), at(doc, "latest_progress", "step"))],
        ["求解器 / rtol / atol", pick(doc.get("solver"), {k: config[k] for k in ("solver", "rtol", "atol", "ode_error_control") if k in config} or None)],
        ["checkpoint 参数", {k: pick(config.get(k), result.get(k)) for k in ("ckpt_step", "compression", "checkpoint_compression", "compression_queue_size", "segment_slots", "max_segment_slots")
                                   if pick(config.get(k), result.get(k)) is not None} or None],
        ["开始时间（上海）", time_label(pick(doc.get("started_at"), config.get("started_at"), status.get("started_at")))],
        ["结束时间（上海）", time_label(pick(doc.get("finished_at"), status.get("completed_at"), status.get("failed_at")))],
    ]
    table(lines, ["项目", "本次值"], settings)
    lines.append("`t` 是物理演化时间；`l` 是对角化流时间。报告按保存的非对角元判定收敛。若只配置 H2 阈值，H4 终值作为观测量，不把它额外解释为已达标。")
    render_reverse_batches(lines, config, result, progress_events)
    if batches or pick(config.get("operator_batch_size"), result.get("operator_batch_size")) is not None:
        heading(lines, "单卡算符分批的执行范围")
        table(lines, ["项目", "值"], [
            ["每批算符数上限", pick(result.get("operator_batch_size"), config.get("operator_batch_size"))],
            ["已完成批次记录数", len(batches) if batches else None],
            ["逻辑单条 H 轨迹网格区间", pick(result.get("logical_steps_evolved"), result.get("steps_evolved"))],
            ["逻辑单条 H 轨迹 checkpoint 数", pick(result.get("logical_checkpoint_count"), batches[0].get("checkpoint_count") if batches else None)],
            ["所有实际执行批次 checkpoint 保存总数", result.get("checkpoint_count")],
        ])
        lines.append("每批只分配该批格点的 O，并重新执行 H 正向流、物理演化及反向重算。本报告的阶段时间、NFE、ODE、压缩次数和传输量包含所有实际执行批次的重复 H 成本。逻辑 checkpoint 数只描述一条共同 H 轨迹，不能替代实际保存总次数；失败或重试产生的观测按其采集范围另列。")
        if recovered_batches:
            lines.append("本次全流程失败；下列批次记录从 operator_batch_complete 事件恢复，只包含完成批次。失败批次的未返回阶段不能补成 0；压缩和CPU交换采集器可能已包含该失败批次已实际执行的部分。")
        if result.get("aggregation_scope"):
            table(lines, ["聚合字段范围", "值"], [[key, value] for key, value in result["aggregation_scope"].items()]
                  if isinstance(result["aggregation_scope"], dict) else [["aggregation_scope", result["aggregation_scope"]]])
        if batches:
            table(lines, ["批次（从0）", "site范围[lo,hi)", "批次墙钟秒", "正向秒", "物理演化秒", "反向秒", "checkpoint实际数", "最终格式数", "收敛", "H2非对角终值"],
                  [[batch.get("batch_index", index), batch.get("operator_site_range"), batch.get("batch_wall_s"),
                    at(batch, "timing", "forward_joint_s"), at(batch, "timing", "time_evo_s"), at(batch, "timing", "backward_pipeline_s"),
                    batch.get("checkpoint_count"), batch.get("checkpoint_formats"), batch.get("converged"), batch.get("H2_offdiag_max")]
                   for index, batch in enumerate(batches)])
            table(lines, ["批次（从0）", "NFE", "ODE solve 次数", "实际传输统计（原字段单位）"],
                  [[batch.get("batch_index", index), batch.get("nfe"), batch.get("ode_solves"), batch.get("transfers")]
                   for index, batch in enumerate(batches)])
    failure = pick(doc.get("error"), status.get("error"))
    if failure:
        lines.extend(["", "失败记录：", "", "```text", str(failure).rstrip(), "```"])
        oom_lines = [line for line in str(doc.get("traceback", "")).splitlines()
                     if "OutOfMemoryError" in line or "CUDA out of memory" in line]
        if oom_lines:
            lines.extend(["", "底层容量错误：", "", "```text", "\n".join(oom_lines), "```"])
        if (case / "failure_traceback.txt").exists():
            lines.extend(["", "[完整失败栈](failure_traceback.txt)"])
        lines.extend(["", "正式收敛的压缩次数、完整阶段耗时和完整内存曲线尚未取得；以下仅为本次实际执行范围内的观测。"])

    heading(lines, "阶段耗时")
    timings = pick(result.get("timing"), profile.get("timing"), {})
    timing_rows = [["测试总经过时间（失败时含失败前执行与清理）", pick(doc.get("wall_s"), doc.get("elapsed_s"), profile.get("wall_s"), status.get("wall_s"), status.get("elapsed_s")), "host wall"],
                   ["流水线调用完整墙钟", doc.get("pipeline_wall_s"), "仅函数成功返回后记录"]]
    for key, value in flatten(timings).items():
        timing_rows.append([STAGE_NAMES.get(key, key), value, "GPU event" if "gpu_s" in key else "原实现计时"])
    if not timings:
        timing_rows.extend([[STAGE_NAMES[key], None, None] for key in ("forward_joint_s", "time_evo_s", "backward_pipeline_s")])
    table(lines, ["阶段／统计键", "秒", "计时口径"], timing_rows)
    if plot_stages(timings, batches, case):
        lines.extend(["![已测主要阶段墙钟耗时](stage_timings.png)", "", "[阶段耗时 SVG](stage_timings.svg)", ""])
    lines.append("流水线的计算、传输和多 GPU 会重叠；设备事件累计值、主机提交区间和阶段墙钟不能直接相加，也不应将它们相加推算总耗时。GPU event 表示同一设备流中两个 CUDA event 的间隔，可能包含流等待或主机提交空隙，不等于 kernel 活跃时间。")
    if batches:
        lines.append("分批模式中 operator_batch_overhead_s 是 wrapper 总墙钟减各批函数 total_s 累计，包含清理、CPU 合并／校验和回调；operator_batch_cleanup_s 是 overhead 的子集，不能再次相加。batch_wall_s 包含该批清理和CPU校验，completion 回调自身写盘计入 wrapper 总墙钟。")
    heading(lines, "计算细分（GPU event）")
    render_full_compute(lines, instrumentation, result)
    events = pick(profile.get("gpu_events"), profile.get("gpu_event_timings"), profile.get("events"), result.get("gpu_event_timings"), {})
    rows = []
    for key, row in event_records(events):
        rows.append([key, pick(row.get("device"), row.get("gpu")), pick(row.get("calls"), row.get("count")),
                     pick(row.get("gpu_s"), row.get("total_gpu_s"), row.get("total_s")),
                     pick(row.get("host_s"), row.get("wall_s")), row.get("meaning")])
    if rows:
        table(lines, ["其他事件标签", "设备", "调用次数", "GPU 秒", "主机秒", "说明"], rows)
    samples = instrumentation.get("compute_samples", [])
    if samples:
        lines.extend(["", "以下是每个阶段／函数／设备／scope 的前 N 次样本，**不是阶段总耗时，不能外推全流程耗时**。ETA 总区间包含其内部收缩，与 inside_eta 的子项重叠。"])
        table(lines, ["阶段", "函数", "GPU", "scope", "完整样本数", "样本 GPU 秒合计", "样本均值秒", "未完成事件数"],
              [[row.get("stage"), row.get("function"), row.get("gpu_id"), row.get("scope"), row.get("measured_calls"),
                row.get("sampled_gpu_s"), row.get("sampled_mean_gpu_s"), row.get("incomplete_events")] for row in samples])
    if instrumentation.get("ode_calls_observed"):
        table(lines, ["已进入 ODE 求解的阶段", "调用次数（含可能失败的调用）"],
              [[key, value] for key, value in instrumentation["ode_calls_observed"].items()])

    heading(lines, "压缩的实际使用次数")
    formats, candidates, rank_calls = compression_summary(profile, result)
    table(lines, ["最终保存格式", "checkpoint 数"], formats)
    if plot_compression(formats, candidates, batches, case, errors):
        lines.extend(["![所有实际批次压缩格式与候选计数](compression_formats.png)", "", "[压缩计数 SVG](compression_formats.svg)", ""])
    lines.append("“最终保存”是后续回放真正使用的格式；候选编码的尝试、通过误差检查和最终被选中是不同计数。H2 保留 dense，格式名称描述 H4；不能把所有 checkpoint 都额外计成一次 dense 压缩。")
    table(lines, ["候选方法", "实际评估次数", "通过检查次数", "显式跳过次数", "主机秒", "GPU 秒"], candidates or [[None] * 6])
    table(lines, ["rSVD 尝试 rank", "因子分解调用数", "主机秒", "GPU 秒"], rank_calls or [[None] * 4])
    writer = pick(result.get("checkpoint_writer_metrics"), profile.get("checkpoint_writer_metrics"), {})
    if not writer and instrumentation.get("checkpoint_writer_metrics_captured"):
        writer = instrumentation["checkpoint_writer_metrics_captured"][-1]
    writer_rows = [[key, value] for key, value in flatten(writer).items()]
    if writer_rows:
        table(lines, ["checkpoint writer 指标", "值（原始字段单位）"], writer_rows)
    lines.append("若计数器包含压缩设备校准／预热，须按原始数据中的 scope 单独辨认；不能把校准产生的调用当作正式 checkpoint 最终保存次数。")

    heading(lines, "数据传输与 CPU 内存交换")
    transfers = pick(profile.get("transfer_events"), profile.get("transfers"), {})
    transfer_rows = []
    for key, row in event_records(transfers):
        transfer_rows.append([key, pick(row.get("calls"), row.get("count")), row.get("bytes"),
                              pick(row.get("host_s"), row.get("wall_s")), row.get("gpu_s"), row.get("scope")])
    table(lines, ["传输标签／方向", "次数", "字节", "主机秒", "GPU 秒", "范围"], transfer_rows or [[None] * 6])
    bulk = instrumentation.get("bulk_transfers", [])
    if bulk:
        table(lines, ["批次（从0）", "方向", "阶段／函数", "GPU", "调用数", "有载荷调用数", "已测字节", "主机秒", "GPU秒", "完整GPU区间", "失败数", "未完成事件"],
              [[row.get("batch_index") if row.get("batch_index") is not None else "单次调用", row.get("direction"),
                str(row.get("stage")) + "/" + str(row.get("function")), row.get("gpu_id"), row.get("count"), row.get("calls_with_payload"),
                row.get("bytes"), row.get("host_s"), row.get("gpu_s"), row.get("completed_gpu_calls"),
                row.get("failed_function_calls"), row.get("incomplete")] for row in bulk])
        if instrumentation.get("bulk_transfer_scope"):
            lines.append("bulk 测量范围：" + str(instrumentation["bulk_transfer_scope"]))
        lines.append("此处bulk数据也在compute_stage_totals出现，不能再次相加；与原生checkpoint copy_／.to传输单列。float／bool／item标量同步和Python list时间控制等小传输没有独立bytes／带宽归因，其等待仍留在外围ODE／RHS及主机控制区间中。bulk字节不代表物理PCIe／NVLink全部流量。")
    cpu_copies = instrumentation.get("cpu_memory_exchange", {})
    if cpu_copies:
        table(lines, ["CPU 交换方向", "次数", "字节", "主机秒"],
              [[key, row.get("count"), row.get("bytes"), row.get("host_s")] for key, row in cpu_copies.items()])
    original_transfers = result.get("transfers", {})
    if original_transfers:
        table(lines, ["原实现传输统计", "值（原始字段单位）"], [[key, value] for key, value in flatten(original_transfers).items()])
    explicit_copy_rows = [
        ["D2H GPU event", pick(at(timings, "checkpoint_d2h_gpu_s"),
                               sum(row["d2h_gpu_s"] for row in writer.get("checkpoints", []) if finite(row.get("d2h_gpu_s")))
                               if any(finite(row.get("d2h_gpu_s")) for row in writer.get("checkpoints", [])) else None)],
        ["H2D GPU event", at(timings, "h2d_copy_gpu_s")],
        ["D2D GPU event", at(timings, "d2d_copy_gpu_s")],
        ["CPU pinned → pageable copy", pick(at(cpu_copies, "pinned_to_pageable", "host_s"), writer.get("pageable_copy_s"))],
        ["CPU pageable → pinned copy", pick(at(cpu_copies, "pageable_to_pinned", "host_s"), writer.get("pinned_copy_s"), at(profile, "cpu_copies", "pageable_to_pinned_s"))],
    ]
    table(lines, ["交换路径", "已测秒数"], explicit_copy_rows)
    if writer.get("checkpoints"):
        writer_detail = writer["checkpoints"]
        table(lines, ["checkpoint step", "编码主机秒", "D2H主机提交秒", "D2H GPU秒", "pinned分配秒", "CPU交换区间秒", "完成等待秒", "载荷字节"],
              [[r.get("step"), r.get("encode_s"), r.get("d2h_submit_host_s"), r.get("d2h_gpu_s"), r.get("pinned_allocate_s"),
                r.get("pageable_copy_s"), r.get("completion_wait_s"), r.get("payload_bytes")] for r in writer_detail])
        lines.append("writer 的 pageable_copy_s 是整个 CPU 转储代码区间（可能含分配等开销）；copy_ 采集的 pinned → pageable 是底层复制调用区间，两者口径不同，不相加。")
    lines.append("CPU pinned/pageable copy 是主机内存拷贝，与 PCIe/NVLink 传输分列。H2D/D2H 的主机调用耗时不是设备传输耗时；同步等待也不等于带宽时间。未采集方向仍写“未测”。")

    heading(lines, "显存与内存占用")
    if plotted:
        lines.extend(["![本次显存与内存采样曲线](memory_timeline.png)", "", "[SVG 矢量图](memory_timeline.svg)", ""])
    else:
        lines.append("内存曲线未生成：没有有效内存时间样本或当前环境缺少 matplotlib。")
    if memory:
        lines.append(f"本图只有本次已执行范围内的 {len(memory)} 个时间点，覆盖 {number(memory[0]['elapsed_s'])}–{number(memory[-1]['elapsed_s'])} 秒；失败／探测运行不代表完整收敛流程的占用曲线。")
    peaks = pick(profile.get("peak_memory"), doc.get("peak_memory"), {})
    final_gpu = doc.get("final_gpu_memory", {})
    global_allocated = {key: value.get("peak_allocated_bytes") for key, value in final_gpu.items()} or None
    global_reserved = {key: value.get("peak_reserved_bytes") for key, value in final_gpu.items()} or None
    peak_rows = [["CUDA allocator 峰值 allocated bytes", pick(result.get("peak_allocated_bytes"), doc.get("peak_allocated_bytes"), peaks.get("allocated_bytes"), global_allocated)],
                 ["CUDA allocator 峰值 reserved bytes", pick(result.get("peak_reserved_bytes"), doc.get("peak_reserved_bytes"), peaks.get("reserved_bytes"), global_reserved)],
                 ["进程 RSS 采样最大 bytes", measured_peak(memory, "cpu_rss_bytes")],
                 ["CPU H 登记载荷采样最大 bytes", measured_peak(memory, "cpu_h_payload_bytes")],
                 ["CPU O 登记载荷采样最大 bytes", measured_peak(memory, "cpu_o_payload_bytes")],
                 ["样本数", len(memory) if memory else None],
                 ["内存原始记录", memory_source]]
    if final_gpu:
        peak_rows = [row for row in peak_rows if not row[0].startswith("CUDA allocator") or row[1] is not None]
    for device, values in final_gpu.items():
        peak_rows.extend([[f"GPU{device} allocator allocated 高水位 bytes", values.get("peak_allocated_bytes")],
                          [f"GPU{device} allocator reserved 高水位 bytes", values.get("peak_reserved_bytes")]])
    for device in gpu_ids(memory):
        for metric, name in (("allocated_bytes", "allocated"), ("reserved_bytes", "reserved"),
                             ("h_payload_bytes", "H 登记载荷"), ("o_payload_bytes", "O 登记载荷")):
            peak_rows.append([f"GPU{device} {name} 采样最大 bytes", measured_peak(memory, f"gpu{device}_{metric}")])
    table(lines, ["内存指标", "值"], peak_rows)
    if doc.get("global_gpu_peak_scope"):
        lines.append("全程峰值计数口径：" + str(doc["global_gpu_peak_scope"]))
    if doc.get("batch_gpu_peaks"):
        table(lines, ["批次（从0）", "site范围", "该批allocator高水位（bytes）"],
              [[row.get("batch_index"), row.get("operator_site_range"), row.get("gpu_memory")] for row in doc["batch_gpu_peaks"]])
    lines.append("采样曲线和采样最大值可能遗漏瞬时峰值；CUDA allocator max_memory_* 才是已登记的 allocator 高水位。H/O 曲线只统计采集器已登记且去重的 tensor storage／checkpoint 载荷；H/O 共享的混合底层 storage、ODE/RHS 临时 tensor、压缩工作区、库工作区、allocator 缓存和其他对象可能未分摊。H + O 不代表总 allocated，也不代表 RSS。RSS 包含进程实际驻留页，VMS 为虚拟地址空间，均不可与 CUDA 显存相加当作同一种内存。NVML 是物理整卡占用（含其他进程／CUDA context），logical GPU 与 physical GPU 的映射以环境变量和硬件 UUID 为准。")

    validation = pick(doc.get("validation"), documents["validation.json"] or None, {})
    if validation:
        heading(lines, "分批数值与采集器验证")
        lines.append("以下验证仅覆盖记录列出的规模、时间、batch size 和容差。小规模通过不替代 n=49、t=10 的实际收敛，也不保证长时间累计误差相同。")
        table(lines, ["验证总体字段", "值"], [[key, validation[key]] for key in
              ("scope", "completed", "passed", "formal_n49_measurement", "config", "grid", "solver", "error") if key in validation])

        def comparison_max(item, names):
            values = [row.get("max_abs_error") for key, row in item.get("comparisons", {}).items()
                      if key in names or any(key.startswith(name) for name in names)]
            return max(value for value in values if finite(value)) if any(finite(value) for value in values) else None

        table(lines, ["n", "t", "batch size", "所有比较通过", "H最大绝对差", "Density绝对差", "Imbalance绝对差", "O最大绝对差", "t0 identity通过", "范围覆盖通过"],
              [[item.get("n"), item.get("t_val"), item.get("batch_size"), item.get("passed"),
                comparison_max(item, ("H0_diag", "Hint")), comparison_max(item, ("Density",)),
                comparison_max(item, ("Imbalance",)), comparison_max(item, ("operators.",)),
                at(item, "t0_identity", "passed"), item.get("ranges_passed")]
               for item in validation.get("cases", [])])
        for key in ("cleanup", "invalid_batch_sizes"):
            if key in validation:
                table(lines, ["其他验证", "实测值"], [[key, validation[key]]])
        control = validation.get("control_instrumentation", {})
        if control:
            table(lines, ["采集器on/off验证", "实测值"], [[key, value] for key, value in control.items() if key != "instrumentation"])
            lines.append("on/off 墙钟比只来自一次预热后的短网格配对，包含调度与缓存噪声，不外推为 n=49 全程采集开销。")
        if args.validation:
            validation_path = args.validation.expanduser().resolve()
            lines.append(f"验证原始数据：[{validation_path.name}]({validation_path})；SHA-256 `{hashlib.sha256(validation_path.read_bytes()).hexdigest()}`。")

    heading(lines, "环境、来源与复现")
    renderer_path = Path(__file__).resolve()
    table(lines, ["报告渲染器（独立于模拟源码）", "值"], [
        ["文件", str(renderer_path)],
        ["SHA-256", hashlib.sha256(renderer_path.read_bytes()).hexdigest()],
    ])
    env_rows = [[key, value] for key, value in flatten(environment).items()]
    if environment.get("gpus"):
        env_rows.append(["GPU 硬件", environment["gpus"]])
    env_rows.extend([[key, config[key]] for key in ("python", "torch_version", "cuda_version", "flow_source_sha256", "grid_sha256", "onsite_sha256") if key in config])
    table(lines, ["软件／硬件／哈希", "值"], env_rows or [[None, None]])
    if documents["launch.json"]:
        table(lines, ["额外启动参数（launch.json）", "实际值"],
              [[key, value] for key, value in documents["launch.json"].items()])
    manifest = documents["manifest.json"]
    sources = pick(config.get("source_hashes"), profile.get("source_hashes"), profile.get("source_sha256"), manifest.get("sources"), {})
    if sources:
        table(lines, ["源文件", "SHA-256"], [[key, value] for key, value in sources.items()])
    command = pick(config.get("reproduce_command"), profile.get("reproduce_command"), manifest.get("reproduce_command"),
                   config.get("command"), profile.get("command"))
    if isinstance(command, list):
        command = shlex.join([str(pick(doc.get("python"), "python3")), *(str(part) for part in command)])
    lines.extend(["", "原始测试复现命令：", "", "```text", cell(command), "```", "",
                  "从已保存数据重建本报告（不会执行 GPU 计算）：", "", "```sh",
                  "python3 test_memory_pipeline/scripts/render_converged_profile.py --input " + shlex.quote(str(case)) +
                  (" --validation " + shlex.quote(str(args.validation.expanduser().resolve())) if args.validation else ""), "```"])
    heading(lines, "原始数据")
    if raw_files:
        rows = []
        for path in raw_files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append([f"[{path.name}]({path.name})", path.stat().st_size, digest])
        table(lines, ["文件", "字节", "SHA-256"], rows)
    else:
        lines.append("未发现 JSON/JSONL/CSV/log 原始文件。")
    if errors:
        heading(lines, "报告读取与绘图限制")
        lines.extend(f"- {error}" for error in errors)
    lines.append("")
    (case / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(case / "REPORT.md"), "classification": label,
                      "memory_samples": len(memory), "memory_plot": plotted, "warnings": errors}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
