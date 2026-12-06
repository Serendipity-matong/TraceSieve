"""Synchronous model checkpoint save span extractor (D2H copy + serialization/write)."""

from __future__ import annotations

import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from ..core.frames import normalize_frame_name
from ..core.intervals import merge_intervals
from ..schema import CheckpointProfile, CheckpointSaveRecord
from .common import infer_main_pid

_ACTIVATION_CKPT_EXCLUSIONS = (
    "utils/checkpoint.py",
    "utils\\checkpoint.py",
    "checkpoint_wrapper",
    "checkpointfunction",
    "activation_checkpoint",
    "grad_checkpoint",
    "recompute",
)
_TORCH_SERIALIZE_SAVE_RE = re.compile(r"serialization\.py.*:\s*(?:_legacy_|_)?save\b", re.IGNORECASE)
_PROFILER_STEP_RE = re.compile(r"^ProfilerStep#(\d+)$")
_CKPT_SAVE_KEYWORDS = (
    "save_checkpoint",
    "_save_checkpoint",
    "save_ckpt",
    "dump_checkpoint",
    "save_state_dict",
    "write_checkpoint",
    "checkpoint_save",
    "torch.save",
    "dcp.save",
    "dist_cp.save",
)
_IO_WRITE_KEYWORDS = (
    "bufferedwriter.write",
    "fileio.write",
    "write_record",
    "zipfile",
    "pickle",
    "os.fsync",
    "posix.write",
    "io.write",
    "pytorchfilewriter",
)


def _is_checkpoint_save_name(name: str) -> bool:
    low = name.lower()
    if any(ex in low for ex in _ACTIVATION_CKPT_EXCLUSIONS):
        return False
    if any(k in low for k in _CKPT_SAVE_KEYWORDS):
        return True
    if _TORCH_SERIALIZE_SAVE_RE.search(name):
        return True
    return False


def _is_io_write_op(name: str) -> bool:
    low = name.lower()
    if any(k in low for k in _IO_WRITE_KEYWORDS):
        return True
    if ("bufferedwriter" in low or "fileio" in low) and "write" in low:
        return True
    return False


def extract_checkpoint_profile(
    events: List[Dict[str, Any]],
    main_pid: Optional[str] = None,
) -> CheckpointProfile:
    """Detect synchronous model checkpoint save spans on the training main process."""
    resolved_main = main_pid or infer_main_pid(events)
    candidates: List[Tuple[float, float, str]] = []
    step_spans: List[Tuple[int, float, float]] = []
    gpu_d2h_spans: List[Tuple[float, float]] = []
    cpu_d2h_spans: List[Tuple[float, float]] = []
    write_spans: List[Tuple[float, float]] = []

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur <= 0:
            continue
        ts = float(ev.get("ts", 0.0) or 0.0)
        end = ts + dur
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        pid = str(ev.get("pid", ""))

        if cat == "gpu_memcpy":
            low = name.lower()
            if "dtoh" in low or "d2h" in low:
                gpu_d2h_spans.append((ts, end))
            continue

        if resolved_main is not None and pid and pid != resolved_main:
            continue

        if cat in ("user_annotation", "cpu_op") and name.startswith("ProfilerStep#"):
            m = _PROFILER_STEP_RE.match(name)
            if m:
                step_spans.append((int(m.group(1)), ts, end))

        if cat in ("python_function", "user_annotation", "cpu_op"):
            if dur >= 5_000.0 and _is_checkpoint_save_name(name):
                candidates.append((ts, end, normalize_frame_name(name)))
            if _is_io_write_op(name):
                write_spans.append((ts, end))
            elif cat == "cpu_op" and name.lower() in ("aten::_to_copy", "aten::to", "aten::copy_"):
                cpu_d2h_spans.append((ts, end))
        elif cat in ("cuda_runtime", "cuda_driver", "hip_runtime") and "memcpy" in name.lower():
            cpu_d2h_spans.append((ts, end))

    if not candidates:
        return CheckpointProfile()

    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    outer_saves: List[Tuple[float, float, str]] = []
    for s, e, cname in candidates:
        if outer_saves and s >= outer_saves[-1][0] and e <= outer_saves[-1][1]:
            continue
        outer_saves.append((s, e, cname))

    step_by_id: Dict[int, Tuple[float, float]] = {}
    for sid, s, e in step_spans:
        prev = step_by_id.get(sid)
        if prev is None or (e - s) > (prev[1] - prev[0]):
            step_by_id[sid] = (s, e)
    profiled_step_count = len(step_by_id)

    d2h_source = gpu_d2h_spans if gpu_d2h_spans else cpu_d2h_spans
    records: List[CheckpointSaveRecord] = []
    for s, e, cname in outer_saves:
        d2h_hits = [(max(s, ds), min(e, de)) for ds, de in d2h_source if ds < e and de > s]
        write_hits = [(max(s, ws), min(e, we)) for ws, we in write_spans if ws < e and we > s]
        d2h_us = sum(x[1] - x[0] for x in merge_intervals(d2h_hits))
        io_write_us = sum(x[1] - x[0] for x in merge_intervals(write_hits))

        matched_step: Optional[int] = None
        mid = 0.5 * (s + e)
        for sid, (ss, se) in step_by_id.items():
            if ss <= mid <= se:
                matched_step = sid
                break

        records.append(
            CheckpointSaveRecord(
                start_us=s,
                end_us=e,
                dur_us=e - s,
                call_site=cname,
                d2h_us=d2h_us,
                io_write_us=io_write_us,
                step_id=matched_step,
            )
        )

    durs = [r.dur_us for r in records]
    return CheckpointProfile(
        save_count=len(records),
        total_save_us=sum(durs),
        min_save_us=min(durs),
        median_save_us=statistics.median(durs),
        max_save_us=max(durs),
        total_d2h_us=sum(r.d2h_us for r in records),
        total_io_write_us=sum(r.io_write_us for r in records),
        profiled_step_count=profiled_step_count,
        saves_per_step_ratio=round(len(records) / profiled_step_count, 2) if profiled_step_count > 0 else 0.0,
        saves=records,
    )
