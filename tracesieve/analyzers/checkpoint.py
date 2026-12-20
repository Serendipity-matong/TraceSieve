"""Synchronous model checkpoint save span extractor (D2H copy + serialization/write)."""

from __future__ import annotations

from collections import defaultdict
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from ..core.frames import normalize_frame_name
from ..core.intervals import merge_intervals
from ..core.trace_index import TraceSource, ensure_trace_index
from ..schema import CheckpointProfile, CheckpointSaveRecord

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
_PROFILER_STEP_RE = re.compile(r"^ProfilerStep\s*#\s*(\d+)$")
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
    return any(k in low for k in _CKPT_SAVE_KEYWORDS) or bool(_TORCH_SERIALIZE_SAVE_RE.search(name))


def _is_io_write_op(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _IO_WRITE_KEYWORDS) or (
        ("bufferedwriter" in low or "fileio" in low) and "write" in low
    )


def extract_checkpoint_profile(
    source: TraceSource,
    main_pid: Optional[str] = None,
) -> CheckpointProfile:
    """Detect synchronous model checkpoint save spans on the training main thread."""
    idx = ensure_trace_index(source)
    resolved_main = main_pid or idx.main_pid
    # Identify the primary training thread (tid owning ProfilerStep# or most runtime launches)
    step_tid_votes: Dict[str, int] = defaultdict(int)
    rt_tid_votes: Dict[str, int] = defaultdict(int)
    for sp in idx.host_spans:
        if sp.dur > 0 and sp.cat == "user_annotation" and sp.name.startswith("ProfilerStep") and _PROFILER_STEP_RE.match(sp.name):
            if resolved_main is None or not sp.pid or sp.pid == resolved_main:
                if sp.tid:
                    step_tid_votes[sp.tid] += 1
    for op in idx.cpu_ops:
        if op.dur > 0 and op.name.startswith("ProfilerStep") and _PROFILER_STEP_RE.match(op.name):
            if resolved_main is None or not op.pid or op.pid == resolved_main:
                if op.tid:
                    step_tid_votes[op.tid] += 1
    for rt in idx.runtime_events:
        if rt.dur >= 0 and (resolved_main is None or not rt.pid or rt.pid == resolved_main):
            if rt.tid:
                rt_tid_votes[rt.tid] += 1
    main_tid: Optional[str] = None
    if step_tid_votes:
        main_tid = max(step_tid_votes.items(), key=lambda x: x[1])[0]
    elif rt_tid_votes:
        main_tid = max(rt_tid_votes.items(), key=lambda x: x[1])[0]

    candidates: List[Tuple[float, float, str]] = []
    step_spans: List[Tuple[int, float, float]] = []
    gpu_d2h_spans: List[Tuple[float, float]] = []
    cpu_d2h_spans: List[Tuple[float, float]] = []
    write_spans: List[Tuple[float, float]] = []

    for g in idx.gpu_events:
        if g.dur <= 0 or g.cat != "gpu_memcpy":
            continue
        low = g.name.lower()
        if "dtoh" in low or "d2h" in low:
            gpu_d2h_spans.append((g.ts, g.end))

    for sp in idx.host_spans:
        if sp.dur <= 0 or sp.cat not in ("python_function", "user_annotation"):
            continue
        if resolved_main is not None and sp.pid and sp.pid != resolved_main:
            continue
        if sp.cat == "user_annotation" and sp.name.startswith("ProfilerStep"):
            m = _PROFILER_STEP_RE.match(sp.name)
            if m:
                step_spans.append((int(m.group(1)), sp.ts, sp.end))
        if main_tid is not None and sp.tid and sp.tid != main_tid:
            continue
        if sp.dur >= 5_000.0 and _is_checkpoint_save_name(sp.name):
            candidates.append((sp.ts, sp.end, normalize_frame_name(sp.name)))
        if _is_io_write_op(sp.name):
            write_spans.append((sp.ts, sp.end))

    for op in idx.cpu_ops:
        if op.dur <= 0:
            continue
        if resolved_main is not None and op.pid and op.pid != resolved_main:
            continue
        if op.name.startswith("ProfilerStep"):
            m = _PROFILER_STEP_RE.match(op.name)
            if m:
                step_spans.append((int(m.group(1)), op.ts, op.end))
        if main_tid is not None and op.tid and op.tid != main_tid:
            continue
        if op.dur >= 5_000.0 and _is_checkpoint_save_name(op.name):
            candidates.append((op.ts, op.end, normalize_frame_name(op.name)))
        if _is_io_write_op(op.name):
            write_spans.append((op.ts, op.end))
        elif op.name.lower() in ("aten::_to_copy", "aten::to", "aten::copy_"):
            cpu_d2h_spans.append((op.ts, op.end))

    for rt in idx.runtime_events:
        if rt.dur <= 0:
            continue
        if resolved_main is not None and rt.pid and rt.pid != resolved_main:
            continue
        if main_tid is not None and rt.tid and rt.tid != main_tid:
            continue
        if "memcpy" in rt.name.lower():
            cpu_d2h_spans.append((rt.ts, rt.end))

    if not candidates:
        return CheckpointProfile()

    # Merge overlapping or slightly skewed candidate save spans (keeping the longest span's call_site)
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    outer_saves: List[Tuple[float, float, str]] = []
    for s, e, cname in candidates:
        if outer_saves and s <= outer_saves[-1][1] + 50.0:
            prev_s, prev_e, prev_name = outer_saves[-1]
            new_e = max(prev_e, e)
            chosen_name = prev_name if (prev_e - prev_s) >= (e - s) else cname
            outer_saves[-1] = (prev_s, new_e, chosen_name)
        else:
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
