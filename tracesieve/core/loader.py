"""Trace discovery, JSON loading, and capability probing for PyTorch Kineto traces."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .trace_index import TraceIndex, build_trace_index
from ..schema import TraceCapabilities

_RANK_RE = re.compile(r"rank[_-]?(\d+)", re.IGNORECASE)
_NON_TRACE_FILENAMES = frozenset(
    {
        "metadata.json",
        "config.json",
        "execution_details.json",
        "manifest.json",
        "summary.json",
    }
)


def discover_trace_files(path: str | Path) -> Dict[int, str]:
    """Discover one or more PyTorch Kineto trace files (.json / .json.gz).

    Returns a mapping ``{rank_id: file_path}``.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Trace path does not exist: {p}")

    if p.is_file():
        rank = _infer_rank_from_filename(p.name, default=0)
        return {rank: str(p)}

    files = sorted(
        f
        for f in p.iterdir()
        if f.is_file()
        and (f.name.endswith(".json") or f.name.endswith(".json.gz"))
        and not f.name.startswith("overlaid_")
        and f.name.lower() not in _NON_TRACE_FILENAMES
        and _is_kineto_trace_file(f)
    )
    if not files:
        raise FileNotFoundError(f"No PyTorch Kineto trace (.json or .json.gz with traceEvents) found in: {p}")

    rank_map: Dict[int, str] = {}
    unranked: List[Path] = []
    for f in files:
        rank = _infer_rank_from_filename(f.name, default=None)
        if rank is None:
            rank = _infer_rank_from_metadata(f)
        if rank is not None and rank not in rank_map:
            rank_map[rank] = str(f)
        else:
            unranked.append(f)

    fallback_rank = 0
    for f in unranked:
        while fallback_rank in rank_map:
            fallback_rank += 1
        rank_map[fallback_rank] = str(f)
    return dict(sorted(rank_map.items()))


def _is_kineto_trace_file(filepath: Path) -> bool:
    """Fast streaming check that a .json/.json.gz file is a Chrome/Kineto trace (object or event list)."""
    needle = b'"traceEvents"'
    overlap = len(needle)
    opener = gzip.open if filepath.name.endswith(".gz") else open
    try:
        with opener(filepath, "rb") as f:
            first_chunk = f.read(65536)
            if not first_chunk:
                return False
            stripped = first_chunk.lstrip()
            if stripped.startswith(b"["):
                # Top-level JSON array Chrome trace: verify event-like fields to reject arbitrary JSON arrays
                return b'"ph"' in first_chunk and (
                    b'"ts"' in first_chunk or b'"cat"' in first_chunk or b'"pid"' in first_chunk
                )
            if needle in first_chunk:
                return True
            prev = first_chunk[-overlap:]
            while True:
                chunk = f.read(65536)
                if not chunk:
                    return False
                if needle in prev + chunk:
                    return True
                prev = chunk[-overlap:]
    except Exception:
        return False


def _infer_rank_from_filename(filename: str, default: Optional[int] = None) -> Optional[int]:
    m = _RANK_RE.search(filename)
    if m:
        return int(m.group(1))
    return default


def _infer_rank_from_metadata(filepath: Path) -> Optional[int]:
    try:
        raw = load_raw_trace(filepath)
        dist_info = raw.get("distributedInfo")
        if isinstance(dist_info, dict) and "rank" in dist_info:
            return int(dist_info["rank"])
    except Exception:
        pass
    return None


def load_raw_trace(filepath: str | Path) -> Dict[str, Any]:
    """Load a raw PyTorch Chrome trace JSON or gzipped JSON."""
    p = Path(filepath)
    if p.name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_trace_index(
    rank_files: Dict[int, str],
    primary_rank: int,
    raw_trace: Optional[Dict[str, Any]] = None,
) -> Tuple[TraceIndex, Dict[str, Any]]:
    """Load one rank's trace and build its single-pass `TraceIndex` + capabilities."""
    data = raw_trace if raw_trace is not None else load_raw_trace(rank_files[primary_rank])
    if isinstance(data, list):
        events: List[Dict[str, Any]] = data
        wrapped: Dict[str, Any] = {"traceEvents": events}
    elif isinstance(data, dict):
        raw_events = data.get("traceEvents")
        events = raw_events if isinstance(raw_events, list) else []
        wrapped = data
    else:
        events = []
        wrapped = {"traceEvents": []}
    index = build_trace_index(
        events,
        num_ranks=len(rank_files),
        rank_ids=sorted(rank_files.keys()),
    )
    return index, wrapped


def probe_capabilities(
    rank_files: Dict[int, str],
    primary_rank: int,
    raw_trace: Optional[Dict[str, Any]] = None,
) -> Tuple[TraceCapabilities, Dict[str, Any]]:
    """Inspect trace capabilities via a single-pass `TraceIndex` scan."""
    index, data = load_trace_index(rank_files, primary_rank, raw_trace=raw_trace)
    return index.capabilities, data


def pick_steady_state_step(steps: List[int], requested_step: Optional[int] = None) -> Tuple[Optional[int], int]:
    """Pick a steady-state step and its 0-based instance index.

    Skips step 0/first warmup iteration when multiple steps are present.
    """
    if not steps:
        return None, 0
    if requested_step is not None and requested_step in steps:
        return requested_step, steps.index(requested_step)
    if len(steps) == 1:
        return steps[0], 0
    idx = 1 if len(steps) <= 3 else len(steps) // 2
    return steps[idx], idx
