"""Trace discovery, JSON loading, and capability probing for PyTorch Kineto traces."""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..extractors.comm import is_comm_kernel_name
from ..schema import TraceCapabilities

_STEP_RE = re.compile(r"ProfilerStep\s*#\s*(\d+)")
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


def ensure_sibling_engines_on_path() -> Tuple[bool, bool]:
    """Allow local development with sibling HolisticTraceAnalysis / TraceLens checkouts."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    parent_dir = repo_root.parent
    for sibling in ("HolisticTraceAnalysis", "TraceLens"):
        candidate = parent_dir / sibling
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))

    hta_ok = False
    tl_ok = False
    try:
        import hta  # noqa: F401

        hta_ok = True
    except Exception:
        pass
    try:
        import TraceLens  # noqa: F401

        tl_ok = True
    except Exception:
        pass
    return hta_ok, tl_ok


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
    fallback_rank = 0
    for f in files:
        rank = _infer_rank_from_filename(f.name, default=None)
        if rank is None:
            rank = _infer_rank_from_metadata(f)
        if rank is None or rank in rank_map:
            while fallback_rank in rank_map:
                fallback_rank += 1
            rank = fallback_rank
        rank_map[rank] = str(f)
    return dict(sorted(rank_map.items()))


def _is_kineto_trace_file(filepath: Path) -> bool:
    """Fast streaming check that a .json/.json.gz file contains a Kineto `traceEvents` key."""
    needle = b'"traceEvents"'
    overlap = len(needle)
    opener = gzip.open if filepath.name.endswith(".gz") else open
    try:
        with opener(filepath, "rb") as f:
            prev = b""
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


def probe_capabilities(
    rank_files: Dict[int, str],
    primary_rank: int,
    raw_trace: Optional[Dict[str, Any]] = None,
) -> Tuple[TraceCapabilities, Dict[str, Any]]:
    """Inspect trace capabilities so downstream adapters degrade gracefully."""
    hta_ok, tl_ok = ensure_sibling_engines_on_path()
    data = raw_trace if raw_trace is not None else load_raw_trace(rank_files[primary_rank])
    events = data.get("traceEvents", [])

    steps = set()
    has_gpu = False
    has_shapes = False
    has_py = False
    has_nccl = False
    has_sync = False

    for ev in events:
        if not isinstance(ev, dict):
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        args = ev.get("args") or {}

        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            has_gpu = True
            if cat == "kernel" and is_comm_kernel_name(name):
                has_nccl = True
        elif cat == "python_function":
            has_py = True
        elif cat in ("user_annotation", "cpu_op"):
            if name.startswith("ProfilerStep"):
                m = _STEP_RE.match(name)
                if m:
                    steps.add(int(m.group(1)))
            if not has_shapes and "Input Dims" in args and args["Input Dims"]:
                has_shapes = True
        elif cat in ("cuda_runtime", "cuda_driver", "hip_runtime"):
            if "Synchronize" in name:
                has_sync = True

    sorted_steps = sorted(steps)
    caps = TraceCapabilities(
        num_ranks=len(rank_files),
        rank_ids=sorted(rank_files.keys()),
        has_gpu_events=has_gpu,
        has_profiler_steps=bool(sorted_steps),
        profiler_steps=sorted_steps,
        has_input_shapes=has_shapes,
        has_python_stacks=has_py,
        has_nccl_events=has_nccl,
        has_cuda_sync_events=has_sync,
        hta_available=hta_ok,
        tracelens_available=tl_ok,
    )
    return caps, data


def pick_steady_state_step(steps: List[int], requested_step: Optional[int] = None) -> Tuple[Optional[int], int]:
    """Pick a steady-state step and its 0-based instance index for HTA.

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
