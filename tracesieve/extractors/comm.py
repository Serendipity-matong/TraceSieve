"""Collective communication GPU kernel breakdown extractor (NCCL/RCCL/custom all-reduce)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from ..core.frames import normalize_frame_name
from ..schema import KernelMatchStat

_COMM_KERNEL_MARKERS = (
    "nccl",
    "rccl",
    "cross_device_reduce",
    "custom_all_reduce",
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reducescatter",
    "reduce_scatter",
    "alltoall",
    "all_to_all",
)


def is_comm_kernel_name(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _COMM_KERNEL_MARKERS)


def extract_comm_kernels(events: List[Dict[str, Any]]) -> Tuple[int, List[KernelMatchStat]]:
    """Aggregate GPU collective communication kernels on the analyzed rank."""
    by_name: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    total_count = 0
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        if str(ev.get("cat", "")).lower() != "kernel":
            continue
        dur = float(ev.get("dur", 0.0) or 0.0)
        if dur <= 0:
            continue
        name = str(ev.get("name", ""))
        if not name or not is_comm_kernel_name(name):
            continue
        clean = normalize_frame_name(name)
        entry = by_name[clean]
        entry[0] += 1.0
        entry[1] += dur
        total_count += 1

    if not by_name:
        return 0, []

    ranked = sorted(by_name.items(), key=lambda x: -x[1][1])[:10]
    stats = [
        KernelMatchStat(
            kernel_name=kname,
            count=int(cnt),
            total_us=tot,
            avg_us=(tot / cnt) if cnt > 0 else 0.0,
            exec_path="comm",
        )
        for kname, (cnt, tot) in ranked
    ]
    return total_count, stats
