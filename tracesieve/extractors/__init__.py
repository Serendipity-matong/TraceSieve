"""Engine-agnostic Kineto domain extractors (DataLoader, Checkpoint, ComputePath, Comm)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from ..schema import CheckpointProfile, ComputePathProfile, DataLoaderProfile, KernelMatchStat
from .checkpoint import extract_checkpoint_profile
from .comm import extract_comm_kernels
from .common import infer_main_pid
from .compute_path import extract_compute_path_profile
from .dataloader import extract_dataloader_profile


@dataclass
class ExtractorBundle:
    """Combined outputs of all raw Kineto domain extractors for one trace."""

    dataloader_profile: DataLoaderProfile = field(default_factory=DataLoaderProfile)
    dataloader_intervals: List[Tuple[float, float]] = field(default_factory=list)
    checkpoint_profile: CheckpointProfile = field(default_factory=CheckpointProfile)
    compute_path_profile: ComputePathProfile = field(default_factory=ComputePathProfile)
    total_comm_kernel_count: int = 0
    top_comm_kernels: List[KernelMatchStat] = field(default_factory=list)


def run_extractors(events: List[Dict[str, Any]]) -> ExtractorBundle:
    """Run all engine-agnostic raw Kineto event extractors sharing one inferred `main_pid`."""
    main_pid = infer_main_pid(events)
    dl_profile, dl_intervals = extract_dataloader_profile(events, main_pid=main_pid)
    resolved_main = dl_profile.main_pid or main_pid
    ckpt_profile = extract_checkpoint_profile(events, main_pid=resolved_main)
    compute_profile = extract_compute_path_profile(events, main_pid=resolved_main)
    comm_count, comm_kernels = extract_comm_kernels(events)
    return ExtractorBundle(
        dataloader_profile=dl_profile,
        dataloader_intervals=dl_intervals,
        checkpoint_profile=ckpt_profile,
        compute_path_profile=compute_profile,
        total_comm_kernel_count=comm_count,
        top_comm_kernels=comm_kernels,
    )


__all__ = [
    "ExtractorBundle",
    "extract_checkpoint_profile",
    "extract_comm_kernels",
    "extract_compute_path_profile",
    "extract_dataloader_profile",
    "run_extractors",
]
