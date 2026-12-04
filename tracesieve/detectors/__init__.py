"""Pluggable bottleneck detectors consuming TraceSieve's UnifiedTraceIR."""

from .base import BaseDetector
from .checkpoint import CheckpointOverheadDetector
from .compute_path import ScalarComputePathDetector
from .dataloader import DataLoaderStarvationDetector
from .gpu_wait import GpuWaitDetector
from .launch_overhead import LaunchOverheadDetector
from .ragged_loop import RaggedLoopDetector
from .roofline_op import RooflineOpDetector
from .straggler_comm import StragglerCommDetector
from .sync_drain import SyncDrainDetector

DEFAULT_DETECTORS = [
    ScalarComputePathDetector(),
    RaggedLoopDetector(),
    SyncDrainDetector(),
    CheckpointOverheadDetector(),
    DataLoaderStarvationDetector(),
    LaunchOverheadDetector(),
    GpuWaitDetector(),
    StragglerCommDetector(),
    RooflineOpDetector(),
]

__all__ = [
    "BaseDetector",
    "CheckpointOverheadDetector",
    "DEFAULT_DETECTORS",
    "DataLoaderStarvationDetector",
    "GpuWaitDetector",
    "LaunchOverheadDetector",
    "RaggedLoopDetector",
    "RooflineOpDetector",
    "ScalarComputePathDetector",
    "StragglerCommDetector",
    "SyncDrainDetector",
]
