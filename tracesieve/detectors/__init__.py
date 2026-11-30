"""Pluggable bottleneck detectors consuming TraceSieve's UnifiedTraceIR."""

from .base import BaseDetector
from .checkpoint import CheckpointOverheadDetector
from .dataloader import DataLoaderStarvationDetector
from .launch_overhead import LaunchOverheadDetector
from .ragged_loop import RaggedLoopDetector
from .roofline_op import RooflineOpDetector
from .spconv_simt import SpconvSimtDetector
from .straggler_comm import StragglerCommDetector
from .sync_drain import SyncDrainDetector

DEFAULT_DETECTORS = [
    SpconvSimtDetector(),
    RaggedLoopDetector(),
    SyncDrainDetector(),
    CheckpointOverheadDetector(),
    DataLoaderStarvationDetector(),
    LaunchOverheadDetector(),
    StragglerCommDetector(),
    RooflineOpDetector(),
]

__all__ = [
    "BaseDetector",
    "CheckpointOverheadDetector",
    "DEFAULT_DETECTORS",
    "DataLoaderStarvationDetector",
    "LaunchOverheadDetector",
    "RaggedLoopDetector",
    "RooflineOpDetector",
    "SpconvSimtDetector",
    "StragglerCommDetector",
    "SyncDrainDetector",
]
