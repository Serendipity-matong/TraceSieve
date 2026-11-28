"""Pluggable bottleneck detectors consuming TraceSieve's UnifiedTraceIR."""

from .base import BaseDetector
from .dataloader import DataLoaderStarvationDetector
from .ragged_loop import RaggedLoopDetector
from .roofline_op import RooflineOpDetector
from .straggler_comm import StragglerCommDetector
from .sync_drain import SyncDrainDetector

DEFAULT_DETECTORS = [
    RaggedLoopDetector(),
    SyncDrainDetector(),
    DataLoaderStarvationDetector(),
    StragglerCommDetector(),
    RooflineOpDetector(),
]

__all__ = [
    "BaseDetector",
    "DEFAULT_DETECTORS",
    "DataLoaderStarvationDetector",
    "RaggedLoopDetector",
    "RooflineOpDetector",
    "StragglerCommDetector",
    "SyncDrainDetector",
]
