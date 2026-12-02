"""Engine adapters bridging HTA, TraceLens, and pure-JSON fallback into UnifiedTraceIR."""

from .fallback_adapter import SYNC_CALL_NAMES, run_pure_json_fallback
from .hta_adapter import HTAAdapterResult, run_hta_analysis
from .tracelens_adapter import TraceLensAdapterResult, run_tracelens_analysis

__all__ = [
    "HTAAdapterResult",
    "SYNC_CALL_NAMES",
    "TraceLensAdapterResult",
    "run_hta_analysis",
    "run_pure_json_fallback",
    "run_tracelens_analysis",
]
