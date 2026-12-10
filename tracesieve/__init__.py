"""TraceSieve: Critical-path-aware automated bottleneck diagnosis for PyTorch traces."""

from .engine import analyze_trace, compare_traces
from .reporting import render_comparison_markdown, render_markdown_report
from .schema import (
    ComparisonReport,
    DiagnosisReport,
    Finding,
    Severity,
    UnifiedTraceIR,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "analyze_trace",
    "compare_traces",
    "render_comparison_markdown",
    "render_markdown_report",
    "ComparisonReport",
    "DiagnosisReport",
    "Finding",
    "Severity",
    "UnifiedTraceIR",
]
