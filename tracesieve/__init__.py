"""TraceSieve: Critical-path-aware automated bottleneck diagnosis for PyTorch traces."""

from .engine import analyze_trace, compare_traces
from .reporting import (
    AdviceResult,
    LLMClientError,
    LLMConfig,
    OpenAICompatClient,
    SimpleSuggestion,
    generate_advice,
    render_comparison_markdown,
    render_markdown_report,
)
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
    "AdviceResult",
    "ComparisonReport",
    "DiagnosisReport",
    "Finding",
    "LLMClientError",
    "LLMConfig",
    "OpenAICompatClient",
    "Severity",
    "SimpleSuggestion",
    "UnifiedTraceIR",
    "analyze_trace",
    "compare_traces",
    "generate_advice",
    "render_comparison_markdown",
    "render_markdown_report",
]
