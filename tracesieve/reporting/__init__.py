"""Markdown rendering and single-pass AI suggestion generation for TraceSieve reports."""

from .advisor import (
    AdviceResult,
    LLMClientError,
    LLMConfig,
    OpenAICompatClient,
    SimpleSuggestion,
    TextCompletionClient,
    build_diagnosis_digest,
    generate_advice,
)
from .markdown import render_comparison_markdown, render_markdown_report

__all__ = [
    "AdviceResult",
    "LLMClientError",
    "LLMConfig",
    "OpenAICompatClient",
    "SimpleSuggestion",
    "TextCompletionClient",
    "build_diagnosis_digest",
    "generate_advice",
    "render_comparison_markdown",
    "render_markdown_report",
]
