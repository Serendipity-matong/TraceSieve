"""Markdown and localized report rendering for TraceSieve diagnosis results."""

from .markdown import render_comparison_markdown, render_markdown_report

__all__ = [
    "render_comparison_markdown",
    "render_markdown_report",
]
