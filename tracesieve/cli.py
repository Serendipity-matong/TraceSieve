"""Command-line interface for TraceSieve."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .engine import analyze_trace, compare_traces
from .reporting import render_comparison_markdown, render_markdown_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracesieve",
        description="Critical-path-aware automated bottleneck diagnosis for PyTorch profiler traces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze a PyTorch Kineto JSON trace or multi-rank directory")
    p_analyze.add_argument("trace_path", help="Path to a .json/.json.gz trace file or multi-rank directory")
    p_analyze.add_argument("--rank", type=int, default=None, help="Explicit rank to focus micro-analysis on")
    p_analyze.add_argument("--step", type=int, default=None, help="Target ProfilerStep ID")
    p_analyze.add_argument("--annotation", type=str, default=None, help="Custom critical path annotation name")
    p_analyze.add_argument("--no-critical-path", action="store_true", help="Disable step-scoped critical path analysis")
    p_analyze.add_argument(
        "--lang",
        choices=["en", "zh"],
        default="en",
        help="Report language: 'en' (English) or 'zh' (Chinese)",
    )
    p_analyze.add_argument("-o", "--output", type=str, default=None, help="Write Markdown report to file")
    p_analyze.add_argument("--json", dest="json_out", type=str, default=None, help="Write full JSON report to file")

    p_diff = sub.add_parser("diff", help="Compare baseline vs. optimized PyTorch profiler traces")
    p_diff.add_argument("baseline", help="Baseline trace file or directory")
    p_diff.add_argument("candidate", help="Optimized/candidate trace file or directory")
    p_diff.add_argument("--baseline-label", default="Baseline", help="Label for baseline trace")
    p_diff.add_argument("--candidate-label", default="Optimized", help="Label for candidate trace")
    p_diff.add_argument("--no-critical-path", action="store_true", help="Disable step-scoped critical path analysis")
    p_diff.add_argument(
        "--lang",
        choices=["en", "zh"],
        default="en",
        help="Report language: 'en' (English) or 'zh' (Chinese)",
    )
    p_diff.add_argument("-o", "--output", type=str, default=None, help="Write Markdown comparison report to file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        report = analyze_trace(
            trace_path=args.trace_path,
            rank=args.rank,
            step=args.step,
            annotation=args.annotation,
            enable_critical_path=not args.no_critical_path,
        )
        md = render_markdown_report(report, lang=args.lang)
        if args.output:
            Path(args.output).write_text(md, encoding="utf-8")
            print(f"Markdown report written to: {args.output}")
        else:
            print(md)
        if args.json_out:
            Path(args.json_out).write_text(report.model_dump_json(indent=2), encoding="utf-8")
            print(f"JSON report written to: {args.json_out}")
        return 0

    if args.command == "diff":
        comp = compare_traces(
            baseline_path=args.baseline,
            candidate_path=args.candidate,
            baseline_label=args.baseline_label,
            candidate_label=args.candidate_label,
            enable_critical_path=not args.no_critical_path,
        )
        md = render_comparison_markdown(comp, lang=args.lang)
        if args.output:
            Path(args.output).write_text(md, encoding="utf-8")
            print(f"Comparison report written to: {args.output}")
        else:
            print(md)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
