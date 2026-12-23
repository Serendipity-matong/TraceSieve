"""Command-line interface for TraceSieve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import analyze_trace, compare_traces
from .reporting import (
    LLMClientError,
    generate_advice,
    render_comparison_markdown,
    render_markdown_report,
)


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
    p_analyze.add_argument(
        "--advise",
        action="store_true",
        help="Append concise plain-language AI fix suggestions via an OpenAI-compatible LLM",
    )
    p_analyze.add_argument(
        "--advise-only",
        action="store_true",
        help="Output only the concise AI fix suggestions instead of the full diagnostic report",
    )
    p_analyze.add_argument("--llm-model", type=str, default=None, help="Override LLM model name")
    p_analyze.add_argument("--llm-base-url", type=str, default=None, help="Override OpenAI-compatible API base URL")
    p_analyze.add_argument("--llm-api-key", type=str, default=None, help="Override LLM API key (or set TRACESIEVE_LLM_API_KEY)")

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
        try:
            report = analyze_trace(
                trace_path=args.trace_path,
                rank=args.rank,
                step=args.step,
                annotation=args.annotation,
                enable_critical_path=not args.no_critical_path,
            )
        except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError) as exc:
            print(f"Error analyzing trace: {exc}", file=sys.stderr)
            return 1
        md = "" if args.advise_only else render_markdown_report(report, lang=args.lang)
        if args.advise or args.advise_only:
            try:
                advice = generate_advice(
                    report,
                    api_key=args.llm_api_key,
                    base_url=args.llm_base_url,
                    model=args.llm_model,
                    lang=args.lang,
                )
            except LLMClientError as exc:
                print(f"Error generating AI advice: {exc}", file=sys.stderr)
                return 1
            advice_md = advice.to_markdown(lang=args.lang)
            if args.advise_only:
                md = advice_md
            else:
                heading = "## AI 简明优化建议" if args.lang == "zh" else "## Concise AI Suggestions"
                md = f"{md.rstrip()}\n\n---\n\n{heading}\n\n{advice_md}\n"
        try:
            if args.output:
                Path(args.output).write_text(md, encoding="utf-8")
                print(f"Markdown report written to: {args.output}")
            else:
                print(md)
            if args.json_out:
                Path(args.json_out).write_text(report.model_dump_json(indent=2), encoding="utf-8")
                print(f"JSON report written to: {args.json_out}")
        except OSError as exc:
            print(f"Error writing output: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "diff":
        try:
            comp = compare_traces(
                baseline_path=args.baseline,
                candidate_path=args.candidate,
                baseline_label=args.baseline_label,
                candidate_label=args.candidate_label,
                enable_critical_path=not args.no_critical_path,
            )
        except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError) as exc:
            print(f"Error comparing traces: {exc}", file=sys.stderr)
            return 1
        md = render_comparison_markdown(comp, lang=args.lang)
        try:
            if args.output:
                Path(args.output).write_text(md, encoding="utf-8")
                print(f"Comparison report written to: {args.output}")
            else:
                print(md)
        except OSError as exc:
            print(f"Error writing output: {exc}", file=sys.stderr)
            return 1
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
