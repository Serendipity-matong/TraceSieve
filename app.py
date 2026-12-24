"""Streamlit Web UI for TraceSieve: upload PyTorch Profiler JSON traces for instant diagnosis."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Sequence, Tuple

import plotly.express as px
import streamlit as st

from tracesieve.engine import analyze_trace, compare_traces
from tracesieve.reporting import (
    LLMClientError,
    generate_advice,
    render_comparison_markdown,
    render_markdown_report,
)

st.set_page_config(page_title="TraceSieve — PyTorch Trace Diagnosis", layout="wide")
st.title("TraceSieve — Critical-Path-Aware PyTorch Trace Diagnosis")
st.caption(
    "Standalone PyTorch Kineto trace analyzer: native op-to-kernel tree, GPU timeline & idle attribution, "
    "multi-rank straggler/skew analysis, causal critical path DAG, and specialized bottleneck detectors."
)

mode = st.sidebar.radio("Mode", ["Single / Multi-Rank Diagnosis", "A/B Before vs. After Diff"])
enable_cp = st.sidebar.checkbox("Enable Step-Scoped Critical Path Analysis", value=True)
report_lang_label = st.sidebar.selectbox("Report Language / 报告语言", ["中文", "English"])
report_lang = "zh" if report_lang_label == "中文" else "en"


def _sanitize_filename(raw_name: str, index: int, seen: set[str]) -> str:
    """Strip directory components to prevent path traversal and disambiguate duplicate basenames."""
    base = Path(raw_name).name or f"trace_{index}.json"
    if base in (".", ".."):
        base = f"trace_{index}.json"
    candidate = base
    if candidate in seen:
        candidate = f"{index}_{base}"
        suffix_idx = 1
        while candidate in seen:
            candidate = f"{index}_{suffix_idx}_{base}"
            suffix_idx += 1
    seen.add(candidate)
    return candidate


def _save_uploads(files: Sequence, target_dir: Path) -> Path:
    seen: set[str] = set()
    saved_paths: list[Path] = []
    for idx, f in enumerate(files):
        safe_name = _sanitize_filename(getattr(f, "name", f"trace_{idx}.json"), idx, seen)
        dest = target_dir / safe_name
        dest.write_bytes(f.getvalue())
        saved_paths.append(dest)
    return target_dir if len(saved_paths) > 1 else saved_paths[0]


def _upload_key(files: Sequence, enable_critical_path: bool) -> Tuple:
    return (
        tuple((getattr(f, "name", ""), getattr(f, "size", len(f.getvalue()))) for f in files),
        enable_critical_path,
    )


if mode == "Single / Multi-Rank Diagnosis":
    uploads = st.file_uploader(
        "Upload PyTorch Profiler trace(s) (.json or .json.gz)",
        type=["json", "gz"],
        accept_multiple_files=True,
    )
    if uploads:
        cur_key = _upload_key(uploads, enable_cp)
        if st.button("Run Diagnosis", type="primary"):
            with st.spinner("Analyzing trace with TraceSieve native engine..."):
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        trace_target = _save_uploads(uploads, Path(tmp))
                        st.session_state["diag_report"] = analyze_trace(
                            trace_target, enable_critical_path=enable_cp
                        )
                        st.session_state["diag_key"] = cur_key
                except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError) as exc:
                    st.error(f"Failed to analyze trace: {exc}")

        if st.session_state.get("diag_key") == cur_key and "diag_report" in st.session_state:
            report = st.session_state["diag_report"]
            s = report.ir.step_summary
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Window", f"{s.total_time_ms:.2f} ms")
            c2.metric("GPU Compute", f"{s.compute_pct:.1f}%")
            c3.metric("True GPU Idle", f"{s.idle_pct:.1f}%")
            c4.metric("Exposed Comm", f"{s.exposed_comm_pct:.1f}%")

            fig = px.pie(
                names=["Compute", "Exposed Comm", "Memory/Copy", "True Idle"],
                values=[
                    max(0.0, s.compute_us / 1000.0),
                    max(0.0, s.exposed_comm_us / 1000.0),
                    max(0.0, s.memory_us / 1000.0),
                    max(0.0, s.true_idle_us / 1000.0),
                ],
                title="GPU Timeline Breakdown (ms)",
            )
            st.plotly_chart(fig, use_container_width=True)

            md = render_markdown_report(report, lang=report_lang)
            st.markdown(md)
            st.download_button(
                "Download Markdown Report",
                md,
                file_name=f"tracesieve_report_{report_lang}.md",
            )
            st.download_button(
                "Download JSON Report",
                report.model_dump_json(indent=2),
                file_name="tracesieve_report.json",
            )

            with st.expander("AI 简明优化建议 / Concise AI Suggestions", expanded=False):
                c_url, c_model, c_key = st.columns(3)
                default_url = (
                    os.environ.get("TRACESIEVE_LLM_BASE_URL")
                    or os.environ.get("OPENAI_BASE_URL")
                    or "https://api.openai.com/v1"
                )
                default_model = (
                    os.environ.get("TRACESIEVE_LLM_MODEL")
                    or os.environ.get("OPENAI_MODEL")
                    or "gpt-4o-mini"
                )
                llm_base_url = c_url.text_input("Base URL", value=default_url)
                llm_model = c_model.text_input("Model", value=default_model)
                llm_api_key = c_key.text_input("API Key (optional if env set)", type="password")
                advice_key = (cur_key, report_lang)
                if st.button("Generate AI Advice / 生成 AI 建议"):
                    with st.spinner("Generating concise plain-language suggestions..."):
                        try:
                            adv = generate_advice(
                                report,
                                api_key=llm_api_key or None,
                                base_url=llm_base_url or None,
                                model=llm_model or None,
                                lang=report_lang,
                            )
                            st.session_state["diag_advice"] = adv
                            st.session_state["diag_advice_key"] = advice_key
                        except LLMClientError as exc:
                            st.error(f"AI advice failed: {exc}")
                if (
                    st.session_state.get("diag_advice_key") == advice_key
                    and "diag_advice" in st.session_state
                ):
                    adv_res = st.session_state["diag_advice"]
                    st.markdown(adv_res.to_markdown(lang=report_lang))
                    meta_parts = []
                    if adv_res.model:
                        meta_parts.append(f"model: `{adv_res.model}`")
                    if adv_res.usage.get("total_tokens"):
                        meta_parts.append(f"tokens: {adv_res.usage['total_tokens']}")
                    if meta_parts:
                        st.caption(" · ".join(meta_parts))
else:
    col_a, col_b = st.columns(2)
    with col_a:
        base_files = st.file_uploader(
            "Baseline Trace(s) (.json / .json.gz)",
            type=["json", "gz"],
            accept_multiple_files=True,
            key="base",
        )
    with col_b:
        cand_files = st.file_uploader(
            "Optimized Trace(s) (.json / .json.gz)",
            type=["json", "gz"],
            accept_multiple_files=True,
            key="cand",
        )

    if base_files and cand_files:
        cur_diff_key = (_upload_key(base_files, enable_cp), _upload_key(cand_files, enable_cp))
        if st.button("Run A/B Comparison", type="primary"):
            with st.spinner("Comparing baseline vs. optimized traces..."):
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        base_dir = Path(tmp) / "baseline"
                        cand_dir = Path(tmp) / "candidate"
                        base_dir.mkdir()
                        cand_dir.mkdir()
                        b_target = _save_uploads(base_files, base_dir)
                        c_target = _save_uploads(cand_files, cand_dir)
                        st.session_state["diff_report"] = compare_traces(
                            b_target, c_target, enable_critical_path=enable_cp
                        )
                        st.session_state["diff_key"] = cur_diff_key
                except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError) as exc:
                    st.error(f"Failed to compare traces: {exc}")

        if st.session_state.get("diff_key") == cur_diff_key and "diff_report" in st.session_state:
            comp = st.session_state["diff_report"]
            md = render_comparison_markdown(comp, lang=report_lang)
            st.markdown(md)
            st.download_button(
                "Download Comparison Markdown",
                md,
                file_name=f"tracesieve_diff_{report_lang}.md",
            )
