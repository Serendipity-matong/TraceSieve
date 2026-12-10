"""Streamlit Web UI for TraceSieve: upload PyTorch Profiler JSON traces for instant diagnosis."""

from __future__ import annotations

import tempfile
from pathlib import Path

import plotly.express as px
import streamlit as st

from tracesieve.engine import analyze_trace, compare_traces
from tracesieve.reporting import render_comparison_markdown, render_markdown_report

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


def _save_uploads(files, target_dir: Path) -> Path:
    for f in files:
        dest = target_dir / f.name
        dest.write_bytes(f.getvalue())
    return target_dir if len(files) > 1 else target_dir / files[0].name


if mode == "Single / Multi-Rank Diagnosis":
    uploads = st.file_uploader(
        "Upload PyTorch Profiler trace(s) (.json or .json.gz)",
        type=["json", "gz"],
        accept_multiple_files=True,
    )
    if uploads and st.button("Run Diagnosis", type="primary"):
        with st.spinner("Analyzing trace with TraceSieve native engine..."):
            with tempfile.TemporaryDirectory() as tmp:
                trace_target = _save_uploads(uploads, Path(tmp))
                report = analyze_trace(trace_target, enable_critical_path=enable_cp)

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

    if base_files and cand_files and st.button("Run A/B Comparison", type="primary"):
        with st.spinner("Comparing baseline vs. optimized traces..."):
            with tempfile.TemporaryDirectory() as tmp:
                base_dir = Path(tmp) / "baseline"
                cand_dir = Path(tmp) / "candidate"
                base_dir.mkdir()
                cand_dir.mkdir()
                b_target = _save_uploads(base_files, base_dir)
                c_target = _save_uploads(cand_files, cand_dir)
                comp = compare_traces(b_target, c_target, enable_critical_path=enable_cp)

        md = render_comparison_markdown(comp, lang=report_lang)
        st.markdown(md)
        st.download_button(
            "Download Comparison Markdown",
            md,
            file_name=f"tracesieve_diff_{report_lang}.md",
        )
