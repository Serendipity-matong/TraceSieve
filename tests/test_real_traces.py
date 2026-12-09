"""Integration tests on real public PyTorch Kineto traces."""

from __future__ import annotations

from pathlib import Path

from tracesieve import analyze_trace


def test_real_public_kineto_traces() -> None:
    project_root = Path(__file__).resolve().parent.parent.parent
    qwen_trace = (
        project_root
        / "TraceLens/tests/traces/h100/Qwen_Qwen1.5-0.5B-Chat__1016005.json.gz"
    )
    bert_trace = (
        project_root
        / "TraceLens/tests/traces/h100/gaunernst_bert-small-uncased__1016001.json.gz"
    )
    owlv2_trace = (
        project_root
        / "TraceLens/tests/traces/h100/google_owlv2-large-patch14-ensemble__1016001.json.gz"
    )
    hta_simple_add = project_root / "HolisticTraceAnalysis/tests/data/critical_path/simple_add"

    if qwen_trace.exists():
        rep = analyze_trace(qwen_trace, enable_critical_path=True)
        assert rep.ir.step_summary.total_time_ms > 0
        assert len(rep.ir.op_aggregates) > 0

    if bert_trace.exists():
        rep_bert = analyze_trace(bert_trace, enable_critical_path=True)
        assert "LAUNCH_OVERHEAD" in {f.category for f in rep_bert.findings}

    if owlv2_trace.exists():
        rep_owl = analyze_trace(owlv2_trace, enable_critical_path=True)
        assert rep_owl.ir.critical_path.succeeded is True
        assert rep_owl.ir.critical_path.bound_breakdown_pct.get("data_loading", 0.0) > 50.0
        dl_finding = next(f for f in rep_owl.findings if f.category == "DATALOADER_STARVATION")
        assert dl_finding.severity.value == "P0"
        assert dl_finding.critical_path_backed is True
        assert dl_finding.estimated_step_gain_ms >= 400.0

    if hta_simple_add.exists():
        rep_cp = analyze_trace(
            hta_simple_add,
            annotation="[param|pytorch.model.alex_net|0|0|0|measure|forward]",
            enable_critical_path=True,
        )
        assert rep_cp.ir.critical_path.succeeded is True
        assert len(rep_cp.ir.critical_path.bound_breakdown_pct) > 0
