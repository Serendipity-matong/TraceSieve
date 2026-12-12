"""Unit tests for single-pass AI suggestion generation (`tracesieve.reporting.advisor`)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from tracesieve import (
    DiagnosisReport,
    Finding,
    LLMConfig,
    OpenAICompatClient,
    Severity,
    UnifiedTraceIR,
    generate_advice,
)
from tracesieve.reporting.advisor import LLMClientError, build_diagnosis_digest
from tracesieve.schema import CriticalPathInfo, IdleGapRecord, OpAggregateRecord, StepSummary


def _sample_report() -> DiagnosisReport:
    ir = UnifiedTraceIR(
        source_paths=["rank0.json"],
        step_summary=StepSummary(total_time_us=100_000.0, compute_us=40_000.0, true_idle_us=60_000.0),
        critical_path=CriticalPathInfo(succeeded=True, bound_breakdown_pct={"cpu_bound": 60.0, "gpu_compute": 40.0}),
        idle_gaps=[
            IdleGapRecord(
                start_us=1000.0,
                end_us=41_000.0,
                dur_us=40_000.0,
                label="RUNTIME_DOMINATED",
                drain_type="sync_drain",
                sync_call_name="cudaStreamSynchronize",
                covering_cpu_op="aten::item",
                call_stack="train.py(42): log_loss",
                on_critical_path=True,
            )
        ],
        op_aggregates=[
            OpAggregateRecord(
                op_name="aten::mm",
                call_site="model.py(18): forward",
                call_count=10,
                total_gpu_us=35_000.0,
                cp_gpu_us=35_000.0,
                sample_shapes=["[[32, 1024], [1024, 1024]]"],
            )
        ],
    )
    findings = [
        Finding(
            id="SYNC_DRAIN_1",
            category="SYNC_DRAIN",
            title="Host-Device sync drain via `cudaStreamSynchronize` (1x, 40.00ms idle)",
            severity=Severity.P0,
            estimated_step_gain_ms=34.0,
            critical_path_backed=True,
            summary="cudaStreamSynchronize drained GPU queue at train.py(42): log_loss.",
            root_cause="loss.item() blocks launch thread.",
            recommendations=["Log loss every N steps."],
            anti_recommendations=[],
        )
    ]
    return DiagnosisReport(ir=ir, findings=findings)


def test_digest_and_generate_advice_structured_and_fallback() -> None:
    """`generate_advice` must pack a compact digest, parse structured JSON, and fall back cleanly on plain text."""
    rep = _sample_report()
    digest = build_diagnosis_digest(rep)
    assert digest["window"]["total_ms"] == 100.0
    assert digest["findings"][0]["category"] == "SYNC_DRAIN"
    assert digest["top_idle_gaps"][0]["call_stack"] == "train.py(42): log_loss"

    captured_msgs: List[Dict[str, str]] = []

    class FakeClient:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def complete(self, messages: List[Dict[str, str]]) -> str:
            captured_msgs.extend(messages)
            return self.reply

    json_reply = json.dumps(
        {
            "summary": "主要慢在每步打印 loss 触发了 GPU 同步等待。",
            "suggestions": [
                {
                    "title": "减少 loss.item() 同步打印",
                    "problem": "train.py(42) 每步调用 loss.item() 让 GPU 空等 40ms。",
                    "action": "改成每 50 步再调用一次 .item() 打印日志。",
                    "expected_gain": "预计省 ~34ms",
                }
            ],
        },
        ensure_ascii=False,
    )
    adv = generate_advice(rep, client=FakeClient(f"```json\n{json_reply}\n```"), lang="zh", max_suggestions=3)
    assert len(captured_msgs) == 2
    assert len(adv.suggestions) == 1
    assert adv.suggestions[0].title == "减少 loss.item() 同步打印"
    md = adv.to_markdown("zh")
    assert "一句话结论" in md and "怎么改" in md and "预计省 ~34ms" in md

    # Graceful fallback when a model returns plain text instead of JSON
    plain_adv = generate_advice(rep, client=FakeClient("把 train.py(42) 的 loss.item() 改成每 50 步打一次就行。"), lang="zh")
    assert plain_adv.suggestions == []
    assert "loss.item()" in plain_adv.to_markdown("zh")


def test_openai_compat_client_http_payload_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAICompatClient must send clean OpenAI Chat Completions JSON and surface malformed responses."""
    captured: Dict[str, Any] = {}

    class FakeResp:
        def __init__(self, body: Dict[str, Any]) -> None:
            self._bytes = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._bytes

        def __enter__(self) -> "FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(req, timeout=45.0):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp({"choices": [{"message": {"content": '{"summary":"ok","suggestions":[]}'}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatClient(LLMConfig(api_key="sk-x", base_url="https://api.example.com/v1/", model="deepseek-chat"))
    out = client.complete([{"role": "user", "content": "hi"}])
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["headers"].get("Authorization") == "Bearer sk-x"
    assert captured["body"]["model"] == "deepseek-chat"
    assert '"summary":"ok"' in out

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=45.0: FakeResp({"choices": []}))
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hi"}])
