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
    rep.ir.dataloader_profile.main_wait_spans = [(500.0, 42_000.0)]
    digest = build_diagnosis_digest(rep)
    assert digest["window"]["total_ms"] == 100.0
    assert digest["window"]["compute_ms"] == 40.0
    assert digest["window"]["idle_ms"] == 60.0
    assert digest["window"]["exposed_comm_ms"] == 0.0
    assert digest["findings"][0]["category"] == "SYNC_DRAIN"
    assert digest["top_idle_gaps"][0]["call_stack"] == "train.py(42): log_loss"
    assert digest["top_idle_gaps"][0]["in_dataloader"] is True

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


def test_advisor_review_hardening_think_tags_redaction_and_en_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify <think> stripping, api_key repr redaction, OSError/non-dict wrapping, digest clipping, and EN formatting."""
    from tracesieve.schema import ComputeFamilyProfile, ComputePathProfile, KernelMatchStat

    # 1. api_key must not appear in repr(LLMConfig)
    cfg = LLMConfig(api_key="sk-secret-value-123", base_url="https://api.example.com/v1", model="deepseek-reasoner")
    assert "sk-secret-value-123" not in repr(cfg)

    # 2. Digest includes relative gap timestamps, scalar_compute_paths, and clips huge kernel names
    rep = _sample_report()
    rep.ir.compute_path_profile = ComputePathProfile(
        total_scalar_simt_us=25_000.0,
        families=[
            ComputeFamilyProfile(
                family="gemm",
                backend="cublas",
                total_scalar_simt_kernel_count=12,
                total_scalar_simt_us=25_000.0,
                total_family_gpu_us=30_000.0,
            )
        ],
    )
    rep.ir.op_aggregates[0].kernel_breakdown = [
        KernelMatchStat(kernel_name="x" * 300, count=10, total_us=25_000.0, exec_path="tensor_core"),
        KernelMatchStat(kernel_name="silu_and_mul_kernel", count=10, total_us=6_000.0, exec_path="other"),
        KernelMatchStat(kernel_name="fp8_quant_kernel", count=10, total_us=4_000.0, exec_path="other"),
        KernelMatchStat(kernel_name="fourth_kernel_clipped", count=1, total_us=100.0, exec_path="other"),
    ]
    digest = build_diagnosis_digest(rep)
    assert digest["window"]["backend"] == "cuda"
    assert digest["top_idle_gaps"][0]["rel_start_ms"] == 0.0
    assert digest["top_idle_gaps"][0]["rel_end_ms"] == 40.0
    assert digest["scalar_compute_paths"][0]["family"] == "gemm"
    assert len(digest["top_ops"][0]["top_kernels"]) == 3
    assert len(digest["top_ops"][0]["top_kernels"][0]["name"]) <= 100
    assert digest["top_ops"][0]["top_kernels"][1]["name"] == "silu_and_mul_kernel"

    # Aggregated top_host_stalls captures repeated moderate stalls even behind one huge gap
    rep_stalls = _sample_report()
    rep_stalls.ir.idle_gaps = [
        IdleGapRecord(gap_id=0, start_us=0.0, end_us=80_000.0, dur_us=80_000.0, label="CPU_OP_DOMINATED", drain_type="starved", call_stack="jit.py: compile"),
        *[
            IdleGapRecord(gap_id=i, start_us=100_000.0 + i * 15_000.0, end_us=110_000.0 + i * 15_000.0, dur_us=10_000.0, label="CPU_OP_DOMINATED", drain_type="starved", call_stack="dp_utils.py: _run_ar -> gloo:all_reduce")
            for i in range(1, 13)
        ],
    ]
    stalls_digest = build_diagnosis_digest(rep_stalls)["top_host_stalls"]
    assert stalls_digest[0]["site"] == "dp_utils.py: _run_ar -> gloo:all_reduce"
    assert stalls_digest[0]["count"] == 12
    assert stalls_digest[0]["total_ms"] == 120.0
    assert stalls_digest[1]["site"] == "jit.py: compile"

    # ROCm backend inference from hip/rccl/ck markers without false-positiving on block_/unpack_/chip
    rep_cuda_tricky = _sample_report()
    rep_cuda_tricky.ir.op_aggregates[0].kernel_breakdown = [
        KernelMatchStat(kernel_name="fused_block_unpack_chip_kernel", count=5, total_us=5_000.0, exec_path="other")
    ]
    assert build_diagnosis_digest(rep_cuda_tricky)["window"]["backend"] == "cuda"

    rep_rocm = _sample_report()
    rep_rocm.ir.idle_gaps[0].sync_call_name = "hipStreamSynchronize"
    assert build_diagnosis_digest(rep_rocm)["window"]["backend"] == "rocm"

    rep_ck = _sample_report()
    rep_ck.ir.idle_gaps[0].sync_call_name = None
    rep_ck.ir.op_aggregates[0].kernel_breakdown = [
        KernelMatchStat(kernel_name="ck_tile_gemm_bf16", count=5, total_us=5_000.0, exec_path="tensor_core")
    ]
    assert build_diagnosis_digest(rep_ck)["window"]["backend"] == "rocm"

    # MI250/MI300 Tensile `Cijk_` kernel must classify as `rocm` even alongside hipified `*_cuda` elementwise names
    rep_tensile = _sample_report()
    rep_tensile.ir.idle_gaps[0].sync_call_name = None
    rep_tensile.ir.op_aggregates[0].kernel_breakdown = [
        KernelMatchStat(kernel_name="direct_copy_kernel_cuda", count=2, total_us=100.0, exec_path="other"),
        KernelMatchStat(kernel_name="Cijk_Alik_Bljk_SB_MT64x16x32_MI16x16x1", count=4, total_us=5_000.0, exec_path="tensor_core"),
    ]
    assert build_diagnosis_digest(rep_tensile)["window"]["backend"] == "rocm"

    # 3. <think> block with braces must not break JSON parsing; EN uses ASCII colon and English fallback title
    class FakeThinkingClient:
        def complete(self, messages: List[Dict[str, str]]) -> str:
            return (
                "<think>considering {not: valid json} inside reasoning</think>\n"
                '{"summary":"Main stall is sync logging.","suggestions":[{"title":"","problem":"item() blocks GPU","action":"Log every 50 steps.","expected_gain":"~34ms"}]}'
            )

    adv_en = generate_advice(rep, client=FakeThinkingClient(), lang="en")
    assert adv_en.suggestions[0].title == "Optimization Suggestion"
    md_en = adv_en.to_markdown("en")
    assert "**Summary**: Main stall is sync logging." in md_en
    assert "：" not in md_en

    # 4. OSError and non-dict JSON responses raise LLMClientError cleanly
    client = OpenAICompatClient(cfg)

    def raise_oserror(req, timeout=45.0):
        raise OSError("connection reset by peer")

    monkeypatch.setattr("urllib.request.urlopen", raise_oserror)
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hi"}])

    class FakeListResp:
        def read(self) -> bytes:
            return b"[1, 2, 3]"

        def __enter__(self) -> "FakeListResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=45.0: FakeListResp())
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hi"}])


def test_cli_advise_flags_and_error_handling(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """`tracesieve analyze --advise` and `--advise-only` wire `generate_advice` and surface LLM errors cleanly."""
    from tracesieve import cli
    from tracesieve.reporting.advisor import AdviceResult, SimpleSuggestion

    rep = _sample_report()
    monkeypatch.setattr(cli, "analyze_trace", lambda **kwargs: rep)

    fake_advice = AdviceResult(
        summary="主要卡在每步同步打印 loss。",
        suggestions=[
            SimpleSuggestion(
                title="减少 .item() 同步",
                problem="每步同步排空 GPU 40ms。",
                action="改成每 50 步再打印一次。",
                expected_gain="预计省 ~34ms",
            )
        ],
    )
    called_kwargs: Dict[str, Any] = {}

    def fake_gen(report: DiagnosisReport, **kwargs: Any) -> AdviceResult:
        called_kwargs.update(kwargs)
        return fake_advice

    monkeypatch.setattr(cli, "generate_advice", fake_gen)

    rc = cli.main(["analyze", "dummy.json", "--lang", "zh", "--advise", "--llm-model", "deepseek-chat"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "## AI 简明优化建议" in out
    assert "减少 .item() 同步" in out
    assert called_kwargs["model"] == "deepseek-chat"
    assert called_kwargs["lang"] == "zh"

    rc2 = cli.main(["analyze", "dummy.json", "--lang", "zh", "--advise-only"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "**一句话结论**" in out2
    assert "## AI 简明优化建议" not in out2

    def fail_gen(report: DiagnosisReport, **kwargs: Any) -> AdviceResult:
        raise LLMClientError("network down")

    monkeypatch.setattr(cli, "generate_advice", fail_gen)
    rc3 = cli.main(["analyze", "dummy.json", "--advise"])
    assert rc3 == 1
    assert "network down" in capsys.readouterr().err


def test_advisor_retry_on_transient_http_and_usage_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """`OpenAICompatClient` retries once on HTTP 429/5xx, skips retry on 401, and exposes model/usage."""
    import io
    import urllib.error

    rep = _sample_report()
    attempts = {"count": 0}

    class FakeOkResp:
        def read(self) -> bytes:
            return json.dumps(
                {
                    "model": "deepseek-chat-v3",
                    "usage": {"prompt_tokens": 410, "completion_tokens": 95, "total_tokens": 505},
                    "choices": [
                        {
                            "message": {
                                "content": '{"summary":"同步拖慢。","suggestions":[{"title":"降频打印","problem":"每步同步","action":"50步打印一次","expected_gain":"~34ms"}]}'
                            }
                        }
                    ],
                }
            ).encode("utf-8")

        def __enter__(self) -> "FakeOkResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def flaky_urlopen(req, timeout=45.0):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", hdrs=None, fp=io.BytesIO(b"rate limited")
            )
        return FakeOkResp()

    monkeypatch.setattr("urllib.request.urlopen", flaky_urlopen)
    client = OpenAICompatClient(
        LLMConfig(api_key="sk-test", base_url="https://api.example.com/v1", model="deepseek-chat", retry_backoff_s=0.0)
    )
    adv = generate_advice(rep, client=client, lang="zh")
    assert attempts["count"] == 2
    assert adv.model == "deepseek-chat-v3"
    assert adv.usage == {"prompt_tokens": 410, "completion_tokens": 95, "total_tokens": 505}
    assert adv.suggestions[0].title == "降频打印"

    # 401 Unauthorized must NOT be retried
    auth_attempts = {"count": 0}

    def auth_fail_urlopen(req, timeout=45.0):
        auth_attempts["count"] += 1
        raise urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized", hdrs=None, fp=io.BytesIO(b"invalid key")
        )

    monkeypatch.setattr("urllib.request.urlopen", auth_fail_urlopen)
    with pytest.raises(LLMClientError, match="HTTP 401"):
        client.complete([{"role": "user", "content": "hi"}])
    assert auth_attempts["count"] == 1
    # Stateless client must not store mutable last_model/last_usage attributes
    assert not hasattr(client, "last_model")
    assert not hasattr(client, "last_usage")

    # Top-level package export parity
    import tracesieve

    assert tracesieve.LLMClientError is LLMClientError
    assert "LLMClientError" in tracesieve.__all__


def test_infer_gpu_backend_uses_top_comm_kernels_and_heaviest_ops() -> None:
    """Backend inference must inspect single-rank top_comm_kernels and top-GPU ops (not insertion order)."""
    from tracesieve.reporting.advisor import _infer_gpu_backend
    from tracesieve.schema import (
        DiagnosisReport,
        KernelMatchStat,
        OpAggregateRecord,
        StepSummary,
        StragglerInfo,
        UnifiedTraceIR,
    )

    # Case 1: Single-rank RCCL comm trace with worst_collective_name=None
    rep_rccl = DiagnosisReport(
        ir=UnifiedTraceIR(
            source_paths=["single_rank_rccl.json"],
            step_summary=StepSummary(total_time_us=10_000.0, exposed_comm_us=5_000.0),
            straggler_info=StragglerInfo(
                total_comm_kernel_count=10,
                top_comm_kernels=[KernelMatchStat(kernel_name="rcclKernel_AllReduce_Sum_bf16", count=10, total_us=5000.0)],
            ),
        ),
        findings=[],
    )
    assert _infer_gpu_backend(rep_rccl) == "rocm"

    # Case 2: 15 tiny generic ops inserted before the heaviest Tensile GEMM op
    tiny_ops = [
        OpAggregateRecord(
            op_name=f"aten::add_{i}",
            total_gpu_us=10.0,
            kernel_breakdown=[KernelMatchStat(kernel_name="vectorized_elementwise_kernel", count=1, total_us=10.0)],
        )
        for i in range(15)
    ]
    heavy_rocm = OpAggregateRecord(
        op_name="aten::mm",
        total_gpu_us=50_000.0,
        kernel_breakdown=[KernelMatchStat(kernel_name="Cijk_Ailk_Bljk_MT64x64_MI16x16x1", count=1, total_us=50_000.0)],
    )
    rep_ordered = DiagnosisReport(
        ir=UnifiedTraceIR(
            source_paths=["late_heavy_op.json"],
            step_summary=StepSummary(total_time_us=60_000.0, compute_us=50_150.0),
            op_aggregates=tiny_ops + [heavy_rocm],
        ),
        findings=[],
    )
    assert _infer_gpu_backend(rep_ordered) == "rocm"
