"""Single-pass AI suggestion generator over a TraceSieve `DiagnosisReport`.

Packs deterministic diagnosis data into a compact digest, sends ONE request to
any OpenAI-compatible Chat Completions endpoint (pure stdlib `urllib`), and
returns 1-3 short, plain-language, actionable modification suggestions.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from pydantic import BaseModel, Field

from ..schema import DiagnosisReport
from .i18n import normalize_lang

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _clip(text: Optional[str], max_len: int = 160) -> Optional[str]:
    if text is None:
        return None
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


class LLMClientError(RuntimeError):
    """Raised when the OpenAI-compatible HTTP call fails."""


@dataclass
class LLMConfig:
    """Connection config for any OpenAI-compatible endpoint (OpenAI, DeepSeek, Qwen, vLLM, Ollama)."""

    api_key: Optional[str] = field(default=None, repr=False)
    base_url: Optional[str] = None
    model: Optional[str] = None
    timeout_s: float = 45.0
    temperature: float = 0.2
    max_tokens: int = 1024
    max_retries: int = 1
    retry_backoff_s: float = 0.5
    extra_headers: Dict[str, str] = field(default_factory=dict)

    def resolved_api_key(self) -> str:
        return (
            self.api_key
            or os.environ.get("TRACESIEVE_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )

    def resolved_base_url(self) -> str:
        raw = (
            self.base_url
            or os.environ.get("TRACESIEVE_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        return raw.rstrip("/")

    def resolved_model(self) -> str:
        return (
            self.model
            or os.environ.get("TRACESIEVE_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        )


class SimpleSuggestion(BaseModel):
    """One concise, plain-language optimization suggestion."""

    title: str
    problem: str
    action: str
    expected_gain: str = ""


class AdviceResult(BaseModel):
    """Concise plain-language advice produced from a `DiagnosisReport`."""

    summary: str
    suggestions: List[SimpleSuggestion] = Field(default_factory=list)
    raw_text: str = ""
    model: Optional[str] = None
    usage: Dict[str, int] = Field(default_factory=dict)

    def to_markdown(self, lang: str = "zh") -> str:
        """Render the concise advice as short, easy-to-read Markdown."""
        is_zh = normalize_lang(lang) == "zh"
        if not self.suggestions:
            return self.summary or self.raw_text

        lines = [f"**一句话结论**：{self.summary}" if is_zh else f"**Summary**: {self.summary}", ""]
        for i, item in enumerate(self.suggestions, start=1):
            gain_str = f"（{item.expected_gain}）" if (is_zh and item.expected_gain) else (
                f" ({item.expected_gain})" if item.expected_gain else ""
            )
            lines.append(f"{i}. **{item.title}**{gain_str}")
            if is_zh:
                lines.append(f"   - **卡在哪**：{item.problem}")
                lines.append(f"   - **怎么改**：{item.action}")
            else:
                lines.append(f"   - **Bottleneck**: {item.problem}")
                lines.append(f"   - **What to change**: {item.action}")
        return "\n".join(lines)


class TextCompletionClient(Protocol):
    """Minimal protocol for `OpenAICompatClient` and custom/mock LLM clients."""

    def complete(self, messages: List[Dict[str, str]]) -> str:
        ...


_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


class OpenAICompatClient:
    """Zero-dependency HTTP client for OpenAI-compatible `/chat/completions`."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()

    def _endpoint_url(self) -> str:
        base = self.config.resolved_base_url()
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def complete_with_meta(
        self, messages: List[Dict[str, str]]
    ) -> Tuple[str, Optional[str], Dict[str, int]]:
        """Execute one chat completion request and return `(content, model, usage)` without shared state."""
        req_model = self.config.resolved_model()
        payload = {
            "model": req_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        api_key = self.config.resolved_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(self.config.extra_headers)

        req_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        endpoint = self._endpoint_url()
        attempts = 1 + max(0, int(self.config.max_retries))
        raw_body = ""
        for attempt in range(attempts):
            req = urllib.request.Request(endpoint, data=req_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                if exc.code in _RETRYABLE_HTTP_CODES and attempt + 1 < attempts:
                    if self.config.retry_backoff_s > 0:
                        time.sleep(self.config.retry_backoff_s * (attempt + 1))
                    continue
                raise LLMClientError(f"LLM HTTP {exc.code} from {endpoint}: {err_body}") from exc
            except urllib.error.URLError as exc:
                raise LLMClientError(f"LLM network error calling {endpoint}: {exc.reason}") from exc
            except TimeoutError as exc:
                raise LLMClientError(f"LLM request timed out after {self.config.timeout_s}s") from exc
            except OSError as exc:
                raise LLMClientError(f"LLM connection error calling {endpoint}: {exc}") from exc

        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM returned invalid JSON: {raw_body[:300]}") from exc

        if not isinstance(data, dict):
            raise LLMClientError(f"LLM response must be a JSON object: {raw_body[:300]}")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError(f"LLM response missing `choices`: {raw_body[:300]}")
        resp_model = str(data.get("model") or req_model)
        usage: Dict[str, int] = {}
        raw_usage = data.get("usage")
        if isinstance(raw_usage, dict):
            usage = {
                k: int(raw_usage[k])
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(raw_usage.get(k), (int, float)) and not isinstance(raw_usage.get(k), bool)
            }
        msg = choices[0].get("message") if isinstance(choices[0], dict) else {}
        content = msg.get("content") if isinstance(msg, dict) else ""
        return str(content or "").strip(), resp_model, usage

    def complete(self, messages: List[Dict[str, str]]) -> str:
        content, _, _ = self.complete_with_meta(messages)
        return content


_ROCM_MARKER_RE = re.compile(
    r"(?<![a-z0-9])(?:rocm|rocblas|hipblas|miopen|rccl|gfx9|cijk_|_zn2ck|xdl_cshuffle|__hip_|igemm_|ck::|ck_|ck(?![a-z0-9_])"
    r"|hip(?:launch|stream|device|event|free|malloc|memcpy|memset|host|graph))",
    re.IGNORECASE,
)
_CUDA_MARKER_RE = re.compile(
    r"(?<![a-z0-9])(?:cuda|cublas|cudnn|nccl|cutlass|ampere_|hopper_|sm_?[789]0)",
    re.IGNORECASE,
)


def _infer_gpu_backend(report: DiagnosisReport) -> str:
    """Infer `'rocm'`, `'cuda'`, or `'unknown'` purely from `DiagnosisReport` fields."""
    ir = report.ir
    samples: List[str] = []
    for fam in ir.compute_path_profile.families:
        if fam.backend:
            samples.append(fam.backend)
    if ir.straggler_info.worst_collective_name:
        samples.append(ir.straggler_info.worst_collective_name)
    for ck in ir.straggler_info.top_comm_kernels[:5]:
        if ck.kernel_name:
            samples.append(ck.kernel_name)
    for g in ir.idle_gaps[:20]:
        if g.sync_call_name:
            samples.append(g.sync_call_name)
        if g.top_runtime:
            samples.append(g.top_runtime)
    top_gpu_ops = sorted(ir.op_aggregates, key=lambda o: o.total_gpu_us, reverse=True)[:12]
    for op in top_gpu_ops:
        for k in op.kernel_breakdown[:3]:
            samples.append(k.kernel_name)

    blob = " ".join(samples)
    if _ROCM_MARKER_RE.search(blob):
        return "rocm"
    if _CUDA_MARKER_RE.search(blob):
        return "cuda"
    return "unknown"


def build_diagnosis_digest(report: DiagnosisReport) -> Dict[str, Any]:
    """Compress `DiagnosisReport` into a compact, high-signal JSON payload for a single LLM pass."""
    ir = report.ir
    s = ir.step_summary
    cp = ir.critical_path
    st = ir.straggler_info
    dl = ir.dataloader_profile
    ckpt = ir.checkpoint_profile

    top_gaps = sorted(ir.idle_gaps, key=lambda g: g.dur_us, reverse=True)[:6]
    gap_origin_us = min((g.start_us for g in ir.idle_gaps), default=0.0)
    dl_spans = dl.main_wait_spans

    host_stall_acc: Dict[tuple, List[float]] = {}
    for g in ir.idle_gaps:
        site = g.call_stack or g.covering_cpu_op or g.sync_call_name or g.top_runtime or "<untraced>"
        in_dl = bool(dl_spans and any(s < g.end_us and e > g.start_us for s, e in dl_spans))
        key = (site, g.drain_type, in_dl)
        bucket = host_stall_acc.get(key)
        if bucket is None:
            host_stall_acc[key] = [1.0, g.dur_us, g.dur_us]
        else:
            bucket[0] += 1.0
            bucket[1] += g.dur_us
            if g.dur_us > bucket[2]:
                bucket[2] = g.dur_us
    top_host_stalls = [
        {
            "site": _clip(site),
            "drain_type": drain_type,
            "count": int(stats[0]),
            "total_ms": round(stats[1] / 1000.0, 2),
            "max_ms": round(stats[2] / 1000.0, 2),
            **({"in_dataloader": True} if in_dl else {}),
        }
        for (site, drain_type, in_dl), stats in sorted(
            host_stall_acc.items(), key=lambda kv: kv[1][1], reverse=True
        )
        if stats[1] >= 100.0
    ][:5]

    top_ops = sorted(ir.op_aggregates, key=lambda o: o.cp_gpu_us if cp.succeeded else o.total_gpu_us, reverse=True)[:6]
    scalar_fams = [
        {
            "family": fam.family,
            "backend": fam.backend,
            "scalar_simt_ms": round(fam.total_scalar_simt_us / 1000.0, 2),
            "family_gpu_ms": round(fam.total_family_gpu_us / 1000.0, 2),
            "kernels": fam.total_scalar_simt_kernel_count,
        }
        for fam in ir.compute_path_profile.families
        if fam.total_scalar_simt_us > 0
    ][:3]

    return {
        "window": {
            "backend": _infer_gpu_backend(report),
            "ranks": ir.capabilities.num_ranks,
            "focus_rank": ir.primary_rank,
            "total_ms": round(s.total_time_ms, 2),
            "compute_ms": round(s.compute_us / 1000.0, 2),
            "compute_pct": round(s.compute_pct, 1),
            "idle_ms": round(s.true_idle_us / 1000.0, 2),
            "idle_pct": round(s.idle_pct, 1),
            "exposed_comm_ms": round(s.exposed_comm_us / 1000.0, 2),
            "exposed_comm_pct": round(s.exposed_comm_pct, 1),
            "dataloader_wait_ms": round(ir.dataloader_wait_us / 1000.0, 2),
        },
        "critical_path_pct": cp.bound_breakdown_pct if cp.succeeded else {},
        "straggler": {
            "ranks": st.potential_straggler_ranks,
            "max_comm_skew_ms": round(st.max_comm_skew_us / 1000.0, 2),
            "worst_collective": _clip(st.worst_collective_name),
        }
        if st.analyzed
        else None,
        "findings": [
            {
                "severity": f.severity.value,
                "category": f.category,
                "gain_ms": f.estimated_step_gain_ms,
                "title": _clip(f.title),
                "summary": _clip(f.summary, 240),
                "anti_recommendations": f.anti_recommendations,
            }
            for f in report.findings[:6]
        ],
        "top_idle_gaps": [
            {
                "rel_start_ms": round((g.start_us - gap_origin_us) / 1000.0, 2),
                "rel_end_ms": round((g.end_us - gap_origin_us) / 1000.0, 2),
                "dur_ms": round(g.dur_us / 1000.0, 2),
                "label": g.label,
                "drain_type": g.drain_type,
                "sync_call": g.sync_call_name,
                "runtime": g.top_runtime,
                "cpu_op": _clip(g.covering_cpu_op),
                "call_stack": _clip(g.call_stack),
                **(
                    {"in_dataloader": True}
                    if dl_spans and any(s < g.end_us and e > g.start_us for s, e in dl_spans)
                    else {}
                ),
            }
            for g in top_gaps
        ],
        "top_host_stalls": top_host_stalls or None,
        "top_ops": [
            {
                "op": _clip(o.op_name),
                "call_site": _clip(o.call_site),
                "calls": o.call_count,
                "gpu_ms": round(o.total_gpu_us / 1000.0, 2),
                "cp_gpu_ms": round(o.cp_gpu_us / 1000.0, 2),
                "shapes": o.sample_shapes[:2],
                "top_kernels": [
                    {
                        "name": _clip(k.kernel_name, 100),
                        "calls": k.count,
                        "ms": round(k.total_us / 1000.0, 2),
                    }
                    for k in o.kernel_breakdown[:3]
                ],
            }
            for o in top_ops
        ],
        "scalar_compute_paths": scalar_fams or None,
        "dataloader": {
            "main_wait_count": dl.main_wait_count,
            "main_wait_ms": round(dl.main_wait_us / 1000.0, 2),
            "main_gpu_idle_ms": round(dl.main_gpu_idle_us / 1000.0, 2) if dl.main_gpu_idle_us is not None else None,
            "worker_count": len(dl.worker_pids),
            "slowest_hotspot": dl.slowest_batch.hotspot_chain if dl.slowest_batch else None,
        }
        if dl.main_wait_count > 0 or dl.worker_batch_count > 0
        else None,
        "checkpoints": {
            "count": ckpt.save_count,
            "total_ms": round(ckpt.total_save_us / 1000.0, 2),
            "saves_per_step": ckpt.saves_per_step_ratio,
        }
        if ckpt.save_count > 0
        else None,
    }


def _build_messages(digest: Dict[str, Any], lang: str, max_suggestions: int) -> List[Dict[str, str]]:
    payload_str = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
    if lang == "zh":
        system = (
            "你是 PyTorch 性能优化助手。请扫一遍给出的诊断数据，用最简短、通俗的大白话给出修改建议。\n"
            "要求：\n"
            f"1. 最多输出 {max_suggestions} 条最值得改的建议（按收益从大到小）；同一块空闲/通信（例如标了 in_dataloader 的空泡）合并成一条，绝不拆开重复算。\n"
            "2. 预计省时必须守预算：空闲类合计 <= window.idle_ms，通信类 <= window.exposed_comm_ms，全部合计 < window.total_ms。\n"
            "3. 每条尽量短小直白（每项 1 句话），少用黑话，优先指出 top_host_stalls/top_idle_gaps/top_ops 里的具体函数或算子，直接说清：卡在哪、怎么改、大概省多少时间；术语随 window.backend（rocm 用 HIP Graph/RCCL/MIOpen，cuda 用 CUDA Graph/NCCL/cuDNN）。\n"
            "4. 严格遵守数据里的 anti_recommendations，绝不编造数据里没有的文件或数字。\n"
            '5. 只返回如下 JSON（不要多余解释）：\n'
            '{"summary":"一句话说明整体主要慢在哪","suggestions":[{"title":"简短标题","problem":"一句话说清卡在哪","action":"一句话说清具体改什么","expected_gain":"预计省 ~XXms"}]}'
        )
        user = f"诊断数据：\n{payload_str}"
    else:
        system = (
            "You are a PyTorch performance assistant. Scan the diagnosis digest once and give the simplest, "
            "shortest, plain-language fix suggestions.\n"
            "Rules:\n"
            f"1. Return at most {max_suggestions} highest-impact suggestions; merge overlapping issues (e.g. gaps flagged `in_dataloader`) into one item instead of double-counting.\n"
            "2. Respect `window` budgets: idle-related gains <= `window.idle_ms`, comm-related <= `window.exposed_comm_ms`, total < `window.total_ms`.\n"
            "3. Keep every field to 1 short plain sentence naming the specific function/op from `top_host_stalls`/`top_idle_gaps`/`top_ops`: where it stalls, what to change, and rough time saved; match hardware terms to `window.backend` (HIP Graph/RCCL on rocm; CUDA Graph/NCCL on cuda).\n"
            "4. Respect any `anti_recommendations` and never invent numbers or files not in the data.\n"
            "5. Return strict JSON only:\n"
            '{"summary":"One-sentence bottom line","suggestions":[{"title":"Short title","problem":"1-sentence bottleneck","action":"1-sentence concrete change","expected_gain":"~XXms saved"}]}'
        )
        user = f"Diagnosis digest:\n{payload_str}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_advice(raw_text: str, max_suggestions: int, lang: str = "zh") -> AdviceResult:
    cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
    candidate = cleaned
    fenced = _JSON_BLOCK_RE.findall(cleaned)
    if fenced:
        candidate = fenced[-1]
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return AdviceResult(summary=cleaned, suggestions=[], raw_text=cleaned)

    if not isinstance(obj, dict):
        return AdviceResult(summary=cleaned, suggestions=[], raw_text=cleaned)

    default_title = "优化建议" if normalize_lang(lang) == "zh" else "Optimization Suggestion"
    summary = str(obj.get("summary") or "").strip()
    raw_items = obj.get("suggestions")
    items: List[SimpleSuggestion] = []
    if isinstance(raw_items, list):
        for entry in raw_items[:max_suggestions]:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            problem = str(entry.get("problem") or "").strip()
            action = str(entry.get("action") or "").strip()
            gain = str(entry.get("expected_gain") or "").strip()
            if title or action:
                items.append(
                    SimpleSuggestion(
                        title=title or default_title,
                        problem=problem,
                        action=action,
                        expected_gain=gain,
                    )
                )
    if not summary and not items:
        return AdviceResult(summary=cleaned, suggestions=[], raw_text=cleaned)
    return AdviceResult(summary=summary, suggestions=items, raw_text=cleaned)


def generate_advice(
    report: DiagnosisReport,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    lang: str = "zh",
    max_suggestions: int = 3,
    timeout_s: float = 45.0,
    client: Optional[TextCompletionClient] = None,
) -> AdviceResult:
    """Hand a deterministic `DiagnosisReport` to an AI once to get 1-3 short, plain-language fix suggestions."""
    norm_lang = normalize_lang(lang)
    cap = max(1, min(int(max_suggestions), 5))
    digest = build_diagnosis_digest(report)
    messages = _build_messages(digest, norm_lang, cap)
    active_client: TextCompletionClient = client or OpenAICompatClient(
        LLMConfig(api_key=api_key, base_url=base_url, model=model, timeout_s=timeout_s)
    )
    resp_model: Optional[str] = None
    usage: Dict[str, int] = {}
    if isinstance(active_client, OpenAICompatClient):
        raw, resp_model, usage = active_client.complete_with_meta(messages)
    else:
        raw = active_client.complete(messages)
    result = _parse_advice(raw, max_suggestions=cap, lang=norm_lang)
    if resp_model:
        result.model = resp_model
    if usage:
        result.usage = usage
    return result
