# TraceSieve

[![CI](https://github.com/Serendipity-matong/TraceSieve/actions/workflows/ci.yml/badge.svg)](https://github.com/Serendipity-matong/TraceSieve/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Standalone, critical-path-aware automated bottleneck diagnosis for PyTorch Kineto profiler (`.json` / `.json.gz`) traces.**

TraceSieve is a **100% self-contained, zero-bloat** performance diagnosis engine for PyTorch training and inference traces — requiring only `pydantic>=2.0` (zero dependency on `pandas`, `numpy`, `networkx`, or external profiling frameworks). It scans each trace **once** into a pre-bucketed `TraceIndex` in O(E log E) time, reconstructs the causal critical path, attributes GPU idle bubbles to exact host/device causes, and ranks actionable bottlenecks in English or Chinese across both **CUDA** and **ROCm (HIP / RCCL)**.

---

## Key Capabilities

- **Single-Pass Native Engine**: Parses Kineto `.json` / `.json.gz` once into `TraceIndex` (`gpu_events`, `runtime_events`, `runtime_by_corr`, `cpu_ops`, `host_spans`, `capabilities`, `main_pid`), eliminating redundant raw-JSON scans.
- **Causal Critical-Path Analysis**: Reconstructs step-scoped causal dependencies across main & autograd backward threads, GPU streams, and blocking syncs to separate true step-extending bottlenecks from hidden/overlapped work.
- **Fine-Grained Idle & Sync Attribution**: Distinguishes explicit host-device sync drains (`.item()`, `.nonzero()`, `cudaFree`/`hipFree`, blocking D2H copies), queued cross-stream waits (`cudaStreamWaitEvent`/`hipStreamWaitEvent`), CPU dispatch starvation, and launch overhead.
- **Multi-Rank Distributed Analysis**: Clock-offset-proof collective skew alignment, comm-comp overlap ratios, and straggler detection (both compute-bound and CPU/DataLoader-stalled stragglers), automatically focusing micro-analysis on the slowest rank unless pinned via `--rank`.
- **Bilingual Reports, A/B Diff & Web UI**: Prioritized Markdown (`--lang en` / `--lang zh`) and JSON reports, before-vs-after A/B regression diffs, and an interactive Streamlit upload UI.

---

## Built-in Bottleneck Detectors (9)

| Detector | Category | What It Diagnoses |
| :--- | :--- | :--- |
| `ScalarComputePathDetector` | `SCALAR_COMPUTE_PATH` | Forward/backward GEMM, Conv, SparseConv, or SDPA falling back to non-Tensor-Core scalar/SIMT kernels |
| `RaggedLoopDetector` | `RAGGED_LOOP` | Dynamic-shape sequential loops launching fragmented tiny kernels (with anti-CUDA-Graph guardrails recommending padding/bucketing/varlen) |
| `SyncDrainDetector` | `SYNC_DRAIN` | Explicit/implicit host-device queue drains (`.item()`, `nonzero`, `cudaFree`/`hipFree`, blocking D2H memcpy) |
| `CheckpointOverheadDetector` | `CHECKPOINT_OVERHEAD` | Synchronous main-thread model checkpoint saves (D2H + disk serialization/write), isolated from async writer threads |
| `DataLoaderStarvationDetector` | `DATALOADER_STARVATION` / `DATALOADER_WORKER_BOTTLENECK` | Main-process DataLoader GPU starvation and (when traced) worker-process `get_data_info` / I/O / `collate` drilldown |
| `LaunchOverheadDetector` | `LAUNCH_OVERHEAD` | CPU host dispatch / kernel launch starvation and long (>=50ms) host CPU blocking stalls (with anti-CUDA-Graph guardrails) |
| `GpuWaitDetector` | `GPU_QUEUE_WAIT` | Queued GPU stream waits (`StreamWaitEvent`) and non-sync runtime-dominated bubbles |
| `StragglerCommDetector` | `STRAGGLER_COMM` | Exposed NCCL/RCCL communication, small-message latency-bound collectives, and multi-rank straggler skew |
| `RooflineOpDetector` | `ROOFLINE_OP` | Critical-path-weighted dominant compute, memory-bound, or custom GPU operators |

---

## Architecture

TraceSieve follows a strict **4-layer acyclic (DAG) architecture** enforced by AST tests in CI:

```text
PyTorch Profiler Trace (.json / .json.gz, single-rank or multi-rank)
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 1 · core/        loader · kineto · trace_index · intervals ·   │
│                        frames  (Single-pass TraceIndex + Capabilities)│
└────────────────────────┬─────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 2 · analyzers/   op_tree · timeline · critical_path ·          │
│                        distributed · dataloader · checkpoint ·       │
│                        compute_path   (All consume shared TraceIndex)│
└────────────────────────┬─────────────────────────────────────────────┘
                         ▼
             [ UnifiedTraceIR (schema.py) ]
                         │
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 3 · detectors/   9 pluggable bottleneck detectors (IR-only)    │
└────────────────────────┬─────────────────────────────────────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 4 · reporting/   markdown.py · i18n.py · advisor.py (EN/ZH & AI)│
└──────────────────────────────────────────────────────────────────────┘
```

### Repository Layout

```text
tracesieve/
├── schema.py        # Pure Pydantic IR, Finding, DiagnosisReport & ComparisonReport schemas
├── core/            # File discovery, Kineto rules, single-pass TraceIndex, intervals, call frames
├── analyzers/       # 7 native analyzers populating UnifiedTraceIR
├── detectors/       # Base helpers + 9 independent IR-only bottleneck detectors
├── reporting/       # Bilingual Markdown, A/B diff & single-pass AI advice (`advisor.py`)
├── engine.py        # Top-level orchestrator (`analyze_trace`, `compare_traces`)
└── cli.py           # `tracesieve` CLI entrypoint
app.py               # Optional Streamlit drag-and-drop Web UI
```

---

## Quick Start

### 1. Install

```bash
pip install -e .

# Optional: Streamlit + Plotly Web UI
pip install -e ".[ui]"

# Optional: test dependencies
pip install -e ".[dev]"
```

### 2. Collect a PyTorch Profiler Trace

```python
import torch

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True,
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1),
    on_trace_ready=lambda p: p.export_chrome_trace("trace_rank0.json.gz"),
) as prof:
    for step, batch in enumerate(dataloader):
        train_step(batch)
        prof.step()
```

### 3. Run via CLI

```bash
# Single-rank or multi-rank directory diagnosis (English or Chinese)
tracesieve analyze path/to/trace_rank0.json.gz --lang zh -o report.md --json report.json

# Append concise plain-language AI suggestions (or print only AI advice via --advise-only)
tracesieve analyze path/to/trace_rank0.json.gz --lang zh --advise --llm-model deepseek-chat

# Pin a specific rank, step, or custom critical-path annotation
tracesieve analyze path/to/rank_dir/ --rank 0 --step 2 --lang en

# Before vs. After A/B comparison
tracesieve diff baseline.json.gz optimized.json.gz --lang zh -o diff_report.md
```

**CLI Options (`tracesieve analyze`)**:
- `--rank <int>`: Pin micro-analysis and critical path to a specific rank (otherwise focuses on the detected straggler rank).
- `--step <int>`: Target `ProfilerStep#<id>` for step-scoped critical path (default picks a steady-state step).
- `--annotation <str>`: Custom `user_annotation` / `cpu_op` window name for critical-path analysis.
- `--no-critical-path`: Disable step-scoped critical-path analysis.
- `--lang {en,zh}`: Output language (`en` default, `zh` Chinese).
- `-o, --output <path>` / `--json <path>`: Export Markdown and/or structured JSON report.
- `--advise` / `--advise-only`: Append (or output only) 1–3 concise plain-language AI fix suggestions via any OpenAI-compatible endpoint.
- `--llm-model` / `--llm-base-url` / `--llm-api-key`: Optional overrides for `TRACESIEVE_LLM_*` / `OPENAI_*` environment variables.

### 4. Use via Python API (Including Single-Pass AI Advice)

```python
from tracesieve import (
    analyze_trace,
    compare_traces,
    generate_advice,
    render_comparison_markdown,
    render_markdown_report,
)

# 1. Deterministic diagnosis & A/B comparison
report = analyze_trace("trace_rank0.json.gz")
print(render_markdown_report(report, lang="zh"))

comp = compare_traces("baseline.json.gz", "optimized.json.gz")
print(render_comparison_markdown(comp, lang="zh"))

# 2. Optional: hand `report` to any OpenAI-compatible AI once for 1-3 short, plain-language fix suggestions
advice = generate_advice(
    report,
    api_key="YOUR_API_KEY",                  # or set OPENAI_API_KEY / TRACESIEVE_LLM_API_KEY
    base_url="https://api.deepseek.com/v1",  # or OPENAI_BASE_URL / TRACESIEVE_LLM_BASE_URL
    model="deepseek-chat",                   # or OPENAI_MODEL / TRACESIEVE_LLM_MODEL
    lang="zh",
)
print(advice.to_markdown())
```

### 5. Run via Web UI

```bash
streamlit run app.py
```

### 6. Run Tests

```bash
python3 -m pytest -v
```

---

## Visibility Boundary (DataLoader Workers)

Standard `torch.profiler` runs inside the **main training process** and does not record forked/spawned DataLoader worker subprocesses unless worker-side tracing is attached. When TraceSieve detects main-process DataLoader starvation (`DataLoader.__next__`) without worker traces, it quantifies the exact GPU idle loss and provides `nsys profile --trace=cuda,nvtx,osrt --sample=process-tree` guidance to drill into worker-level I/O wait, CPU decoding, thread oversubscription, or sample skew.

## License

MIT License.
