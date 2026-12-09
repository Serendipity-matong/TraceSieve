# TraceSieve

[![CI](https://github.com/Serendipity-matong/TraceSieve/actions/workflows/ci.yml/badge.svg)](https://github.com/Serendipity-matong/TraceSieve/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Standalone, critical-path-aware automated bottleneck diagnosis for PyTorch profiler (`.json` / `.json.gz`) traces.**

TraceSieve is a **100% self-contained, lightweight** PyTorch Kineto trace diagnosis engine (only `pydantic>=2.0` required — zero dependency on `pandas`, `numpy`, `networkx`, or external profiling frameworks). It parses each trace **once** in $O(E \log E)$ time and combines macro distributed / critical-path analysis with micro operator, GPU timeline, and fine-grained idle-gap attribution, supporting both **CUDA** and **ROCm (HIP / RCCL)** across training and inference workloads.

---

## Highlights

- **Single-Pass Native Engine ($O(E \log E)$)**: Parses Kineto JSON/gzip once and runs native op-tree attribution, GPU timeline sweep-line, multi-rank straggler/skew analysis, and causal critical-path DAG reconstruction in pure Python.
- **Critical-Path-Weighted Prioritization**: Distinguishes hidden/overlapped work on auxiliary streams from bottlenecks that actually extend step latency.
- **Fine-Grained Idle & Sync Attribution**: Separates explicit host-device sync drains (`.item()`, `.nonzero()`, `cudaFree`/`hipFree`, blocking D2H copies), queued stream waits (`StreamWaitEvent`), CPU starvation, and kernel launch overhead.
- **Specialized Pluggable Detectors**:
  - `RaggedLoopDetector` — dynamic-shape sequential loops with anti-CUDA-Graph guardrails (recommends Ragged Padding / Bucketing / Varlen).
  - `SyncDrainDetector` & `GpuWaitDetector` — sync drains and queued cross-stream GPU waits.
  - `DataLoaderStarvationDetector` — main-process DataLoader wait + worker-process drilldown (when traced).
  - `CheckpointOverheadDetector` — blocking model checkpoint save overhead (D2H + disk write).
  - `ComputePathDetector` & `RooflineOpDetector` — non-Tensor-Core scalar/SIMT fallbacks and critical-path-weighted hot ops.
  - `StragglerCommDetector` — multi-rank straggler ranks, comm-comp overlap, and clock-offset-proof collective skew.
- **Bilingual Reports + A/B Diff + Web UI**: English (`--lang en`) and Chinese (`--lang zh`) Markdown reports, JSON export, before-vs-after diff, and Streamlit upload UI.

---

## Architecture

```text
PyTorch Profiler Trace (.json / .json.gz, single-rank or multi-rank)
                         │
                         ▼  (Single-pass JSON load & capability probe)
    ┌────────────────────┼────────────────────┬────────────────────┐
    ▼                    ▼                    ▼                    ▼
[Op Tree]          [GPU Timeline]      [Distributed]       [Critical Path]
• Call-site &      • Compute/Comm/     • Straggler rank    • Causal backward
  Input Dims         Idle sweep-line   • Comm-comp overlap   DAG trace
• Kernel exec-path • Sync / Wait /     • Clock-offset-     • CP breakdown &
  classification     Starvation gaps     proof NCCL skew     correlation IDs
    └────────────────────┴────────────────────┴────────────────────┘
                         │  + Domain Extractors (DataLoader, Checkpoint, ComputePath, Comm)
                         ▼
       [Unified Trace IR + Correlation-ID Critical-Path Alignment]
                         │
                         ▼
               [Pluggable Bottleneck Detectors]
                         │
                         ▼
      [Prioritized EN / ZH Markdown, JSON Report & A/B Diff]
```

---

## Quick Start

### 1. Install

```bash
pip install -e .
# Optional: install UI extras (Streamlit + Plotly)
pip install -e ".[ui]"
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
# Single or multi-rank diagnosis (English or Chinese)
tracesieve analyze path/to/trace_rank0.json.gz --lang zh -o report.md --json report.json

# Before vs. After optimization comparison
tracesieve diff baseline.json.gz optimized.json.gz --lang zh -o diff_report.md
```

### 4. Run via Web UI (Drag-and-Drop JSON Upload)

```bash
streamlit run app.py
```

---

## Visibility Boundary (DataLoader Workers)

Standard `torch.profiler` runs inside the **main training process** and does not record forked/spawned DataLoader worker subprocesses unless worker-side tracing is attached. When TraceSieve detects main-process DataLoader starvation (`DataLoader.__next__`) without worker traces, it quantifies the exact GPU idle loss and provides `nsys profile --trace=cuda,nvtx,osrt --sample=process-tree` guidance to drill into worker-level I/O wait, CPU decoding, thread oversubscription, or sample skew.

## License

MIT License.
