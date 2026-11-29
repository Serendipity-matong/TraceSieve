# TraceSieve

[![CI](https://github.com/Serendipity-matong/TraceSieve/actions/workflows/ci.yml/badge.svg)](https://github.com/Serendipity-matong/TraceSieve/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Critical-path-aware automated bottleneck diagnosis for PyTorch profiler (`.json` / `.json.gz`) traces.**

TraceSieve bridges the gap between **macro distributed execution graphs** ([HTA / HolisticTraceAnalysis](https://github.com/facebookresearch/HolisticTraceAnalysis)) and **micro operator / idle-gap attribution** ([TraceLens](https://github.com/AMD-AGI/TraceLens)), while adding specialized detectors for real-world autonomous driving & multimodal training bottlenecks — such as **variable-length (ragged) sequential loops** (`single_loss`, per-sample refine/patch) where generic tools mistakenly recommend static CUDA Graphs.

---

## Why TraceSieve?

| Capability | HTA | TraceLens | **TraceSieve** |
| :--- | :---: | :---: | :---: |
| Critical Path Dependency Graph (DAG) | ✅ | ❌ | ✅ *(via HTA adapter)* |
| Multi-Rank Straggler Identification | ✅ | ⚠️ *(NCCL skew only)* | ✅ *(HTA Straggler + TraceLens NCCL)* |
| Call-Stack + Shape Aggregation & Idle Gap Classification | ❌ | ✅ | ✅ *(via TraceLens adapter)* |
| Critical-Path-Weighted Priority Ranking | ❌ | ❌ | ✅ *(filters hidden/overlapped noise)* |
| **Dynamic-Shape / Ragged Loop Detector** *(anti-CUDA-Graph guard)* | ❌ | ❌ | ✅ *(recommends Ragged Padding / Bucketing / Varlen)* |
| Upload JSON Web UI + A/B Diff Report | ❌ | ❌ | ✅ *(CLI + Streamlit UI)* |

---

## Architecture

```text
PyTorch Profiler Trace (.json / .json.gz, single-rank or multi-rank)
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
  [HTA Adapter]                   [TraceLens Adapter]
  • Critical Path DAG             • Trace2Tree (Py stack + Input Dims)
  • Multi-rank Stragglers         • IdleTimeAnalyser (Sync / Launch / CPU)
  • Comm-Comp Overlap             • GPU Timeline + Multi-rank NCCL Skew
        └────────────────┬────────────────┘
                         ▼
       [Unified Trace IR + Correlation-ID Alignment]
                         │
                         ▼
               [Pluggable Detectors]
  • RaggedLoopDetector      — dynamic-shape sequential loops (e.g., Occ4D single_loss)
  • SyncDrainDetector       — .item() / nonzero / bool_mask / cudaFree queue drains
  • DataLoaderStarvation    — main-thread DataLoader wait + worker drilldown hint
  • StragglerCommDetector   — exposed NCCL comm & slow-rank skew
  • RooflineOpDetector      — critical-path-weighted compute/memory hot ops
                         │
                         ▼
      [Prioritized Markdown / JSON Report & A/B Diff]
```

---

## Quick Start

### 1. Install

```bash
pip install -e .
# Optional: install UI extras (Streamlit + Plotly)
pip install -e ".[ui]"
# Optional: install HTA and TraceLens engines
pip install HolisticTraceAnalysis
pip install git+https://github.com/AMD-AGI/TraceLens.git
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
# Single or multi-rank diagnosis
tracesieve analyze path/to/trace_rank0.json.gz -o report.md --json report.json

# Before vs. After optimization comparison (e.g., single_loss vs. ragged padding)
tracesieve diff baseline.json.gz optimized.json.gz -o diff_report.md
```

### 4. Run via Web UI (Drag-and-Drop JSON Upload)

```bash
streamlit run app.py
```

---

## Visibility Boundary (DataLoader Workers)

PyTorch Profiler (`torch.profiler`) runs only inside the **main training process** and does not record forked/spawned DataLoader worker subprocesses. When TraceSieve detects main-process DataLoader starvation (`DataLoader.__next__`), it quantifies the GPU idle loss and provides exact `nsys profile --trace=cuda,nvtx,osrt --sample=process-tree` guidance to drill into worker-level IO wait, CPU decoding, thread oversubscription, or sample skew.

## License

MIT License.
