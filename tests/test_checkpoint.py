"""Checkpoint save overhead detection and isolation from sync/launch/dataloader findings."""

from __future__ import annotations

import json
from pathlib import Path

from tracesieve import analyze_trace
from tracesieve.reporting import render_markdown_report


def test_detects_periodic_checkpoint_saves_separately(tmp_path: Path) -> None:
    """4 profiled steps saving a checkpoint every iter (0.89-0.97s, total 3.68s) must emit CHECKPOINT_OVERHEAD separately."""
    events = []
    main_pid = 1000
    main_tid = 1000
    gpu_pid = 0
    stream = 7
    t = 50_000_000.0
    corr = 100
    save_durs = [890_000.0, 920_000.0, 900_000.0, 970_000.0]

    for idx, ckpt_dur in enumerate(save_durs, start=1):
        step_start = t
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::mm",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + 1_000.0,
                "dur": 200.0,
                "args": {"External id": corr, "Input Dims": [[2048, 2048], [2048, 2048]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + 1_050.0,
                "dur": 30.0,
                "args": {"correlation": corr, "External id": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ampere_bf16_gemm_kernel",
                "pid": gpu_pid,
                "tid": stream,
                "ts": t + 1_100.0,
                "dur": 1_500_000.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        corr += 1

        cs = t + 1_510_000.0
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "mmengine/hooks/checkpoint_hook.py(285): _save_checkpoint",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs,
                "dur": ckpt_dur,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "torch/serialization.py(618): save",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs + 5_000.0,
                "dur": ckpt_dur - 10_000.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaStreamSynchronize",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs + 8_000.0,
                "dur": 40_000.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "gpu_memcpy",
                "name": "Memcpy DtoH (Device -> Pinned)",
                "pid": gpu_pid,
                "tid": stream,
                "ts": cs + 50_000.0,
                "dur": 120_000.0,
                "args": {"correlation": corr, "stream": stream},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "<built-in method write of _io.BufferedWriter object at 0x7f112233>",
                "pid": main_pid,
                "tid": main_tid,
                "ts": cs + 200_000.0,
                "dur": ckpt_dur - 250_000.0,
            }
        )
        corr += 1

        step_end = cs + ckpt_dur + 5_000.0
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": f"ProfilerStep#{idx}",
                "pid": main_pid,
                "tid": main_tid,
                "ts": step_start,
                "dur": step_end - step_start,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "torch/utils/checkpoint.py(313): checkpoint",
                "pid": main_pid,
                "tid": main_tid,
                "ts": step_start + 500.0,
                "dur": 100_000.0,
            }
        )
        t = step_end + 10_000.0

    trace_file = tmp_path / "periodic_ckpt.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    ckpt = report.ir.checkpoint_profile
    assert ckpt.save_count == 4
    assert ckpt.profiled_step_count == 4
    assert ckpt.saves_per_step_ratio == 1.0
    assert abs(ckpt.total_save_us - 3_680_000.0) < 1e-3
    assert abs(ckpt.min_save_us - 890_000.0) < 1e-3
    assert abs(ckpt.max_save_us - 970_000.0) < 1e-3
    assert ckpt.total_d2h_us >= 400_000.0
    assert ckpt.total_io_write_us >= 2_500_000.0

    categories = {f.category for f in report.findings}
    assert "CHECKPOINT_OVERHEAD" in categories
    assert "SYNC_DRAIN" not in categories
    assert "DATALOADER_STARVATION" not in categories

    cf = next(f for f in report.findings if f.category == "CHECKPOINT_OVERHEAD")
    assert cf.severity.value == "P0"
    assert "3.68s" in cf.title
    assert "0.89s" in cf.title and "0.97s" in cf.title

    md = render_markdown_report(report)
    assert "### Checkpoint Save Overhead" in md
    assert "SPCONV_ALLOW_TF32" in md or "checkpoint" in md.lower()


def test_checkpoint_recognizes_spaced_profiler_step_names() -> None:
    """`ProfilerStep #N` with spaces must count toward `profiled_step_count` and `saves_per_step_ratio`."""
    from tracesieve.analyzers.checkpoint import extract_checkpoint_profile

    events = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep #1", "pid": 1, "tid": 10, "ts": 0.0, "dur": 500_000.0},
        {"ph": "X", "cat": "python_function", "name": "trainer.py(99): save_checkpoint", "pid": 1, "tid": 10, "ts": 200_000.0, "dur": 250_000.0},
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep #2", "pid": 1, "tid": 10, "ts": 510_000.0, "dur": 500_000.0},
        {"ph": "X", "cat": "python_function", "name": "trainer.py(99): save_checkpoint", "pid": 1, "tid": 10, "ts": 710_000.0, "dur": 250_000.0},
    ]
    prof = extract_checkpoint_profile(events)
    assert prof.save_count == 2
    assert prof.profiled_step_count == 2
    assert prof.saves_per_step_ratio == 1.0
    assert [s.step_id for s in prof.saves] == [1, 2]
