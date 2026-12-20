"""DataLoader main-process vs. worker-process attribution & partial-CP guard tests."""

from __future__ import annotations

import json
from pathlib import Path

from tracesieve import analyze_trace
from tracesieve.detectors.dataloader import DataLoaderStarvationDetector
from tracesieve.reporting import render_markdown_report
from tracesieve.schema import CriticalPathInfo, StepSummary, UnifiedTraceIR


def test_merged_main_and_worker_dataloader_trace(tmp_path: Path) -> None:
    """Merged main+5-worker trace reproducing exact production edge cases:
    - 6 explicit `main dataloader wait/batch N` (0.77ms) wrapped by 5 wider `enumerate(DataLoader)#...__next__`
      -> must count 6 batches / 0.77ms, NOT 11 batches / 3.42ms!
    - Main wait overlapped with GPU busy time must report only 0.12ms actual GPU idle overlap.
    - Worker `threading._bootstrap` covering the entire fetch must NOT outrank leaf `BufferedReader.read`.
    - Background logging thread `QueueListener` `posix.read` on same PID must NOT pollute hotspots.
    - Slowest batch 50 must surface chain `dataset/get_data_info -> read_json -> BufferedReader.read`.
    """
    events = []
    main_pid = 1000
    main_tid = 1000
    gpu_pid = 0
    stream = 7
    t0 = 10_000_000.0

    main_waits = [
        (45, 120.0, True),
        (46, 130.0, True),
        (47, 110.0, True),
        (48, 140.0, True),
        (49, 130.0, True),
        (50, 140.0, False),
    ]
    t = t0
    corr = 900
    for bid, dur, has_outer_next in main_waits:
        if has_outer_next:
            events.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": "enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__",
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": t - 200.0,
                    "dur": 530.0,
                }
            )
        for cat in ("user_annotation", "dataloader_timing"):
            events.append(
                {
                    "ph": "X",
                    "cat": cat,
                    "name": f"main dataloader wait/batch {bid}",
                    "pid": main_pid,
                    "tid": main_tid,
                    "ts": t,
                    "dur": dur,
                }
            )
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::mm",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + dur + 10.0,
                "dur": 50.0,
                "args": {"External id": corr, "Input Dims": [[4096, 1024], [1024, 1024]]},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": main_pid,
                "tid": main_tid,
                "ts": t + dur + 20.0,
                "dur": 10.0,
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
                "ts": t + dur + 35.0,
                "dur": 200_750.0,
                "args": {"correlation": corr, "External id": corr, "stream": stream},
            }
        )
        t += 200_600.0
        corr += 1

    worker_specs = [
        (2001, 46, 3_180_000.0, 2_580_000.0, 45_000.0, 2_100_000.0),
        (2002, 47, 4_500_000.0, 3_920_000.0, 50_000.0, 3_300_000.0),
        (2003, 48, 5_600_000.0, 4_950_000.0, 55_000.0, 4_100_000.0),
        (2004, 49, 7_200_000.0, 6_550_000.0, 60_000.0, 5_500_000.0),
        (2005, 50, 10_740_000.0, 10_130_000.0, 80_000.0, 8_740_000.0),
    ]
    for wpid, bid, fetch_us, gdi_us, col_us, read_us in worker_specs:
        ws = t0 - fetch_us
        log_tid = wpid + 9000
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "logging/handlers.py(1530): QueueListener._monitor",
                "pid": wpid,
                "tid": log_tid,
                "ts": ws,
                "dur": fetch_us,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "multiprocessing/connection.py(414): _recv_bytes",
                "pid": wpid,
                "tid": log_tid,
                "ts": ws + 100.0,
                "dur": fetch_us - 200.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "<built-in method read of posix module>",
                "pid": wpid,
                "tid": log_tid,
                "ts": ws + 200.0,
                "dur": fetch_us - 400.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "threading.py(1030): _bootstrap",
                "pid": wpid,
                "tid": wpid,
                "ts": ws - 50_000.0,
                "dur": fetch_us + 100_000.0,
            }
        )
        for cat in ("user_annotation", "dataloader_timing"):
            events.append(
                {
                    "ph": "X",
                    "cat": cat,
                    "name": f"worker fetch/batch {bid}",
                    "pid": wpid,
                    "tid": wpid,
                    "ts": ws,
                    "dur": fetch_us,
                }
            )
        events.append(
            {
                "ph": "X",
                "cat": "dataloader_timing",
                "name": "dataset/get_data_info",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + 10_000.0,
                "dur": gdi_us,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "occ4d/dataset.py(210): read_json",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + 15_000.0,
                "dur": read_us + 200_000.0,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "python_function",
                "name": "<built-in method read of _io.BufferedReader object at 0x7f1234567890>",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + 20_000.0,
                "dur": read_us,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "dataloader_timing",
                "name": "dataloader collate",
                "pid": wpid,
                "tid": wpid,
                "ts": ws + fetch_us - col_us - 5_000.0,
                "dur": col_us,
            }
        )

    trace_file = tmp_path / "merged_main_5workers.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    dl = report.ir.dataloader_profile

    assert dl.main_wait_count == 6
    assert dl.main_wait_batch_ids == [45, 46, 47, 48, 49, 50]
    assert abs(dl.main_wait_us - 770.0) < 1e-3
    assert dl.main_gpu_idle_us is not None
    assert abs(dl.main_gpu_idle_us - 120.0) < 1e-3

    assert len(dl.worker_pids) == 5
    assert dl.worker_batch_count == 5
    assert dl.slowest_batch is not None
    assert dl.slowest_batch.batch_id == 50
    assert abs(dl.slowest_batch.io_read_us - 8_740_000.0) < 1e-3
    assert dl.slowest_batch.top_inner_op is not None
    assert "BufferedReader" in dl.slowest_batch.top_inner_op
    assert "_bootstrap" not in dl.slowest_batch.top_inner_op
    assert dl.slowest_batch.hotspot_chain is not None
    assert "dataset/get_data_info" in dl.slowest_batch.hotspot_chain
    assert "read_json" in dl.slowest_batch.hotspot_chain
    assert "BufferedReader" in dl.slowest_batch.hotspot_chain
    assert dl.top_worker_inner_ops and "BufferedReader" in dl.top_worker_inner_ops[0]["name"]

    categories = {f.category for f in report.findings}
    assert "DATALOADER_STARVATION" not in categories
    assert "DATALOADER_WORKER_BOTTLENECK" in categories
    wb = next(f for f in report.findings if f.category == "DATALOADER_WORKER_BOTTLENECK")
    assert wb.severity.value == "P0"
    assert "read_json" in wb.summary

    md = render_markdown_report(report)
    assert "DataLoader Main vs. Worker Breakdown" in md
    assert "Batch 50" in md
    assert "read_json" in md
    assert "QueueListener" not in md
    assert "posix" not in md


def test_worker_logging_thread_queue_read_not_misattributed(tmp_path: Path) -> None:
    """Logging/IPC queue `read()` on a worker thread must NOT be ranked as dataset file I/O."""
    t0 = 10_000_000.0
    events = [
        {
            "ph": "X",
            "cat": "dataloader_timing",
            "name": "main dataloader wait/batch 1",
            "pid": 1000,
            "tid": 1000,
            "ts": t0,
            "dur": 2_000.0,
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "ampere_bf16_gemm_kernel",
            "pid": 0,
            "tid": 7,
            "ts": t0 + 2_100.0,
            "dur": 100_000.0,
            "args": {"correlation": 1, "stream": 7},
        },
        {
            "ph": "X",
            "cat": "dataloader_timing",
            "name": "worker fetch/batch 1",
            "pid": 2001,
            "tid": 2001,
            "ts": t0 - 5_470_000.0,
            "dur": 5_470_000.0,
        },
        {
            "ph": "X",
            "cat": "dataloader_timing",
            "name": "dataset/get_data_info",
            "pid": 2001,
            "tid": 2001,
            "ts": t0 - 5_460_000.0,
            "dur": 4_500_000.0,
        },
        {
            "ph": "X",
            "cat": "python_function",
            "name": "logging/handlers.py(1530): QueueListener._monitor",
            "pid": 2001,
            "tid": 2099,
            "ts": t0 - 5_470_000.0,
            "dur": 5_470_000.0,
        },
        {
            "ph": "X",
            "cat": "python_function",
            "name": "queue.py(171): get",
            "pid": 2001,
            "tid": 2099,
            "ts": t0 - 5_469_000.0,
            "dur": 5_468_000.0,
        },
        {
            "ph": "X",
            "cat": "python_function",
            "name": "<built-in method read of _io.BufferedReader object at 0x7f0011223344>",
            "pid": 2001,
            "tid": 2099,
            "ts": t0 - 5_468_000.0,
            "dur": 5_466_000.0,
        },
    ]
    trace_file = tmp_path / "worker_logging_read.json"
    trace_file.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    report = analyze_trace(trace_file, enable_critical_path=False)
    dl = report.ir.dataloader_profile
    assert dl.slowest_batch is not None
    assert dl.slowest_batch.io_read_us == 0.0
    assert dl.slowest_batch.top_inner_op is None
    assert dl.top_worker_inner_ops == []
    wb = next(f for f in report.findings if f.category == "DATALOADER_WORKER_BOTTLENECK")
    assert "BufferedReader" not in wb.root_cause
    assert "no direct file-read leaf frames were verified" in wb.root_cause


def test_dataloader_partial_cp_window_guard() -> None:
    """Partial-window CP must not drastically undercount full-window DataLoader starvation."""
    ir = UnifiedTraceIR(
        source_paths=["dummy.json"],
        step_summary=StepSummary(total_time_us=1_000_000.0, true_idle_us=500_000.0),
        critical_path=CriticalPathInfo(succeeded=True),
        dataloader_wait_us=600_000.0,
        dataloader_cp_us=9_000.0,
        dataloader_call_count=5,
    )
    findings = DataLoaderStarvationDetector().detect(ir)
    assert len(findings) == 1
    assert findings[0].estimated_step_gain_ms >= 400.0

    # Inner-frame attributed gaps inside `main_wait_spans` (e.g. scipy.zoom without "dataloader" in call_stack)
    # must still count toward `dl_idle_us` and `dl_cp_idle_us`.
    from tracesieve.schema import DataLoaderProfile, IdleGapRecord

    ir_inner = UnifiedTraceIR(
        source_paths=["owlv2.json"],
        step_summary=StepSummary(total_time_us=200_000.0, true_idle_us=120_000.0),
        critical_path=CriticalPathInfo(succeeded=True),
        dataloader_profile=DataLoaderProfile(
            main_wait_count=1,
            main_wait_us=120_000.0,
            main_gpu_idle_us=None,
            main_wait_spans=[(10_000.0, 130_000.0)],
        ),
        dataloader_wait_us=120_000.0,
        dataloader_call_count=1,
        idle_gaps=[
            IdleGapRecord(
                gap_id=0,
                start_us=11_000.0,
                end_us=129_000.0,
                dur_us=118_000.0,
                label="CPU_OP_DOMINATED",
                drain_type="starved",
                covering_cpu_op="scipy/ndimage/_interpolation.py(739): zoom",
                call_stack="image_processing_owlv2.py(301): resize -> scipy/ndimage/_interpolation.py(739): zoom",
                on_critical_path=True,
            )
        ],
    )
    inner_findings = DataLoaderStarvationDetector().detect(ir_inner)
    assert len(inner_findings) == 1
    assert inner_findings[0].critical_path_backed is True
    assert inner_findings[0].evidence["gpu_starved_ms"] == 118.0


def test_single_process_trace_without_main_pid_does_not_report_fake_worker() -> None:
    """When main_pid is unknown (CPU-only trace), main-thread default_collate/get_data_info must not create fake workers."""
    from tracesieve.analyzers.dataloader import extract_dataloader_profile

    events = [
        {"ph": "X", "cat": "python_function", "name": "dataset/get_data_info", "pid": 500, "tid": 1, "ts": 100.0, "dur": 5_000.0},
        {"ph": "X", "cat": "python_function", "name": "default_collate", "pid": 500, "tid": 1, "ts": 5_200.0, "dur": 1_000.0},
    ]
    prof, _ = extract_dataloader_profile(events)
    assert prof.worker_pids == []
    assert prof.worker_batch_count == 0
    assert prof.collate_total_us == 0.0
