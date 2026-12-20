"""DataLoader main-process wait vs. worker-process fetch/get_data_info/collate extractor."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.frames import dedup_frames, normalize_frame_name
from ..core.intervals import keep_outermost_intervals, merge_intervals
from ..core.kineto import DL_TIMING_CATS, is_main_dataloader_wait_name
from ..core.trace_index import TraceSource, ensure_trace_index
from ..schema import DataLoaderProfile, WorkerBatchRecord

_WORKER_EVENT_CATS = DL_TIMING_CATS | frozenset({"cpu_op", "python_function"})
_BATCH_ID_RE = re.compile(r"batch[\s/_#-]*(\d+)", re.IGNORECASE)
_IO_READ_KEYWORDS = (
    "io.read",
    "readinto",
    "pread",
    "os.read",
    "posix.read",
    "pickle.load",
    "unpickler.load",
    "imdecode",
    "cv2.imread",
)
_WORKER_BOILERPLATE_MARKERS = (
    "threading.py",
    "_bootstrap",
    "_worker_loop",
    "multiprocessing/process.py",
    "multiprocessing/spawn.py",
    "multiprocessing/forkserver.py",
    "multiprocessing/queues.py",
    "torch/utils/data/_utils/worker.py",
    "torch/utils/data/_utils/fetch.py",
    "runpy.py",
    "<module>",
)
_NON_DATA_IO_MARKERS = (
    "logging/",
    "logging\\",
    "queuelistener",
    "queuehandler",
    "loguru",
    "tensorboard",
    "wandb",
    "multiprocessing/connection.py",
    "multiprocessing/queues.py",
    "multiprocessing/synchronize.py",
    "multiprocessing/resource_tracker.py",
    "queue.py",
    "selectors.py",
    "socket.py",
    "recv_bytes",
    "_recv_bytes",
    "grpc",
)


def _parse_batch_id(name: str) -> Optional[int]:
    m = _BATCH_ID_RE.search(name)
    return int(m.group(1)) if m else None


def _is_worker_fetch_name(name: str) -> bool:
    low = name.lower()
    return "worker fetch" in low or "worker_fetch" in low


def _is_get_data_info_name(name: str) -> bool:
    low = name.lower()
    return "get_data_info" in low or "get data info" in low


def _is_collate_name(name: str) -> bool:
    low = name.lower()
    return (
        "dataloader collate" in low
        or "dataloader_collate" in low
        or "collate_fn" in low
        or "default_collate" in low
    )


def _is_io_read_op(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _IO_READ_KEYWORDS) or (
        ("bufferedreader" in low or "fileio" in low) and "read" in low
    )


def _is_worker_boilerplate(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _WORKER_BOILERPLATE_MARKERS)


def _is_non_data_io_frame(name: str) -> bool:
    """Identify logging / IPC / queue-listener frames whose `read()` calls are NOT dataset file I/O."""
    low = name.lower()
    return any(m in low for m in _NON_DATA_IO_MARKERS)


def _compute_batch_self_time_and_chain(
    tid_events: List[Tuple[str, float, float, str]],
    batch_start: float,
    batch_end: float,
    target_tids: Optional[Set[str]] = None,
) -> Tuple[Dict[str, float], Dict[str, float], float, Optional[str], float, Optional[str]]:
    """Compute exclusive (self) time per inner op and trace the hottest leaf's call chain."""
    by_tid: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    for tid, s, e, name in tid_events:
        cs = max(batch_start, s)
        ce = min(batch_end, e)
        if ce > cs:
            by_tid[tid].append((cs, ce, name))

    if target_tids:
        matched_tids = {
            tid: evs
            for tid, evs in by_tid.items()
            if tid in target_tids
            and any(
                not _is_worker_boilerplate(n)
                and not _is_worker_fetch_name(n)
                and not _is_non_data_io_frame(n)
                for _s, _e, n in evs
            )
        }
        if matched_tids:
            by_tid = matched_tids

    self_totals: Dict[str, float] = defaultdict(float)
    incl_totals: Dict[str, float] = defaultdict(float)
    io_read_spans: List[Tuple[float, float]] = []
    best_chain_by_op: Dict[str, Tuple[float, List[str]]] = {}

    for _tid, evs in by_tid.items():
        evs.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        n = len(evs)
        parents: List[int] = [-1] * n
        direct_children: List[List[Tuple[float, float]]] = [[] for _ in range(n)]
        is_non_data_io: List[bool] = [False] * n
        stack: List[int] = []

        for i, (s, e, name) in enumerate(evs):
            while stack and evs[stack[-1]][1] <= s + 0.5:
                stack.pop()
            if stack:
                p_idx = stack[-1]
                ps, pe, _ = evs[p_idx]
                parents[i] = p_idx
                cs, ce = max(ps, s), min(pe, e)
                if ce > cs:
                    direct_children[p_idx].append((cs, ce))
                is_non_data_io[i] = is_non_data_io[p_idx] or _is_non_data_io_frame(name)
            else:
                is_non_data_io[i] = _is_non_data_io_frame(name)
            stack.append(i)

        per_name_spans: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for i, (s, e, name) in enumerate(evs):
            if is_non_data_io[i]:
                continue

            dur = e - s
            child_merged = merge_intervals(direct_children[i])
            child_dur = sum(ce - cs for cs, ce in child_merged)
            self_us = max(0.0, dur - child_dur)

            if _is_io_read_op(name):
                io_read_spans.append((s, e))

            if _is_worker_boilerplate(name) or _is_worker_fetch_name(name):
                continue

            per_name_spans[name].append((s, e))
            self_totals[name] += self_us

            if (
                self_us > 0
                and not _is_get_data_info_name(name)
                and not _is_collate_name(name)
                and self_us > best_chain_by_op.get(name, (-1.0, []))[0]
            ):
                chain_rev: List[str] = [name]
                cur_p = parents[i]
                while cur_p != -1:
                    p_name = evs[cur_p][2]
                    if (
                        not _is_worker_boilerplate(p_name)
                        and not _is_worker_fetch_name(p_name)
                        and not _is_non_data_io_frame(p_name)
                    ):
                        if p_name != chain_rev[-1]:
                            chain_rev.append(p_name)
                    cur_p = parents[cur_p]
                best_chain_by_op[name] = (self_us, list(reversed(chain_rev)))

        for op_name, spans in per_name_spans.items():
            incl_totals[op_name] += sum(ce - cs for cs, ce in merge_intervals(spans))

    io_read_us = sum(e - s for s, e in merge_intervals(io_read_spans))

    ranked_self = [
        (name, dur)
        for name, dur in self_totals.items()
        if not _is_get_data_info_name(name) and not _is_collate_name(name) and dur > 0
    ]
    ranked_self.sort(key=lambda x: -x[1])
    top_op = ranked_self[0][0] if ranked_self else None
    top_self_us = ranked_self[0][1] if ranked_self else 0.0

    chain_str: Optional[str] = None
    if top_op and top_op in best_chain_by_op:
        chain_frames = dedup_frames(best_chain_by_op[top_op][1])
        if len(chain_frames) > 4:
            chain_frames = [chain_frames[0]] + chain_frames[-3:]
        chain_str = " -> ".join(chain_frames)

    return self_totals, incl_totals, io_read_us, top_op, top_self_us, chain_str


def extract_dataloader_profile(
    source: TraceSource,
    main_pid: Optional[str] = None,
) -> Tuple[DataLoaderProfile, List[Tuple[float, float]]]:
    """Separate main-process DataLoader waits from worker-side fetch / get_data_info / collate timings."""
    idx = ensure_trace_index(source)
    resolved_main = main_pid or idx.main_pid
    profile = DataLoaderProfile(main_pid=resolved_main)

    main_explicit_by_batch: Dict[int, Tuple[float, float]] = {}
    main_explicit_unbatched: List[Tuple[float, float]] = []
    main_fallback_next: List[Tuple[float, float]] = []

    worker_fetches_by_batch: Dict[Tuple[str, int], Tuple[float, float, str]] = {}
    worker_fetches_unbatched: List[Tuple[str, str, float, float]] = []
    worker_get_data_info: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    worker_collate: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    worker_pids_set: Set[str] = set()
    per_pid_inner_events: Dict[str, List[Tuple[str, float, float, str]]] = defaultdict(list)

    def _visit_host_event(pid: str, tid: str, ts: float, end: float, cat: str, name: str) -> None:
        is_main_pid = resolved_main is None or not pid or pid == resolved_main
        is_worker_pid = resolved_main is None or pid != resolved_main

        if cat in DL_TIMING_CATS and is_main_dataloader_wait_name(name):
            if not is_main_pid:
                return
            low = name.lower()
            is_explicit_main = "main dataloader wait" in low or "main_dataloader_wait" in low
            if is_explicit_main:
                batch_id = _parse_batch_id(name)
                if batch_id is not None:
                    prev = main_explicit_by_batch.get(batch_id)
                    if prev is None or (end - ts) > (prev[1] - prev[0]):
                        main_explicit_by_batch[batch_id] = (ts, end)
                else:
                    main_explicit_unbatched.append((ts, end))
                return
            main_fallback_next.append((ts, end))
            return

        if cat in DL_TIMING_CATS and _is_worker_fetch_name(name):
            if is_worker_pid and pid:
                worker_pids_set.add(pid)
            batch_id = _parse_batch_id(name)
            if batch_id is not None:
                key = (pid, batch_id)
                prev = worker_fetches_by_batch.get(key)
                if prev is None or (end - ts) > (prev[1] - prev[0]):
                    worker_fetches_by_batch[key] = (ts, end, tid)
            else:
                worker_fetches_unbatched.append((pid, tid, ts, end))
            return

        if _is_get_data_info_name(name):
            if is_worker_pid:
                if resolved_main is not None and pid:
                    worker_pids_set.add(pid)
                worker_get_data_info[pid].append((ts, end, tid))
                per_pid_inner_events[pid].append((tid, ts, end, normalize_frame_name(name)))
            return

        if _is_collate_name(name):
            if is_worker_pid:
                if resolved_main is not None and pid:
                    worker_pids_set.add(pid)
                worker_collate[pid].append((ts, end))
                per_pid_inner_events[pid].append((tid, ts, end, normalize_frame_name(name)))
            return

        if is_worker_pid:
            clean = normalize_frame_name(name)
            if clean:
                per_pid_inner_events[pid].append((tid, ts, end, clean))

    for sp in idx.host_spans:
        if sp.dur > 0:
            _visit_host_event(sp.pid, sp.tid, sp.ts, sp.end, sp.cat, sp.name)
    for op in idx.cpu_ops:
        if op.dur > 0:
            _visit_host_event(op.pid, op.tid, op.ts, op.end, "cpu_op", op.name)

    if main_explicit_by_batch or main_explicit_unbatched:
        main_spans: List[Tuple[float, float]] = list(main_explicit_by_batch.values())
        if main_explicit_unbatched:
            for s, e in keep_outermost_intervals(main_explicit_unbatched):
                if not any(
                    (ms <= s + 1.0 and me >= e - 1.0) or (s <= ms + 1.0 and e >= me - 1.0)
                    for ms, me in main_spans
                ):
                    main_spans.append((s, e))
        merged_main = merge_intervals(main_spans)
        profile.main_wait_count = len(main_spans)
        profile.main_wait_batch_ids = sorted(main_explicit_by_batch.keys())
    else:
        outer_next = keep_outermost_intervals(main_fallback_next)
        merged_main = merge_intervals(outer_next)
        profile.main_wait_count = len(outer_next)
        profile.main_wait_batch_ids = []

    profile.main_wait_us = sum(e - s for s, e in merged_main)
    profile.main_wait_spans = list(merged_main)

    worker_batch_specs: List[Tuple[str, Optional[str], Optional[int], float, float]] = []
    batched_spans_by_pid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for (pid, bid), (s, e, fetch_tid) in worker_fetches_by_batch.items():
        worker_batch_specs.append((pid, fetch_tid, bid, s, e))
        batched_spans_by_pid[pid].append((s, e))
    if worker_fetches_unbatched:
        by_pid_tid: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
        for pid, fetch_tid, s, e in worker_fetches_unbatched:
            by_pid_tid[(pid, fetch_tid)].append((s, e))
        for (pid, fetch_tid), spans in by_pid_tid.items():
            existing = batched_spans_by_pid.get(pid, [])
            for s, e in keep_outermost_intervals(spans):
                if any(
                    (bs <= s + 1.0 and be >= e - 1.0) or (s <= bs + 1.0 and e >= be - 1.0)
                    for bs, be in existing
                ):
                    continue
                worker_batch_specs.append((pid, fetch_tid, None, s, e))

    global_self_totals: Dict[str, float] = defaultdict(float)
    global_incl_totals: Dict[str, float] = defaultdict(float)
    worker_records: List[WorkerBatchRecord] = []

    for pid, fetch_tid, bid, s, e in worker_batch_specs:
        fetch_us = e - s
        gdi_hits = [
            (max(s, gs), min(e, ge), gtid)
            for gs, ge, gtid in worker_get_data_info.get(pid, [])
            if gs < e and ge > s
        ]
        gdi_spans = [(gs, ge) for gs, ge, _gtid in gdi_hits]
        col_spans = [
            (max(s, cs), min(e, ce))
            for cs, ce in worker_collate.get(pid, [])
            if cs < e and ce > s
        ]
        gdi_us = sum(x[1] - x[0] for x in merge_intervals(gdi_spans))
        col_us = sum(x[1] - x[0] for x in merge_intervals(col_spans))

        target_tids: Set[str] = set()
        if fetch_tid:
            target_tids.add(fetch_tid)
        for _gs, _ge, gtid in gdi_hits:
            if gtid:
                target_tids.add(gtid)

        self_t, incl_t, io_read_us, top_op, top_self_us, chain_str = _compute_batch_self_time_and_chain(
            per_pid_inner_events.get(pid, []), s, e, target_tids=target_tids or None
        )
        for k, v in self_t.items():
            if not _is_get_data_info_name(k) and not _is_collate_name(k):
                global_self_totals[k] += v
                global_incl_totals[k] += incl_t.get(k, v)

        worker_records.append(
            WorkerBatchRecord(
                batch_id=bid,
                worker_pid=pid,
                fetch_us=fetch_us,
                get_data_info_us=gdi_us,
                collate_us=col_us,
                io_read_us=io_read_us,
                top_inner_op=top_op,
                top_inner_us=top_self_us,
                hotspot_chain=chain_str,
            )
        )

    profile.worker_pids = sorted(worker_pids_set)
    profile.collate_total_us = sum(
        sum(x[1] - x[0] for x in merge_intervals(spans))
        for pid, spans in worker_collate.items()
        if pid in worker_pids_set
    )

    if worker_records:
        worker_records.sort(key=lambda r: r.fetch_us, reverse=True)
        fetches = [r.fetch_us for r in worker_records]
        profile.worker_batches = worker_records
        profile.worker_batch_count = len(worker_records)
        profile.worker_fetch_min_us = min(fetches)
        profile.worker_fetch_median_us = statistics.median(fetches)
        profile.worker_fetch_max_us = max(fetches)
        profile.slowest_batch = worker_records[0]

        gdi_shares = [r.get_data_info_pct for r in worker_records if r.get_data_info_us > 0]
        if gdi_shares:
            profile.get_data_info_share_min_pct = round(min(gdi_shares), 1)
            profile.get_data_info_share_max_pct = round(max(gdi_shares), 1)

        profile.top_worker_inner_ops = [
            {
                "name": name,
                "self_ms": round(self_dur / 1000.0, 2),
                "inclusive_ms": round(global_incl_totals.get(name, self_dur) / 1000.0, 2),
                "is_io_read": _is_io_read_op(name),
            }
            for name, self_dur in sorted(global_self_totals.items(), key=lambda x: -x[1])[:5]
            if self_dur > 0
        ]

    return profile, merged_main
