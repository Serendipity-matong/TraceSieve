"""Base interface for TraceSieve bottleneck detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AbstractSet, List, Tuple

from ..core.intervals import merge_intervals, overlaps_any_span
from ..schema import ComputeFamilyProfile, Finding, IdleGapRecord, Severity, UnifiedTraceIR


class BaseDetector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        """Inspect UnifiedTraceIR and emit prioritized bottleneck findings."""
        raise NotImplementedError


def classify_severity(gain_ms: float, total_ms: float) -> Severity:
    """Assign P0/P1/P2 severity based on share of step time (with share-gated absolute floors)."""
    if total_ms <= 0:
        return Severity.P2
    ratio = gain_ms / total_ms
    if ratio >= 0.15 or (gain_ms >= 20.0 and ratio >= 0.03):
        return Severity.P0
    if ratio >= 0.05 or (gain_ms >= 5.0 and ratio >= 0.01):
        return Severity.P1
    return Severity.P2


def is_scalar_family_significant(fam: ComputeFamilyProfile, window_us: float) -> bool:
    """Return True when a compute family's scalar/SIMT time meets SCALAR_COMPUTE_PATH thresholds."""
    if fam.total_scalar_simt_kernel_count <= 0:
        return False
    fam_window = max(window_us, fam.total_family_gpu_us, fam.total_scalar_simt_us)
    share = (fam.total_scalar_simt_us / fam_window) if fam_window > 0 else 0.0
    return (share >= 0.05 and fam.total_scalar_simt_us >= 5_000.0) or fam.total_scalar_simt_us >= 50_000.0


def filter_non_sync_idle_gaps(
    ir: UnifiedTraceIR,
    labels: AbstractSet[str],
) -> Tuple[List[IdleGapRecord], float, float, float, bool]:
    """Filter non-sync, non-DataLoader, non-checkpoint idle gaps matching `labels`.

    Returns `(gaps, total_gap_us, cp_gap_us, effective_us, cp_backed)`.
    """
    ckpt_spans = merge_intervals([(s.start_us, s.end_us) for s in ir.checkpoint_profile.saves])
    dl_spans = merge_intervals(ir.dataloader_profile.main_wait_spans)
    matched: List[IdleGapRecord] = []
    for g in ir.idle_gaps:
        if g.drain_type == "sync_drain" or g.sync_call_name is not None:
            continue
        if g.label not in labels:
            continue
        if "dataloader" in (g.covering_cpu_op or "").lower() or "dataloader" in (g.call_stack or "").lower():
            continue
        if overlaps_any_span(g.start_us, g.end_us, dl_spans, is_merged=True):
            continue
        if overlaps_any_span(g.start_us, g.end_us, ckpt_spans, is_merged=True):
            continue
        matched.append(g)

    total_gap_us = sum(g.dur_us for g in matched)
    cp_gap_us = sum(g.dur_us for g in matched if g.on_critical_path)
    cp_backed = ir.critical_path.succeeded and cp_gap_us > 0
    # Guard against partial-window CP graphs undercounting global gaps
    eff_us = cp_gap_us if (cp_backed and cp_gap_us >= 0.25 * total_gap_us) else total_gap_us
    return matched, total_gap_us, cp_gap_us, eff_us, cp_backed
