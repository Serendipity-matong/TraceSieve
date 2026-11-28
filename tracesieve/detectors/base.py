"""Base interface for TraceSieve bottleneck detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..schema import Finding, Severity, UnifiedTraceIR


class BaseDetector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, ir: UnifiedTraceIR) -> List[Finding]:
        """Inspect UnifiedTraceIR and emit prioritized bottleneck findings."""
        raise NotImplementedError


def classify_severity(gain_ms: float, total_ms: float) -> Severity:
    """Assign P0/P1/P2 severity based on share of step time."""
    if total_ms <= 0:
        return Severity.P2
    ratio = gain_ms / total_ms
    if ratio >= 0.15 or gain_ms >= 20.0:
        return Severity.P0
    if ratio >= 0.05 or gain_ms >= 5.0:
        return Severity.P1
    return Severity.P2
