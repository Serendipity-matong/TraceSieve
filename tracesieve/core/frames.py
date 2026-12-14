"""Python call-stack and frame-name normalization helpers."""

from __future__ import annotations

import re
from typing import List

_ADDRESS_RE = re.compile(r"\s+at\s+0x[0-9a-fA-F]+|0x[0-9a-fA-F]{6,}")
_NN_MODULE_IDX_RE = re.compile(r"^(nn\.Module:\s*.+?)_\d+$")
_SKIP_FRAME_PREFIXES = (
    "<built-in ",
    "<method ",
    "torch/",
    "typing.py",
    "functools.py",
    "contextlib.py",
    "ProfilerStep",
)


def normalize_frame_name(name: str) -> str:
    """Strip object memory addresses (`at 0x...`) and per-instance `nn.Module` indices (`_0`, `_1`)."""
    cleaned = _ADDRESS_RE.sub("", name).strip()
    cleaned = re.sub(r"\s+>", ">", cleaned)
    cleaned = _NN_MODULE_IDX_RE.sub(r"\1", cleaned)
    return cleaned


def is_wrapper_frame(name: str) -> bool:
    """Return True for CPython/PyTorch wrapper frames that should be penetrated when locating user call sites."""
    if name == "<built-in function collect>":
        return False
    return any(name.startswith(prefix) for prefix in _SKIP_FRAME_PREFIXES)


def dedup_frames(frames: List[str]) -> List[str]:
    """Remove consecutive duplicate frame names while preserving order."""
    out: List[str] = []
    for f in frames:
        if f and (not out or out[-1] != f):
            out.append(f)
    return out
