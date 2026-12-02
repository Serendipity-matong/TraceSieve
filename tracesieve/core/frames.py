"""Python call-stack and frame-name normalization helpers."""

from __future__ import annotations

import ast
import re
from typing import Any, List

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
    return any(name.startswith(prefix) for prefix in _SKIP_FRAME_PREFIXES)


def dedup_frames(frames: List[str]) -> List[str]:
    """Remove consecutive duplicate frame names while preserving order."""
    out: List[str] = []
    for f in frames:
        if f and (not out or out[-1] != f):
            out.append(f)
    return out


def shorten_call_stack(stack: Any, max_frames: int = 4) -> str:
    """Normalize and shorten a TraceLens or raw Python call stack to its innermost frames."""
    if isinstance(stack, str) and stack.strip().startswith("["):
        try:
            parsed = ast.literal_eval(stack)
            if isinstance(parsed, (list, tuple)):
                stack = parsed
        except (ValueError, SyntaxError):
            pass
    if isinstance(stack, (list, tuple)):
        parts = [normalize_frame_name(str(p)) for p in stack if str(p).strip()]
    else:
        parts = [normalize_frame_name(p) for p in str(stack).replace("\n", " -> ").split("->") if p.strip()]
    parts = dedup_frames(parts)
    if len(parts) <= max_frames:
        return " -> ".join(parts)
    return " -> ".join(parts[-max_frames:])
