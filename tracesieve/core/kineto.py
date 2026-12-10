"""Canonical PyTorch Kineto event classification constants and pure predicates.

This bottom-layer module has zero imports from other `tracesieve` packages so
that `core`, `analyzers`, and `detectors` share one source of truth without
layer inversion.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

GPU_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
RUNTIME_CATS = frozenset({"cuda_runtime", "cuda_driver", "hip_runtime"})
DL_TIMING_CATS = frozenset({"user_annotation", "dataloader_timing"})

EXPLICIT_SYNC_NAMES = frozenset(
    {
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
        "cudaEventSynchronize",
        "hipDeviceSynchronize",
        "hipStreamSynchronize",
        "hipEventSynchronize",
        "cudaFree",
        "hipFree",
        "cudaFreeHost",
        "hipFreeHost",
        "hipHostFree",
        "cudaMemcpyDtoH",
        "cudaMemcpy",
        "hipMemcpyDtoH",
        "hipMemcpy",
    }
)
TIMING_GATED_MEMCPY_NAMES = frozenset(
    {
        "cudaMemcpyAsync",
        "hipMemcpyAsync",
        "hipMemcpyWithStream",
        "cudaMemcpyWithStream",
        "cudaMemcpy2DAsync",
        "hipMemcpy2DAsync",
    }
)
SYNC_CALL_NAMES = EXPLICIT_SYNC_NAMES | TIMING_GATED_MEMCPY_NAMES

STREAM_WAIT_NAMES = frozenset(
    {
        "cudaStreamWaitEvent",
        "hipStreamWaitEvent",
        "cuStreamWaitEvent",
    }
)

_LAUNCH_API_TOKENS = ("launchkernel", "graphlaunch", "launchcooperativekernel")

_COMM_KERNEL_MARKERS = (
    "nccl",
    "rccl",
    "cross_device_reduce",
    "custom_all_reduce",
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reducescatter",
    "reduce_scatter",
    "alltoall",
    "all_to_all",
)

_TENSOR_CORE_KERNEL_MARKERS = (
    "tensorop",
    "hmma",
    "imma",
    "wmma",
    "mma_",
    "xmma",
    "tf32",
    "s1688",
    "s16816",
    "h1688",
    "h16816",
    "h884",
    "hgemm",
    "bf16_gemm",
    "fp8_gemm",
    "e4m3",
    "e5m2",
    "flash_fwd",
    "flash_bwd",
    "fmha_cutlass",
    "volta_h",
    "turing_h",
    "ampere_h",
    "ampere_bf16",
    "hopper_",
    "wgmma",
    "gmma",
)

_SCALAR_SIMT_KERNEL_MARKERS = (
    "simt",
    "sgemm",
    "scudnn",
    "implicit_convolve_sgemm",
    "convolve_sgemm",
    "winograd_nonfused",
    "dgrad_alg0_engine",
    "wgrad_alg0_engine",
    "dgrad2d_grouped_direct",
)


def is_comm_kernel_name(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _COMM_KERNEL_MARKERS)


def is_launch_api_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _LAUNCH_API_TOKENS)


def is_launch_runtime_name(name: str) -> bool:
    """Return True for async kernel/memory launch runtime calls (excludes malloc/free/sync)."""
    low = name.lower()
    return (
        "launch" in low
        or "memcpyasync" in low
        or "memsetasync" in low
        or "graphlaunch" in low
    )


def is_main_dataloader_wait_name(name: str) -> bool:
    low = name.lower()
    if "worker" in low or "get_data_info" in low or "collate" in low:
        return False
    if "main dataloader wait" in low or "main_dataloader_wait" in low:
        return True
    if "enumerate(dataloader)" in low or (("dataloaderiter" in low) and "__next__" in low):
        return True
    return False


def infer_main_pid(events: List[Dict[str, Any]]) -> Optional[str]:
    """Identify the training main process PID (owns CUDA launches, ProfilerStep, or main dataloader wait)."""
    explicit_votes: Dict[str, int] = defaultdict(int)
    runtime_votes: Dict[str, int] = defaultdict(int)
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        pid = str(ev.get("pid", ""))
        if not pid:
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        if cat in DL_TIMING_CATS and is_main_dataloader_wait_name(name):
            explicit_votes[pid] += 10
        elif name.startswith("ProfilerStep"):
            explicit_votes[pid] += 5
        elif cat in RUNTIME_CATS:
            runtime_votes[pid] += 1
    if explicit_votes:
        return max(explicit_votes.items(), key=lambda x: x[1])[0]
    if runtime_votes:
        return max(runtime_votes.items(), key=lambda x: x[1])[0]
    return None


def classify_compute_kernel_path(kname: str) -> str:
    """Classify a GPU kernel into `scalar_simt`, `tensor_core`, or `other` using generic naming conventions."""
    low = kname.lower()
    if any(m in low for m in _TENSOR_CORE_KERNEL_MARKERS) and "simt" not in low:
        return "tensor_core"
    if any(m in low for m in _SCALAR_SIMT_KERNEL_MARKERS):
        return "scalar_simt"
    return "other"


def format_shape(dims: Any) -> str:
    if dims is None:
        return ""
    if isinstance(dims, (list, tuple)):
        non_empty = [d for d in dims if d not in ((), [], None, "")]
        if not non_empty:
            return ""
        return str(non_empty)
    s = str(dims).strip()
    return "" if s in ("", "[]", "()", "-1") else s


def infer_bound_type(op_name: str, op_cat: str) -> str:
    low_name = op_name.lower()
    low_cat = op_cat.lower()
    if any(k in low_name or k in low_cat for k in ("mm", "gemm", "linear", "conv", "bmm", "sdpa", "attention")):
        return "compute"
    if any(
        k in low_name or k in low_cat
        for k in ("norm", "softmax", "elementwise", "add", "mul", "copy", "index", "cat", "slice", "loss", "cross_entropy")
    ):
        return "memory"
    return "unknown"
