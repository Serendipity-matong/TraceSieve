"""Unified Intermediate Representation (IR) and Finding schemas for TraceSieve.

All timestamps and durations inside the IR use integer/float microseconds (us)
aligned directly to PyTorch Kineto Chrome Trace JSON units, while reported
step-time gains are expressed in milliseconds (ms) for readability.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field


class Severity(str, Enum):
    P0 = "P0"  # Critical bottleneck dominating the critical path
    P1 = "P1"  # Major optimization opportunity
    P2 = "P2"  # Secondary / advisory finding


class TraceCapabilities(BaseModel):
    """Detected schema features of the uploaded PyTorch Kineto trace(s)."""

    num_ranks: int = 1
    rank_ids: List[int] = Field(default_factory=lambda: [0])
    has_gpu_events: bool = False
    has_profiler_steps: bool = False
    profiler_steps: List[int] = Field(default_factory=list)
    has_input_shapes: bool = False
    has_python_stacks: bool = False
    has_nccl_events: bool = False
    has_cuda_sync_events: bool = False
    hta_available: bool = False
    tracelens_available: bool = False


class StepSummary(BaseModel):
    """Normalized GPU timeline breakdown for the analyzed step/window."""

    rank: int = 0
    step_id: Optional[int] = None
    total_time_us: float = 0.0
    compute_us: float = 0.0
    exposed_comm_us: float = 0.0
    overlapped_comm_us: float = 0.0
    memory_us: float = 0.0
    true_idle_us: float = 0.0

    @property
    def total_time_ms(self) -> float:
        return self.total_time_us / 1000.0

    @property
    def compute_pct(self) -> float:
        return (self.compute_us / self.total_time_us * 100.0) if self.total_time_us > 0 else 0.0

    @property
    def exposed_comm_pct(self) -> float:
        return (self.exposed_comm_us / self.total_time_us * 100.0) if self.total_time_us > 0 else 0.0

    @property
    def idle_pct(self) -> float:
        return (self.true_idle_us / self.total_time_us * 100.0) if self.total_time_us > 0 else 0.0


class CriticalPathInfo(BaseModel):
    """Summary of HTA Critical Path analysis mapped to event fingerprints."""

    succeeded: bool = False
    rank: int = 0
    step_annotation: Optional[str] = None
    step_instance_id: Optional[int] = None
    total_cp_duration_us: float = 0.0
    bound_breakdown_pct: Dict[str, float] = Field(default_factory=dict)
    # Fingerprints of GPU events on the critical path: (ts_int, dur_int, correlation_int)
    cp_gpu_keys: Set[Tuple[int, int, int]] = Field(default_factory=set)
    # Fingerprints of CPU events on the critical path: (ts_int, dur_int, name)
    cp_cpu_keys: Set[Tuple[int, int, str]] = Field(default_factory=set)
    # Fallback time intervals [start_us, end_us] of critical path edges/nodes
    cp_intervals: List[Tuple[float, float]] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class IdleGapRecord(BaseModel):
    """Fine-grained GPU idle gap produced by TraceLens IdleTimeAnalyser (or fallback)."""

    gap_id: Optional[int] = None
    start_us: float
    end_us: float
    dur_us: float
    label: str  # CPU_OP_DOMINATED, LAUNCH_DOMINATED, RUNTIME_DOMINATED, UNTRACED_DOMINATED, UNEXPLAINED_GPU_WAIT, etc.
    sub_label: Optional[str] = None
    drain_type: str = "starved"  # sync_drain | starved | unknown
    sync_call_name: Optional[str] = None
    top_runtime: Optional[str] = None
    submit_latency_us: float = 0.0
    covering_cpu_op: Optional[str] = None
    call_stack: Optional[str] = None
    on_critical_path: bool = False
    cp_overlap_ratio: float = 0.0


class KernelMatchStat(BaseModel):
    """Per-kernel-name count, GPU duration, and inferred execution path summary."""

    kernel_name: str
    count: int = 0
    total_us: float = 0.0
    avg_us: float = 0.0
    exec_path: str = "other"  # scalar_simt | tensor_core | other


class OpAggregateRecord(BaseModel):
    """Per-(operator, call_site) aggregate linking CPU ops, Input Dims, and GPU kernels."""

    op_name: str
    call_site: str = "<unknown>"
    call_count: int = 0
    unique_shape_count: int = 0
    sample_shapes: List[str] = Field(default_factory=list)
    total_cpu_us: float = 0.0
    total_gpu_us: float = 0.0
    mean_gpu_us: float = 0.0
    total_kernel_launches: int = 0
    cp_gpu_us: float = 0.0
    cp_ratio: float = 0.0
    bound_type: Optional[str] = None  # compute | memory | launch | unknown
    sample_kernels: List[str] = Field(default_factory=list)
    kernel_breakdown: List[KernelMatchStat] = Field(default_factory=list)


class StragglerInfo(BaseModel):
    """Multi-rank straggler & collective communication skew summary."""

    analyzed: bool = False
    potential_straggler_ranks: List[int] = Field(default_factory=list)
    comm_comp_overlap_pct_by_rank: Dict[int, float] = Field(default_factory=dict)
    max_comm_skew_us: float = 0.0
    worst_collective_name: Optional[str] = None
    per_rank_step_us: Dict[int, float] = Field(default_factory=dict)
    total_comm_kernel_count: int = 0
    top_comm_kernels: List[KernelMatchStat] = Field(default_factory=list)


class WorkerBatchRecord(BaseModel):
    """Per-batch timing breakdown inside a DataLoader worker process."""

    batch_id: Optional[int] = None
    worker_pid: str = ""
    fetch_us: float = 0.0
    get_data_info_us: float = 0.0
    collate_us: float = 0.0
    io_read_us: float = 0.0
    top_inner_op: Optional[str] = None
    top_inner_us: float = 0.0  # self-time (exclusive) of hottest leaf op
    hotspot_chain: Optional[str] = None  # e.g. dataset/get_data_info -> read_json -> BufferedReader.read

    @property
    def get_data_info_pct(self) -> float:
        return (self.get_data_info_us / self.fetch_us * 100.0) if self.fetch_us > 0 else 0.0


class DataLoaderProfile(BaseModel):
    """Separated main-process wait vs. DataLoader worker-process timing breakdown."""

    main_pid: Optional[str] = None
    worker_pids: List[str] = Field(default_factory=list)
    main_wait_count: int = 0
    main_wait_us: float = 0.0
    main_gpu_idle_us: Optional[float] = None  # exact GPU-idle time during deduped main waits
    main_wait_batch_ids: List[int] = Field(default_factory=list)
    worker_batch_count: int = 0
    worker_fetch_min_us: float = 0.0
    worker_fetch_median_us: float = 0.0
    worker_fetch_max_us: float = 0.0
    get_data_info_share_min_pct: float = 0.0
    get_data_info_share_max_pct: float = 0.0
    collate_total_us: float = 0.0
    slowest_batch: Optional[WorkerBatchRecord] = None
    top_worker_inner_ops: List[Dict[str, Any]] = Field(default_factory=list)
    worker_batches: List[WorkerBatchRecord] = Field(default_factory=list)


class CheckpointSaveRecord(BaseModel):
    """Single model checkpoint save span observed on the training main process."""

    start_us: float
    end_us: float
    dur_us: float
    call_site: str = "<unknown>"
    d2h_us: float = 0.0
    io_write_us: float = 0.0
    gpu_idle_us: float = 0.0
    step_id: Optional[int] = None


class CheckpointProfile(BaseModel):
    """Aggregated model checkpoint save overhead across the analyzed window."""

    save_count: int = 0
    total_save_us: float = 0.0
    min_save_us: float = 0.0
    median_save_us: float = 0.0
    max_save_us: float = 0.0
    total_d2h_us: float = 0.0
    total_io_write_us: float = 0.0
    total_gpu_idle_us: float = 0.0
    profiled_step_count: int = 0
    saves_per_step_ratio: float = 0.0
    saves: List[CheckpointSaveRecord] = Field(default_factory=list)


class ComputeDirectionProfile(BaseModel):
    """Kernel-level execution path breakdown for one direction (forward/backward/unknown) of a compute op family."""

    direction: str  # forward | backward | unknown
    op_names: List[str] = Field(default_factory=list)
    op_call_count: int = 0
    op_total_gpu_us: float = 0.0  # ALL GPU kernels linked to ops in this family & direction
    all_linked_kernel_count: int = 0
    scalar_simt_kernel_count: int = 0
    scalar_simt_total_us: float = 0.0  # ONLY matched non-Tensor-Core scalar/SIMT compute kernels
    scalar_simt_kernels: List[KernelMatchStat] = Field(default_factory=list)
    tensor_core_kernel_count: int = 0
    tensor_core_total_us: float = 0.0
    other_kernel_count: int = 0
    other_kernel_total_us: float = 0.0

    @property
    def scalar_simt_share_of_op_gpu_pct(self) -> float:
        return (self.scalar_simt_total_us / self.op_total_gpu_us * 100.0) if self.op_total_gpu_us > 0 else 0.0


class ComputeFamilyProfile(BaseModel):
    """Unified forward + backward execution-path profile for a single compute operator family (e.g., gemm, conv, spconv)."""

    family: str  # e.g. gemm | conv | spconv | attention | <normalized op root>
    backend: str = "generic"  # cublas | cudnn | spconv | cutlass | sdpa | generic
    forward: Optional[ComputeDirectionProfile] = None
    backward: Optional[ComputeDirectionProfile] = None
    unknown: Optional[ComputeDirectionProfile] = None
    total_scalar_simt_kernel_count: int = 0
    total_scalar_simt_us: float = 0.0
    total_tensor_core_us: float = 0.0
    total_family_gpu_us: float = 0.0
    op_names: List[str] = Field(default_factory=list)


class ComputePathProfile(BaseModel):
    """Generic GPU compute execution-path breakdown across all operator families."""

    families: List[ComputeFamilyProfile] = Field(default_factory=list)
    total_scalar_simt_kernel_count: int = 0
    total_scalar_simt_us: float = 0.0
    total_tensor_core_us: float = 0.0


class UnifiedTraceIR(BaseModel):
    """Canonical TraceSieve IR fusing HTA and TraceLens views of PyTorch traces."""

    source_paths: List[str]
    primary_rank: int = 0
    capabilities: TraceCapabilities = Field(default_factory=TraceCapabilities)
    step_summary: StepSummary = Field(default_factory=StepSummary)
    critical_path: CriticalPathInfo = Field(default_factory=CriticalPathInfo)
    idle_gaps: List[IdleGapRecord] = Field(default_factory=list)
    op_aggregates: List[OpAggregateRecord] = Field(default_factory=list)
    straggler_info: StragglerInfo = Field(default_factory=StragglerInfo)
    dataloader_profile: DataLoaderProfile = Field(default_factory=DataLoaderProfile)
    checkpoint_profile: CheckpointProfile = Field(default_factory=CheckpointProfile)
    compute_path_profile: ComputePathProfile = Field(default_factory=ComputePathProfile)
    dataloader_wait_us: float = 0.0
    dataloader_cp_us: float = 0.0
    dataloader_call_count: int = 0
    warnings: List[str] = Field(default_factory=list)


class Finding(BaseModel):
    """A prioritized, evidence-backed performance bottleneck finding."""

    id: str
    category: str  # RAGGED_LOOP | SYNC_DRAIN | DATALOADER_STARVATION | ROOFLINE_OP | STRAGGLER_COMM | LAUNCH_OVERHEAD
    title: str
    severity: Severity
    estimated_step_gain_ms: float
    critical_path_backed: bool = False
    summary: str
    evidence: Dict[str, Any] = Field(default_factory=dict)
    root_cause: str
    recommendations: List[str] = Field(default_factory=list)
    anti_recommendations: List[str] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    """Complete single-workload diagnosis report."""

    ir: UnifiedTraceIR
    findings: List[Finding] = Field(default_factory=list)


class ComparisonMetricDiff(BaseModel):
    metric: str
    baseline: float
    candidate: float
    delta: float
    delta_pct: float
    unit: str = "ms"


class ComparisonReport(BaseModel):
    """A/B before-vs-after trace comparison report."""

    baseline_label: str
    candidate_label: str
    baseline_report: DiagnosisReport
    candidate_report: DiagnosisReport
    metric_diffs: List[ComparisonMetricDiff] = Field(default_factory=list)
    resolved_categories: List[str] = Field(default_factory=list)
    remaining_categories: List[str] = Field(default_factory=list)
    new_categories: List[str] = Field(default_factory=list)
