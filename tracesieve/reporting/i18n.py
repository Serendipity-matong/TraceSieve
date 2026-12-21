"""Localization helpers for rendering TraceSieve reports in English (`en`) or Chinese (`zh`)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..schema import Finding

SUPPORTED_LANGS = ("en", "zh")

CATEGORY_LABELS_ZH: Dict[str, str] = {
    "SCALAR_COMPUTE_PATH": "标量/非 Tensor Core 计算路径",
    "RAGGED_LOOP": "动态形状串行循环",
    "SYNC_DRAIN": "主机-设备同步排空",
    "CHECKPOINT_OVERHEAD": "Checkpoint 保存开销",
    "DATALOADER_STARVATION": "DataLoader 主线程饿死",
    "DATALOADER_WORKER_BOTTLENECK": "DataLoader Worker 备料瓶颈",
    "LAUNCH_OVERHEAD": "CPU 发射/调度瓶颈",
    "GPU_QUEUE_WAIT": "GPU 队列挂起 / 跨流事件等待",
    "STRAGGLER_COMM": "集合通信暴露 / 慢卡拖尾",
    "ROOFLINE_OP": "热点计算/访存算子",
}

METRIC_LABELS_ZH: Dict[str, str] = {
    "Total Window Time": "总分析窗口耗时",
    "GPU Compute Time": "GPU 计算耗时",
    "True GPU Idle Time": "真实 GPU 空闲耗时",
    "Exposed Comm Time": "暴露通信耗时",
    "DataLoader Wait": "DataLoader 主线程等待",
    "Tracked Kernel Launches": "跟踪到的 Kernel 发射次数",
    "Sync Drain Events": "同步排空事件数",
}

DIRECTION_LABELS_ZH: Dict[str, str] = {
    "Forward": "前向",
    "Backward": "反向",
    "Unknown": "未归属方向",
    "forward": "前向",
    "backward": "反向",
    "unknown": "未归属方向",
}


def normalize_lang(lang: str) -> str:
    """Normalize language code to `'en'` or `'zh'`."""
    low = (lang or "en").strip().lower().replace("_", "-")
    if low in ("en", "en-us", "en-gb"):
        return "en"
    if low in ("zh", "zh-cn", "zh-hans", "cn"):
        return "zh"
    raise ValueError(f"Unsupported report language: {lang!r}. Expected one of {SUPPORTED_LANGS}.")


def _fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.2f}ms"


def localize_finding(
    f: Finding,
    lang: str,
) -> Tuple[str, str, str, List[str], List[str]]:
    """Return `(title, summary, root_cause, recommendations, anti_recommendations)` in `lang`."""
    code = normalize_lang(lang)
    if code == "en":
        return f.title, f.summary, f.root_cause, list(f.recommendations), list(f.anti_recommendations)

    ev = f.evidence or {}
    cat = f.category

    if cat == "SCALAR_COMPUTE_PATH":
        return _zh_scalar_compute_path(f, ev)
    if cat == "CHECKPOINT_OVERHEAD":
        return _zh_checkpoint_overhead(f, ev)
    if cat == "DATALOADER_STARVATION":
        return _zh_dataloader_starvation(f, ev)
    if cat == "DATALOADER_WORKER_BOTTLENECK":
        return _zh_dataloader_worker(f, ev)
    if cat == "RAGGED_LOOP":
        return _zh_ragged_loop(f, ev)
    if cat == "SYNC_DRAIN":
        return _zh_sync_drain(f, ev)
    if cat == "LAUNCH_OVERHEAD":
        return _zh_launch_overhead(f, ev)
    if cat == "GPU_QUEUE_WAIT":
        return _zh_gpu_wait(f, ev)
    if cat == "STRAGGLER_COMM":
        return _zh_straggler_comm(f, ev)
    if cat == "ROOFLINE_OP":
        return _zh_roofline_op(f, ev)

    return f.title, f.summary, f.root_cause, list(f.recommendations), list(f.anti_recommendations)


def _zh_scalar_compute_path(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    fam = ev.get("compute_family", "compute")
    backend = ev.get("backend", "generic")
    tot_ms = float(ev.get("total_scalar_simt_ms", 0.0))
    tot_cnt = int(ev.get("total_scalar_simt_kernel_count", 0))
    fam_gpu_ms = float(ev.get("total_family_gpu_ms", 0.0))
    share = float(ev.get("scalar_simt_window_share_pct", 0.0))

    hits = [
        (key, label, float(dp.get("scalar_simt_total_ms", 0.0)))
        for key, label in (("forward", "前向"), ("backward", "反向"), ("unknown", "未归属"))
        for dp in (ev.get(key),)
        if isinstance(dp, dict) and int(dp.get("scalar_simt_kernel_count", 0)) > 0
    ]
    hit_keys = {k for k, _, _ in hits}
    if {"forward", "backward"} <= hit_keys:
        scope = "前向与反向均"
    elif "forward" in hit_keys:
        scope = "前向"
    elif "backward" in hit_keys:
        scope = "反向"
    else:
        scope = ""

    if len(hits) <= 1:
        dur_str = _fmt_ms(hits[0][2] if hits else tot_ms)
    else:
        parts = " + ".join(f"{lbl} {_fmt_ms(ms)}" for _, lbl, ms in hits)
        dur_str = f"共 {_fmt_ms(tot_ms)}：{parts}" if "unknown" in hit_keys else parts
    title = f"`{fam}` {scope}命中非 Tensor Core 标量/SIMT kernel（{dur_str}）"

    dir_parts: List[str] = []
    for key, label in (("forward", "前向"), ("backward", "反向"), ("unknown", "未归属方向")):
        dp = ev.get(key)
        if isinstance(dp, dict) and int(dp.get("scalar_simt_kernel_count", 0)) > 0:
            dp_cnt = int(dp.get("scalar_simt_kernel_count", 0))
            dp_simt_ms = float(dp.get("scalar_simt_total_ms", 0.0))
            dp_op_ms = float(dp.get("op_total_gpu_ms", 0.0))
            dp_share = float(dp.get("scalar_simt_share_of_op_gpu_pct", 0.0))
            dir_parts.append(
                f"{label}命中 {dp_cnt} 次标量/SIMT kernel，耗时 {_fmt_ms(dp_simt_ms)} "
                f"（该方向关联算子总 GPU 耗时 {_fmt_ms(dp_op_ms)}，占比 {dp_share:.1f}%）"
            )

    is_rocm = backend in ("miopen", "rocblas", "ck")
    hw_unit = "Matrix Core (MFMA)" if is_rocm else "Tensor Core"
    profiler_tool = "`rocprofv3`" if is_rocm else "Nsight Compute（`ncu`）"
    summary = (
        f"计算算子族 `{fam}`（后端 `{backend}`）共发射 {tot_cnt} 次非 {hw_unit} 标量/SIMT kernel，"
        f"累计 {_fmt_ms(tot_ms)}（占分析窗口 {share:.1f}%；该算子族关联总 GPU 耗时 {_fmt_ms(fam_gpu_ms)}）。"
        + ("；".join(dir_parts) + "。" if dir_parts else "")
        + f"注意：trace 中的 kernel 名称仅可识别执行路径，实际 {hw_unit} 利用率需使用硬件计数器（如 {profiler_tool}）实测。"
    )
    root_cause = (
        f"`{fam}` 的主要计算 kernel 走到了标量/SIMT 路径（非 {hw_unit}），未能使用 "
        + ("BF16/FP16 Matrix Core" if is_rocm else "TF32/BF16/FP16 Tensor Core")
        + f" 加速。Kernel 名称只能确认派发路径，实际 {hw_unit} 利用率需通过 {profiler_tool} 硬件计数器验证。"
    )

    if backend == "spconv":
        hint = "对于 `spconv`/`cumm`，在支持的 GPU（Ampere+ / Hopper）和 spconv 版本上开启 `spconv_constants.SPCONV_ALLOW_TF32 = True`，或检查输入是否可切到 BF16/FP16 混合精度。"
    elif backend == "cublas":
        hint = "对于 PyTorch/cuBLAS 矩阵乘，检查 `torch.backends.cuda.matmul.allow_tf32 = True`（或 `torch.set_float32_matmul_precision('high')`）以及 `torch.amp.autocast` 混合精度配置。"
    elif backend == "cudnn":
        hint = "对于 PyTorch/cuDNN 卷积，检查 `torch.backends.cudnn.allow_tf32 = True`、`torch.amp.autocast`（BF16/FP16）以及通道维 8/16 对齐。"
    elif is_rocm:
        hint = f"对于 ROCm/`{backend}` 算子，将输入与权重切到 BF16/FP16（`torch.amp.autocast`）并核查矩阵/通道维对齐，使算子派发到 Matrix Core (MFMA) kernel 而非标量 FP32。"
    elif backend == "sdpa":
        hint = "对于 Attention/SDPA，排查为何绕过了 FlashAttention / Memory-Efficient 后端（如 FP32 输入、自定义 mask 或不支持的 head_dim），尽量切至 BF16/FP16。"
    else:
        hint = "检查输入/权重是否可启用 BF16/FP16 混合精度（`torch.amp.autocast`）或 TF32 Tensor Core 路径，并确认张量维度对齐。"

    recs = [
        hint,
        "用相同输入与相同的 checkpoint 保存配置跑一次开关前后的控制变量 A/B 对照：分别检查前向与反向 kernel 名称是否切离标量/SIMT 路径、耗时降低幅度，以及数值精度/收敛是否可接受。",
        f"确认 kernel 路径切换后，再使用 {profiler_tool} 硬件计数器测量实际 {hw_unit} 利用率。",
    ]
    return title, summary, root_cause, recs, []


def _zh_checkpoint_overhead(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    cnt = int(ev.get("save_count", 0))
    steps = int(ev.get("profiled_step_count", 0))
    ratio = float(ev.get("saves_per_step_ratio", 0.0))
    min_s = float(ev.get("per_save_min_s", 0.0))
    med_s = float(ev.get("per_save_median_s", 0.0))
    max_s = float(ev.get("per_save_max_s", 0.0))
    tot_s = float(ev.get("total_save_s", 0.0))
    share = float(ev.get("window_share_pct", 0.0))
    d2h_ms = float(ev.get("total_d2h_ms", 0.0))
    write_ms = float(ev.get("total_io_write_ms", 0.0))
    idle_s = float(ev.get("total_gpu_idle_s", 0.0))

    range_str = f"{min_s:.2f}s–{max_s:.2f}s/次" if cnt > 1 else f"{tot_s:.2f}s"
    step_str = (
        f"采集到的 {steps} 个完整迭代中" + ("每轮均触发保存" if ratio >= 0.8 else f"平均 {ratio:.2f} 次/迭代")
        if steps > 0
        else "当前分析窗口内"
    )
    title = f"高频 Checkpoint 保存累计耗时 {tot_s:.2f}s（共 {cnt} 次，{range_str}）"
    details: List[str] = []
    if d2h_ms > 0:
        details.append(f"D2H 拷贝 {d2h_ms:.1f}ms")
    if write_ms > 0:
        details.append(f"序列化写盘 {write_ms:.1f}ms")
    if idle_s > 0:
        details.append(f"保存期间 GPU 空闲 {idle_s:.2f}s")
    detail_str = f"（{'，'.join(details)}）" if details else ""

    summary = (
        f"{step_str}共观测到 {cnt} 次模型 checkpoint 保存，单次耗时 {range_str}（中位数 {med_s:.2f}s），"
        f"合计 {tot_s:.2f}s（占窗口 {share:.1f}%）{detail_str}。"
    )
    root_cause = (
        "同步保存 checkpoint 会在训练主线程将模型/优化器状态从 GPU 拷回 CPU（D2H）并序列化写入磁盘，直接阻塞后续迭代。"
    )
    recs = [
        "若业务与容错策略允许，降低 checkpoint 保存频率（例如每 N 个 iteration 或每 epoch 保存一次，而非每轮都存）。",
        "采用异步 checkpoint（如 `torch.distributed.checkpoint.async_save` 或 pinned CPU 内存暂存 + 后台写盘线程），使写盘与下一轮计算重叠。",
        "做其他优化（如验证 `SPCONV_ALLOW_TF32` 等精度改动）的对照实验时，两组应保持完全相同的 checkpoint 保存设置，避免混淆两项改动的影响。",
    ]
    return title, summary, root_cause, recs, []


def _zh_dataloader_starvation(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    cnt = int(ev.get("main_wait_count", 0))
    wait_ms = float(ev.get("main_wait_ms", 0.0))
    gpu_ms = float(ev.get("gpu_starved_ms", 0.0))
    share = float(ev.get("window_share_pct", 0.0))
    has_workers = int(ev.get("worker_count", 0)) > 0
    has_io_read = bool(ev.get("has_io_read", False))
    gdi_max_pct = float(ev.get("get_data_info_share_max_pct", 0.0))

    title = f"DataLoader 主线程等待导致 GPU 饿死（{gpu_ms:.2f}ms GPU 空闲）"
    summary = (
        f"训练主线程阻塞等待 DataLoader 共 {cnt} 次（去重后主线程等待 {wait_ms:.2f}ms，"
        f"实际造成 GPU 空闲 {gpu_ms:.2f}ms，占窗口 {share:.1f}%）。"
    )
    root_cause = "上游 DataLoader worker 未能在上一轮 GPU 计算结束前交付下一批数据，导致主进程卡在取数队列上。"
    if has_workers:
        recs = []
        if has_io_read:
            recs.append("消除 `get_data_info` 内的随机小文件读盘：将元数据打包为 LMDB/Parquet/WebDataset 或内存映射索引。")
            recs.append("将热点数据分片或元数据预热至本地 NVMe SSD / `/dev/shm`，消除远程存储长尾毛刺。")
        if gdi_max_pct >= 50.0:
            recs.append("在 worker 启动阶段一次性预加载或共享紧凑元数据索引（使用 copy-on-write / 共享 Arrow 或 NumPy 缓冲区，避免多 worker 内存膨胀）。")
        recs.append("在 worker 内部解耦异步预取并调整 `num_workers`、`prefetch_factor`、`pin_memory=True`。")
    else:
        recs = [
            "开启 `pin_memory=True`、`persistent_workers=True`、`prefetch_factor>=2`，并配合 `non_blocking=True` 让 H2D 拷贝与计算重叠。",
            "限制每个 worker 内部的线程数（`OMP_NUM_THREADS=1`、`cv2.setNumThreads(0)`、`torch.set_num_threads(1)`），避免多进程 CPU 线程过载争抢。",
            "当前单进程 PyTorch Profiler JSON 未包含 worker 子进程细节；建议合并 worker 时间线或使用 `nsys profile --trace=cuda,nvtx,osrt --sample=process-tree` 区分存储 I/O、CPU 解码与 `collate_fn` 序列化开销。",
        ]
    return title, summary, root_cause, recs, []


def _zh_dataloader_worker(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    min_s = float(ev.get("worker_fetch_min_s", 0.0))
    med_s = float(ev.get("worker_fetch_median_s", 0.0))
    max_s = float(ev.get("worker_fetch_max_s", 0.0))
    w_cnt = int(ev.get("worker_count", 0))
    b_cnt = int(ev.get("worker_batch_count", 0))
    main_cnt = int(ev.get("main_wait_count", 0))
    main_ms = float(ev.get("main_wait_ms", 0.0))
    raw_main_gpu_ms = ev.get("main_gpu_idle_ms")
    main_gpu_ms = float(raw_main_gpu_ms) if raw_main_gpu_ms is not None else None
    gdi_range = ev.get("get_data_info_share_pct_range") or [0.0, 0.0]
    slowest = ev.get("slowest_batch") or {}
    top_ops = ev.get("top_worker_inner_ops") or []
    has_io = float(slowest.get("io_read_s", 0.0)) > 0 or any(op.get("is_io_read") for op in top_ops)
    if "main_starved" in ev:
        main_fast = not bool(ev.get("main_starved"))
    else:
        main_fast = "main-thread fetch fast" in f.title.lower()

    title = (
        f"DataLoader Worker 备料缓慢（{min_s:.2f}s–{max_s:.2f}s/批"
        + ("；本次窗口内主线程取数很快" if main_fast else "")
        + "）"
    )
    gdi_str = (
        f"，其中 `dataset/get_data_info` 占 {gdi_range[0]:.0f}%–{gdi_range[1]:.0f}%"
        if len(gdi_range) == 2 and float(gdi_range[1]) > 0
        else ""
    )
    slowest_str = ""
    if slowest:
        bid = f"Batch {slowest['batch_id']}" if slowest.get("batch_id") is not None else "最慢批次"
        slowest_str = f"最慢批次 {bid}（worker `{slowest.get('worker_pid', '')}`）耗时 {float(slowest.get('fetch_s', 0.0)):.2f}s"
        if float(slowest.get("get_data_info_s", 0.0)) > 0:
            slowest_str += f"（`get_data_info`: {float(slowest.get('get_data_info_s', 0.0)):.2f}s / {float(slowest.get('get_data_info_pct', 0.0)):.1f}%）"
        if slowest.get("hotspot_chain"):
            slowest_str += f"，热点调用链 `{slowest['hotspot_chain']}`（叶子自耗时 {float(slowest.get('top_inner_self_s', 0.0)):.2f}s）"
        elif slowest.get("top_inner_op") and float(slowest.get("top_inner_self_s", 0.0)) > 0:
            slowest_str += f"，独占耗时最高 `{slowest['top_inner_op']}`（{float(slowest.get('top_inner_self_s', 0.0)):.2f}s）"
        slowest_str += "。"

    gpu_ov_clause = f"，实际 GPU 空闲重叠 {main_gpu_ms:.2f}ms" if main_gpu_ms is not None else ""
    main_note = (
        f"本次窗口内主线程抓 {main_cnt} 批累计仅等待 {main_ms:.2f}ms（被预取队列掩盖{gpu_ov_clause}）"
        if main_fast
        else f"主线程已出现等待（{main_cnt} 批共 {main_ms:.2f}ms{gpu_ov_clause}）"
    )
    summary = (
        f"{w_cnt} 个 worker 共抓取 {b_cnt} 批数据，单批备料耗时 {min_s:.2f}s–{max_s:.2f}s（中位数 {med_s:.2f}s）{gdi_str}。"
        f"{slowest_str}注：{main_note}。"
    )

    if has_io and len(gdi_range) == 2 and float(gdi_range[1]) >= 50.0:
        root_cause = (
            "Worker 备料瓶颈主要由 `dataset/get_data_info` 内部的同步文件/存储 I/O（如 `BufferedReader.read`）主导，"
            "引发秒级单批延迟与显著的长尾抖动。"
        )
    elif len(gdi_range) == 2 and float(gdi_range[1]) >= 50.0:
        root_cause = (
            "Worker 备料大部分时间消耗在 `dataset/get_data_info` 中（当前调用栈未观测到直接文件读叶子帧，"
            "建议对 `get_data_info` 内部做更细粒度打点，区分存储 I/O、反序列化/解码与 CPU 预处理）。"
        )
    else:
        root_cause = "DataLoader worker 单批准备耗时长达数百毫秒至数秒；一旦预取队列耗尽或 GPU 计算提速，将直接饿死主训练循环。"

    recs: List[str] = []
    if has_io:
        recs.append("消除 `get_data_info` 内的逐样本随机小文件读盘（`BufferedReader.read`）：将样本元数据/索引打包为连续的 LMDB、Parquet、WebDataset 或内存映射文件。")
        recs.append("将热点分片或索引预热至本地 NVMe SSD / 内存盘（`/dev/shm`），避免远程 NAS/OSS 读盘长尾。")
    if len(gdi_range) == 2 and float(gdi_range[1]) >= 50.0:
        recs.append("在 worker 启动阶段一次性预加载或共享紧凑元数据索引（使用 copy-on-write / 共享 Arrow 或 NumPy 缓冲区，避免多 worker 内存膨胀）。")
    recs.append("均衡样本尺寸或在 worker 内引入异步预取线程避免轮询队头阻塞，再联合调优 `num_workers` 与 `prefetch_factor`。")
    return title, summary, root_cause, recs, []


def _zh_ragged_loop(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    site = ev.get("call_site", "<unknown>")
    calls = int(ev.get("total_op_calls", 0))
    launches = int(ev.get("total_kernel_launches", 0))
    shapes = int(ev.get("max_unique_shapes", 0))
    cpu_ms = float(ev.get("cpu_time_ms", 0.0))
    gpu_ms = float(ev.get("gpu_time_ms", 0.0))
    idle_ms = float(ev.get("attributed_idle_ms", 0.0))

    title = f"动态形状串行循环高频发射碎片化小 kernel（调用点 `{site}`）"
    summary = (
        f"调用点 `{site}` 触发了 {calls} 次变长动态形状算子调用（共 {launches} 次 GPU kernel 发射，最多 {shapes} 种不同 shape），"
        f"CPU 耗时 {cpu_ms:.2f}ms vs GPU 耗时 {gpu_ms:.2f}ms，关联 GPU 空闲冒泡 {idle_ms:.2f}ms。"
    )
    root_cause = (
        "变长（ragged）张量迫使代码退化为 Python 串行 `for` 循环（如逐样本 refine/patch 或 `single_loss`），"
        "造成极高的 CPU 发射开销、极小的 GPU kernel（SM 占用率低）以及频繁的 GPU 饿死空泡。"
    )
    recs = [
        "使用 Ragged Patch + Padding + Boolean Mask 将变长循环向量化/批处理，合并为少量大 kernel。",
        "若样本长度存在重长尾，采用 Bucket Padding（分桶对齐）或限制最大长度，控制 padding 带来的额外计算与显存开销。",
        "对于极端稀疏或注意力类算子，可考虑 PyTorch `NestedTensor`（jagged 布局）或基于 `cu_seqlens` 的 varlen kernel。",
        "张量形状规整化后，再结合 `torch.compile` 或 Triton 算子融合进一步提速。",
    ]
    anti = [
        "不要在未规整动态形状前直接套静态 CUDA Graph——shape 变化会导致图捕获失效或频繁重捕获。",
        "不要在未解决动态 shape 前盲目开默认 `torch.compile`——会引发反复重编译与 guard failure。",
    ]
    return title, summary, root_cause, recs, anti


def _zh_sync_drain(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    sync_call = str(ev.get("sync_call", "cudaSync"))
    call_stack = str(ev.get("call_stack", "<unknown>"))
    cnt = int(ev.get("count", 0))
    idle_ms = float(ev.get("total_idle_ms", 0.0))
    is_alloc = "Free" in sync_call or "Malloc" in sync_call

    title = f"主机-设备同步排空 `{sync_call}`（{cnt} 次，造成 {idle_ms:.2f}ms GPU 空闲）"
    summary = f"`{sync_call}` 在 `{call_stack}` 处排空 GPU 队列 {cnt} 次，累计产生 {idle_ms:.2f}ms 的 GPU 空闲冒泡。"
    root_cause = "同步 CUDA Runtime 调用阻塞 CPU 发射线程直至已入队 GPU kernel 全部排空，破坏了 CPU-GPU 异步流水线。"
    recs = (
        [
            "动态张量形状很可能导致 PyTorch Caching Allocator 显存碎片化，从而触发同步 `cudaFree`/`cudaMalloc`。",
            "固定/分桶张量形状，或设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 缓解碎片。",
        ]
        if is_alloc
        else [
            "消除训练步内的隐式/显式同步操作：`.item()`、`.cpu()`、`if tensor > 0:`、`torch.nonzero()` 以及布尔掩码索引（`x[mask]`）。",
            "将动态布尔掩码过滤替换为定长掩码算术（`torch.where` / loss mask），保持 GPU 异步流水执行。",
            "标量指标日志（如 loss）改为每 N 步汇总一次，或在独立 stream 上异步 D2H 拷贝。",
        ]
    )
    return title, summary, root_cause, recs, []


def _zh_launch_overhead(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    idle_ms = float(ev.get("starved_idle_ms", 0.0))
    pct = float(ev.get("starved_idle_pct", 0.0))
    cnt = int(ev.get("gap_count", 0))
    med_us = float(ev.get("median_gap_us", 0.0))
    static_ok = bool(ev.get("static_shape_friendly", True))

    if ev.get("is_coarse_host_stall"):
        coarse_cnt = int(ev.get("coarse_stall_count", 0))
        coarse_ms = float(ev.get("coarse_stall_ms", idle_ms))
        culprits = ev.get("top_culprit_ops") or []
        culprit_note = f"主要阻塞点：{', '.join(culprits[:2])}。" if culprits else ""
        title = f"主机 CPU 长时间阻塞导致 GPU 空等（{coarse_cnt} 次共 {coarse_ms:.2f}ms，占窗口 {pct:.1f}%）"
        summary = (
            f"检测到 {coarse_cnt} 段超长（>=50ms）主机侧阻塞空泡，共 {coarse_ms:.2f}ms"
            f"（占非同步总空闲 {idle_ms:.2f}ms / 窗口 {pct:.1f}%）。{culprit_note}"
        )
        root_cause = "少数耗时极长的主机侧阻塞调用（如运行时 JIT 编译、CPU 预处理/IO、Gloo 等 CPU 集合通信或 Python GC）卡住主线程，导致 GPU 长时间闲置。"
        recs = [
            "定位上述主要阻塞调用并将其移出热循环（例如提前预编译/预热 JIT kernel、将 CPU 预处理异步化或移至后台 worker、将 CPU 集合通信切到 GPU NCCL/RCCL）。",
            "避免在训练/推理步循环内触发同步 Python GC 或繁重的主机端元数据构建。",
        ]
        anti = ["不要指望静态 CUDA Graph 或 `torch.compile` 解决长耗时（>=50ms）主机 CPU 阻塞，应先移除或异步化对应阻塞调用。"]
        return title, summary, root_cause, recs, anti

    title = f"CPU 调度/发射瓶颈导致 GPU 饿死（{idle_ms:.2f}ms，占窗口 {pct:.1f}%）"
    summary = (
        f"检测到 {cnt} 段非同步、非 DataLoader 导致的主机侧饿死空泡，累计 {idle_ms:.2f}ms"
        f"（占窗口 {pct:.1f}%，空泡中位数 {med_us:.1f}us）。"
    )
    root_cause = "主机 CPU 发射 GPU kernel 的速度跟不上 GPU 执行速度——常见于小模型 eager 模式、高频微秒级小算子或较重的 Python/框架调度开销。"
    if static_ok:
        recs = [
            "开启 `torch.compile(model, mode='reduce-overhead')`，自动融合小算子并捕获 CUDA Graph。",
            "对稳态前向/反向循环使用静态 CUDA Graph（`torch.cuda.CUDAGraph`）消除逐 kernel CPU 发射延迟。",
            "适当增大单卡 micro-batch 或使用融合优化器（`AdamW(fused=True)`），让 GPU 计算时长覆盖 CPU 调度开销。",
        ]
        anti: List[str] = []
    else:
        recs = [
            "检测到动态输入形状：先通过 padding + mask 或分桶对齐稳定张量形状，再启用静态 CUDA Graph。",
            "尝试 `torch.compile(model, dynamic=True)` 在控制重编译的前提下降低 Python 调度开销。",
            "使用融合优化器/归一化/逐元素算子（`AdamW(fused=True)`、Triton fusion）减少 kernel 发射总数。",
        ]
        anti = ["在动态形状未分桶/对齐前避免直接开启静态 CUDA Graph，否则会导致图捕获失败或反复重捕获。"]
    return title, summary, root_cause, recs, anti


def _zh_gpu_wait(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    idle_ms = float(ev.get("wait_idle_ms", 0.0))
    pct = float(ev.get("wait_idle_pct", 0.0))
    cnt = int(ev.get("gap_count", 0))
    sub_ms = float(ev.get("submit_latency_ms", 0.0))
    top_rt = ev.get("top_runtime")
    is_sw = bool(ev.get("is_stream_wait"))

    if is_sw:
        rt_note = f"；前置 `{top_rt}`" if top_rt else ""
        title = f"GPU 队列/跨流事件挂起导致空闲（{idle_ms:.2f}ms，占窗口 {pct:.1f}%{rt_note}）"
        summary = (
            f"检测到 {cnt} 段 GPU 队列挂起空泡，累计 {idle_ms:.2f}ms（占窗口 {pct:.1f}%，"
            f"kernel 提交到开始执行延迟 {sub_ms:.2f}ms）"
            + (f"，前置运行时调用为 `{top_rt}`。" if top_rt else "。")
            + "主机侧其实早已完成 kernel 入队，GPU 是在等待上游跨流/外部事件，并非 CPU 发射饿死。"
        )
        root_cause = (
            "已入队的 GPU kernel 被跨流或外部事件依赖阻塞（如 `cudaStreamWaitEvent`/`hipStreamWaitEvent`）。"
            "常见于计算流/传输流/通信流之间的生产-消费失衡、上游集合通信或流水线阶段延迟，或单步切片 trace 开头等待前序未收录 step 的遗留事件。"
        )
        recs = [
            "检查 `cudaStreamWaitEvent`/`hipStreamWaitEvent` 对应的上游生产流或上游 rank（如通信流、异步 H2D/D2H 拷贝流、前序流水线阶段）。",
            "避免在已被上游事件阻塞的 stream 上追加同步主机操作（如阻塞式 D2H 拷贝），否则会把 CPU 发射线程一并拖住。",
            "若该 trace 为单步切片，先确认开头的 `StreamWaitEvent` 是否仅在等待上一个未收录 step 收尾，避免误判为稳态瓶颈。",
        ]
        anti = [
            "不要误判为 CPU 发射瓶颈——kernel 早已由主机提交（`submit_latency` 占主导），单纯开启 CUDA Graph 无法消除上游跨流或前序事件等待。",
        ]
        return title, summary, root_cause, recs, anti

    title = f"未归属 GPU 空闲空泡（{idle_ms:.2f}ms，占窗口 {pct:.1f}%）"
    summary = f"检测到 {cnt} 段未归属 GPU 空闲空泡，累计 {idle_ms:.2f}ms（占窗口 {pct:.1f}%），期间无对应的主机发射或同步事件。"
    root_cause = "GPU 在较长时间内处于空闲且无主机侧发射或同步事件记录——常见于在线推理请求间歇、未开启全线程采集的宿主阻塞，或 profiler 采集边界。"
    recs = [
        "核查采集窗口是否包含了在线服务请求间隙或 profiler warmup/teardown 边界。",
        "开启 `with_stack=True` 与 CPU 活动采集，确认是否存在未被 trace 覆盖的宿主机线程阻塞。",
    ]
    return title, summary, root_cause, recs, []


def _zh_straggler_comm(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    if f.id == "STRAGGLER_COMM_SKEW":
        ranks = ev.get("potential_straggler_ranks", [])
        skew_ms = float(ev.get("max_comm_skew_ms", 0.0))
        title = f"检测到多卡慢卡拖尾（Straggler Rank: {ranks}）"
        summary = f"多卡分析识别出潜在慢卡 rank {ranks}，最大集合通信偏移（skew）达 {skew_ms:.2f}ms。"
        root_cause = "各 rank 间的计算量或数据加载不均衡，导致快卡提前进入集合通信屏障空等慢卡。"
        recs = [
            "重点排查慢卡 rank 的 DataLoader 延迟与样本序列/patch 长度分布。",
            "使用长度均衡的分布式采样器或跨 rank 动态微批负载均衡。",
        ]
        return title, summary, root_cause, recs, []

    exp_ms = float(ev.get("exposed_comm_ms", 0.0))
    top_comms = ev.get("top_comm_kernels") or []
    top0 = top_comms[0] if top_comms else None
    is_small_msg = (
        isinstance(top0, dict)
        and int(top0.get("count", 0)) >= 100
        and float(top0.get("avg_us", 0.0)) < 200.0
    )

    pct_val = ev.get("exposed_comm_pct")
    if pct_val is not None:
        pct_str = f"{float(pct_val):.1f}%"
    elif "% of step" in f.title:
        try:
            pct_str = f.title.split(",")[-1].split("%")[0].strip() + "%"
        except Exception:
            pct_str = ""
    else:
        pct_str = ""
    title = f"集合通信暴露占比过高（{exp_ms:.2f}ms" + (f"，占窗口 {pct_str}" if pct_str else "") + "）"

    overlap_pct = ev.get("comm_comp_overlap_pct")
    overlap_clause = f"，通信-计算重叠率 {float(overlap_pct):.1f}%" if overlap_pct is not None else ""
    top_phrase = ""
    if isinstance(top0, dict):
        t_name = str(top0.get("kernel_name", "<unknown>"))
        t_cnt = int(top0.get("count", 0))
        t_ms = float(top0.get("total_ms", 0.0))
        t_avg = float(top0.get("avg_us", 0.0))
        top_phrase = (
            f"耗时最高的集合通信 kernel：`{t_name}`"
            f"（{t_cnt} 次，累计 {t_ms:.2f}ms，均值 {t_avg:.1f}us/次）。"
        )
    summary = (
        f"未与计算重叠的暴露集合通信耗时 {exp_ms:.2f}ms"
        + (f"（占总窗口 {pct_str}{overlap_clause}）。" if pct_str else (f"（{overlap_clause.lstrip('，')}）。" if overlap_clause else "。"))
        + top_phrase
    )

    if is_small_msg:
        root_cause = "高频微秒级集合通信 kernel 表明当前瓶颈为小消息延迟受限（如每层频繁触发 Ring AllReduce），而非单纯带宽打满。"
        recs = [
            "在显存允许前提下降低通信频次或缩小 TP 通信组规模（例如降低 TP 度并改用更高 DP/EP）。",
            "检查硬件互联与 TP 规模是否支持低延迟自定义/IPC AllReduce 或 NVLS/Tree 算法，避免退回 Ring LL 小包通信。",
            "合并相邻小通信原语或启用通信-计算重叠（async TP / 梯度分桶）。",
        ]
    else:
        root_cause = "集合通信未能与计算充分重叠，或存在慢卡拖尾导致快卡在 NCCL 屏障内空等。"
        recs = [
            "优先排查是否存在慢卡 rank（DataLoader 或变长负载不均），先消除跨卡同步偏移再调 NCCL。",
            "启用梯度分桶与异步通信重叠（DDP `bucket_cap_mb`、FSDP2 预取/反向重叠、Megatron `--overlap-grad-reduce`）。",
            "检查互联拓扑（NVLink vs PCIe/RDMA），确认通信消息未被拆碎为大量小包。",
        ]
    return title, summary, root_cause, recs, []


def _zh_roofline_op(f: Finding, ev: Dict[str, Any]) -> Tuple[str, str, str, List[str], List[str]]:
    op_name = str(ev.get("op_name", "unknown"))
    site = str(ev.get("call_site", "<unknown>"))
    bound = str(ev.get("bound_type") or "unknown")
    cnt = int(ev.get("call_count", 0))
    launches = int(ev.get("total_kernel_launches", 0))
    gpu_ms = float(ev.get("total_gpu_ms", 0.0))
    cp_ms = float(ev.get("cp_gpu_ms", 0.0))
    bound_zh = {"compute": "计算密集型", "memory": "访存密集型"}.get(bound, "GPU")

    share_val = ev.get("step_share_pct")
    if share_val is not None:
        pct_str = f"{float(share_val):.1f}%"
    elif "% of step)" in f.title:
        try:
            pct_str = f.title.rsplit("(", 1)[-1].split("%")[0].strip() + "%"
        except Exception:
            pct_str = ""
    else:
        pct_str = ""
    title = f"热点{bound_zh}算子 `{op_name}`（调用点 `{site}`" + (f"，占窗口 {pct_str}" if pct_str else "") + "）"
    launch_phrase = f"（{launches} 个 kernel）" if launches > 0 else ""
    cp_phrase = f"（其中关键路径上 {cp_ms:.2f}ms）" if cp_ms > 0 else ""
    summary = f"`{op_name}` 共调用 {cnt} 次{launch_phrase}，GPU 累计耗时 {gpu_ms:.2f}ms{cp_phrase}。"
    root_cause = (
        f"该主导{bound_zh}算子占据了较大比例的"
        + ("关键路径 " if f.critical_path_backed else "")
        + "GPU 执行时间。"
    )
    if bound == "memory":
        recs = [
            "算子偏访存带宽受限：使用 `torch.compile` 或 Triton（如 Liger-Kernel）融合相邻的逐元素/归一化/激活算子。",
            "检查该调用点附近是否存在多余的布局拷贝（`.contiguous()`、transpose/cat 拷贝）。",
        ]
    elif bound == "compute":
        recs = [
            "算子偏计算密集：核查 BF16/FP8/TF32 Tensor Core 路径与矩阵维度对齐（8/16/64 的倍数）。",
            "若为 Attention/SDPA 算子，确认已命中 FlashAttention / cuDNN SDPA 后端而非 math 回退路径。",
        ]
    else:
        recs = [
            "使用 Nsight Compute（`ncu`）剖析该算子，确认其属于访存带宽受限、算力受限还是延迟受限。",
            "检查张量形状、数据类型（FP32 vs BF16/FP16）及 kernel 实现，评估算子融合或更优后端。",
        ]
    return title, summary, root_cause, recs, []
