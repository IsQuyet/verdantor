#[cfg(any(test, feature = "test-support"))]
use std::time::Duration;
use std::time::Instant;

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
use bevy::diagnostic::{Diagnostic, DiagnosticsStore};
#[cfg(feature = "gpu-timing")]
use bevy::prelude::Local;
use bevy::prelude::{Res, ResMut, Resource};

use crate::world_sync::SharedRenderTelemetry;

/// 主循环单帧 CPU 耗时与单调帧序号计时器（`First -> Last`）。
///
/// 供 `world_sync` 渲染提取、`diagnostics` 自动冻结/环形缓冲与基准测试共用。
/// 核心状态推进通过显式单调纳秒时间戳方法（[`Self::begin_frame_at_ns`]、
/// [`Self::mark_update_end_at_ns`]、[`Self::end_frame_at_ns`]）驱动；生产系统仅负责读取
/// `Instant::now()` 转为单调纳秒喂入，测试可直接注入确定性纳秒值。
#[derive(Resource)]
pub struct MainCpuFrameTimer {
    clock_epoch: Instant,
    frame_start_ns: Option<u64>,
    update_end_ns: Option<u64>,
    prev_first_ns: Option<u64>,
    last_interval_ms: Option<f32>,
    last_completed_mono_ms: f64,
    current_seq: u64,
    last_completed_seq: Option<u64>,
    last_completed_ms: f32,
    last_completed_update_ms: Option<f32>,
    last_completed_post_update_ms: Option<f32>,
    last_main_end_telemetry_ns: u64,
    last_first_next_telemetry_ns: u64,
    // 仅保留供范围外既有测试夹具（diagnostics/tests/harness.rs 与 bench/tests/telemetry_and_gpu.rs）编译兼容；
    // 新测试应直接调用 begin_frame_at_ns / end_frame_at_ns 注入确定性单调时间戳。
    #[cfg(any(test, feature = "test-support"))]
    test_clock_offset_ns: u64,
}

impl Default for MainCpuFrameTimer {
    fn default() -> Self {
        Self {
            clock_epoch: Instant::now(),
            frame_start_ns: None,
            update_end_ns: None,
            prev_first_ns: None,
            last_interval_ms: None,
            last_completed_mono_ms: 0.0,
            current_seq: 0,
            last_completed_seq: None,
            last_completed_ms: 0.0,
            last_completed_update_ms: None,
            last_completed_post_update_ms: None,
            last_main_end_telemetry_ns: 0,
            last_first_next_telemetry_ns: 0,
            #[cfg(any(test, feature = "test-support"))]
            test_clock_offset_ns: 0,
        }
    }
}

impl MainCpuFrameTimer {
    /// 将当前墙钟读取为相对本计时器起点的单调纳秒时间戳。
    #[inline]
    #[must_use]
    pub fn monotonic_now_ns(&self) -> u64 {
        let base = Instant::now()
            .saturating_duration_since(self.clock_epoch)
            .as_nanos() as u64;
        #[cfg(any(test, feature = "test-support"))]
        {
            base.saturating_add(self.test_clock_offset_ns)
        }
        #[cfg(not(any(test, feature = "test-support")))]
        {
            base
        }
    }

    /// 使用显式单调纳秒时间戳标记主循环帧起点、计算帧间隔并递增单调帧序号。
    pub fn begin_frame_at_ns(&mut self, now_ns: u64, telemetry_ns: u64) {
        self.last_interval_ms = self
            .prev_first_ns
            .map(|prev| (now_ns.saturating_sub(prev) as f64 / 1_000_000.0) as f32);
        self.prev_first_ns = Some(now_ns);
        self.last_completed_mono_ms = now_ns as f64 / 1_000_000.0;
        self.last_first_next_telemetry_ns = telemetry_ns;
        self.frame_start_ns = Some(now_ns);
        self.update_end_ns = None;
        self.current_seq = self.current_seq.wrapping_add(1).max(1);
    }

    /// 使用显式单调纳秒时间戳记录 `Update` 阶段尾部时间点。
    #[inline]
    pub fn mark_update_end_at_ns(&mut self, now_ns: u64) {
        self.update_end_ns = Some(now_ns);
    }

    /// 使用显式单调纳秒时间戳收口本帧主世界 CPU 耗时与可选 `Update`/`PostUpdate` 分段耗时。
    pub fn end_frame_at_ns(&mut self, now_ns: u64, telemetry_ns: u64) {
        if let Some(start_ns) = self.frame_start_ns.take() {
            let total_ms = (now_ns.saturating_sub(start_ns) as f64 / 1_000_000.0) as f32;
            let (update_ms, post_update_ms) = match self.update_end_ns.take() {
                Some(upd_ns) => (
                    Some((upd_ns.saturating_sub(start_ns) as f64 / 1_000_000.0) as f32),
                    Some((now_ns.saturating_sub(upd_ns) as f64 / 1_000_000.0) as f32),
                ),
                None => (None, None),
            };
            self.last_completed_ms = total_ms;
            self.last_completed_update_ms = update_ms;
            self.last_completed_post_update_ms = post_update_ms;
            self.last_main_end_telemetry_ns = telemetry_ns;
            self.last_completed_seq = Some(self.current_seq);
        }
    }

    #[inline]
    #[must_use]
    pub fn current_seq(&self) -> u64 {
        self.current_seq
    }

    #[inline]
    #[must_use]
    pub const fn last_interval_ms(&self) -> Option<f32> {
        self.last_interval_ms
    }

    #[inline]
    #[must_use]
    pub const fn last_completed_seq(&self) -> Option<u64> {
        self.last_completed_seq
    }

    #[inline]
    #[must_use]
    pub const fn last_completed_ms(&self) -> f32 {
        self.last_completed_ms
    }

    #[inline]
    #[must_use]
    pub const fn last_completed_update_ms(&self) -> Option<f32> {
        self.last_completed_update_ms
    }

    #[inline]
    #[must_use]
    pub const fn last_completed_post_update_ms(&self) -> Option<f32> {
        self.last_completed_post_update_ms
    }

    #[inline]
    #[must_use]
    pub const fn last_main_end_telemetry_ns(&self) -> u64 {
        self.last_main_end_telemetry_ns
    }

    #[inline]
    #[must_use]
    pub const fn last_first_next_telemetry_ns(&self) -> u64 {
        self.last_first_next_telemetry_ns
    }

    #[inline]
    #[must_use]
    pub const fn last_completed_mono_ms(&self) -> f64 {
        self.last_completed_mono_ms
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn rewind_prev_first(&mut self, delta: Duration) {
        if self.prev_first_ns.is_some() {
            self.test_clock_offset_ns = self
                .test_clock_offset_ns
                .saturating_add(delta.as_nanos() as u64);
        }
    }
}

/// 在主调度 `First` 标记帧起点、计算 `First[N] -> First[N+1]` 帧间隔并递增单调帧序号。
pub fn mark_main_cpu_start(
    mut timer: ResMut<MainCpuFrameTimer>,
    telemetry: Option<Res<SharedRenderTelemetry>>,
) {
    let now_ns = timer.monotonic_now_ns();
    let telemetry_ns = telemetry
        .as_deref()
        .filter(|t| t.0.detailed_profiling_active())
        .map_or(0, |t| t.0.elapsed_ns());
    timer.begin_frame_at_ns(now_ns, telemetry_ns);
}

/// 仅在基准/精细剖析启用时挂载，用于在 `Update` 尾部记录分段时间戳。
pub fn mark_main_update_end(timer: Option<ResMut<MainCpuFrameTimer>>) {
    if let Some(mut timer) = timer {
        let now_ns = timer.monotonic_now_ns();
        timer.mark_update_end_at_ns(now_ns);
    }
}

/// 在主调度 `Last` 收口本帧主世界 CPU 耗时与可选 `Update`/`PostUpdate` 分段耗时。
pub fn record_main_cpu_end(
    mut timer: ResMut<MainCpuFrameTimer>,
    telemetry: Option<Res<SharedRenderTelemetry>>,
) {
    let now_ns = timer.monotonic_now_ns();
    let telemetry_ns = telemetry
        .as_deref()
        .filter(|t| t.0.detailed_profiling_active())
        .map_or(0, |t| t.0.elapsed_ns());
    timer.end_frame_at_ns(now_ns, telemetry_ns);
}

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[inline]
fn is_top_level_gpu_pass_diag(diag: &Diagnostic) -> bool {
    let path = diag.path().as_str();
    diag.is_enabled
        && path.starts_with("render/")
        && path.ends_with("/elapsed_gpu")
        && diag.path().components().count() == 3
}

/// 返回诊断存储中最新顶层 GPU Pass 时间戳批次时刻（无有效样本时为 `None`）。
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[inline]
#[must_use]
pub fn latest_gpu_batch_time(store: &DiagnosticsStore) -> Option<Instant> {
    let mut latest_time: Option<Instant> = None;
    for diag in store.iter() {
        if is_top_level_gpu_pass_diag(diag)
            && let Some(m) = diag.measurement()
            && m.value.is_finite()
            && m.value >= 0.0
        {
            latest_time = Some(match latest_time {
                Some(prev) => prev.max(m.time),
                None => m.time,
            });
        }
    }
    latest_time
}

/// 与单帧 GPU 时间戳同批回读的基准源阶段/圈次标签名（由 `DiagnosticsRecorder::record_u32` 随同帧写入）。
#[cfg(feature = "gpu-timing")]
pub const BENCH_GPU_PHASE_TAG_NAME: &str = "verdantor_bench_phase_tag";
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
pub const BENCH_GPU_PHASE_TAG_PATH: &str = "render/verdantor_bench_phase_tag";

/// 与单帧 GPU 时间戳同批回读的诊断帧序号 `frame_seq` 低/高 32 位标签名（`gpu-timing` + `TIMESTAMP_QUERY` 下启用）。
#[cfg(feature = "gpu-timing")]
const DIAG_GPU_FRAME_SEQ_LO_NAME: &str = "verdantor_diag_frame_seq_lo";
#[cfg(feature = "gpu-timing")]
const DIAG_GPU_FRAME_SEQ_HI_NAME: &str = "verdantor_diag_frame_seq_hi";
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
pub const DIAG_GPU_FRAME_SEQ_LO_PATH: &str = "render/verdantor_diag_frame_seq_lo";
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
pub const DIAG_GPU_FRAME_SEQ_HI_PATH: &str = "render/verdantor_diag_frame_seq_hi";

/// 在 `RenderApp` 提取当帧诊断帧序号供 GPU 时间戳标签同批写入。
#[cfg(feature = "gpu-timing")]
#[derive(Resource, Default)]
pub struct ExtractedDiagGpuFrameSeq(u64);

/// 将主世界 [`MainCpuFrameTimer::current_seq`] 提取至渲染世界。
#[cfg(feature = "gpu-timing")]
pub fn extract_diag_gpu_frame_seq(
    main_timer: bevy::render::Extract<Option<Res<MainCpuFrameTimer>>>,
    mut extracted: ResMut<ExtractedDiagGpuFrameSeq>,
) {
    extracted.0 = main_timer
        .as_deref()
        .map_or(0, MainCpuFrameTimer::current_seq);
}

/// 在 `RenderGraph` 回读阶段前写入 64 位诊断帧序号标签（严格守卫于 `TIMESTAMP_QUERY`）。
#[cfg(feature = "gpu-timing")]
pub fn record_diag_gpu_frame_seq(
    extracted: Res<ExtractedDiagGpuFrameSeq>,
    recorder: Option<Res<bevy::render::diagnostic::DiagnosticsRecorder>>,
    render_device: Res<bevy::render::renderer::RenderDevice>,
    render_queue: Res<bevy::render::renderer::RenderQueue>,
    mut pending_buffers: ResMut<bevy::render::renderer::PendingCommandBuffers>,
    mut tag_buffers: Local<Option<[bevy::render::render_resource::Buffer; 2]>>,
) {
    use bevy::render::diagnostic::RecordDiagnostics;
    use bevy::render::render_resource::{
        BufferDescriptor, BufferUsages, CommandEncoderDescriptor, WgpuFeatures,
    };

    let Some(recorder) = recorder else {
        return;
    };
    if extracted.0 == 0 {
        return;
    }
    // 严格守卫于 TIMESTAMP_QUERY 能力，无硬件支持时绝不调用 record_u32，避免 Bevy 0.20.1 NotMapped panic。
    if !render_device
        .features()
        .contains(WgpuFeatures::TIMESTAMP_QUERY)
    {
        return;
    }
    let bufs = tag_buffers.get_or_insert_with(|| {
        [
            render_device.create_buffer(&BufferDescriptor {
                label: Some("verdantor_diag_gpu_frame_seq_lo_src"),
                size: 4,
                usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            render_device.create_buffer(&BufferDescriptor {
                label: Some("verdantor_diag_gpu_frame_seq_hi_src"),
                size: 4,
                usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ]
    });
    let lo = (extracted.0 & 0xffff_ffff) as u32;
    let hi = (extracted.0 >> 32) as u32;
    render_queue.write_buffer(&bufs[0], 0, &lo.to_le_bytes());
    render_queue.write_buffer(&bufs[1], 0, &hi.to_le_bytes());
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("verdantor_diag_gpu_frame_seq_encoder"),
    });
    recorder.record_u32(&mut encoder, &bufs[0].slice(..), DIAG_GPU_FRAME_SEQ_LO_NAME);
    recorder.record_u32(&mut encoder, &bufs[1].slice(..), DIAG_GPU_FRAME_SEQ_HI_NAME);
    pending_buffers.push_encoder(encoder, "verdantor_diag_gpu_frame_seq");
}

/// 单批异步硬件 GPU Pass 耗时拆解（严格分离主 3D 视图、深度预通道、阴影、显式后处理/UI 与未分类通道，不累加嵌套子区间）。
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuPassBatch {
    pub main_opaque_pass_ms: Option<f64>,
    pub main_opaque_pass_path: Option<String>,
    pub depth_prepass_ms: Option<f64>,
    pub depth_prepass_paths: Vec<String>,
    pub shadow_pass_ms: Option<f64>,
    pub shadow_pass_paths: Vec<String>,
    pub post_process_ui_ms: Option<f64>,
    pub post_process_ui_paths: Vec<String>,
    pub other_passes_ms: Option<f64>,
    pub other_passes_paths: Vec<String>,
    pub gpu_total_ms: Option<f64>,
    pub raw_paths: Vec<String>,
    pub multi_view_main_opaque_count: usize,
    pub ambiguous_multi_view: bool,
    /// 同批随帧回读的基准源阶段/圈次标签（`None` 表示缺失或存在多条冲突标签）。
    pub source_phase_tag: Option<u32>,
}

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuPassBucket {
    MainOpaque3d,
    DepthPrepass,
    Shadow,
    PostProcessUi,
    Other,
}

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[inline]
fn classify_top_level_gpu_pass(pass: &str) -> GpuPassBucket {
    match pass {
        "main_opaque_pass_3d" => GpuPassBucket::MainOpaque3d,
        "early prepass"
        | crate::arena_render::LATE_PREPASS_LABEL
        | "late prepass"
        | "early deferred prepass"
        | "late deferred prepass"
        | "prepass" => GpuPassBucket::DepthPrepass,
        "per_view_shadow_pass" | "shadow_pass" | "shadows" => GpuPassBucket::Shadow,
        "tonemapping"
        | "bloom"
        | "smaa"
        | "fxaa"
        | "taa"
        | "contrast_adaptive_sharpening"
        | "postprocessing"
        | "auto_exposure"
        | "depth_of_field"
        | "motion_blur"
        | "msaa_writeback"
        | "upscaling"
        | "ui"
        | "ui_pass"
        | "main_opaque_pass_2d"
        | "main_transparent_pass_2d"
        | "main_pass_2d" => GpuPassBucket::PostProcessUi,
        _ => GpuPassBucket::Other,
    }
}

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[inline]
fn add_opt_ms(acc: &mut Option<f64>, val: f64) {
    *acc = Some(acc.unwrap_or(0.0) + val);
}

/// 采集最新到达的单批异步硬件 GPU Pass 耗时拆解（同批次时间戳不重复返回）。
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
pub fn collect_fresh_gpu_pass_batch(
    store: &DiagnosticsStore,
    last_batch_time: &mut Option<Instant>,
) -> Option<GpuPassBatch> {
    let batch_time = latest_gpu_batch_time(store)?;
    if last_batch_time.is_some_and(|prev| batch_time <= prev) {
        return None;
    }
    *last_batch_time = Some(batch_time);

    let count_for_time = |d: &Diagnostic| -> usize {
        d.measurements()
            .filter(|m| m.time == batch_time && m.value.is_finite() && m.value >= 0.0)
            .count()
    };

    let main_opaque_count = store
        .iter()
        .find(|d| d.is_enabled && d.path().as_str() == "render/main_opaque_pass_3d/elapsed_gpu")
        .map_or(0, count_for_time);

    // 同批次出现多个 main_opaque_pass_3d 或同名 3D 深度预通道时无法区分主/副相机，禁止盲取第 0 条；
    // Bevy 0.20.1 单 3D 相机在 EARLY/LATE 阴影阶段均会输出同名 per_view_shadow_pass，属单视图合法早晚两段，须求和而非误判多相机。
    let multi_3d_pass = store.iter().any(|d| {
        if !is_top_level_gpu_pass_diag(d) {
            return false;
        }
        let path = d.path().as_str();
        let pass = &path["render/".len()..path.len() - "/elapsed_gpu".len()];
        matches!(
            classify_top_level_gpu_pass(pass),
            GpuPassBucket::MainOpaque3d | GpuPassBucket::DepthPrepass
        ) && count_for_time(d) > 1
    });

    let source_phase_tag = store
        .iter()
        .find(|d| d.is_enabled && d.path().as_str() == BENCH_GPU_PHASE_TAG_PATH)
        .and_then(|d| {
            let tags: Vec<u32> = d
                .measurements()
                .filter(|m| {
                    m.time == batch_time
                        && m.value.is_finite()
                        && m.value >= 0.0
                        && m.value <= u32::MAX as f64
                })
                .map(|m| m.value.round() as u32)
                .collect();
            (tags.len() == 1).then(|| tags[0])
        });

    let mut batch = GpuPassBatch {
        multi_view_main_opaque_count: main_opaque_count,
        ambiguous_multi_view: multi_3d_pass,
        source_phase_tag,
        ..Default::default()
    };

    let mut any_observed = false;
    for diag in store.iter() {
        if !is_top_level_gpu_pass_diag(diag) {
            continue;
        }
        let path = diag.path().as_str();
        let pass = &path["render/".len()..path.len() - "/elapsed_gpu".len()];
        let vals: Vec<f64> = diag
            .measurements()
            .filter(|m| m.time == batch_time && m.value.is_finite() && m.value >= 0.0)
            .map(|m| m.value)
            .collect();
        if vals.is_empty() {
            continue;
        }

        any_observed = true;
        batch.raw_paths.push(path.to_owned());
        let bucket = classify_top_level_gpu_pass(pass);
        if multi_3d_pass
            && matches!(
                bucket,
                GpuPassBucket::MainOpaque3d | GpuPassBucket::DepthPrepass | GpuPassBucket::Shadow
            )
        {
            continue;
        }
        let sum_vals: f64 = vals.iter().sum();
        match bucket {
            GpuPassBucket::MainOpaque3d => {
                batch.main_opaque_pass_ms = Some(vals[0]);
                batch.main_opaque_pass_path = Some(path.to_owned());
            }
            GpuPassBucket::DepthPrepass => {
                add_opt_ms(&mut batch.depth_prepass_ms, vals[0]);
                batch.depth_prepass_paths.push(path.to_owned());
            }
            GpuPassBucket::Shadow => {
                add_opt_ms(&mut batch.shadow_pass_ms, sum_vals);
                batch.shadow_pass_paths.push(path.to_owned());
            }
            GpuPassBucket::PostProcessUi => {
                add_opt_ms(&mut batch.post_process_ui_ms, sum_vals);
                batch.post_process_ui_paths.push(path.to_owned());
            }
            GpuPassBucket::Other => {
                add_opt_ms(&mut batch.other_passes_ms, sum_vals);
                batch.other_passes_paths.push(path.to_owned());
            }
        }
    }

    if !multi_3d_pass {
        let mut total = 0.0_f64;
        let mut any_total = false;
        for v in [
            batch.main_opaque_pass_ms,
            batch.depth_prepass_ms,
            batch.shadow_pass_ms,
            batch.post_process_ui_ms,
            batch.other_passes_ms,
        ]
        .into_iter()
        .flatten()
        {
            total += v;
            any_total = true;
        }
        batch.gpu_total_ms = any_total.then_some(total);
    }

    batch.raw_paths.sort();
    batch.depth_prepass_paths.sort();
    batch.shadow_pass_paths.sort();
    batch.post_process_ui_paths.sort();
    batch.other_passes_paths.sort();
    any_observed.then_some(batch)
}

/// 单帧异步硬件 GPU Pass 耗时汇总（附带同批解码的可选 `frame_seq`）。
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuPassSample {
    pub frame_seq: Option<u64>,
    pub gpu_pass_ms: f32,
    pub main_opaque_ms: Option<f32>,
    pub depth_prepass_ms: Option<f32>,
    pub shadow_ms: Option<f32>,
    pub post_ui_ms: Option<f32>,
    pub other_ms: Option<f32>,
}

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
fn read_single_u32_tag_at(
    store: &DiagnosticsStore,
    path: &str,
    batch_time: Instant,
) -> Option<u32> {
    let diag = store
        .iter()
        .find(|d| d.is_enabled && d.path().as_str() == path)?;
    let mut found: Option<u32> = None;
    for m in diag.measurements() {
        if m.time != batch_time {
            continue;
        }
        if !m.value.is_finite() || m.value < 0.0 || m.value > f64::from(u32::MAX) {
            return None;
        }
        let val = m.value.round() as u32;
        if found.is_some_and(|prev| prev != val) {
            return None;
        }
        found = Some(val);
    }
    found
}

#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
fn read_gpu_frame_seq_at(store: &DiagnosticsStore, batch_time: Instant) -> Option<u64> {
    let lo = read_single_u32_tag_at(store, DIAG_GPU_FRAME_SEQ_LO_PATH, batch_time)?;
    let hi = read_single_u32_tag_at(store, DIAG_GPU_FRAME_SEQ_HI_PATH, batch_time)?;
    let seq = u64::from(lo) | (u64::from(hi) << 32);
    (seq > 0).then_some(seq)
}

/// 采集所有新到达的硬件 GPU Pass 时间戳批次（按时间升序）及同批 `frame_seq` 标签：
/// - 同一批时间戳若包含双相机同名 Pass 的多条记录，均会完整累加而不被 `back()` 丢弃；
/// - 无新批次到达或 3D 视图无新时间戳时自动排除陈旧时间片且零堆分配返回空；
/// - 缺失或冲突的 `frame_seq` 标签返回 `frame_seq: None`，上层绝不误归属到到达帧。
#[cfg(any(feature = "gpu-timing", test, feature = "test-support"))]
pub fn collect_fresh_gpu_pass_samples(
    store: &DiagnosticsStore,
    last_batch_time: &mut Option<Instant>,
) -> Vec<GpuPassSample> {
    let Some(latest) = latest_gpu_batch_time(store) else {
        return Vec::new();
    };
    if last_batch_time.is_some_and(|prev| latest <= prev) {
        return Vec::new();
    }

    let mut fresh_times: Vec<Instant> = Vec::new();
    for diag in store.iter() {
        if !is_top_level_gpu_pass_diag(diag) {
            continue;
        }
        for m in diag.measurements() {
            if m.value.is_finite()
                && m.value >= 0.0
                && last_batch_time.is_none_or(|prev| m.time > prev)
            {
                fresh_times.push(m.time);
            }
        }
    }
    fresh_times.sort_unstable();
    fresh_times.dedup();

    let mut out = Vec::with_capacity(fresh_times.len());
    for batch_time in fresh_times {
        *last_batch_time = Some(batch_time);
        let mut sum = 0.0_f64;
        let mut main_opaque: Option<f64> = None;
        let mut depth_prepass: Option<f64> = None;
        let mut shadow: Option<f64> = None;
        let mut post_ui: Option<f64> = None;
        let mut other: Option<f64> = None;
        let mut any = false;
        for diag in store.iter() {
            if !is_top_level_gpu_pass_diag(diag) {
                continue;
            }
            let path = diag.path().as_str();
            let pass = &path["render/".len()..path.len() - "/elapsed_gpu".len()];
            let bucket = classify_top_level_gpu_pass(pass);
            for m in diag.measurements() {
                if m.time == batch_time && m.value.is_finite() && m.value >= 0.0 {
                    sum += m.value;
                    match bucket {
                        GpuPassBucket::MainOpaque3d => add_opt_ms(&mut main_opaque, m.value),
                        GpuPassBucket::DepthPrepass => add_opt_ms(&mut depth_prepass, m.value),
                        GpuPassBucket::Shadow => add_opt_ms(&mut shadow, m.value),
                        GpuPassBucket::PostProcessUi => add_opt_ms(&mut post_ui, m.value),
                        GpuPassBucket::Other => add_opt_ms(&mut other, m.value),
                    }
                    any = true;
                }
            }
        }
        if any {
            out.push(GpuPassSample {
                frame_seq: read_gpu_frame_seq_at(store, batch_time),
                gpu_pass_ms: sum as f32,
                main_opaque_ms: main_opaque.map(|v| v as f32),
                depth_prepass_ms: depth_prepass.map(|v| v as f32),
                shadow_ms: shadow.map(|v| v as f32),
                post_ui_ms: post_ui.map(|v| v as f32),
                other_ms: other.map(|v| v as f32),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_monotonic_timestamps_drive_frame_intervals_and_sub_timings() {
        let mut timer = MainCpuFrameTimer::default();
        assert_eq!(timer.current_seq(), 0);
        assert_eq!(timer.last_completed_seq(), None);
        assert_eq!(timer.last_interval_ms(), None);

        // 第 1 帧：t = 10ms 起跑，Update 结束于 12.5ms，Last 结束于 14.0ms。
        timer.begin_frame_at_ns(10_000_000, 100);
        assert_eq!(timer.current_seq(), 1);
        assert_eq!(timer.last_interval_ms(), None);
        assert!((timer.last_completed_mono_ms() - 10.0).abs() < 1e-6);
        assert_eq!(timer.last_first_next_telemetry_ns(), 100);

        timer.mark_update_end_at_ns(12_500_000);
        timer.end_frame_at_ns(14_000_000, 200);
        assert_eq!(timer.last_completed_seq(), Some(1));
        assert!((timer.last_completed_ms() - 4.0).abs() < 1e-5);
        assert!((timer.last_completed_update_ms().unwrap() - 2.5).abs() < 1e-5);
        assert!((timer.last_completed_post_update_ms().unwrap() - 1.5).abs() < 1e-5);
        assert_eq!(timer.last_main_end_telemetry_ns(), 200);

        // 第 2 帧：隔 594ms 启动（t = 604ms），精确量度 First[1] -> First[2] = 594ms。
        timer.begin_frame_at_ns(604_000_000, 300);
        assert_eq!(timer.current_seq(), 2);
        assert!((timer.last_interval_ms().unwrap() - 594.0).abs() < 1e-4);
        assert!((timer.last_completed_mono_ms() - 604.0).abs() < 1e-6);
        // 第 2 帧未调用 mark_update_end_at_ns 时分段耗时必须为 None，不沿用上一帧旧值。
        timer.end_frame_at_ns(606_250_000, 400);
        assert_eq!(timer.last_completed_seq(), Some(2));
        assert!((timer.last_completed_ms() - 2.25).abs() < 1e-5);
        assert_eq!(timer.last_completed_update_ms(), None);
        assert_eq!(timer.last_completed_post_update_ms(), None);
    }
}
