use std::time::Duration;
#[cfg(any(feature = "gpu-timing", test))]
use std::time::Instant;

#[cfg(any(feature = "gpu-timing", test))]
use bevy::diagnostic::{Diagnostic, DiagnosticsStore};
#[cfg(feature = "gpu-timing")]
use bevy::prelude::{Local, Resource};
use bevy::prelude::{Res, ResMut, Time};

use super::{
    AUTO_PRESERVE_THRESHOLD_MS, BENCH_FREEZE_WARMUP_FRAMES, BenchActivity, CRASH_CONTEXT,
    CRASH_CTX_SYNC_INTERVAL, DebugViewMode, DiagnosticSources, FrameContextTag, FrameDiagnostics,
    FrameRuntimeState, FrameTimingSample, GameMode, MainCpuFrameTimer, PrevFrameTelemetry,
    RENDER_CPU_RING_CAP, RenderCpuSample, TRACE_MAX_SAMPLES, flush_trace_to_disk,
    format_repro_command, skip_trace_flush_without_data_paths, step_auto_freeze_capture,
};

#[cfg(any(feature = "gpu-timing", test))]
#[inline]
pub(super) fn is_top_level_gpu_pass_diag(diag: &Diagnostic) -> bool {
    let path = diag.path().as_str();
    diag.is_enabled
        && path.starts_with("render/")
        && path.ends_with("/elapsed_gpu")
        && diag.path().components().count() == 3
}

#[cfg(any(feature = "gpu-timing", test))]
#[inline]
pub(crate) fn latest_gpu_batch_time(store: &DiagnosticsStore) -> Option<Instant> {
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
pub(crate) const BENCH_GPU_PHASE_TAG_NAME: &str = "verdantor_bench_phase_tag";
#[cfg(any(feature = "gpu-timing", test))]
pub(crate) const BENCH_GPU_PHASE_TAG_PATH: &str = "render/verdantor_bench_phase_tag";

/// 与单帧 GPU 时间戳同批回读的诊断帧序号 `frame_seq` 低/高 32 位标签名（`gpu-timing` + `TIMESTAMP_QUERY` 下启用）。
#[cfg(feature = "gpu-timing")]
const DIAG_GPU_FRAME_SEQ_LO_NAME: &str = "verdantor_diag_frame_seq_lo";
#[cfg(feature = "gpu-timing")]
const DIAG_GPU_FRAME_SEQ_HI_NAME: &str = "verdantor_diag_frame_seq_hi";
#[cfg(any(feature = "gpu-timing", test))]
pub(super) const DIAG_GPU_FRAME_SEQ_LO_PATH: &str = "render/verdantor_diag_frame_seq_lo";
#[cfg(any(feature = "gpu-timing", test))]
pub(super) const DIAG_GPU_FRAME_SEQ_HI_PATH: &str = "render/verdantor_diag_frame_seq_hi";

#[cfg(feature = "gpu-timing")]
#[derive(Resource, Default)]
pub(super) struct ExtractedDiagGpuFrameSeq(u64);

#[cfg(feature = "gpu-timing")]
pub(super) fn extract_diag_gpu_frame_seq(
    main_timer: bevy::render::Extract<Option<Res<MainCpuFrameTimer>>>,
    mut extracted: ResMut<ExtractedDiagGpuFrameSeq>,
) {
    extracted.0 = main_timer
        .as_deref()
        .map_or(0, MainCpuFrameTimer::current_seq);
}

#[cfg(feature = "gpu-timing")]
pub(super) fn record_diag_gpu_frame_seq(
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
#[cfg(any(feature = "gpu-timing", test))]
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct GpuPassBatch {
    pub(crate) main_opaque_pass_ms: Option<f64>,
    pub(crate) main_opaque_pass_path: Option<String>,
    pub(crate) depth_prepass_ms: Option<f64>,
    pub(crate) depth_prepass_paths: Vec<String>,
    pub(crate) shadow_pass_ms: Option<f64>,
    pub(crate) shadow_pass_paths: Vec<String>,
    pub(crate) post_process_ui_ms: Option<f64>,
    pub(crate) post_process_ui_paths: Vec<String>,
    pub(crate) other_passes_ms: Option<f64>,
    pub(crate) other_passes_paths: Vec<String>,
    pub(crate) gpu_total_ms: Option<f64>,
    pub(crate) raw_paths: Vec<String>,
    pub(crate) multi_view_main_opaque_count: usize,
    pub(crate) ambiguous_multi_view: bool,
    /// 同批随帧回读的基准源阶段/圈次标签（`None` 表示缺失或存在多条冲突标签）。
    pub(crate) source_phase_tag: Option<u32>,
}

#[cfg(any(feature = "gpu-timing", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuPassBucket {
    MainOpaque3d,
    DepthPrepass,
    Shadow,
    PostProcessUi,
    Other,
}

#[cfg(any(feature = "gpu-timing", test))]
#[inline]
fn classify_top_level_gpu_pass(pass: &str) -> GpuPassBucket {
    match pass {
        "main_opaque_pass_3d" => GpuPassBucket::MainOpaque3d,
        "early prepass"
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

#[cfg(any(feature = "gpu-timing", test))]
#[inline]
pub(super) fn add_opt_ms(acc: &mut Option<f64>, val: f64) {
    *acc = Some(acc.unwrap_or(0.0) + val);
}

#[cfg(any(feature = "gpu-timing", test))]
pub(crate) fn collect_fresh_gpu_pass_batch(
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

#[cfg(any(feature = "gpu-timing", test))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct GpuPassSample {
    pub(crate) frame_seq: Option<u64>,
    pub(crate) gpu_pass_ms: f32,
    pub(crate) main_opaque_ms: Option<f32>,
    pub(crate) depth_prepass_ms: Option<f32>,
    pub(crate) shadow_ms: Option<f32>,
    pub(crate) post_ui_ms: Option<f32>,
    pub(crate) other_ms: Option<f32>,
}

#[cfg(any(feature = "gpu-timing", test))]
pub(super) fn read_single_u32_tag_at(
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

#[cfg(any(feature = "gpu-timing", test))]
pub(super) fn read_gpu_frame_seq_at(store: &DiagnosticsStore, batch_time: Instant) -> Option<u64> {
    let lo = read_single_u32_tag_at(store, DIAG_GPU_FRAME_SEQ_LO_PATH, batch_time)?;
    let hi = read_single_u32_tag_at(store, DIAG_GPU_FRAME_SEQ_HI_PATH, batch_time)?;
    let seq = u64::from(lo) | (u64::from(hi) << 32);
    (seq > 0).then_some(seq)
}

/// 采集所有新到达的硬件 GPU Pass 时间戳批次（按时间升序）及同批 `frame_seq` 标签：
/// - 同一批时间戳若包含双相机同名 Pass 的多条记录，均会完整累加而不被 `back()` 丢弃；
/// - 停用 3D（如 `EcoOff`）或尚无新批次到达时自动排除陈旧时间片且零堆分配返回空；
/// - 缺失或冲突的 `frame_seq` 标签返回 `frame_seq: None`，上层绝不误归属到到达帧。
#[cfg(any(feature = "gpu-timing", test))]
pub(super) fn collect_fresh_gpu_pass_samples(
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

fn capture_frame_telemetry(
    sources: &DiagnosticSources,
    bench_activity: BenchActivity,
) -> PrevFrameTelemetry {
    let cam_tf = sources.camera.single().ok();
    let pos = cam_tf.map_or([0.0; 3], |tf| {
        sources.cam_state.world_meters(tf.translation)
    });
    let yaw_pitch = [sources.cam_state.yaw, sources.cam_state.pitch];
    let stats = sources.sync.stats();
    let queues = sources.sync.queue_snapshot();
    let last_edit_ms = sources
        .edit
        .as_deref()
        .and_then(|e| e.last_edit_ms)
        .unwrap_or(0.0) as f32;
    let raw = &sources.telemetry.0;
    let gpu_geom_bytes = raw.effective_gpu_geom_bytes(&sources.sync);
    let menu = sources.menu.as_deref();
    let window_unfocused = menu.is_some_and(|m| m.window_unfocused)
        || sources.window.single().is_ok_and(|w| !w.focused);
    let runtime = FrameRuntimeState {
        world_epoch: sources.sync.world_epoch(),
        bench_activity,
        game_mode: menu.map(|m| m.mode),
        window_unfocused,
    };
    let metrics = raw.published_metrics_snapshot();
    PrevFrameTelemetry {
        runtime,
        stream_view_ms: queues.stream_view_ms,
        stream_poll_ms: queues.stream_poll_ms,
        pack_install_ms: queues.pack_install_ms,
        last_edit_ms,
        pos,
        yaw_pitch,
        main_batches: metrics.main_opaque_batches,
        main_bins: metrics.main_opaque_bins,
        shadow_batches: metrics.shadow_batches,
        loaded_chunks: stats.loaded_chunks,
        visible_meshes: sources.sync.visible_mesh_count(),
        lod_meshes: sources.sync.lod_mesh_counts(),
        gpu_geom_mib: (gpu_geom_bytes as f64 / (1024.0 * 1024.0)) as f32,
        pending_gen: stats.pending_gen,
        in_flight_gen: stats.in_flight_gen,
        pending_mesh: stats.pending_mesh,
        in_flight_mesh: stats.in_flight_mesh,
        pending_pack: queues.pending_pack,
        pending_install: queues.pending_install,
        superseded: queues.superseded,
    }
}

fn resolve_interval_context(
    prev: FrameRuntimeState,
    cur: FrameRuntimeState,
    is_export_frame: bool,
    bench_active_frames_after_step: u64,
) -> FrameContextTag {
    if is_export_frame {
        return FrameContextTag::DiagnosticExport;
    }
    if prev.window_unfocused || cur.window_unfocused {
        return FrameContextTag::Unfocused;
    }
    if prev.world_epoch != cur.world_epoch {
        return FrameContextTag::WorldSwitch;
    }
    if prev.game_mode == Some(GameMode::Title) || cur.game_mode == Some(GameMode::Title) {
        return FrameContextTag::Title;
    }
    if prev.game_mode == Some(GameMode::Paused) || cur.game_mode == Some(GameMode::Paused) {
        return FrameContextTag::Paused;
    }
    if prev.bench_activity == BenchActivity::ColdLoad
        || cur.bench_activity == BenchActivity::ColdLoad
    {
        return FrameContextTag::ColdLoad;
    }
    if cur.bench_activity == BenchActivity::Active && prev.bench_activity == BenchActivity::Active {
        return if bench_active_frames_after_step > BENCH_FREEZE_WARMUP_FRAMES {
            FrameContextTag::Bench
        } else {
            FrameContextTag::Warmup
        };
    }
    // 自动冻结与 HUD 60 帧尖刺预热（SPIKE_WARMUP_FRAMES）解耦：
    // 失焦/暂停/标题页/切世界等切换的 1 帧边界帧已由上方 `prev || cur` 精确过滤，
    // 恢复后的第 2 帧即进入 `Active` 态恢复卡顿检测，不让 60 帧 HUD 预热掩盖真实卡顿。
    FrameContextTag::Active
}

pub(super) fn sample_frame_diagnostics(
    sources: DiagnosticSources,
    debug_view: Option<Res<DebugViewMode>>,
    mut diag: ResMut<FrameDiagnostics>,
) {
    let cur = capture_frame_telemetry(&sources, diag.bench_activity);
    let now = sources
        .real_time
        .as_deref()
        .map_or(Duration::ZERO, Time::elapsed);
    let (completed_seq, dt_ms, main_cpu_ms, mono_ms) =
        if let Some(timer) = sources.main_cpu_timer.as_deref() {
            let Some(seq) = timer.last_completed_seq else {
                // 首帧尚未完成 Last，先对齐捕获首帧遥测基线后退出，避免写入重复的 frame=1 行。
                diag.prev_frame = Some(cur);
                return;
            };
            (
                seq,
                timer.last_interval_ms.unwrap_or(0.0),
                timer.last_completed_ms,
                timer.last_completed_mono_ms(),
            )
        } else {
            // 未挂载 MainCpuFrameTimer 的独立单元测试回退 Time<Real>（绝不被 Time<Virtual> 250ms 封顶截断）。
            let dt_ms = (sources
                .real_time
                .as_deref()
                .map_or_else(|| sources.time.delta_secs_f64(), Time::delta_secs_f64)
                * 1000.0) as f32;
            (0, dt_ms, 0.0, now.as_secs_f64() * 1000.0)
        };
    // First[N] -> First[N+1] 间隔与 First->Last 耗时量度的都是已完成帧 N，将其与上一帧捕获的 CPU 阶段/队列快照同帧对齐；
    // render_cpu_ms 与 gpu_pass_ms 初值均为 None，待异步到达后按 frame_seq 精确回填，绝不误归属到到达帧。
    let aligned = diag.prev_frame.replace(cur).unwrap_or(cur);
    let is_export_frame = diag
        .suppress_export_frame_seq
        .take()
        .is_some_and(|seq| seq == 0 || completed_seq == 0 || seq == completed_seq);
    let is_raw_active = !aligned.runtime.window_unfocused
        && !cur.runtime.window_unfocused
        && aligned.runtime.world_epoch == cur.runtime.world_epoch
        && aligned
            .runtime
            .game_mode
            .is_none_or(|m| m == GameMode::Playing)
        && cur.runtime.game_mode.is_none_or(|m| m == GameMode::Playing)
        && aligned.runtime.bench_activity != BenchActivity::ColdLoad
        && cur.runtime.bench_activity != BenchActivity::ColdLoad;
    let in_bench_session = aligned.runtime.bench_activity == BenchActivity::Active
        && cur.runtime.bench_activity == BenchActivity::Active
        && aligned.runtime.world_epoch == cur.runtime.world_epoch
        && aligned.runtime.game_mode != Some(GameMode::Title)
        && cur.runtime.game_mode != Some(GameMode::Title);
    // 基准冷载/初启预热与失焦/暂停恢复解耦：同一活跃基准会话内仅在失焦/暂停边界跳过 1 帧，
    // 不重置已完成的冷载预热进度，避免复焦后第 2、3 帧继续被 Warmup 吞掉。
    let next_bench_active_frames = if !in_bench_session {
        0
    } else if is_raw_active {
        diag.bench_active_frames.saturating_add(1)
    } else {
        diag.bench_active_frames
    };
    let context = resolve_interval_context(
        aligned.runtime,
        cur.runtime,
        is_export_frame,
        next_bench_active_frames,
    );
    let timing = FrameTimingSample {
        frame: completed_seq,
        mono_ms,
        frame_ms: dt_ms,
        main_cpu_ms,
        render_cpu_ms: None,
        gpu_pass_ms: None,
        context,
    };
    let row = aligned.to_trace_row(timing);

    let recorded = diag.record_frame(row, is_raw_active, |frame_index| {
        aligned.to_spike_event(frame_index, timing)
    });
    if !in_bench_session {
        diag.bench_active_frames = 0;
    } else if recorded.is_some() {
        diag.bench_active_frames = next_bench_active_frames;
    }
    if let Some(recorded_row) = recorded
        && recorded_row.frame_ms >= AUTO_PRESERVE_THRESHOLD_MS
        && !recorded_row.context.is_active_play_or_bench()
    {
        diag.expected_pauses.record(recorded_row.context);
    }

    if diag.trace_recording
        && let Some(recorded_row) = recorded
    {
        diag.trace_rows.push(recorded_row);
    }

    let mut drained_render = [RenderCpuSample::default(); RENDER_CPU_RING_CAP];
    let drained_count = sources
        .telemetry
        .0
        .drain_render_timing_samples(&mut drained_render);
    for &sample in &drained_render[..drained_count] {
        diag.backfill_render_cpu_ms(sample.frame_seq, sample.render_cpu_ns as f32 / 1_000_000.0);
        if diag.bench_activity != BenchActivity::None && diag.bench_render_inbox.len() < 512 {
            diag.bench_render_inbox.push(sample);
        }
    }

    #[cfg(feature = "gpu-timing")]
    if let Some(store) = sources.diagnostics_store.as_deref() {
        diag.drain_and_backfill_gpu_pass_samples(store);
    }

    let latest_backfilled = recorded.and_then(|_| diag.latest_ring_row().copied());
    step_auto_freeze_capture(
        &sources,
        debug_view.as_deref().copied().unwrap_or_default(),
        &mut diag,
        cur.runtime.world_epoch,
        latest_backfilled,
    );

    if diag.trace_recording && diag.trace_rows.len() >= TRACE_MAX_SAMPLES {
        let cur_seq = sources
            .main_cpu_timer
            .as_deref()
            .map_or(0, MainCpuFrameTimer::current_seq);
        diag.suppress_export_frame_seq = Some(cur_seq);
        if let Some(paths) = sources.data_paths.as_deref() {
            flush_trace_to_disk(&mut diag, &paths.diagnostics_dir(), now);
        } else {
            skip_trace_flush_without_data_paths(&mut diag, now);
        }
    }
    sources
        .telemetry
        .0
        .set_diag_inventory_active(diag.trace_recording);

    // 以 1 Hz 低频刷新进程级崩溃上下文。
    let should_sync_crash = diag
        .last_crash_sync
        .is_none_or(|prev| now.saturating_sub(prev) >= CRASH_CTX_SYNC_INTERVAL);
    if should_sync_crash {
        diag.last_crash_sync = Some(now);
        if let Some(shared) = CRASH_CONTEXT.get()
            && let Ok(mut state) = shared.try_lock()
        {
            let ctx = &mut state.context;
            let render = sources.telemetry.0.snapshot();
            let perf = diag.summary();
            let (gpu, backend) = render
                .adapter
                .unwrap_or_else(|| ("unknown".to_owned(), "unknown".to_owned()));
            let seed = sources.sync.active_seed();
            let scale_pct = sources
                .render_scale
                .as_deref()
                .map_or(100, |p| p.scale.percent());
            let aa_cli = sources
                .render_scale
                .as_deref()
                .map_or("smaa", |p| p.anti_aliasing.cli_tag());
            ctx.gpu_adapter = gpu;
            ctx.gpu_backend = backend;
            ctx.world_name = sources
                .sync
                .active_world_name()
                .unwrap_or("memory")
                .to_owned();
            ctx.seed_hex = format!("0x{seed:016x}");
            ctx.pos = cur.pos;
            ctx.yaw_pitch = cur.yaw_pitch;
            ctx.lod_max = sources.view_config.lod_max;
            ctx.lod_quality = sources.view_config.lod_quality.label().to_owned();
            ctx.loaded_chunks = cur.loaded_chunks;
            ctx.visible_meshes = cur.visible_meshes;
            ctx.p50_ms = perf.p50_ms;
            ctx.p99_ms = perf.p99_ms;
            ctx.repro_command = format_repro_command(
                seed,
                cur.pos,
                cur.yaw_pitch,
                *sources.view_config,
                u32::from(scale_pct),
                aa_cli,
            );
        }
    }
}
