use std::time::Duration;

use bevy::prelude::{Res, ResMut, Time};

use super::{
    AUTO_PRESERVE_THRESHOLD_MS, BENCH_FREEZE_WARMUP_FRAMES, BenchActivity, CRASH_CONTEXT,
    CRASH_CTX_SYNC_INTERVAL, DebugViewMode, DiagnosticSources, FrameContextTag, FrameDiagnostics,
    FrameRuntimeState, FrameTimingSample, GameMode, MainCpuFrameTimer, PrevFrameTelemetry,
    RENDER_CPU_RING_CAP, RenderCpuSample, TRACE_MAX_SAMPLES, flush_trace_to_disk,
    format_repro_command, skip_trace_flush_without_data_paths, step_auto_freeze_capture,
};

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
            let Some(seq) = timer.last_completed_seq() else {
                // 首帧尚未完成 Last，先对齐捕获首帧遥测基线后退出，避免写入重复的 frame=1 行。
                diag.prev_frame = Some(cur);
                return;
            };
            (
                seq,
                timer.last_interval_ms().unwrap_or(0.0),
                timer.last_completed_ms(),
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
