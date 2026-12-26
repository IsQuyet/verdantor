use crate::diagnostics::FrameDiagnostics;
#[cfg(any(feature = "gpu-timing", test))]
use crate::diagnostics::GpuPassBatch;
use renderer::world_sync::{RenderSnapshot, WorldSyncState};

use super::config::{
    BenchStage, EXPLORE_SEGMENT_COUNT, EXPLORE_SEGMENT_DISTANCE_M, OVER_BUDGET_THRESHOLD_MS,
    SEVERE_FRAME_THRESHOLD_MS,
};
#[cfg(any(feature = "gpu-timing", test))]
use super::report_model::GpuPassSummary;
use super::report_model::{
    DeliveryLegSnapshot, ExploreDecaySummary, ExploreSegmentMetrics, FrameSummary,
    MovingRouteMetrics, PhaseGpuPassMetrics, PhaseMetrics, PipelineEndSnapshot, RawFrameSample,
    SamplePhase, SevereFrame,
};

#[cfg(any(feature = "gpu-timing", test))]
const MAX_GPU_PASS_SAMPLES_PER_PHASE: usize = 4096;

/// 编码基准源阶段、子阶段与圈次标签，随同批 GPU 时间戳回读以防止跨阶段或跨圈串台；
/// 0 保留给非测量态（冷载/跨阶段重置/终点回签等待/换圈复位/结束）。
#[cfg(any(feature = "gpu-timing", test))]
#[inline]
pub(super) const fn encode_bench_gpu_phase_tag(
    stage: BenchStage,
    phase: SamplePhase,
    lap: usize,
) -> u32 {
    let lap_u32 = lap as u32;
    (lap_u32 << 8) | (phase.gpu_tag_id() << 4) | stage.gpu_tag_id()
}

#[cfg(any(feature = "gpu-timing", test))]
#[derive(Default)]
pub(super) struct GpuPhaseAccum {
    discarded_transition_batches: usize,
    batch_count: usize,
    multi_view_batches_seen: usize,
    ambiguous_multi_view_batches: usize,
    main_opaque: Vec<f64>,
    main_opaque_paths: Vec<String>,
    depth_prepass: Vec<f64>,
    depth_prepass_paths: Vec<String>,
    shadow: Vec<f64>,
    shadow_paths: Vec<String>,
    post_process_ui: Vec<f64>,
    post_process_ui_paths: Vec<String>,
    other_passes: Vec<f64>,
    other_passes_paths: Vec<String>,
    gpu_total: Vec<f64>,
    raw_paths_observed: Vec<String>,
}

#[cfg(any(feature = "gpu-timing", test))]
impl GpuPhaseAccum {
    #[inline]
    fn push_unique(dst: &mut Vec<String>, val: String) {
        if !dst.contains(&val) {
            dst.push(val);
        }
    }

    pub(super) fn record_batch(&mut self, batch: GpuPassBatch, expected_source_tag: u32) {
        if batch.source_phase_tag != Some(expected_source_tag) {
            self.discarded_transition_batches += 1;
            return;
        }
        if self.batch_count >= MAX_GPU_PASS_SAMPLES_PER_PHASE {
            return;
        }
        self.batch_count += 1;
        if batch.multi_view_main_opaque_count > 1 {
            self.multi_view_batches_seen += 1;
        }
        if batch.ambiguous_multi_view {
            self.ambiguous_multi_view_batches += 1;
        }
        if let Some(v) = batch.main_opaque_pass_ms {
            self.main_opaque.push(v);
        }
        if let Some(p) = batch.main_opaque_pass_path {
            Self::push_unique(&mut self.main_opaque_paths, p);
        }
        if let Some(v) = batch.depth_prepass_ms {
            self.depth_prepass.push(v);
        }
        for p in batch.depth_prepass_paths {
            Self::push_unique(&mut self.depth_prepass_paths, p);
        }
        if let Some(v) = batch.shadow_pass_ms {
            self.shadow.push(v);
        }
        for p in batch.shadow_pass_paths {
            Self::push_unique(&mut self.shadow_paths, p);
        }
        if let Some(v) = batch.post_process_ui_ms {
            self.post_process_ui.push(v);
        }
        for p in batch.post_process_ui_paths {
            Self::push_unique(&mut self.post_process_ui_paths, p);
        }
        if let Some(v) = batch.other_passes_ms {
            self.other_passes.push(v);
        }
        for p in batch.other_passes_paths {
            Self::push_unique(&mut self.other_passes_paths, p);
        }
        if let Some(v) = batch.gpu_total_ms {
            self.gpu_total.push(v);
        }
        for p in batch.raw_paths {
            Self::push_unique(&mut self.raw_paths_observed, p);
        }
    }

    fn summarize_pass(samples: &[f64], paths: &[String]) -> Option<GpuPassSummary> {
        let s = summarize(samples)?;
        let mut diagnostic_paths = paths.to_vec();
        diagnostic_paths.sort();
        Some(GpuPassSummary {
            samples: s.samples,
            mean_ms: s.mean_ms,
            p50_ms: s.p50_ms,
            p95_ms: s.p95_ms,
            p99_ms: s.p99_ms,
            max_ms: s.max_ms,
            diagnostic_paths,
        })
    }

    fn finalize(
        &self,
        gpu_timing_enabled: bool,
        timestamp_query_supported: Option<bool>,
    ) -> PhaseGpuPassMetrics {
        if !gpu_timing_enabled {
            return PhaseGpuPassMetrics::unavailable("gpu_timing_feature_disabled");
        }
        let main_opaque_pass = Self::summarize_pass(&self.main_opaque, &self.main_opaque_paths);
        let depth_prepass = Self::summarize_pass(&self.depth_prepass, &self.depth_prepass_paths);
        let shadow_pass = Self::summarize_pass(&self.shadow, &self.shadow_paths);
        let post_process_ui =
            Self::summarize_pass(&self.post_process_ui, &self.post_process_ui_paths);
        let other_passes = Self::summarize_pass(&self.other_passes, &self.other_passes_paths);
        let gpu_total = Self::summarize_pass(&self.gpu_total, &[]);
        let available = main_opaque_pass.is_some();
        let missing_reason = if available {
            None
        } else if self.ambiguous_multi_view_batches > 0 {
            Some("ambiguous_multi_view")
        } else if timestamp_query_supported == Some(false) {
            Some("timestamp_query_unsupported")
        } else {
            Some("no_fresh_samples")
        };
        let mut raw_paths_observed = self.raw_paths_observed.clone();
        raw_paths_observed.sort();
        PhaseGpuPassMetrics {
            available,
            missing_reason,
            batch_count: self.batch_count,
            discarded_transition_batches: self.discarded_transition_batches,
            multi_view_batches_seen: self.multi_view_batches_seen,
            ambiguous_multi_view_batches: self.ambiguous_multi_view_batches,
            raw_paths_observed,
            main_opaque_pass,
            depth_prepass,
            shadow_pass,
            post_process_ui,
            other_passes,
            gpu_total,
        }
    }
}

#[inline]
pub(super) fn render_snapshot_matches(
    render: &RenderSnapshot,
    has_render_app: bool,
    min_frame_seq: u64,
    expected_world_epoch: u64,
) -> bool {
    // 无头测试未挂载 RenderApp 且未显式标注帧号/世界代际时，允许沿用模拟快照。
    if !has_render_app && render.metrics_frame_seq == 0 && render.metrics_world_epoch == 0 {
        return true;
    }
    render.metrics_world_epoch == expected_world_epoch && render.metrics_frame_seq >= min_frame_seq
}

/// 逐帧 CSV 批次字段严格匹配当前记录帧序号与世界纪元；若渲染线程滞后或处于旧纪元则留空，绝不将上一帧/上一阶段批次误贴到本行。
#[inline]
pub(super) fn render_snapshot_matches_exact_frame(
    render: &RenderSnapshot,
    has_render_app: bool,
    expected_frame_seq: u64,
    expected_world_epoch: u64,
) -> bool {
    if !has_render_app && render.metrics_frame_seq == 0 && render.metrics_world_epoch == 0 {
        return true;
    }
    render.metrics_world_epoch == expected_world_epoch
        && render.metrics_frame_seq == expected_frame_seq
}

#[derive(Default)]
pub(super) struct PhaseAccum {
    pub(super) sample_count: usize,
    pub(super) start_ns: Option<u64>,
    pub(super) end_ns: Option<u64>,
    pub(super) start_seq: Option<u64>,
    pub(super) end_seq: Option<u64>,
    min_render_frame_seq: u64,
    expected_world_epoch: u64,
    install_start: u64,
    unload_start: u64,
    last_move_installed_total: u64,
    last_move_unloaded_total: u64,
    last_move_pipeline: Option<PipelineEndSnapshot>,
    pub(super) accum_wall_ms: f64,
    pub(super) tail_partial_ms: Option<f64>,
    pub(super) accum_installed: u64,
    accum_unloaded: u64,
    main_batches_max: usize,
    shadow_batches_max: usize,
    pub(super) window_open: bool,
    pub(super) end_render: Option<RenderSnapshot>,
    end_pipeline: PipelineEndSnapshot,
    #[cfg(any(feature = "gpu-timing", test))]
    pub(super) gpu_batches: GpuPhaseAccum,
}

pub(super) struct PhaseFinalizeCtx<'a> {
    pub(super) raw_samples: &'a [RawFrameSample],
    pub(super) diag: Option<&'a FrameDiagnostics>,
    pub(super) gpu_timing_enabled: bool,
    pub(super) timestamp_query_supported: Option<bool>,
}

impl PhaseAccum {
    pub(super) fn begin_window(
        &mut self,
        min_render_frame_seq: u64,
        now_ns: u64,
        sync: &WorldSyncState,
    ) {
        self.start_ns.get_or_insert(now_ns);
        self.end_ns = Some(now_ns);
        self.min_render_frame_seq = min_render_frame_seq;
        self.expected_world_epoch = sync.world_epoch();
        self.install_start = sync.chunks_installed_total;
        self.unload_start = sync.chunks_unloaded_total;
        self.last_move_installed_total = sync.chunks_installed_total;
        self.last_move_unloaded_total = sync.chunks_unloaded_total;
        self.last_move_pipeline = Some(PipelineEndSnapshot::capture(sync));
        self.window_open = true;
    }

    pub(super) fn close_window(&mut self, now_ns: u64, frame_seq: u64, sync: &WorldSyncState) {
        self.close_window_with(
            now_ns,
            frame_seq,
            sync.chunks_installed_total,
            sync.chunks_unloaded_total,
            PipelineEndSnapshot::capture(sync),
        );
    }

    pub(super) fn close_window_at_last_move(&mut self, now_ns: u64, frame_seq: u64) {
        self.close_window_with(
            now_ns,
            frame_seq,
            self.last_move_installed_total,
            self.last_move_unloaded_total,
            self.last_move_pipeline.clone().unwrap_or_default(),
        );
    }

    fn close_window_with(
        &mut self,
        now_ns: u64,
        frame_seq: u64,
        installed_total: u64,
        unloaded_total: u64,
        pipeline: PipelineEndSnapshot,
    ) {
        if !self.window_open {
            return;
        }
        self.window_open = false;
        if let Some(lap_start) = self.end_ns.or(self.start_ns) {
            self.accum_wall_ms += now_ns.saturating_sub(lap_start) as f64 / 1_000_000.0;
        }
        self.end_ns = Some(now_ns);
        self.end_seq = Some(frame_seq);
        self.accum_installed += installed_total.saturating_sub(self.install_start);
        self.accum_unloaded += unloaded_total.saturating_sub(self.unload_start);
        self.end_pipeline = pipeline;
    }

    pub(super) fn record_sample(&mut self, frame_seq: u64, sync: &WorldSyncState) {
        self.sample_count += 1;
        self.start_seq.get_or_insert(frame_seq);
        self.last_move_installed_total = sync.chunks_installed_total;
        self.last_move_unloaded_total = sync.chunks_unloaded_total;
        self.last_move_pipeline = Some(PipelineEndSnapshot::capture(sync));
    }

    pub(super) fn record_tail_partial(&mut self, tail_ms: f64) {
        if tail_ms.is_finite() && tail_ms > 0.0 {
            self.tail_partial_ms = Some(self.tail_partial_ms.unwrap_or(0.0) + tail_ms);
        }
    }

    pub(super) fn record_render_stats(&mut self, render: &RenderSnapshot, has_render_app: bool) {
        if !render_snapshot_matches(
            render,
            has_render_app,
            self.min_render_frame_seq,
            self.expected_world_epoch,
        ) {
            return;
        }
        self.main_batches_max = self.main_batches_max.max(render.main_opaque_batches);
        self.shadow_batches_max = self.shadow_batches_max.max(render.shadow_batches);
        self.end_render = Some(render.clone());
    }

    pub(super) fn finalize_stage_phase(
        &self,
        stage: BenchStage,
        phase: SamplePhase,
        route: Option<MovingRouteMetrics>,
        ctx: &PhaseFinalizeCtx<'_>,
    ) -> PhaseMetrics {
        self.finalize_matching(|s| s.stage == stage && s.phase == phase, route, ctx)
    }

    pub(super) fn finalize_matching(
        &self,
        matches_sample: impl Fn(&RawFrameSample) -> bool,
        route: Option<MovingRouteMetrics>,
        ctx: &PhaseFinalizeCtx<'_>,
    ) -> PhaseMetrics {
        let dts: Vec<f64> = ctx
            .raw_samples
            .iter()
            .filter(|s| matches_sample(s))
            .map(|s| s.dt_ms)
            .collect();
        let frames = dts.len();
        let frame_time_ms = summarize(&dts);
        let wall_ms = if self.accum_wall_ms > 0.0 {
            self.accum_wall_ms
        } else {
            dts.iter().sum()
        };
        let avg_fps = if frames > 0 && wall_ms > 0.0 {
            Some(frames as f64 / (wall_ms / 1000.0))
        } else {
            None
        };
        let (over_budget_frames, longest_over_budget_streak) =
            count_over_budget(&dts, OVER_BUDGET_THRESHOLD_MS);

        let spikes = ctx
            .diag
            .map(|d| d.spikes_in_seq_range(self.start_seq, self.end_seq));
        let severe_long_frames = ctx
            .raw_samples
            .iter()
            .filter(|s| matches_sample(s) && s.dt_ms >= SEVERE_FRAME_THRESHOLD_MS)
            .map(|s| {
                let matched = spikes
                    .as_ref()
                    .and_then(|list| list.iter().find(|ev| ev.frame_index == s.frame_seq));
                let cur_render = s.render_timing;
                let prev_render = s.prev_render_timing;
                // Last(RecordFrameEnd) 至上一帧 RenderApp(PostCleanup) 的重叠窗（非可加窗口，可与 bench_last 重叠并包含在 pre_extract 内）。
                let prev_render_overlap_ms = prev_render.and_then(|pr| {
                    (s.main_end_ns > 0 && pr.render_end_ns > 0).then(|| {
                        pr.render_end_ns.saturating_sub(s.main_end_ns) as f32 / 1_000_000.0
                    })
                });
                SevereFrame {
                    frame_seq: s.frame_seq,
                    timestamp_ns: s.timestamp_ns,
                    frame_ms: s.dt_ms,
                    diag_first_interval_ms: s.diag_first_interval_ms,
                    diag_spike_seq: matched.map(|ev| ev.frame_index),
                    main_cpu_ms: matched.map(|ev| ev.main_cpu_ms).or(s.diag_main_cpu_ms),
                    render_cpu_ms: matched
                        .and_then(|ev| ev.render_cpu_ms)
                        .or_else(|| cur_render.map(|r| r.render_cpu_ns as f32 / 1_000_000.0)),
                    gpu_pass_ms: matched
                        .and_then(|ev| ev.gpu_pass_ms)
                        .or_else(|| s.gpu_timing.and_then(|g| g.gpu_pass_ms)),
                    main_update_ms: s.diag_main_update_ms,
                    main_post_update_ms: s.diag_main_post_update_ms,
                    prev_render_cpu_ms: prev_render.map(|r| r.render_cpu_ns as f32 / 1_000_000.0),
                    prev_render_overlap_ms,
                    mesh_alloc_ms: cur_render.map(|r| r.mesh_alloc_ns as f32 / 1_000_000.0),
                    swapchain_acquire_ms: cur_render
                        .map(|r| r.swapchain_acquire_ns as f32 / 1_000_000.0),
                    graph_submit_ms: cur_render.map(|r| r.graph_submit_ns as f32 / 1_000_000.0),
                    post_graph_tail_ms: cur_render
                        .map(|r| r.post_graph_tail_ns as f32 / 1_000_000.0),
                    displaced_keys: cur_render.map(|r| r.displaced_keys),
                    stream_poll_ms: Some(s.sync_profile.stream_poll_ms),
                    pack_install_ms: Some(s.sync_profile.pack_install_ms),
                }
            })
            .collect();

        #[cfg(any(feature = "gpu-timing", test))]
        let gpu_pass_ms = self
            .gpu_batches
            .finalize(ctx.gpu_timing_enabled, ctx.timestamp_query_supported);
        #[cfg(not(any(feature = "gpu-timing", test)))]
        let gpu_pass_ms = {
            let _ = (ctx.gpu_timing_enabled, ctx.timestamp_query_supported);
            PhaseGpuPassMetrics::unavailable("gpu_timing_feature_disabled")
        };

        PhaseMetrics {
            frames,
            wall_ms,
            tail_partial_ms: self.tail_partial_ms,
            start_seq: self.start_seq,
            end_seq: self.end_seq,
            start_clock_ns: self.start_ns,
            end_clock_ns: self.end_ns,
            chunks_installed: self.accum_installed,
            chunks_unloaded: self.accum_unloaded,
            avg_fps,
            over_budget_frames,
            longest_over_budget_streak,
            main_opaque_batches_latest: self.end_render.as_ref().map(|r| r.main_opaque_batches),
            main_opaque_batches_max: self.main_batches_max,
            shadow_batches_latest: self.end_render.as_ref().map(|r| r.shadow_batches),
            shadow_batches_max: self.shadow_batches_max,
            frame_time_ms,
            gpu_pass_ms,
            route,
            severe_long_frames,
            end_pipeline: self.end_pipeline.clone(),
        }
    }
}

#[derive(Default)]
pub(super) struct DeliveryProbeTracker {
    pub(super) move_start_lru_restores: u64,
    pub(super) gpu_lru_restores_during_move: u64,
    pub(super) outbound_end: Option<DeliveryLegSnapshot>,
    pub(super) return_end: Option<DeliveryLegSnapshot>,
    pub(super) move_end: Option<DeliveryLegSnapshot>,
    pub(super) catch_up_end: Option<DeliveryLegSnapshot>,
    pub(super) catch_up_anchor_pos_m: Option<[f32; 3]>,
    pub(super) catch_up_start_ns: Option<u64>,
    pub(super) coverage_recovery_ms: Option<f64>,
    pub(super) global_settle_ms: Option<f64>,
    pub(super) catch_up_settled_ticks: usize,
    pub(super) root_boundary_z_m: f32,
    pub(super) jitter_phase_m: f64,
    pub(super) jitter_last_side: i8,
    pub(super) jitter_crossings: usize,
    pub(super) jitter_max_excursion_m: f32,
}

#[derive(Default)]
pub(super) struct MovingTracker {
    pub(super) current_lap: usize,
    pub(super) laps_completed: usize,
    pub(super) lap_distance_m: f32,
    pub(super) total_distance_m: f32,
    pub(super) last_lap_overshoot_m: f32,
    pub(super) total_overshoot_m: f32,
    pub(super) start_pose: Option<[f64; 3]>,
    pub(super) gpu_geom_max_bytes: usize,
    pub(super) cpu_cache_max_bytes: usize,
    pub(super) superseded_max: usize,
    pub(super) pending_despawn_max: usize,
}

#[derive(Debug, Clone)]
struct ExploreSegmentAccum {
    index: usize,
    start_distance_m: f32,
    end_distance_m: f32,
    frame_dts_ms: Vec<f64>,
    main_cpu_ms: Vec<f64>,
    wall_ms: f64,
    severe_frames: usize,
    voxel_bytes_end: usize,
    voxel_bytes_peak: usize,
    chunk_count_end: usize,
    chunk_count_peak: usize,
    gpu_resident_bytes_end: usize,
    gpu_resident_bytes_peak: usize,
    cpu_mesh_cache_bytes_end: usize,
    cpu_mesh_cache_bytes_peak: usize,
}

#[derive(Debug, Clone, Default)]
pub(super) struct ExploreSegmentTracker {
    segment_distance_m: f32,
    segments: Vec<ExploreSegmentAccum>,
}

impl ExploreSegmentTracker {
    pub(super) fn new(target_distance_m: f32, segment_distance_m: f32) -> Self {
        let count = if target_distance_m > 0.0 && segment_distance_m > 0.0 {
            ((target_distance_m / segment_distance_m).round() as usize).max(1)
        } else {
            EXPLORE_SEGMENT_COUNT
        };
        let mut segments = Vec::with_capacity(count);
        for i in 0..count {
            let start_distance_m = i as f32 * segment_distance_m;
            let end_distance_m = if i + 1 == count {
                target_distance_m
            } else {
                (i + 1) as f32 * segment_distance_m
            };
            segments.push(ExploreSegmentAccum {
                index: i,
                start_distance_m,
                end_distance_m,
                frame_dts_ms: Vec::new(),
                main_cpu_ms: Vec::new(),
                wall_ms: 0.0,
                severe_frames: 0,
                voxel_bytes_end: 0,
                voxel_bytes_peak: 0,
                chunk_count_end: 0,
                chunk_count_peak: 0,
                gpu_resident_bytes_end: 0,
                gpu_resident_bytes_peak: 0,
                cpu_mesh_cache_bytes_end: 0,
                cpu_mesh_cache_bytes_peak: 0,
            });
        }
        Self {
            segment_distance_m,
            segments,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "记录单帧开荒距离分段性能与内存驻留观测快照"
    )]
    pub(super) fn record_frame(
        &mut self,
        distance_before_step_m: f32,
        dt_ms: f64,
        main_cpu_ms: Option<f64>,
        voxel_bytes: usize,
        chunk_count: usize,
        gpu_resident_bytes: usize,
        cpu_mesh_cache_bytes: usize,
    ) {
        if self.segments.is_empty()
            || !self.segment_distance_m.is_finite()
            || self.segment_distance_m <= 0.0
        {
            return;
        }
        let clamped_dist = if distance_before_step_m.is_finite() {
            distance_before_step_m.max(0.0)
        } else {
            0.0
        };
        let idx = ((clamped_dist / self.segment_distance_m).floor() as usize)
            .min(self.segments.len() - 1);
        let seg = &mut self.segments[idx];
        if dt_ms.is_finite() && dt_ms >= 0.0 {
            seg.frame_dts_ms.push(dt_ms);
            seg.wall_ms += dt_ms;
            if dt_ms >= SEVERE_FRAME_THRESHOLD_MS {
                seg.severe_frames += 1;
            }
        }
        if let Some(cpu) = main_cpu_ms
            && cpu.is_finite()
            && cpu >= 0.0
        {
            seg.main_cpu_ms.push(cpu);
        }
        seg.voxel_bytes_end = voxel_bytes;
        seg.voxel_bytes_peak = seg.voxel_bytes_peak.max(voxel_bytes);
        seg.chunk_count_end = chunk_count;
        seg.chunk_count_peak = seg.chunk_count_peak.max(chunk_count);
        seg.gpu_resident_bytes_end = gpu_resident_bytes;
        seg.gpu_resident_bytes_peak = seg.gpu_resident_bytes_peak.max(gpu_resident_bytes);
        seg.cpu_mesh_cache_bytes_end = cpu_mesh_cache_bytes;
        seg.cpu_mesh_cache_bytes_peak = seg.cpu_mesh_cache_bytes_peak.max(cpu_mesh_cache_bytes);
    }

    pub(super) fn finalize(&self) -> (Vec<ExploreSegmentMetrics>, ExploreDecaySummary) {
        let segment_distance_m = if self.segment_distance_m > 0.0 {
            self.segment_distance_m
        } else {
            EXPLORE_SEGMENT_DISTANCE_M
        };
        let metrics: Vec<ExploreSegmentMetrics> = self
            .segments
            .iter()
            .map(|seg| {
                let frame_sum = summarize(&seg.frame_dts_ms);
                let cpu_sum = summarize(&seg.main_cpu_ms);
                ExploreSegmentMetrics {
                    index: seg.index,
                    start_distance_m: seg.start_distance_m,
                    end_distance_m: seg.end_distance_m,
                    midpoint_distance_m: 0.5
                        * (f64::from(seg.start_distance_m) + f64::from(seg.end_distance_m)),
                    frames: seg.frame_dts_ms.len(),
                    wall_ms: seg.wall_ms,
                    severe_frames: seg.severe_frames,
                    frame_ms_mean: frame_sum.as_ref().map(|s| s.mean_ms),
                    frame_ms_p50: frame_sum.as_ref().map(|s| s.p50_ms),
                    frame_ms_p95: frame_sum.as_ref().map(|s| s.p95_ms),
                    frame_ms_p99: frame_sum.as_ref().map(|s| s.p99_ms),
                    frame_ms_max: frame_sum.as_ref().map(|s| s.max_ms),
                    main_cpu_samples: seg.main_cpu_ms.len(),
                    main_cpu_ms_mean: cpu_sum.as_ref().map(|s| s.mean_ms),
                    main_cpu_ms_p50: cpu_sum.as_ref().map(|s| s.p50_ms),
                    main_cpu_ms_p99: cpu_sum.as_ref().map(|s| s.p99_ms),
                    voxel_bytes_end: seg.voxel_bytes_end,
                    voxel_bytes_peak: seg.voxel_bytes_peak,
                    chunk_count_end: seg.chunk_count_end,
                    chunk_count_peak: seg.chunk_count_peak,
                    gpu_resident_bytes_end: seg.gpu_resident_bytes_end,
                    gpu_resident_bytes_peak: seg.gpu_resident_bytes_peak,
                    cpu_mesh_cache_bytes_end: seg.cpu_mesh_cache_bytes_end,
                    cpu_mesh_cache_bytes_peak: seg.cpu_mesh_cache_bytes_peak,
                }
            })
            .collect();
        let target_segments = if metrics.is_empty() {
            EXPLORE_SEGMENT_COUNT
        } else {
            metrics.len()
        };
        let decay = summarize_explore_decay(&metrics, target_segments, segment_distance_m);
        (metrics, decay)
    }
}

#[derive(Default)]
pub(super) struct EnvAuditTracker {
    pub(super) focus_observed_frames: usize,
    pub(super) focus_lost_frames: usize,
    pub(super) resolution_observed_frames: usize,
    pub(super) resolution_mismatch_frames: usize,
    pub(super) first_resolution_mismatch: Option<String>,
    pub(super) fps_cap_observed_frames: usize,
    pub(super) vsync_cap_observed_frames: usize,
    pub(super) present_mode_unconfirmed_frames: usize,
    pub(super) first_frame_cap_observed: Option<String>,
}

fn count_over_budget(samples: &[f64], threshold_ms: f64) -> (usize, usize) {
    let mut count = 0_usize;
    let mut streak = 0_usize;
    let mut longest = 0_usize;
    for &ms in samples {
        if ms > threshold_ms {
            count += 1;
            streak += 1;
            longest = longest.max(streak);
        } else {
            streak = 0;
        }
    }
    (count, longest)
}

pub(crate) fn summarize(samples: &[f64]) -> Option<FrameSummary> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let len = sorted.len();
    let pct = |p: usize| sorted[(len * p).div_ceil(100).saturating_sub(1)];
    let mean_ms = sorted.iter().sum::<f64>() / len as f64;
    let p50_ms = pct(50);
    Some(FrameSummary {
        samples: len,
        mean_ms,
        p50_ms,
        p95_ms: pct(95),
        p99_ms: pct(99),
        max_ms: sorted[len - 1],
        fps_p50: if p50_ms > 0.0 { 1000.0 / p50_ms } else { 0.0 },
        fps_mean: if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
    })
}

/// 普通最小二乘（OLS）线性回归斜率；样本点少于 2、横坐标零方差或存在非有限值时返回 `None`。
pub(crate) fn ols_slope(points: &[(f64, f64)]) -> Option<f64> {
    if points.len() < 2 {
        return None;
    }
    if points
        .iter()
        .any(|&(x, y)| !x.is_finite() || !y.is_finite())
    {
        return None;
    }
    let n = points.len() as f64;
    let mean_x = points.iter().map(|&(x, _)| x).sum::<f64>() / n;
    let mean_y = points.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let mut numer = 0.0_f64;
    let mut denom = 0.0_f64;
    for &(x, y) in points {
        let dx = x - mean_x;
        let dy = y - mean_y;
        numer += dx * dy;
        denom += dx * dx;
    }
    if !denom.is_finite() || denom <= 1e-12 {
        return None;
    }
    let slope = numer / denom;
    slope.is_finite().then_some(slope)
}

#[inline]
fn bytes_delta_i64(end_bytes: usize, start_bytes: usize) -> i64 {
    let diff = end_bytes as i128 - start_bytes as i128;
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

#[inline]
fn safe_bytes_ratio(num: usize, denom: usize) -> Option<f64> {
    if denom == 0 {
        return None;
    }
    let ratio = num as f64 / denom as f64;
    ratio.is_finite().then_some(ratio)
}

pub(crate) fn summarize_explore_decay(
    segments: &[ExploreSegmentMetrics],
    target_segments: usize,
    segment_distance_m: f32,
) -> ExploreDecaySummary {
    const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

    let populated: Vec<&ExploreSegmentMetrics> = segments.iter().filter(|s| s.frames > 0).collect();
    let populated_segments = populated.len();

    let frame_p99_km_pts: Vec<(f64, f64)> = populated
        .iter()
        .filter_map(|s| {
            s.frame_ms_p99
                .filter(|v| v.is_finite())
                .map(|v| (s.midpoint_distance_m / 1000.0, v))
        })
        .collect();
    let frame_p99_seg_pts: Vec<(f64, f64)> = populated
        .iter()
        .filter_map(|s| {
            s.frame_ms_p99
                .filter(|v| v.is_finite())
                .map(|v| (s.index as f64, v))
        })
        .collect();
    let frame_p99_first_to_last_delta_ms = if frame_p99_km_pts.len() >= 2 {
        let delta = frame_p99_km_pts.last().unwrap().1 - frame_p99_km_pts[0].1;
        delta.is_finite().then_some(delta)
    } else {
        None
    };

    let cpu_p99_km_pts: Vec<(f64, f64)> = populated
        .iter()
        .filter_map(|s| {
            s.main_cpu_ms_p99
                .filter(|v| v.is_finite())
                .map(|v| (s.midpoint_distance_m / 1000.0, v))
        })
        .collect();
    let cpu_p99_seg_pts: Vec<(f64, f64)> = populated
        .iter()
        .filter_map(|s| {
            s.main_cpu_ms_p99
                .filter(|v| v.is_finite())
                .map(|v| (s.index as f64, v))
        })
        .collect();
    let main_cpu_p99_first_to_last_delta_ms = if cpu_p99_km_pts.len() >= 2 {
        let delta = cpu_p99_km_pts.last().unwrap().1 - cpu_p99_km_pts[0].1;
        delta.is_finite().then_some(delta)
    } else {
        None
    };

    let voxel_bytes_peak = populated
        .iter()
        .map(|s| s.voxel_bytes_peak)
        .max()
        .unwrap_or(0);
    let gpu_resident_bytes_peak = populated
        .iter()
        .map(|s| s.gpu_resident_bytes_peak)
        .max()
        .unwrap_or(0);
    let cpu_mesh_cache_bytes_peak = populated
        .iter()
        .map(|s| s.cpu_mesh_cache_bytes_peak)
        .max()
        .unwrap_or(0);

    let mut summary = ExploreDecaySummary {
        target_segments,
        populated_segments,
        segment_distance_m,
        frame_p99_slope_ms_per_km: ols_slope(&frame_p99_km_pts),
        frame_p99_slope_ms_per_segment: ols_slope(&frame_p99_seg_pts),
        frame_p99_first_to_last_delta_ms,
        main_cpu_p99_slope_ms_per_km: ols_slope(&cpu_p99_km_pts),
        main_cpu_p99_slope_ms_per_segment: ols_slope(&cpu_p99_seg_pts),
        main_cpu_p99_first_to_last_delta_ms,
        voxel_bytes_peak,
        gpu_resident_bytes_peak,
        cpu_mesh_cache_bytes_peak,
        ..ExploreDecaySummary::default()
    };

    if let (Some(first), Some(last)) = (populated.first(), populated.last()) {
        let has_pair = populated.len() >= 2;
        let mid = populated[(populated.len() - 1) / 2];

        let voxel_pts: Vec<(f64, f64)> = populated
            .iter()
            .map(|s| {
                (
                    s.midpoint_distance_m / 1000.0,
                    s.voxel_bytes_end as f64 / BYTES_PER_MIB,
                )
            })
            .collect();
        let gpu_pts: Vec<(f64, f64)> = populated
            .iter()
            .map(|s| {
                (
                    s.midpoint_distance_m / 1000.0,
                    s.gpu_resident_bytes_end as f64 / BYTES_PER_MIB,
                )
            })
            .collect();

        summary.voxel_bytes_first_end = Some(first.voxel_bytes_end);
        summary.voxel_bytes_last_end = Some(last.voxel_bytes_end);
        summary.voxel_bytes_first_to_last_delta =
            has_pair.then(|| bytes_delta_i64(last.voxel_bytes_end, first.voxel_bytes_end));
        summary.voxel_bytes_second_half_delta =
            has_pair.then(|| bytes_delta_i64(last.voxel_bytes_end, mid.voxel_bytes_end));
        summary.voxel_bytes_last_to_first_ratio = has_pair
            .then(|| safe_bytes_ratio(last.voxel_bytes_end, first.voxel_bytes_end))
            .flatten();
        summary.voxel_bytes_peak_to_first_ratio =
            safe_bytes_ratio(voxel_bytes_peak, first.voxel_bytes_end);
        summary.voxel_mib_slope_per_km = ols_slope(&voxel_pts);

        summary.gpu_resident_bytes_first_end = Some(first.gpu_resident_bytes_end);
        summary.gpu_resident_bytes_last_end = Some(last.gpu_resident_bytes_end);
        summary.gpu_resident_bytes_first_to_last_delta = has_pair
            .then(|| bytes_delta_i64(last.gpu_resident_bytes_end, first.gpu_resident_bytes_end));
        summary.gpu_resident_bytes_second_half_delta = has_pair
            .then(|| bytes_delta_i64(last.gpu_resident_bytes_end, mid.gpu_resident_bytes_end));
        summary.gpu_resident_bytes_last_to_first_ratio = has_pair
            .then(|| safe_bytes_ratio(last.gpu_resident_bytes_end, first.gpu_resident_bytes_end))
            .flatten();
        summary.gpu_resident_bytes_peak_to_first_ratio =
            safe_bytes_ratio(gpu_resident_bytes_peak, first.gpu_resident_bytes_end);
        summary.gpu_resident_mib_slope_per_km = ols_slope(&gpu_pts);

        summary.cpu_mesh_cache_bytes_first_end = Some(first.cpu_mesh_cache_bytes_end);
        summary.cpu_mesh_cache_bytes_last_end = Some(last.cpu_mesh_cache_bytes_end);
        summary.cpu_mesh_cache_bytes_second_half_delta = has_pair
            .then(|| bytes_delta_i64(last.cpu_mesh_cache_bytes_end, mid.cpu_mesh_cache_bytes_end));
    }

    summary
}
