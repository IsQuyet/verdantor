use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[cfg(any(feature = "gpu-timing", test))]
use bevy::diagnostic::DiagnosticsStore;
use bevy::prelude::*;
use bevy_framepace::FramepaceSettings;
use world::ContentRegistry;

use renderer::camera::{CameraState, RenderScalePresenter};
use renderer::config::scaled_3d_size;
use renderer::telemetry::MainCpuFrameTimer;
#[cfg(any(feature = "gpu-timing", test))]
use renderer::telemetry::{
    collect_fresh_gpu_pass_batch, collect_fresh_gpu_pass_samples, latest_gpu_batch_time,
};
use renderer::world_sync::{
    RENDER_CPU_RING_CAP, RenderCpuSample, RenderSnapshot, SharedRenderTelemetry, WorldSyncState,
};

const BENCH_SPIKE_WARMUP_FRAMES: u64 = 60;
const BENCH_SPIKE_THRESHOLD_MS: f32 = 20.0;
const BENCH_SPIKE_HISTORY_LEN: usize = 16;

use super::config::{BenchConfig, BenchOutcome, BenchStage};
use super::edit_persist::{EditExecState, PersistExecState};
use super::render_bridge::{
    ResolvedPresentMode, effective_vsync_state, format_framepace_limiter_effective,
    framepace_limiter_is_capped,
};
#[cfg(any(feature = "gpu-timing", test))]
use super::report_model::FrameGpuTiming;
use super::report_model::{BenchPhase, ColdLoadReport, RawFrameSample, SamplePhase, StagesReport};
#[cfg(any(feature = "gpu-timing", test))]
use super::stats::encode_bench_gpu_phase_tag;
use super::stats::{
    DeliveryProbeTracker, EnvAuditTracker, ExploreSegmentTracker, MovingTracker, PhaseAccum,
    render_snapshot_matches_exact_frame,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BenchSpikeFrameState {
    active: bool,
    focused: bool,
    world_epoch: u64,
}

#[derive(Resource)]
pub(super) struct BenchRunner {
    pub(super) config: BenchConfig,
    pub(super) content: Arc<ContentRegistry>,
    pub(super) stage_index: usize,
    pub(super) stages_completed: Vec<BenchStage>,
    pub(super) phase: BenchPhase,
    pub(super) started_ns: u64,
    pub(super) frame_begin_ns: u64,
    pub(super) stage_cold_start_ns: u64,
    pub(super) stage_cold_ticks: usize,
    pub(super) stage_world_reset: bool,
    pub(super) stage_cold_load_kind: &'static str,
    pub(super) needs_initial_persist_init: bool,
    pub(super) world_dirty: bool,
    pub(super) world_resets_performed: usize,
    pub(super) phase_last_sample_ns: Option<u64>,
    pub(super) tick_seq: u64,
    pub(super) current_frame_seq: u64,
    pub(super) stage_min_render_frame_seq: u64,
    pub(super) current_diag_seq: u64,
    pub(super) diag_seq_source: &'static str,
    pub(super) settled_ticks: usize,
    pub(super) warmup_closed_this_frame: bool,
    pub(super) steady_closed_this_frame: bool,
    pub(super) moving_closed_this_frame: bool,
    pub(super) outbound_closed_this_frame: bool,
    pub(super) return_closed_this_frame: bool,
    pub(super) catch_up_closed_this_frame: bool,
    pub(super) stage_ready_to_advance: bool,
    pub(super) stage_failed_this_frame: bool,
    pub(super) dest_target_render_seq: u64,
    pub(super) dest_wait_started_ns: Option<u64>,
    pub(super) dest_acked_opaque_batches: Option<usize>,
    pub(super) render_ack_timeout_detail: Option<String>,
    pub(super) dest_settled_moves: usize,
    pub(super) current_stage_cold_load: Option<ColdLoadReport>,
    pub(super) warmup_accum: PhaseAccum,
    pub(super) steady_accum: PhaseAccum,
    pub(super) moving_accum: PhaseAccum,
    pub(super) outbound_accum: PhaseAccum,
    pub(super) return_accum: PhaseAccum,
    pub(super) catch_up_accum: PhaseAccum,
    pub(super) mv: MovingTracker,
    pub(super) outbound_mv: MovingTracker,
    pub(super) return_mv: MovingTracker,
    pub(super) explore_tracker: ExploreSegmentTracker,
    pub(super) probe: DeliveryProbeTracker,
    pub(super) edit_exec: EditExecState,
    pub(super) persist_exec: PersistExecState,
    pub(super) stages_report: StagesReport,
    pub(super) audit: EnvAuditTracker,
    pub(super) last_render: Option<RenderSnapshot>,
    pub(super) raw_samples: Vec<RawFrameSample>,
    pub(super) last_step_benchmark_ms: f32,
    pub(super) recent_render_by_seq: VecDeque<RenderCpuSample>,
    pub(super) max_render_acked_seq: u64,
    pub(super) prev_spike_state: Option<BenchSpikeFrameState>,
    pub(super) spike_active_frames: u64,
    pub(super) last_spike_seq: u64,
    pub(super) spike_seqs: [u64; BENCH_SPIKE_HISTORY_LEN],
    pub(super) spike_cursor: usize,
    pub(super) finalized: bool,
    pub(super) outcome_sink: Arc<Mutex<Option<BenchOutcome>>>,
    #[cfg(any(feature = "gpu-timing", test))]
    pub(super) last_gpu_batch_time: Option<Instant>,
    #[cfg(any(feature = "gpu-timing", test))]
    pub(super) last_gpu_sample_batch_time: Option<Instant>,
    #[cfg(test)]
    pub(super) test_clock_ns: Option<u64>,
    #[cfg(test)]
    pub(super) test_assume_settled: bool,
    #[cfg(test)]
    pub(super) test_require_render_ack: bool,
    #[cfg(test)]
    pub(super) test_gpu_timing_enabled: Option<bool>,
    #[cfg(test)]
    pub(super) test_fail_persist_dir: bool,
}

impl BenchRunner {
    pub(super) fn new(
        config: BenchConfig,
        content: Arc<ContentRegistry>,
        outcome_sink: Arc<Mutex<Option<BenchOutcome>>>,
    ) -> Self {
        let starts_with_persist = config.stages.first() == Some(&BenchStage::Persist);
        Self {
            config,
            content,
            stage_index: 0,
            stages_completed: Vec::new(),
            phase: BenchPhase::ColdLoad,
            started_ns: 0,
            frame_begin_ns: 0,
            stage_cold_start_ns: 0,
            stage_cold_ticks: 0,
            stage_world_reset: starts_with_persist,
            stage_cold_load_kind: if starts_with_persist {
                "in_process_engine_reset_cold_load"
            } else {
                "process_initial_cold_load"
            },
            needs_initial_persist_init: starts_with_persist,
            world_dirty: false,
            world_resets_performed: 0,
            phase_last_sample_ns: None,
            tick_seq: 0,
            current_frame_seq: 0,
            stage_min_render_frame_seq: 0,
            current_diag_seq: 0,
            diag_seq_source: "bench_tick_fallback (tick-1)",
            settled_ticks: 0,
            warmup_closed_this_frame: false,
            steady_closed_this_frame: false,
            moving_closed_this_frame: false,
            outbound_closed_this_frame: false,
            return_closed_this_frame: false,
            catch_up_closed_this_frame: false,
            stage_ready_to_advance: false,
            stage_failed_this_frame: false,
            dest_target_render_seq: 0,
            dest_wait_started_ns: None,
            dest_acked_opaque_batches: None,
            render_ack_timeout_detail: None,
            dest_settled_moves: 0,
            current_stage_cold_load: None,
            warmup_accum: PhaseAccum::default(),
            steady_accum: PhaseAccum::default(),
            moving_accum: PhaseAccum::default(),
            outbound_accum: PhaseAccum::default(),
            return_accum: PhaseAccum::default(),
            catch_up_accum: PhaseAccum::default(),
            mv: MovingTracker::default(),
            outbound_mv: MovingTracker::default(),
            return_mv: MovingTracker::default(),
            explore_tracker: ExploreSegmentTracker::default(),
            probe: DeliveryProbeTracker::default(),
            edit_exec: EditExecState::default(),
            persist_exec: PersistExecState::default(),
            stages_report: StagesReport::default(),
            audit: EnvAuditTracker::default(),
            last_render: None,
            raw_samples: Vec::with_capacity(2048),
            last_step_benchmark_ms: 0.0,
            recent_render_by_seq: VecDeque::with_capacity(64),
            max_render_acked_seq: 0,
            prev_spike_state: None,
            spike_active_frames: 0,
            last_spike_seq: 0,
            spike_seqs: [0; BENCH_SPIKE_HISTORY_LEN],
            spike_cursor: 0,
            finalized: false,
            outcome_sink,
            #[cfg(any(feature = "gpu-timing", test))]
            last_gpu_batch_time: None,
            #[cfg(any(feature = "gpu-timing", test))]
            last_gpu_sample_batch_time: None,
            #[cfg(test)]
            test_clock_ns: None,
            #[cfg(test)]
            test_assume_settled: false,
            #[cfg(test)]
            test_require_render_ack: false,
            #[cfg(test)]
            test_gpu_timing_enabled: None,
            #[cfg(test)]
            test_fail_persist_dir: false,
        }
    }

    #[inline]
    pub(super) fn current_stage(&self) -> Option<BenchStage> {
        self.config.stages.get(self.stage_index).copied()
    }

    pub(super) fn reset_per_stage_trackers(&mut self) {
        self.stage_world_reset = false;
        self.stage_cold_load_kind = "uninitialized";
        self.phase_last_sample_ns = None;
        self.settled_ticks = 0;
        self.stage_cold_ticks = 0;
        self.warmup_closed_this_frame = false;
        self.steady_closed_this_frame = false;
        self.moving_closed_this_frame = false;
        self.outbound_closed_this_frame = false;
        self.return_closed_this_frame = false;
        self.catch_up_closed_this_frame = false;
        self.stage_ready_to_advance = false;
        self.stage_failed_this_frame = false;
        self.dest_target_render_seq = 0;
        self.dest_wait_started_ns = None;
        self.dest_acked_opaque_batches = None;
        self.dest_settled_moves = 0;
        self.current_stage_cold_load = None;
        self.warmup_accum = PhaseAccum::default();
        self.steady_accum = PhaseAccum::default();
        self.moving_accum = PhaseAccum::default();
        self.outbound_accum = PhaseAccum::default();
        self.return_accum = PhaseAccum::default();
        self.catch_up_accum = PhaseAccum::default();
        self.mv = MovingTracker::default();
        self.outbound_mv = MovingTracker::default();
        self.return_mv = MovingTracker::default();
        self.explore_tracker = ExploreSegmentTracker::default();
        self.probe = DeliveryProbeTracker::default();
        self.edit_exec = EditExecState::default();
        self.persist_exec = PersistExecState::default();
    }

    #[inline]
    pub(super) fn is_gpu_timing_enabled(&self) -> bool {
        #[cfg(test)]
        if let Some(enabled) = self.test_gpu_timing_enabled {
            return enabled;
        }
        cfg!(feature = "gpu-timing")
    }

    #[cfg(any(feature = "gpu-timing", test))]
    #[inline]
    pub(super) fn active_gpu_phase_tag(&self) -> u32 {
        let Some(stage) = self.current_stage() else {
            return 0;
        };
        match self.phase {
            BenchPhase::WarmupMeasure => encode_bench_gpu_phase_tag(stage, SamplePhase::Warmup, 0),
            BenchPhase::StableMeasure => encode_bench_gpu_phase_tag(stage, SamplePhase::Steady, 0),
            BenchPhase::MovingMeasure => {
                let lap = self.mv.current_lap.max(1);
                encode_bench_gpu_phase_tag(stage, SamplePhase::Moving, lap)
            }
            BenchPhase::OutboundMeasure => {
                encode_bench_gpu_phase_tag(stage, SamplePhase::Outbound, 1)
            }
            BenchPhase::ReturnMeasure => encode_bench_gpu_phase_tag(stage, SamplePhase::Return, 1),
            BenchPhase::CatchUpMeasure => {
                encode_bench_gpu_phase_tag(stage, SamplePhase::CatchUp, 0)
            }
            _ => 0,
        }
    }

    #[cfg(any(feature = "gpu-timing", test))]
    pub(super) fn flush_gpu_pass_baseline(&mut self, store: Option<&DiagnosticsStore>) {
        if !self.is_gpu_timing_enabled() {
            return;
        }
        if let Some(latest) = store.and_then(latest_gpu_batch_time) {
            self.last_gpu_batch_time = Some(match self.last_gpu_batch_time {
                Some(prev) => prev.max(latest),
                None => latest,
            });
        }
    }

    #[cfg(any(feature = "gpu-timing", test))]
    pub(super) fn collect_gpu_pass_for_phase(
        &mut self,
        stage: BenchStage,
        phase: SamplePhase,
        store: Option<&DiagnosticsStore>,
    ) {
        if !self.is_gpu_timing_enabled() {
            return;
        }
        let Some(store) = store else {
            return;
        };
        let lap = match phase {
            SamplePhase::Moving => self.mv.current_lap.max(1),
            SamplePhase::Outbound | SamplePhase::Return => 1,
            SamplePhase::Warmup | SamplePhase::Steady | SamplePhase::CatchUp => 0,
        };
        let expected_tag = encode_bench_gpu_phase_tag(stage, phase, lap);
        if let Some(batch) = collect_fresh_gpu_pass_batch(store, &mut self.last_gpu_batch_time) {
            match phase {
                SamplePhase::Warmup => self
                    .warmup_accum
                    .gpu_batches
                    .record_batch(batch, expected_tag),
                SamplePhase::Steady => self
                    .steady_accum
                    .gpu_batches
                    .record_batch(batch, expected_tag),
                SamplePhase::Moving => self
                    .moving_accum
                    .gpu_batches
                    .record_batch(batch, expected_tag),
                SamplePhase::Outbound => {
                    self.moving_accum
                        .gpu_batches
                        .record_batch(batch.clone(), expected_tag);
                    self.outbound_accum
                        .gpu_batches
                        .record_batch(batch, expected_tag);
                }
                SamplePhase::Return => {
                    self.moving_accum
                        .gpu_batches
                        .record_batch(batch.clone(), expected_tag);
                    self.return_accum
                        .gpu_batches
                        .record_batch(batch, expected_tag);
                }
                SamplePhase::CatchUp => self
                    .catch_up_accum
                    .gpu_batches
                    .record_batch(batch, expected_tag),
            }
        }
    }

    pub(super) fn record_resolution_check(
        &mut self,
        window: Option<&Window>,
        render_scale: Option<&RenderScalePresenter>,
    ) {
        let Some(w) = window else {
            return;
        };
        self.audit.resolution_observed_frames += 1;
        let actual = [w.physical_width(), w.physical_height()];
        let expected_internal = scaled_3d_size((actual[0], actual[1]), self.config.render_scale);
        let actual_internal = render_scale.map_or(expected_internal, |p| {
            p.effective_internal_3d_size((actual[0], actual[1]))
        });
        let win_mismatch = actual == [0, 0]
            || self
                .config
                .expected_resolution
                .is_some_and(|(ew, eh)| actual != [ew, eh]);
        if win_mismatch || actual_internal != expected_internal {
            self.audit.resolution_mismatch_frames += 1;
            if self.audit.first_resolution_mismatch.is_none() {
                self.audit.first_resolution_mismatch = Some(format!(
                    "stage={:?} phase={:?} diag_seq={} window={}x{} expected={:?} internal_3d={}x{} expected_internal={}x{}",
                    self.current_stage(),
                    self.phase,
                    self.current_diag_seq,
                    actual[0],
                    actual[1],
                    self.config.expected_resolution,
                    actual_internal.0,
                    actual_internal.1,
                    expected_internal.0,
                    expected_internal.1
                ));
            }
        }
    }

    pub(super) fn record_frame_cap_check(
        &mut self,
        window: Option<&Window>,
        framepace: Option<&FramepaceSettings>,
        resolved_present_mode: ResolvedPresentMode,
    ) {
        let fps_capped = framepace.is_some_and(|fp| framepace_limiter_is_capped(&fp.limiter));
        let requested_mode = window.map(|w| w.present_mode);
        let vsync_state = effective_vsync_state(requested_mode, resolved_present_mode);
        let vsync_capped = vsync_state == Some(true);
        if fps_capped {
            self.audit.fps_cap_observed_frames += 1;
        }
        if vsync_capped {
            self.audit.vsync_cap_observed_frames += 1;
        } else if vsync_state.is_none() {
            self.audit.present_mode_unconfirmed_frames += 1;
        }
        if (fps_capped || vsync_capped) && self.audit.first_frame_cap_observed.is_none() {
            self.audit.first_frame_cap_observed = Some(format!(
                "stage={:?} phase={:?} diag_seq={} max_fps_effective={} present_mode={} present_mode_effective={}",
                self.current_stage(),
                self.phase,
                self.current_diag_seq,
                framepace.map_or_else(
                    || "absent".to_owned(),
                    |fp| format_framepace_limiter_effective(&fp.limiter),
                ),
                requested_mode.map_or_else(|| "absent".to_owned(), |m| format!("{m:?}")),
                resolved_present_mode.as_str(),
            ));
        }
    }

    #[inline]
    pub(super) fn is_world_settled(&self, sync: &WorldSyncState) -> bool {
        #[cfg(test)]
        if self.test_assume_settled {
            return true;
        }
        sync.is_settled()
    }

    pub(super) fn current_monotonic_ns(&self, telemetry: &SharedRenderTelemetry) -> u64 {
        #[cfg(test)]
        if let Some(ns) = self.test_clock_ns {
            return ns;
        }
        let epoch = telemetry.0.clock_epoch.get_or_init(Instant::now);
        Instant::now().saturating_duration_since(*epoch).as_nanos() as u64
    }

    pub(super) fn advance_clock_after_blocking(&mut self, blocking_elapsed_ns: u64) {
        #[cfg(test)]
        if let Some(ns) = self.test_clock_ns.as_mut() {
            *ns = ns.saturating_add(blocking_elapsed_ns);
        }
        #[cfg(not(test))]
        let _ = blocking_elapsed_ns;
    }

    pub(super) fn reset_camera_for_stage(
        &self,
        stage: BenchStage,
        cam_state: &CameraState,
        camera: &mut Transform,
    ) {
        let local_pos = cam_state.local_from_world(self.config.start_pos_for_stage(stage));
        let rot = Quat::from_euler(
            EulerRot::YXZ,
            self.config.start_yaw,
            self.config.start_pitch,
            0.0,
        );
        *camera = Transform::from_translation(local_pos).with_rotation(rot);
    }

    pub(super) fn push_sample(
        &mut self,
        stage: BenchStage,
        phase: SamplePhase,
        lap: usize,
        overshoot_m: f32,
        ctx: &MoveSampleCtx<'_>,
    ) {
        let frame_seq = self.current_diag_seq;
        let lap_distance_m = match phase {
            SamplePhase::Warmup => {
                self.warmup_accum.record_sample(frame_seq, ctx.sync);
                0.0
            }
            SamplePhase::Steady => {
                self.steady_accum.record_sample(frame_seq, ctx.sync);
                0.0
            }
            SamplePhase::Moving => {
                self.moving_accum.record_sample(frame_seq, ctx.sync);
                self.mv.lap_distance_m
            }
            SamplePhase::Outbound => {
                self.moving_accum.record_sample(frame_seq, ctx.sync);
                self.outbound_accum.record_sample(frame_seq, ctx.sync);
                self.outbound_mv.lap_distance_m
            }
            SamplePhase::Return => {
                self.moving_accum.record_sample(frame_seq, ctx.sync);
                self.return_accum.record_sample(frame_seq, ctx.sync);
                self.return_mv.lap_distance_m
            }
            SamplePhase::CatchUp => {
                self.catch_up_accum.record_sample(frame_seq, ctx.sync);
                0.0
            }
        };
        let world_epoch = ctx.sync.world_epoch();
        let exact_render_match = render_snapshot_matches_exact_frame(
            ctx.render,
            ctx.has_render_app,
            frame_seq,
            world_epoch,
        );
        let render_timing = self
            .recent_render_by_seq
            .iter()
            .rev()
            .find(|r| r.frame_seq == frame_seq && r.world_epoch.is_none_or(|e| e == world_epoch))
            .copied();
        let prev_seq = frame_seq.saturating_sub(1);
        let prev_render_timing = (prev_seq > 0)
            .then(|| {
                self.recent_render_by_seq
                    .iter()
                    .rev()
                    .find(|r| {
                        r.frame_seq == prev_seq && r.world_epoch.is_none_or(|e| e == world_epoch)
                    })
                    .copied()
            })
            .flatten();
        self.raw_samples.push(RawFrameSample {
            stage,
            phase,
            lap,
            frame_seq,
            world_epoch,
            diag_completed_seq: ctx
                .main_timer
                .and_then(MainCpuFrameTimer::last_completed_seq),
            timestamp_ns: ctx.now_ns,
            dt_ms: ctx.dt_ms,
            diag_first_interval_ms: ctx.main_timer.and_then(MainCpuFrameTimer::last_interval_ms),
            diag_main_cpu_ms: ctx.main_timer.map(MainCpuFrameTimer::last_completed_ms),
            pos_m: ctx.pos_m,
            lap_distance_m,
            total_distance_m: self.mv.total_distance_m,
            overshoot_m,
            focused: ctx.focused,
            installed_total: ctx.sync.chunks_installed_total,
            unloaded_total: ctx.sync.chunks_unloaded_total,
            visible_meshes: ctx.sync.visible_mesh_count(),
            main_batches: exact_render_match.then_some(ctx.render.main_opaque_batches),
            shadow_batches: exact_render_match.then_some(ctx.render.shadow_batches),
            diag_main_update_ms: ctx
                .main_timer
                .and_then(MainCpuFrameTimer::last_completed_update_ms),
            diag_main_post_update_ms: ctx
                .main_timer
                .and_then(MainCpuFrameTimer::last_completed_post_update_ms),
            main_end_ns: ctx
                .main_timer
                .map_or(0, MainCpuFrameTimer::last_main_end_telemetry_ns),
            first_next_ns: ctx
                .main_timer
                .map_or(0, MainCpuFrameTimer::last_first_next_telemetry_ns),
            bench_last_ms: self.last_step_benchmark_ms,
            resident_gpu_bytes_est: ctx.resident_gpu_bytes_est,
            sync_profile: ctx.sync.last_frame_profile(),
            render_timing,
            prev_render_timing,
            gpu_timing: None,
        });
    }

    pub(super) fn record_bench_spike(
        &mut self,
        main_timer: Option<&MainCpuFrameTimer>,
        focused: Option<bool>,
        world_epoch: u64,
    ) {
        let Some(timer) = main_timer else {
            return;
        };
        let cur_state = BenchSpikeFrameState {
            active: !matches!(
                self.phase,
                BenchPhase::ColdLoad | BenchPhase::MovingLapReset | BenchPhase::Done
            ),
            focused: focused == Some(true),
            world_epoch,
        };
        let Some(completed_seq) = timer.last_completed_seq() else {
            // 首帧尚未完成 Last，先捕获状态基线，不计入连续有效聚焦帧计数。
            self.prev_spike_state = Some(cur_state);
            return;
        };
        if completed_seq == self.last_spike_seq {
            return;
        }
        self.last_spike_seq = completed_seq;
        // First[N] -> First[N+1] 区间量度已完成帧 N，仅当两端均为活跃阶段、主窗口聚焦且世界纪元一致时累加。
        let aligned = self
            .prev_spike_state
            .replace(cur_state)
            .unwrap_or(cur_state);
        let is_valid_focused_interval = aligned.active
            && cur_state.active
            && aligned.focused
            && cur_state.focused
            && aligned.world_epoch == cur_state.world_epoch;
        if !is_valid_focused_interval {
            self.spike_active_frames = 0;
            return;
        }
        let Some(dt_ms) = timer.last_interval_ms() else {
            return;
        };
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return;
        }
        self.spike_active_frames = self.spike_active_frames.saturating_add(1);
        if self.spike_active_frames > BENCH_SPIKE_WARMUP_FRAMES && dt_ms >= BENCH_SPIKE_THRESHOLD_MS
        {
            self.spike_seqs[self.spike_cursor] = completed_seq;
            self.spike_cursor = (self.spike_cursor + 1) % BENCH_SPIKE_HISTORY_LEN;
        }
    }

    pub(super) fn drain_and_backfill_timings(
        &mut self,
        telemetry: &SharedRenderTelemetry,
        #[cfg(any(feature = "gpu-timing", test))] diag_store: Option<&DiagnosticsStore>,
    ) {
        let mut drained = [RenderCpuSample::default(); RENDER_CPU_RING_CAP];
        let count = telemetry.0.drain_render_timing_samples(&mut drained);
        for &sample in &drained[..count] {
            if sample.frame_seq == 0 {
                continue;
            }
            self.max_render_acked_seq = self.max_render_acked_seq.max(sample.frame_seq);
            if self.recent_render_by_seq.len() >= 64 {
                self.recent_render_by_seq.pop_front();
            }
            self.recent_render_by_seq.push_back(sample);
            let next_seq = sample.frame_seq.saturating_add(1);
            for row in self.raw_samples.iter_mut().rev().take(128) {
                let epoch_matches = sample.world_epoch.is_none_or(|e| e == row.world_epoch);
                if row.frame_seq == sample.frame_seq && epoch_matches {
                    row.render_timing = Some(sample);
                } else if row.frame_seq == next_seq && epoch_matches {
                    row.prev_render_timing = Some(sample);
                } else if row.frame_seq < sample.frame_seq {
                    break;
                }
            }
        }

        #[cfg(any(feature = "gpu-timing", test))]
        if let Some(store) = diag_store {
            let gpu_samples =
                collect_fresh_gpu_pass_samples(store, &mut self.last_gpu_sample_batch_time);
            for sample in gpu_samples {
                let Some(seq) = sample.frame_seq else {
                    continue;
                };
                let timing = FrameGpuTiming {
                    gpu_pass_ms: Some(sample.gpu_pass_ms),
                    main_opaque_ms: sample.main_opaque_ms,
                    depth_prepass_ms: sample.depth_prepass_ms,
                    shadow_ms: sample.shadow_ms,
                    post_ui_ms: sample.post_ui_ms,
                    other_ms: sample.other_ms,
                };
                for row in self.raw_samples.iter_mut().rev().take(128) {
                    if row.frame_seq == seq {
                        row.gpu_timing = Some(timing);
                        break;
                    }
                    if row.frame_seq < seq {
                        break;
                    }
                }
            }
        }
    }

    pub(super) fn begin_catch_up(
        &mut self,
        now_ns: u64,
        anchor_pos_m: [f32; 3],
        sync: &WorldSyncState,
    ) {
        self.probe.catch_up_anchor_pos_m = Some(anchor_pos_m);
        self.probe.catch_up_start_ns = Some(now_ns);
        self.probe.coverage_recovery_ms = None;
        self.probe.global_settle_ms = None;
        self.probe.catch_up_settled_ticks = 0;
        let min_seq = self.current_frame_seq.saturating_add(1);
        self.catch_up_accum.begin_window(min_seq, now_ns, sync);
        self.phase = BenchPhase::CatchUpMeasure;
    }

    pub(super) fn enter_settling_destination(
        &mut self,
        now_ns: u64,
        main_timer: Option<&MainCpuFrameTimer>,
    ) {
        self.dest_target_render_seq =
            main_timer.map_or_else(|| self.tick_seq.max(1), MainCpuFrameTimer::current_seq);
        self.dest_wait_started_ns = Some(now_ns);
        self.dest_settled_moves = 0;
        self.phase = BenchPhase::SettlingDestination;
    }
}

pub(super) struct MoveSampleCtx<'a> {
    pub(super) now_ns: u64,
    pub(super) dt_ms: f64,
    pub(super) pos_m: [f64; 3],
    pub(super) focused: Option<bool>,
    pub(super) main_timer: Option<&'a MainCpuFrameTimer>,
    pub(super) sync: &'a WorldSyncState,
    pub(super) render: &'a RenderSnapshot,
    pub(super) has_render_app: bool,
    pub(super) resident_gpu_bytes_est: usize,
}
