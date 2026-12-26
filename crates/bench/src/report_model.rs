use world::LOD_LEVEL_COUNT;
use world::serde::Serialize;

use renderer::world_sync::{
    RenderCpuSample, SpatialDemandSnapshot, SyncFrameProfile, SyncQueueSnapshot, WorldSyncState,
};

use super::config::{BenchStage, RunnerIdentity, TerminationStatus};
use super::stats::summarize;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BenchPhase {
    ColdLoad,
    WarmupAnchor,
    WarmupMeasure,
    StableAnchor,
    StableMeasure,
    MovingAnchor,
    MovingMeasure,
    OutboundMeasure,
    ReturnMeasure,
    CatchUpMeasure,
    SettlingDestination,
    MovingLapReset,
    EditSetup,
    EditSettle,
    EditBlockOps,
    EditWaitBlockBatches,
    EditSculptOps,
    EditWaitFinish,
    PersistSetup,
    PersistSettle,
    PersistBlockOps,
    PersistSculptOp,
    PersistWaitFinish,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SamplePhase {
    Warmup,
    Steady,
    Moving,
    Outbound,
    Return,
    CatchUp,
}

impl SamplePhase {
    #[inline]
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Steady => "steady",
            Self::Moving => "moving",
            Self::Outbound => "outbound",
            Self::Return => "return",
            Self::CatchUp => "catch_up",
        }
    }

    #[cfg(any(feature = "gpu-timing", test))]
    #[inline]
    pub(super) const fn gpu_tag_id(self) -> u32 {
        match self {
            Self::Warmup => 1,
            Self::Steady => 2,
            Self::Moving => 3,
            Self::Outbound => 4,
            Self::Return => 5,
            Self::CatchUp => 6,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct PipelineEndSnapshot {
    pub(crate) pending_gen: usize,
    pub(crate) in_flight_gen: usize,
    pub(crate) pending_mesh: usize,
    pub(crate) in_flight_mesh: usize,
    pub(crate) pending_pack: usize,
    pub(crate) in_flight_pack: usize,
    pub(crate) pending_install: usize,
    pub(crate) superseded: usize,
    pub(crate) pending_despawn: usize,
    pub(crate) is_settled: bool,
    pub(crate) visible_meshes: usize,
    pub(crate) lod_meshes: [usize; LOD_LEVEL_COUNT],
}

impl PipelineEndSnapshot {
    pub(super) fn capture(sync: &WorldSyncState) -> Self {
        let stats = sync.stats();
        let q: SyncQueueSnapshot = sync.queue_snapshot();
        Self {
            pending_gen: stats.pending_gen,
            in_flight_gen: stats.in_flight_gen,
            pending_mesh: stats.pending_mesh,
            in_flight_mesh: stats.in_flight_mesh,
            pending_pack: q.pending_pack,
            in_flight_pack: q.in_flight_pack,
            pending_install: q.pending_install,
            superseded: q.superseded,
            pending_despawn: sync.pending_despawn_count(),
            is_settled: sync.is_settled(),
            visible_meshes: sync.visible_mesh_count(),
            lod_meshes: sync.lod_mesh_counts(),
        }
    }

    #[inline]
    pub(crate) const fn total_unfinished_work(&self) -> usize {
        self.pending_gen
            + self.in_flight_gen
            + self.pending_mesh
            + self.in_flight_mesh
            + self.pending_pack
            + self.in_flight_pack
            + self.pending_install
            + self.superseded
            + self.pending_despawn
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct SpatialProbeSummary {
    pub(crate) total_points: usize,
    pub(crate) target_precision_ready: usize,
    pub(crate) valid_parent_fallback: usize,
    pub(crate) valid_empty_air: usize,
    pub(crate) missing_or_overlapping: usize,
    pub(crate) anchor_pos_m: [f32; 3],
}

impl SpatialProbeSummary {
    #[inline]
    pub(crate) const fn all_target_or_valid_empty(&self) -> bool {
        self.total_points > 0 && self.valid_parent_fallback == 0 && self.missing_or_overlapping == 0
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct DeliveryLegSnapshot {
    pub(crate) unfinished_work_total: usize,
    // TOML requires tables after primitive fields.
    pub(crate) pipeline: PipelineEndSnapshot,
    pub(crate) spatial_demand: SpatialDemandSnapshot,
    pub(crate) spatial_probes: SpatialProbeSummary,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct StreamingDeliveryProbeReport {
    pub(crate) stage_kind: BenchStage,
    pub(crate) coverage_recovery_ms: Option<f64>,
    pub(crate) coverage_recovered: bool,
    pub(crate) global_settle_ms: Option<f64>,
    pub(crate) global_settled: bool,
    pub(crate) gpu_lru_restores_during_move: u64,
    pub(crate) boundary_crossings: Option<usize>,
    pub(crate) max_excursion_m: Option<f32>,
    pub(crate) root_boundary_z_m: Option<f32>,
    // TOML requires tables after primitive fields.
    pub(crate) outbound_end: Option<DeliveryLegSnapshot>,
    pub(crate) return_end: Option<DeliveryLegSnapshot>,
    pub(crate) move_end: Option<DeliveryLegSnapshot>,
    pub(crate) catch_up_end: Option<DeliveryLegSnapshot>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ColdLoadReport {
    pub(crate) wall_ms: f64,
    pub(crate) chunks_installed: u64,
    pub(crate) chunks_unloaded: u64,
    pub(crate) loaded_chunks: usize,
    pub(crate) uniform_chunks: usize,
    pub(crate) mixed_chunks: usize,
    pub(crate) non_empty_meshes: usize,
    pub(crate) lod_chunks: [usize; LOD_LEVEL_COUNT],
    pub(crate) lod_meshes: [usize; LOD_LEVEL_COUNT],
    pub(crate) input_vertices: usize,
    pub(crate) gpu_vertices: usize,
    pub(crate) vertex_inflation: f64,
    pub(crate) triangles: usize,
    pub(crate) chunk_mib: f64,
    pub(crate) bytes_per_voxel: f64,
    pub(crate) gpu_geom_mib: f64,
    pub(crate) cpu_cache_mib: f64,
    pub(crate) main_opaque_batches: usize,
    pub(crate) shadow_batches: usize,
    pub(crate) shadow_views: usize,
    pub(crate) end_pipeline: PipelineEndSnapshot,
}

/// 单次严重长帧（`frame_ms >= 50ms`，按 `Move -> Move` 门禁口径判定）的跨线程归因摘要。
///
/// # 口径说明（非可加窗口）
/// - `frame_ms` 保留基准门禁采用的 `Move -> Move` 帧间隔；`diag_first_interval_ms` 单列主循环 `First -> First` 间隔。
/// - `prev_render_overlap_ms` 为本帧 `Last(RecordFrameEnd)` 至上一帧 `RenderApp(PostCleanup)` 的重叠窗，
///   可与 `bench_last_ms` 重叠并包含在 `pre_extract_ms` 内，不可与其余窗口直接相加。
/// - `mesh_alloc_ms`、`swapchain_acquire_ms`、`graph_submit_ms`（图提交段）与 `post_graph_tail_ms`
///   （图后尾段：含 Bevy 读回、二次 `queue.submit` 与交换链呈现）为 `RenderApp` 内关键检查点子区间，
///   彼此之和不等于 `render_cpu_ms`。
#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct SevereFrame {
    pub(crate) frame_seq: u64,
    pub(crate) timestamp_ns: u64,
    pub(crate) frame_ms: f64,
    pub(crate) diag_first_interval_ms: Option<f32>,
    pub(crate) diag_spike_seq: Option<u64>,
    pub(crate) main_cpu_ms: Option<f32>,
    pub(crate) render_cpu_ms: Option<f32>,
    pub(crate) gpu_pass_ms: Option<f32>,
    pub(crate) main_update_ms: Option<f32>,
    pub(crate) main_post_update_ms: Option<f32>,
    pub(crate) prev_render_cpu_ms: Option<f32>,
    pub(crate) prev_render_overlap_ms: Option<f32>,
    pub(crate) mesh_alloc_ms: Option<f32>,
    pub(crate) swapchain_acquire_ms: Option<f32>,
    pub(crate) graph_submit_ms: Option<f32>,
    pub(crate) post_graph_tail_ms: Option<f32>,
    pub(crate) displaced_keys: Option<u32>,
    pub(crate) stream_poll_ms: Option<f32>,
    pub(crate) pack_install_ms: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct FrameSummary {
    pub(crate) samples: usize,
    pub(crate) mean_ms: f64,
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
    pub(crate) fps_p50: f64,
    pub(crate) fps_mean: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct LatencySummary {
    pub(crate) samples: usize,
    pub(crate) mean_ms: f64,
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
}

impl LatencySummary {
    pub(super) fn from_samples(samples: &[f64]) -> Option<Self> {
        let s = summarize(samples)?;
        Some(Self {
            samples: s.samples,
            mean_ms: s.mean_ms,
            p50_ms: s.p50_ms,
            p95_ms: s.p95_ms,
            p99_ms: s.p99_ms,
            max_ms: s.max_ms,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct EditBenchSample {
    pub(crate) cpu_edit_ms: f64,
    pub(crate) gpu_pack_swap_cpu_ms: f64,
    pub(crate) render_schedule_ack_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct EditGroupMetrics {
    pub(crate) ops: usize,
    // TOML requires tables after primitive fields.
    pub(crate) cpu_edit_ms: Option<LatencySummary>,
    pub(crate) gpu_pack_swap_cpu_ms: Option<LatencySummary>,
    pub(crate) render_schedule_ack_ms: Option<LatencySummary>,
}

impl EditGroupMetrics {
    pub(super) fn from_samples(samples: &[EditBenchSample]) -> Self {
        let cpu: Vec<f64> = samples.iter().map(|s| s.cpu_edit_ms).collect();
        let swap: Vec<f64> = samples.iter().map(|s| s.gpu_pack_swap_cpu_ms).collect();
        let ack: Vec<f64> = samples.iter().map(|s| s.render_schedule_ack_ms).collect();
        Self {
            ops: samples.len(),
            cpu_edit_ms: LatencySummary::from_samples(&cpu),
            gpu_pack_swap_cpu_ms: LatencySummary::from_samples(&swap),
            render_schedule_ack_ms: LatencySummary::from_samples(&ack),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct MovingRouteMetrics {
    pub(crate) target_lap_distance_m: f32,
    pub(crate) laps_completed: usize,
    pub(crate) actual_lap_distance_m: f32,
    pub(crate) total_distance_m: f32,
    pub(crate) last_lap_overshoot_m: f32,
    pub(crate) total_overshoot_m: f32,
    pub(crate) speed_mps: f32,
    pub(crate) completed_route: bool,
    pub(crate) sufficient_samples: bool,
    pub(crate) superseded_max: usize,
    pub(crate) pending_despawn_max: usize,
    pub(crate) gpu_geom_end_mib: f64,
    pub(crate) gpu_geom_peak_mib: f64,
    pub(crate) cpu_mesh_cache_peak_mib: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct GpuPassSummary {
    pub(crate) samples: usize,
    pub(crate) mean_ms: f64,
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
    pub(crate) diagnostic_paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct PhaseGpuPassMetrics {
    pub(crate) available: bool,
    pub(crate) missing_reason: Option<&'static str>,
    pub(crate) batch_count: usize,
    pub(crate) discarded_transition_batches: usize,
    pub(crate) multi_view_batches_seen: usize,
    pub(crate) ambiguous_multi_view_batches: usize,
    pub(crate) raw_paths_observed: Vec<String>,
    // TOML requires nested tables after primitive/array fields.
    pub(crate) main_opaque_pass: Option<GpuPassSummary>,
    pub(crate) depth_prepass: Option<GpuPassSummary>,
    pub(crate) shadow_pass: Option<GpuPassSummary>,
    pub(crate) post_process_ui: Option<GpuPassSummary>,
    pub(crate) other_passes: Option<GpuPassSummary>,
    pub(crate) gpu_total: Option<GpuPassSummary>,
}

impl PhaseGpuPassMetrics {
    pub(super) const fn unavailable(reason: &'static str) -> Self {
        Self {
            available: false,
            missing_reason: Some(reason),
            batch_count: 0,
            discarded_transition_batches: 0,
            multi_view_batches_seen: 0,
            ambiguous_multi_view_batches: 0,
            raw_paths_observed: Vec::new(),
            main_opaque_pass: None,
            depth_prepass: None,
            shadow_pass: None,
            post_process_ui: None,
            other_passes: None,
            gpu_total: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct PhaseMetrics {
    pub(crate) frames: usize,
    pub(crate) wall_ms: f64,
    pub(crate) tail_partial_ms: Option<f64>,
    pub(crate) start_seq: Option<u64>,
    pub(crate) end_seq: Option<u64>,
    pub(crate) start_clock_ns: Option<u64>,
    pub(crate) end_clock_ns: Option<u64>,
    pub(crate) chunks_installed: u64,
    pub(crate) chunks_unloaded: u64,
    pub(crate) avg_fps: Option<f64>,
    pub(crate) over_budget_frames: usize,
    pub(crate) longest_over_budget_streak: usize,
    pub(crate) main_opaque_batches_latest: Option<usize>,
    pub(crate) main_opaque_batches_max: usize,
    pub(crate) shadow_batches_latest: Option<usize>,
    pub(crate) shadow_batches_max: usize,
    // TOML requires tables and arrays-of-tables after primitive fields.
    pub(crate) frame_time_ms: Option<FrameSummary>,
    pub(crate) gpu_pass_ms: PhaseGpuPassMetrics,
    pub(crate) route: Option<MovingRouteMetrics>,
    pub(crate) severe_long_frames: Vec<SevereFrame>,
    pub(crate) end_pipeline: PipelineEndSnapshot,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct WarmupStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) isolated_from_measured_stages: bool,
    // TOML requires tables after primitive fields.
    pub(crate) cold_load: ColdLoadReport,
    pub(crate) metrics: PhaseMetrics,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct SteadyStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    // TOML requires tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) metrics: PhaseMetrics,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct StraightStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    pub(crate) speed_mps: f32,
    pub(crate) start_pos: [f32; 3],
    pub(crate) moving_start_pose: Option<[f64; 3]>,
    pub(crate) destination_acked_opaque_batches: Option<usize>,
    // TOML requires tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) moving: PhaseMetrics,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct TurnaroundStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    pub(crate) speed_mps: f32,
    pub(crate) start_pos: [f32; 3],
    pub(crate) moving_start_pose: Option<[f64; 3]>,
    pub(crate) destination_acked_opaque_batches: Option<usize>,
    // TOML requires tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) moving: PhaseMetrics,
    pub(crate) outbound: PhaseMetrics,
    pub(crate) return_leg: PhaseMetrics,
    pub(crate) catch_up: PhaseMetrics,
    pub(crate) delivery_probe: StreamingDeliveryProbeReport,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct RootJitterStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    pub(crate) speed_mps: f32,
    pub(crate) start_pos: [f32; 3],
    pub(crate) moving_start_pose: Option<[f64; 3]>,
    pub(crate) destination_acked_opaque_batches: Option<usize>,
    // TOML requires tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) moving: PhaseMetrics,
    pub(crate) catch_up: PhaseMetrics,
    pub(crate) delivery_probe: StreamingDeliveryProbeReport,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ExploreSegmentMetrics {
    pub(crate) index: usize,
    pub(crate) start_distance_m: f32,
    pub(crate) end_distance_m: f32,
    pub(crate) midpoint_distance_m: f64,
    pub(crate) frames: usize,
    pub(crate) wall_ms: f64,
    pub(crate) severe_frames: usize,
    pub(crate) frame_ms_mean: Option<f64>,
    pub(crate) frame_ms_p50: Option<f64>,
    pub(crate) frame_ms_p95: Option<f64>,
    pub(crate) frame_ms_p99: Option<f64>,
    pub(crate) frame_ms_max: Option<f64>,
    pub(crate) main_cpu_samples: usize,
    pub(crate) main_cpu_ms_mean: Option<f64>,
    pub(crate) main_cpu_ms_p50: Option<f64>,
    pub(crate) main_cpu_ms_p99: Option<f64>,
    pub(crate) voxel_bytes_end: usize,
    pub(crate) voxel_bytes_peak: usize,
    pub(crate) chunk_count_end: usize,
    pub(crate) chunk_count_peak: usize,
    pub(crate) gpu_resident_bytes_end: usize,
    pub(crate) gpu_resident_bytes_peak: usize,
    pub(crate) cpu_mesh_cache_bytes_end: usize,
    pub(crate) cpu_mesh_cache_bytes_peak: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ExploreDecaySummary {
    pub(crate) target_segments: usize,
    pub(crate) populated_segments: usize,
    pub(crate) segment_distance_m: f32,
    pub(crate) frame_p99_slope_ms_per_km: Option<f64>,
    pub(crate) frame_p99_slope_ms_per_segment: Option<f64>,
    pub(crate) frame_p99_first_to_last_delta_ms: Option<f64>,
    pub(crate) main_cpu_p99_slope_ms_per_km: Option<f64>,
    pub(crate) main_cpu_p99_slope_ms_per_segment: Option<f64>,
    pub(crate) main_cpu_p99_first_to_last_delta_ms: Option<f64>,
    pub(crate) voxel_bytes_first_end: Option<usize>,
    pub(crate) voxel_bytes_last_end: Option<usize>,
    pub(crate) voxel_bytes_peak: usize,
    pub(crate) voxel_bytes_first_to_last_delta: Option<i64>,
    pub(crate) voxel_bytes_second_half_delta: Option<i64>,
    pub(crate) voxel_bytes_last_to_first_ratio: Option<f64>,
    pub(crate) voxel_bytes_peak_to_first_ratio: Option<f64>,
    pub(crate) voxel_mib_slope_per_km: Option<f64>,
    pub(crate) gpu_resident_bytes_first_end: Option<usize>,
    pub(crate) gpu_resident_bytes_last_end: Option<usize>,
    pub(crate) gpu_resident_bytes_peak: usize,
    pub(crate) gpu_resident_bytes_first_to_last_delta: Option<i64>,
    pub(crate) gpu_resident_bytes_second_half_delta: Option<i64>,
    pub(crate) gpu_resident_bytes_last_to_first_ratio: Option<f64>,
    pub(crate) gpu_resident_bytes_peak_to_first_ratio: Option<f64>,
    pub(crate) gpu_resident_mib_slope_per_km: Option<f64>,
    pub(crate) cpu_mesh_cache_bytes_first_end: Option<usize>,
    pub(crate) cpu_mesh_cache_bytes_last_end: Option<usize>,
    pub(crate) cpu_mesh_cache_bytes_peak: usize,
    pub(crate) cpu_mesh_cache_bytes_second_half_delta: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ExploreStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    pub(crate) speed_mps: f32,
    pub(crate) target_distance_m: f32,
    pub(crate) segment_distance_m: f32,
    pub(crate) segment_count_target: usize,
    pub(crate) start_pos: [f32; 3],
    pub(crate) moving_start_pose: Option<[f64; 3]>,
    pub(crate) destination_acked_opaque_batches: Option<usize>,
    // TOML requires tables and arrays-of-tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) moving: PhaseMetrics,
    pub(crate) catch_up: PhaseMetrics,
    pub(crate) delivery_probe: StreamingDeliveryProbeReport,
    pub(crate) decay: ExploreDecaySummary,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) segments: Vec<ExploreSegmentMetrics>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct EditStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    pub(crate) wall_ms: f64,
    pub(crate) ack_endpoint: &'static str,
    pub(crate) block_ops_count: usize,
    pub(crate) sculpt_ops_count: usize,
    pub(crate) block_wall_main_batches: usize,
    pub(crate) block_wall_shadow_batches: usize,
    pub(crate) main_opaque_batches_max: usize,
    pub(crate) shadow_batches_max: usize,
    pub(crate) post_edit_main_batches: usize,
    pub(crate) post_edit_shadow_batches: usize,
    pub(crate) integrity_passed: bool,
    pub(crate) error: Option<String>,
    // TOML requires tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) block_edits: EditGroupMetrics,
    pub(crate) sculpt_edits: EditGroupMetrics,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct PersistStageReport {
    pub(crate) world_reset_before_stage: bool,
    pub(crate) cold_load_kind: &'static str,
    pub(crate) cold_load_scope_note: Option<&'static str>,
    pub(crate) reopen_io_scope: &'static str,
    pub(crate) reopen_io_note: &'static str,
    pub(crate) wall_ms: f64,
    pub(crate) ack_endpoint: &'static str,
    pub(crate) flush_close_ms: Option<f64>,
    pub(crate) reopen_ms: Option<f64>,
    pub(crate) reboot_reload_ms: Option<f64>,
    pub(crate) evict_384m_reload_ms: Option<f64>,
    pub(crate) saved_chunks: usize,
    pub(crate) db_bytes: u64,
    pub(crate) bricks_verified: usize,
    pub(crate) brick_rays_verified: usize,
    pub(crate) sculpt_voxels_verified: usize,
    pub(crate) non_empty_meshes_verified: usize,
    pub(crate) cold_l1_overlay_verified: bool,
    pub(crate) main_opaque_batches_max: usize,
    pub(crate) shadow_batches_max: usize,
    pub(crate) integrity_passed: bool,
    pub(crate) error: Option<String>,
    // TOML requires tables after primitive fields.
    pub(crate) in_process_cold_load: Option<ColdLoadReport>,
    pub(crate) block_edits: EditGroupMetrics,
    pub(crate) sculpt_edits: EditGroupMetrics,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct StagesReport {
    pub(crate) warmup: Option<WarmupStageReport>,
    pub(crate) steady: Option<SteadyStageReport>,
    pub(crate) straight: Option<StraightStageReport>,
    pub(crate) turnaround: Option<TurnaroundStageReport>,
    pub(crate) root_jitter: Option<RootJitterStageReport>,
    pub(crate) explore: Option<ExploreStageReport>,
    pub(crate) edit: Option<EditStageReport>,
    pub(crate) persist: Option<PersistStageReport>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct BenchMeta {
    pub(crate) seed_requested: String,
    pub(crate) seed_effective: String,
    pub(crate) seed_hex: String,
    pub(crate) pack_dir_requested: Option<String>,
    pub(crate) lod_max: u8,
    pub(crate) lod_quality: String,
    pub(crate) radius_chunks: i64,
    pub(crate) effective_radius_m: f32,
    pub(crate) budget_requested: &'static str,
    pub(crate) budget_effective: &'static str,
    pub(crate) burst_load_budget: bool,
    pub(crate) window_mode_requested: String,
    pub(crate) window_mode_effective: Option<String>,
    pub(crate) resolution_requested: Option<[u32; 2]>,
    pub(crate) expected_resolution: Option<[u32; 2]>,
    pub(crate) window_physical: Option<[u32; 2]>,
    pub(crate) internal_3d_resolution: Option<[u32; 2]>,
    pub(crate) resolution_observed_frames: usize,
    pub(crate) resolution_mismatch_frames: usize,
    pub(crate) first_resolution_mismatch: Option<String>,
    pub(crate) render_scale_percent: u8,
    pub(crate) anti_aliasing_requested: String,
    pub(crate) anti_aliasing_effective: Option<String>,
    pub(crate) msaa_effective: Option<String>,
    pub(crate) vsync_requested: bool,
    pub(crate) present_mode: Option<String>,
    pub(crate) present_mode_effective: String,
    pub(crate) vsync_effective: Option<bool>,
    pub(crate) vsync_proven: Option<bool>,
    pub(crate) max_fps_requested: String,
    pub(crate) max_fps_effective: Option<String>,
    pub(crate) fps_cap_active: bool,
    pub(crate) vsync_cap_active: bool,
    pub(crate) frame_rate_capped: bool,
    pub(crate) pipelined_rendering: bool,
    pub(crate) depth_prepass: Option<bool>,
    pub(crate) occlusion_culling: Option<bool>,
    pub(crate) projection_kind: &'static str,
    pub(crate) fov_y_deg: Option<f32>,
    pub(crate) gpu_adapter: Option<String>,
    pub(crate) gpu_backend: Option<String>,
    pub(crate) gpu_driver: Option<String>,
    pub(crate) gpu_preprocessing: Option<&'static str>,
    pub(crate) multi_draw_indirect_count: Option<bool>,
    pub(crate) timestamp_query_supported: Option<bool>,
    pub(crate) pbr_stats_present: bool,
    pub(crate) pbr_fallback_1x1: bool,
    pub(crate) pbr_loaded_maps: usize,
    pub(crate) pbr_expected_maps: usize,
    pub(crate) pbr_dims: Option<[u32; 2]>,
    pub(crate) pbr_vram_mib: Option<f64>,
    pub(crate) focus_observed_frames: usize,
    pub(crate) focus_lost_frames: usize,
    pub(crate) focus_maintained: Option<bool>,
    pub(crate) warmup_included: bool,
    pub(crate) warmup_target_secs: f64,
    pub(crate) warmup_min_frames: usize,
    pub(crate) steady_target_secs: f64,
    pub(crate) timeout_secs: f64,
    pub(crate) min_moving_samples: usize,
    pub(crate) speed_override_mps: Option<f32>,
    pub(crate) start_yaw: f32,
    pub(crate) start_pitch: f32,
    pub(crate) world_resets_performed: usize,
    pub(crate) single_process_multi_stage: bool,
    pub(crate) in_process_cold_load_scope: &'static str,
    pub(crate) in_process_cold_load_note: &'static str,
    pub(crate) in_process_persist_reopen_scope: &'static str,
    pub(crate) in_process_persist_reopen_note: &'static str,
    pub(crate) frame_seq_source: &'static str,
    // TOML requires tables after primitive fields.
    pub(crate) runner: RunnerIdentity,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ValidityReport {
    pub(crate) is_valid: bool,
    pub(crate) acceptance_eligible: bool,
    pub(crate) termination: TerminationStatus,
    pub(crate) correctness_passed: bool,
    pub(crate) all_stages_completed: bool,
    pub(crate) terrain_loaded: bool,
    pub(crate) render_batches_observed: bool,
    pub(crate) routes_completed: bool,
    pub(crate) counters_consistent: bool,
    pub(crate) failure_codes: Vec<String>,
    pub(crate) failure_details: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct BenchReport {
    pub(crate) schema_version: u32,
    pub(crate) suite: String,
    pub(crate) stages_requested: Vec<BenchStage>,
    pub(crate) stages_completed: Vec<BenchStage>,
    pub(crate) quality_standard: &'static str,
    pub(crate) timestamp_unix_secs: u64,
    pub(crate) raw_samples_path: Option<String>,
    // TOML requires tables after primitive fields.
    pub(crate) meta: BenchMeta,
    pub(crate) validity: ValidityReport,
    pub(crate) stages: StagesReport,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FrameGpuTiming {
    pub(crate) gpu_pass_ms: Option<f32>,
    pub(crate) main_opaque_ms: Option<f32>,
    pub(crate) depth_prepass_ms: Option<f32>,
    pub(crate) shadow_ms: Option<f32>,
    pub(crate) post_ui_ms: Option<f32>,
    pub(crate) other_ms: Option<f32>,
}

#[derive(Debug, Clone)]
pub(crate) struct RawFrameSample {
    pub(crate) stage: BenchStage,
    pub(crate) phase: SamplePhase,
    pub(crate) lap: usize,
    pub(crate) frame_seq: u64,
    pub(crate) world_epoch: u64,
    pub(crate) diag_completed_seq: Option<u64>,
    pub(crate) timestamp_ns: u64,
    pub(crate) dt_ms: f64,
    pub(crate) diag_first_interval_ms: Option<f32>,
    pub(crate) diag_main_cpu_ms: Option<f32>,
    pub(crate) pos_m: [f64; 3],
    pub(crate) lap_distance_m: f32,
    pub(crate) total_distance_m: f32,
    pub(crate) overshoot_m: f32,
    pub(crate) focused: Option<bool>,
    pub(crate) installed_total: u64,
    pub(crate) unloaded_total: u64,
    pub(crate) visible_meshes: usize,
    pub(crate) main_batches: Option<usize>,
    pub(crate) shadow_batches: Option<usize>,
    pub(crate) diag_main_update_ms: Option<f32>,
    pub(crate) diag_main_post_update_ms: Option<f32>,
    pub(crate) main_end_ns: u64,
    pub(crate) first_next_ns: u64,
    pub(crate) bench_last_ms: f32,
    /// 主世界当帧估算常驻几何字节（`installed + gpu_lru`）；渲染线程实测值由 `render_timing.gpu_geom_bytes` 按帧号精确回填。
    pub(crate) resident_gpu_bytes_est: usize,
    pub(crate) sync_profile: SyncFrameProfile,
    pub(crate) render_timing: Option<RenderCpuSample>,
    pub(crate) prev_render_timing: Option<RenderCpuSample>,
    pub(crate) gpu_timing: Option<FrameGpuTiming>,
}
