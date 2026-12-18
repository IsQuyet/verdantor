use std::fmt::Write as _;
use std::fs;
use std::num::NonZeroU8;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::renderer::RenderAdapterInfo;
use bevy::render::{ExtractSchedule, RenderApp};
use bevy::window::{PrimaryWindow, WindowCloseRequested, WindowMode};

use voxel::{BlockId, NaturalId};
use world::serde::Serialize;
use world::{BLOCK_AIR, ContentRegistry, LOD_LEVEL_COUNT, TerrainPalette, toml};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::diagnostics::{DiagnosticStep, FrameDiagnostics, MainCpuFrameTimer, SpikeEvent};
use crate::light_volume::LightVolumeState;
use crate::material::SharedTerrainMaterial;
use crate::pbr_atlas::PbrAtlasStats;
use crate::settings::{AntiAliasing, RenderScale, scaled_3d_size};
use crate::world_sync::{
    RenderSnapshot, SharedRenderTelemetry, StreamerHost, SyncQueueSnapshot, WorldSyncState,
};

pub(crate) const BENCH_SCHEMA_VERSION: u32 = 1;
pub(crate) const SCENARIO_ID: &str = "ground_steady_straight_flight";
pub(crate) const SCENARIO_VERSION: u32 = 1;

const WARMUP_FRAMES: usize = 20;
const QUICK_STEADY_SECS: f64 = 2.0;
const FORMAL_STEADY_SECS: f64 = 10.0;
const QUICK_TIMEOUT_SECS: f64 = 45.0;
const FORMAL_TIMEOUT_SECS: f64 = 120.0;
const FORMAL_MIN_SAMPLES: usize = 100;
const FORMAL_MAX_LAPS: usize = 4;
const MOVING_TARGET_DISTANCE_L0_M: f32 = 64.0;
const MOVING_TARGET_DISTANCE_LOD_M: f32 = 128.0;
const OVER_BUDGET_THRESHOLD_MS: f64 = 16.666_7;
const SEVERE_FRAME_THRESHOLD_MS: f64 = 50.0;
const DEST_RENDER_ACK_TIMEOUT_SECS: f64 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum BenchProfile {
    #[default]
    Quick,
    Formal,
}

impl BenchProfile {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Formal => "formal",
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_steady_secs(self) -> f64 {
        match self {
            Self::Quick => QUICK_STEADY_SECS,
            Self::Formal => FORMAL_STEADY_SECS,
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_timeout_secs(self) -> f64 {
        match self {
            Self::Quick => QUICK_TIMEOUT_SECS,
            Self::Formal => FORMAL_TIMEOUT_SECS,
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_min_samples(self) -> usize {
        match self {
            Self::Quick => 0,
            Self::Formal => FORMAL_MIN_SAMPLES,
        }
    }

    #[inline]
    #[must_use]
    pub const fn scope_note(self) -> &'static str {
        match self {
            Self::Quick => "quick — daily dev feedback only; NOT valid for formal acceptance",
            Self::Formal => "formal — acceptance-grade fixed-route run",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub struct RunnerIdentity {
    pub git_commit: Option<String>,
    pub git_dirty: Option<bool>,
    pub artifact_id: Option<String>,
    pub runner_id: Option<String>,
    pub binary_path: String,
    pub build_profile: String,
    pub build_features: Vec<String>,
    pub os: String,
    pub arch: String,
}

impl RunnerIdentity {
    #[must_use]
    pub fn from_process_env() -> Self {
        let env_opt = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        };
        let git_dirty = env_opt("VERDANTOR_GIT_DIRTY").and_then(|v| match v.as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        });
        let binary_path = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "verdantor".to_owned());
        let mut build_features = Vec::new();
        if cfg!(feature = "profile-tracy") {
            build_features.push("profile-tracy".to_owned());
        }
        Self {
            git_commit: env_opt("VERDANTOR_GIT_COMMIT"),
            git_dirty,
            artifact_id: env_opt("VERDANTOR_ARTIFACT_ID"),
            runner_id: env_opt("VERDANTOR_RUNNER_ID"),
            binary_path,
            build_profile: if cfg!(debug_assertions) {
                "debug".to_owned()
            } else {
                "release".to_owned()
            },
            build_features,
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub profile: BenchProfile,
    pub pipelined_rendering: bool,
    pub speed_mps: f32,
    pub max_throughput: bool,
    pub view_config: ViewConfig,
    pub window_mode_requested: String,
    pub resolution_requested: Option<(u32, u32)>,
    pub expected_resolution: Option<(u32, u32)>,
    pub render_scale: RenderScale,
    pub anti_aliasing: AntiAliasing,
    pub vsync_requested: bool,
    pub pack_dir_requested: Option<String>,
    pub world_seed_requested: u64,
    pub start_pos: [f32; 3],
    pub start_yaw: f32,
    pub start_pitch: f32,
    pub steady_secs: f64,
    pub timeout_secs: f64,
    pub min_formal_samples: usize,
    pub warmup_frames: usize,
    pub output_path: Option<PathBuf>,
    pub write_artifacts: bool,
    pub runner_identity: RunnerIdentity,
}

impl BenchConfig {
    #[must_use]
    pub fn for_profile(profile: BenchProfile, lod_max: u8, speed_mps: f32) -> Self {
        Self {
            profile,
            pipelined_rendering: true,
            speed_mps,
            max_throughput: false,
            view_config: ViewConfig {
                lod_max,
                ..ViewConfig::default()
            },
            window_mode_requested: "Borderless".to_owned(),
            resolution_requested: None,
            expected_resolution: None,
            render_scale: RenderScale::default(),
            anti_aliasing: AntiAliasing::default(),
            vsync_requested: false,
            pack_dir_requested: None,
            world_seed_requested: world::TerrainConfig::default().seed,
            start_pos: CameraState::DEFAULT_SPAWN_POS,
            start_yaw: CameraState::DEFAULT_YAW,
            start_pitch: CameraState::DEFAULT_PITCH,
            steady_secs: profile.default_steady_secs(),
            timeout_secs: profile.default_timeout_secs(),
            min_formal_samples: profile.default_min_samples(),
            warmup_frames: WARMUP_FRAMES,
            output_path: None,
            write_artifacts: true,
            runner_identity: RunnerIdentity::from_process_env(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum TerminationStatus {
    Completed,
    ControlledTimeout,
    EarlyExit,
    CorrectnessFailed,
}

impl TerminationStatus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::ControlledTimeout => "controlled_timeout",
            Self::EarlyExit => "early_exit",
            Self::CorrectnessFailed => "correctness_failed",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchOutcome {
    pub report_path: Option<PathBuf>,
    pub raw_samples_path: Option<PathBuf>,
    pub is_valid: bool,
    pub exit_success: bool,
    pub termination: TerminationStatus,
    pub failure_codes: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct GpuAdapterDetails {
    name: String,
    backend: String,
    driver: String,
    driver_info: String,
    device_type: String,
    vendor: u32,
    device: u32,
}

#[derive(Debug, Default)]
struct BenchRenderBridgeInner {
    adapter: OnceLock<GpuAdapterDetails>,
    has_render_app: AtomicBool,
}

#[derive(Resource, Clone, Default)]
struct SharedGpuAdapterDetails(Arc<BenchRenderBridgeInner>);

impl SharedGpuAdapterDetails {
    #[inline]
    fn has_render_app(&self) -> bool {
        self.0.has_render_app.load(Ordering::Acquire)
    }
}

fn collect_bench_adapter_details(
    info: Option<Res<RenderAdapterInfo>>,
    shared: Res<SharedGpuAdapterDetails>,
) {
    if let Some(info) = info {
        shared.0.adapter.get_or_init(|| GpuAdapterDetails {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BenchPhase {
    ColdLoad,
    StableWarmup,
    StableAnchor,
    StableMeasure,
    MovingAnchor,
    MovingMeasure,
    SettlingDestination,
    MovingLapReset,
    Done,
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
    fn capture(sync: &WorldSyncState) -> Self {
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
    pub(crate) end_pipeline: PipelineEndSnapshot,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct SpikeAnomalyRef {
    pub(crate) frame_index: u64,
    pub(crate) frame_ms: f32,
    pub(crate) main_cpu_ms: f32,
    pub(crate) render_cpu_ms: Option<f32>,
    pub(crate) gpu_pass_ms: Option<f32>,
}

impl From<SpikeEvent> for SpikeAnomalyRef {
    fn from(ev: SpikeEvent) -> Self {
        Self {
            frame_index: ev.frame_index,
            frame_ms: ev.frame_ms,
            main_cpu_ms: ev.main_cpu_ms,
            render_cpu_ms: ev.render_cpu_ms,
            gpu_pass_ms: ev.gpu_pass_ms,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct LongFrameAnomaly {
    pub(crate) frame_seq: u64,
    pub(crate) timestamp_ns: u64,
    pub(crate) frame_ms: f64,
    pub(crate) diag_spike_ref: Option<SpikeAnomalyRef>,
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
    pub(crate) frame_time_ms: Option<FrameSummary>,
    pub(crate) over_budget_frames: usize,
    pub(crate) longest_over_budget_streak: usize,
    pub(crate) main_opaque_batches_latest: Option<usize>,
    pub(crate) main_opaque_bins_latest: Option<usize>,
    pub(crate) main_opaque_batches_max: usize,
    pub(crate) shadow_batches_latest: Option<usize>,
    pub(crate) shadow_views_latest: Option<usize>,
    pub(crate) shadow_batches_max: usize,
    pub(crate) severe_long_frames: Vec<LongFrameAnomaly>,
    pub(crate) end_pipeline: PipelineEndSnapshot,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct MovingPhaseMetrics {
    pub(crate) base: PhaseMetrics,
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
pub(crate) struct TimingContract {
    pub(crate) clock_source: String,
    pub(crate) frame_seq_source: String,
    pub(crate) move_vs_frame_boundary: String,
    pub(crate) steady_target_secs: f64,
    pub(crate) moving_target_lap_distance_m: f32,
    pub(crate) moving_speed_mps: f32,
    pub(crate) over_budget_threshold_ms: f64,
    pub(crate) severe_frame_threshold_ms: f64,
    pub(crate) timeout_secs: f64,
    pub(crate) min_formal_samples: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct RequestedConfig {
    pub(crate) world_seed: String,
    pub(crate) world_seed_hex: String,
    pub(crate) pack_dir: Option<String>,
    pub(crate) lod_max: u8,
    pub(crate) lod_quality: String,
    pub(crate) radius_chunks: i64,
    pub(crate) budget_mode: String,
    pub(crate) window_mode: String,
    pub(crate) resolution: Option<[u32; 2]>,
    pub(crate) expected_resolution: Option<[u32; 2]>,
    pub(crate) render_scale_percent: u8,
    pub(crate) anti_aliasing: String,
    pub(crate) vsync: bool,
    pub(crate) frame_cap_mode: String,
    pub(crate) start_pos: [f32; 3],
    pub(crate) start_yaw: f32,
    pub(crate) start_pitch: f32,
    pub(crate) speed_mps: f32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct EffectiveConfig {
    pub(crate) world_seed: String,
    pub(crate) world_seed_hex: String,
    pub(crate) pbr_stats_present: bool,
    pub(crate) pbr_textures_loaded: bool,
    pub(crate) pbr_fallback_1x1: bool,
    pub(crate) pbr_from_pack_dir: bool,
    pub(crate) pbr_expected_maps: usize,
    pub(crate) pbr_loaded_maps: usize,
    pub(crate) pbr_dims: Option<[u32; 2]>,
    pub(crate) pbr_layers: Option<u32>,
    pub(crate) pbr_mips: Option<u32>,
    pub(crate) pbr_vram_mib: Option<f64>,
    pub(crate) pbr_build_ms: Option<f64>,
    pub(crate) projection_kind: String,
    pub(crate) fov_y_deg: Option<f32>,
    pub(crate) near_clip: Option<f32>,
    pub(crate) far_clip: Option<f32>,
    pub(crate) radius_chunks: i64,
    pub(crate) l0_radius_m: f32,
    pub(crate) effective_radius_m: f32,
    pub(crate) lod_max: u8,
    pub(crate) lod_quality: String,
    pub(crate) window_mode: Option<String>,
    pub(crate) window_physical: Option<[u32; 2]>,
    pub(crate) internal_3d_resolution: Option<[u32; 2]>,
    pub(crate) resolution_observed_frames: usize,
    pub(crate) resolution_mismatch_frames: usize,
    pub(crate) first_resolution_mismatch: Option<String>,
    pub(crate) render_scale_percent: u8,
    pub(crate) anti_aliasing: String,
    pub(crate) applied_anti_aliasing: Option<String>,
    pub(crate) depth_prepass: Option<bool>,
    pub(crate) occlusion_culling: Option<bool>,
    pub(crate) budget_mode: String,
    pub(crate) burst_load_budget: bool,
    pub(crate) window_present_mode_configured: Option<String>,
    pub(crate) vsync_proven_effective: Option<bool>,
    pub(crate) frame_cap_proven: String,
    pub(crate) pipelined_rendering: bool,
    pub(crate) gpu_preprocessing: Option<String>,
    pub(crate) multi_draw_indirect_count: Option<bool>,
    pub(crate) gpu_adapter: Option<String>,
    pub(crate) gpu_backend: Option<String>,
    pub(crate) gpu_driver: Option<String>,
    pub(crate) gpu_driver_info: Option<String>,
    pub(crate) gpu_device_type: Option<String>,
    pub(crate) gpu_vendor: Option<u32>,
    pub(crate) gpu_device: Option<u32>,
    pub(crate) focus_observed_frames: usize,
    pub(crate) focus_lost_frames: usize,
    pub(crate) focus_maintained: Option<bool>,
    pub(crate) moving_start_pose: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct RunManifest {
    pub(crate) schema_version: u32,
    pub(crate) scenario_id: String,
    pub(crate) scenario_version: u32,
    pub(crate) profile: BenchProfile,
    pub(crate) scope_note: String,
    pub(crate) timestamp_unix_secs: u64,
    pub(crate) runner_identity: RunnerIdentity,
    pub(crate) timing_contract: TimingContract,
    pub(crate) requested: RequestedConfig,
    pub(crate) effective: EffectiveConfig,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ValidityFailure {
    pub(crate) code: String,
    pub(crate) detail: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct RunValidity {
    pub(crate) is_valid: bool,
    pub(crate) formal_acceptance_eligible: bool,
    pub(crate) termination: TerminationStatus,
    pub(crate) failure_reasons: Vec<ValidityFailure>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct CorrectnessReport {
    pub(crate) passed: bool,
    pub(crate) terrain_loaded: bool,
    pub(crate) render_batches_observed: bool,
    pub(crate) route_completed: bool,
    pub(crate) cross_phase_counters_consistent: bool,
    pub(crate) issues: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct BenchReport {
    pub(crate) raw_samples_path: Option<String>,
    pub(crate) manifest: RunManifest,
    pub(crate) validity: RunValidity,
    pub(crate) correctness: CorrectnessReport,
    pub(crate) cold_load: ColdLoadReport,
    pub(crate) steady: PhaseMetrics,
    pub(crate) moving: MovingPhaseMetrics,
}

#[derive(Debug, Clone)]
pub(crate) struct RawFrameSample {
    pub(crate) phase: &'static str,
    pub(crate) lap: usize,
    pub(crate) frame_seq: u64,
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
    pub(crate) main_batches: usize,
    pub(crate) shadow_batches: usize,
}

struct PhaseSampleAccum {
    ms: Vec<f64>,
    seqs: Vec<(u64, u64, f64)>,
    start_ns: Option<u64>,
    end_ns: Option<u64>,
    start_seq: Option<u64>,
    end_seq: Option<u64>,
    install_start: u64,
    unload_start: u64,
    last_move_installed_total: u64,
    last_move_unloaded_total: u64,
    last_move_pipeline: Option<PipelineEndSnapshot>,
    accum_wall_ms: f64,
    tail_partial_ms: Option<f64>,
    accum_installed: u64,
    accum_unloaded: u64,
    main_batches_max: usize,
    shadow_batches_max: usize,
    window_open: bool,
    end_render: Option<RenderSnapshot>,
    end_pipeline: PipelineEndSnapshot,
}

impl Default for PhaseSampleAccum {
    fn default() -> Self {
        Self {
            ms: Vec::new(),
            seqs: Vec::new(),
            start_ns: None,
            end_ns: None,
            start_seq: None,
            end_seq: None,
            install_start: 0,
            unload_start: 0,
            last_move_installed_total: 0,
            last_move_unloaded_total: 0,
            last_move_pipeline: None,
            accum_wall_ms: 0.0,
            tail_partial_ms: None,
            accum_installed: 0,
            accum_unloaded: 0,
            main_batches_max: 0,
            shadow_batches_max: 0,
            window_open: false,
            end_render: None,
            end_pipeline: PipelineEndSnapshot::default(),
        }
    }
}

impl PhaseSampleAccum {
    fn begin_window(&mut self, now_ns: u64, sync: &WorldSyncState) {
        self.start_ns.get_or_insert(now_ns);
        self.end_ns = Some(now_ns);
        self.install_start = sync.chunks_installed_total;
        self.unload_start = sync.chunks_unloaded_total;
        self.last_move_installed_total = sync.chunks_installed_total;
        self.last_move_unloaded_total = sync.chunks_unloaded_total;
        self.last_move_pipeline = Some(PipelineEndSnapshot::capture(sync));
        self.window_open = true;
    }

    fn close_window(&mut self, now_ns: u64, frame_seq: u64, sync: &WorldSyncState) {
        self.close_window_with_snapshot(
            now_ns,
            frame_seq,
            sync.chunks_installed_total,
            sync.chunks_unloaded_total,
            PipelineEndSnapshot::capture(sync),
        );
    }

    fn close_window_at_last_move(&mut self, now_ns: u64, frame_seq: u64) {
        let installed = self.last_move_installed_total;
        let unloaded = self.last_move_unloaded_total;
        let pipeline = self.last_move_pipeline.clone().unwrap_or_default();
        self.close_window_with_snapshot(now_ns, frame_seq, installed, unloaded, pipeline);
    }

    fn close_window_with_snapshot(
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

    fn record_sample(&mut self, frame_seq: u64, now_ns: u64, ms: f64, sync: &WorldSyncState) {
        self.start_seq.get_or_insert(frame_seq);
        self.last_move_installed_total = sync.chunks_installed_total;
        self.last_move_unloaded_total = sync.chunks_unloaded_total;
        self.last_move_pipeline = Some(PipelineEndSnapshot::capture(sync));
        self.ms.push(ms);
        self.seqs.push((frame_seq, now_ns, ms));
    }

    fn record_tail_partial(&mut self, tail_ms: f64) {
        if tail_ms.is_finite() && tail_ms > 0.0 {
            self.tail_partial_ms = Some(self.tail_partial_ms.unwrap_or(0.0) + tail_ms);
        }
    }

    fn record_render_stats(&mut self, render: &RenderSnapshot) {
        self.main_batches_max = self.main_batches_max.max(render.main_opaque_batches);
        self.shadow_batches_max = self.shadow_batches_max.max(render.shadow_batches);
        self.end_render = Some(render.clone());
    }

    fn finalize_metrics(&self, diag: Option<&FrameDiagnostics>) -> PhaseMetrics {
        let summary = summarize(&self.ms);
        let wall_ms = if self.accum_wall_ms > 0.0 {
            self.accum_wall_ms
        } else {
            self.ms.iter().sum()
        };
        let frames = self.ms.len();
        let avg_fps = if frames > 0 && wall_ms > 0.0 {
            Some(frames as f64 / (wall_ms / 1000.0))
        } else {
            None
        };
        let (over_budget_frames, longest_over_budget_streak) =
            count_over_budget(&self.ms, OVER_BUDGET_THRESHOLD_MS);

        let spikes = diag.map(|d| d.spikes_in_seq_range(self.start_seq, self.end_seq));
        let severe_long_frames = self
            .seqs
            .iter()
            .filter(|&&(_, _, ms)| ms >= SEVERE_FRAME_THRESHOLD_MS)
            .map(|&(seq, ts_ns, ms)| {
                let matched_spike = spikes
                    .as_ref()
                    .and_then(|list| list.iter().find(|s| s.frame_index == seq).cloned())
                    .map(SpikeAnomalyRef::from);
                LongFrameAnomaly {
                    frame_seq: seq,
                    timestamp_ns: ts_ns,
                    frame_ms: ms,
                    diag_spike_ref: matched_spike,
                }
            })
            .collect();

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
            frame_time_ms: summary,
            over_budget_frames,
            longest_over_budget_streak,
            main_opaque_batches_latest: self.end_render.as_ref().map(|r| r.main_opaque_batches),
            main_opaque_bins_latest: self.end_render.as_ref().map(|r| r.main_opaque_bins),
            main_opaque_batches_max: self.main_batches_max,
            shadow_batches_latest: self.end_render.as_ref().map(|r| r.shadow_batches),
            shadow_views_latest: self.end_render.as_ref().map(|r| r.shadow_views),
            shadow_batches_max: self.shadow_batches_max,
            severe_long_frames,
            end_pipeline: self.end_pipeline.clone(),
        }
    }
}

#[derive(Resource)]
struct BenchRunner {
    config: BenchConfig,
    phase: BenchPhase,
    started_ns: u64,
    phase_last_sample_ns: Option<u64>,
    tick_seq: u64,
    current_diag_seq: u64,
    current_diag_first_interval_ms: Option<f32>,
    current_diag_main_cpu_ms: Option<f32>,
    diag_seq_source: &'static str,
    warmup_left: usize,
    settled_ticks: usize,
    steady_closed_this_frame: bool,
    moving_closed_this_frame: bool,
    dest_target_render_seq: u64,
    dest_wait_started_ns: Option<u64>,
    destination_acked_opaque_batches: Option<usize>,
    render_ack_timeout_detail: Option<String>,
    dest_settled_moves: usize,
    cold: ColdLoadReport,
    cold_complete: bool,
    steady: PhaseSampleAccum,
    moving: PhaseSampleAccum,
    current_lap: usize,
    laps_completed: usize,
    lap_distance_m: f32,
    total_distance_m: f32,
    last_lap_overshoot_m: f32,
    total_overshoot_m: f32,
    moving_start_pose: Option<[f64; 3]>,
    moving_gpu_geom_max_bytes: usize,
    moving_cpu_cache_max_bytes: usize,
    moving_superseded_max: usize,
    moving_pending_despawn_max: usize,
    focus_observed_frames: usize,
    focus_lost_frames: usize,
    resolution_observed_frames: usize,
    resolution_mismatch_frames: usize,
    first_resolution_mismatch: Option<String>,
    last_render: Option<RenderSnapshot>,
    raw_samples: Vec<RawFrameSample>,
    finalized: bool,
    outcome_sink: Arc<Mutex<Option<BenchOutcome>>>,
    #[cfg(test)]
    test_clock_ns: Option<u64>,
    #[cfg(test)]
    test_assume_settled: bool,
    #[cfg(test)]
    test_require_render_ack: bool,
}

impl BenchRunner {
    fn new(config: BenchConfig, outcome_sink: Arc<Mutex<Option<BenchOutcome>>>) -> Self {
        let warmup_left = config.warmup_frames;
        Self {
            config,
            phase: BenchPhase::ColdLoad,
            started_ns: 0,
            phase_last_sample_ns: None,
            tick_seq: 0,
            current_diag_seq: 0,
            current_diag_first_interval_ms: None,
            current_diag_main_cpu_ms: None,
            diag_seq_source: "bench_tick_fallback (tick-1)",
            warmup_left,
            settled_ticks: 0,
            steady_closed_this_frame: false,
            moving_closed_this_frame: false,
            dest_target_render_seq: 0,
            dest_wait_started_ns: None,
            destination_acked_opaque_batches: None,
            render_ack_timeout_detail: None,
            dest_settled_moves: 0,
            cold: ColdLoadReport::default(),
            cold_complete: false,
            steady: PhaseSampleAccum::default(),
            moving: PhaseSampleAccum::default(),
            current_lap: 0,
            laps_completed: 0,
            lap_distance_m: 0.0,
            total_distance_m: 0.0,
            last_lap_overshoot_m: 0.0,
            total_overshoot_m: 0.0,
            moving_start_pose: None,
            moving_gpu_geom_max_bytes: 0,
            moving_cpu_cache_max_bytes: 0,
            moving_superseded_max: 0,
            moving_pending_despawn_max: 0,
            focus_observed_frames: 0,
            focus_lost_frames: 0,
            resolution_observed_frames: 0,
            resolution_mismatch_frames: 0,
            first_resolution_mismatch: None,
            last_render: None,
            raw_samples: Vec::with_capacity(1024),
            finalized: false,
            outcome_sink,
            #[cfg(test)]
            test_clock_ns: None,
            #[cfg(test)]
            test_assume_settled: false,
            #[cfg(test)]
            test_require_render_ack: false,
        }
    }

    fn record_resolution_check(
        &mut self,
        window: Option<&Window>,
        render_scale: Option<&RenderScalePresenter>,
    ) {
        let Some(w) = window else {
            return;
        };
        self.resolution_observed_frames += 1;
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
        let internal_mismatch = actual_internal != expected_internal;
        if win_mismatch || internal_mismatch {
            self.resolution_mismatch_frames += 1;
            if self.first_resolution_mismatch.is_none() {
                self.first_resolution_mismatch = Some(format!(
                    "phase={:?} diag_seq={} window={}x{} expected={:?} internal_3d={}x{} expected_internal={}x{}",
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

    #[inline]
    fn is_world_settled(&self, sync: &WorldSyncState) -> bool {
        #[cfg(test)]
        if self.test_assume_settled {
            return true;
        }
        sync.is_settled()
    }

    fn current_monotonic_ns(&self, telemetry: &SharedRenderTelemetry) -> u64 {
        #[cfg(test)]
        if let Some(ns) = self.test_clock_ns {
            return ns;
        }
        let epoch = telemetry.0.clock_epoch.get_or_init(Instant::now);
        Instant::now().saturating_duration_since(*epoch).as_nanos() as u64
    }

    fn reset_camera_to_start(&self, cam_state: &CameraState, camera: &mut Transform) {
        let local_pos = cam_state.local_from_world(self.config.start_pos);
        let rot = Quat::from_euler(
            EulerRot::YXZ,
            self.config.start_yaw,
            self.config.start_pitch,
            0.0,
        );
        *camera = Transform::from_translation(local_pos).with_rotation(rot);
    }
}

pub struct BenchPlugin {
    pub config: BenchConfig,
    pub outcome: Arc<Mutex<Option<BenchOutcome>>>,
}

impl Plugin for BenchPlugin {
    fn build(&self, app: &mut App) {
        let mut cfg = self.config.clone();
        cfg.pipelined_rendering =
            cfg.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        if let Some(telemetry) = app.world().get_resource::<SharedRenderTelemetry>() {
            telemetry.0.clock_epoch.get_or_init(Instant::now);
            telemetry.0.set_bench_inventory_active(true);
        }
        let adapter_shared = SharedGpuAdapterDetails::default();
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            adapter_shared
                .0
                .has_render_app
                .store(true, Ordering::Release);
            render_app
                .insert_resource(adapter_shared.clone())
                .add_systems(ExtractSchedule, collect_bench_adapter_details);
        }
        if !app
            .world()
            .contains_resource::<Messages<WindowCloseRequested>>()
        {
            app.add_message::<WindowCloseRequested>();
        }
        app.insert_resource(adapter_shared)
            .insert_resource(BenchRunner::new(cfg, Arc::clone(&self.outcome)))
            .add_systems(Update, step_benchmark_move.in_set(ClientStep::Move))
            .add_systems(
                Last,
                (
                    step_benchmark,
                    handle_bench_early_exit.after(step_benchmark),
                )
                    .after(DiagnosticStep::RecordFrameEnd)
                    .before(OnAppExitSystems),
            );
    }
}

type BenchCameraQuery<'w, 's> = Single<
    'w,
    's,
    (
        &'static mut Transform,
        Option<&'static Projection>,
        Has<DepthPrepass>,
        Has<OcclusionCulling>,
    ),
    With<FlyCamera>,
>;

/// 在 `ClientStep::Move` 按统一单调时钟边界采集并结算稳态/飞行帧耗、位移、队列计数与相机步进。
#[expect(
    clippy::too_many_arguments,
    reason = "统一在 ClientStep::Move 边界对齐帧耗采样、轨迹锚定、位移推进与跨段计数结算"
)]
fn step_benchmark_move(
    mut runner: ResMut<BenchRunner>,
    sync: Res<WorldSyncState>,
    telemetry: Res<SharedRenderTelemetry>,
    cam_state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    main_timer: Option<Res<MainCpuFrameTimer>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&telemetry);
    if runner.tick_seq == 0 {
        runner.started_ns = now_ns;
    }
    runner.tick_seq += 1;

    let (diag_seq, diag_first_ms, diag_cpu_ms, seq_src) = match main_timer.as_deref() {
        Some(t) => (
            t.last_completed_seq()
                .unwrap_or_else(|| t.current_seq().saturating_sub(1)),
            t.last_interval_ms(),
            t.last_completed_seq().map(|_| t.last_completed_ms()),
            "main_cpu_frame_timer (completed N-1)",
        ),
        None => (
            runner.tick_seq.saturating_sub(1),
            None,
            None,
            "bench_tick_fallback (tick-1)",
        ),
    };
    runner.current_diag_seq = diag_seq;
    runner.current_diag_first_interval_ms = diag_first_ms;
    runner.current_diag_main_cpu_ms = diag_cpu_ms;
    runner.diag_seq_source = seq_src;

    let render = telemetry.0.snapshot();
    let focused = windows.single().ok().map(|w| w.focused);

    match runner.phase {
        BenchPhase::StableAnchor => {
            runner.steady.begin_window(now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.phase = BenchPhase::StableMeasure;
        }
        BenchPhase::StableMeasure => {
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.steady.record_sample(diag_seq, now_ns, dt_ms, &sync);
            let pos_m = cam_state.world_meters(camera.translation);
            let sample = build_raw_sample(
                "steady",
                0,
                diag_seq,
                main_timer.as_deref(),
                now_ns,
                dt_ms,
                pos_m,
                0.0,
                0.0,
                0.0,
                focused,
                &sync,
                &render,
            );
            runner.raw_samples.push(sample);

            let steady_elapsed_ms = runner
                .steady
                .start_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
            if steady_elapsed_ms >= runner.config.steady_secs * 1000.0
                && !runner.steady.ms.is_empty()
            {
                runner.steady.close_window(now_ns, diag_seq, &sync);
                runner.steady_closed_this_frame = true;
                runner.phase = BenchPhase::MovingAnchor;
            }
        }
        BenchPhase::MovingAnchor => {
            runner.moving_start_pose = Some(cam_state.world_meters(camera.translation));
            runner.moving.begin_window(now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.current_lap = runner.laps_completed + 1;
            runner.lap_distance_m = 0.0;
            runner.dest_wait_started_ns = None;
            runner.phase = BenchPhase::MovingMeasure;
        }
        BenchPhase::MovingMeasure => {
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let step = advance_bench_flight(&mut camera, runner.config.speed_mps, Some(dt_ms));
            runner.lap_distance_m += step;
            runner.total_distance_m += step;

            let target_dist = moving_target_distance(view_config.lod_max);
            let overshoot = (runner.lap_distance_m - target_dist).max(0.0);
            runner.moving.record_sample(diag_seq, now_ns, dt_ms, &sync);
            let pos_m = cam_state.world_meters(camera.translation);
            let sample = build_raw_sample(
                "moving",
                runner.current_lap,
                diag_seq,
                main_timer.as_deref(),
                now_ns,
                dt_ms,
                pos_m,
                runner.lap_distance_m,
                runner.total_distance_m,
                overshoot,
                focused,
                &sync,
                &render,
            );
            runner.raw_samples.push(sample);

            if runner.lap_distance_m >= target_dist {
                runner.laps_completed += 1;
                runner.last_lap_overshoot_m = overshoot;
                runner.total_overshoot_m += overshoot;
                runner.moving.close_window(now_ns, diag_seq, &sync);
                runner.moving_closed_this_frame = true;
                runner.dest_target_render_seq = main_timer
                    .as_deref()
                    .map_or_else(|| runner.tick_seq.max(1), MainCpuFrameTimer::current_seq);
                runner.dest_wait_started_ns = Some(now_ns);
                runner.dest_settled_moves = 0;
                runner.phase = BenchPhase::SettlingDestination;
            }
        }
        BenchPhase::SettlingDestination => {
            runner.dest_settled_moves += 1;
        }
        BenchPhase::ColdLoad
        | BenchPhase::StableWarmup
        | BenchPhase::MovingLapReset
        | BenchPhase::Done => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "基准步进系统需在单帧汇总世界流、GPU 遥测、PBR 图集、诊断、相机与窗口焦点"
)]
fn step_benchmark(
    mut runner: ResMut<BenchRunner>,
    sync: Res<WorldSyncState>,
    telemetry: Res<SharedRenderTelemetry>,
    adapter_details: Res<SharedGpuAdapterDetails>,
    cam_state: Res<CameraState>,
    pbr_stats: Option<Res<PbrAtlasStats>>,
    view_config: Res<ViewConfig>,
    render_scale: Option<Res<RenderScalePresenter>>,
    diag: Option<Res<FrameDiagnostics>>,
    mut camera: BenchCameraQuery,
    windows: Query<&Window, With<PrimaryWindow>>,
    close_requests: MessageReader<WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&telemetry);
    let render = telemetry.0.snapshot();
    runner.last_render = Some(render.clone());
    let win_ref = windows.single().ok();
    let focused = win_ref.map(|w| w.focused);

    let in_measured_frame = matches!(
        runner.phase,
        BenchPhase::StableMeasure | BenchPhase::MovingMeasure | BenchPhase::SettlingDestination
    ) || runner.steady_closed_this_frame
        || runner.moving_closed_this_frame;
    if in_measured_frame {
        if let Some(f) = focused {
            runner.focus_observed_frames += 1;
            if !f {
                runner.focus_lost_frames += 1;
            }
        }
        runner.record_resolution_check(win_ref, render_scale.as_deref());
    }

    if runner.phase == BenchPhase::StableMeasure || runner.steady_closed_this_frame {
        runner.steady.record_render_stats(&render);
        runner.steady_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::MovingMeasure || runner.moving_closed_this_frame {
        runner.moving.record_render_stats(&render);
        runner.moving_gpu_geom_max_bytes =
            runner.moving_gpu_geom_max_bytes.max(render.gpu_geom_bytes);
        runner.moving_cpu_cache_max_bytes = runner
            .moving_cpu_cache_max_bytes
            .max(sync.cpu_mesh_cache_bytes());
        runner.moving_superseded_max = runner.moving_superseded_max.max(sync.superseded_count());
        runner.moving_pending_despawn_max = runner
            .moving_pending_despawn_max
            .max(sync.pending_despawn_count());
        runner.moving_closed_this_frame = false;
    }

    let total_elapsed_secs = now_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000_000.0;
    if total_elapsed_secs >= runner.config.timeout_secs {
        settle_active_phase_tail(&mut runner, &sync, &render, now_ns);
        finalize_and_emit(
            &mut runner,
            &sync,
            &telemetry,
            &adapter_details,
            &cam_state,
            *view_config,
            pbr_stats.as_deref().copied(),
            render_scale.as_deref(),
            diag.as_deref(),
            &camera,
            win_ref,
            TerminationStatus::ControlledTimeout,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    if !close_requests.is_empty() {
        settle_active_phase_tail(&mut runner, &sync, &render, now_ns);
        finalize_and_emit(
            &mut runner,
            &sync,
            &telemetry,
            &adapter_details,
            &cam_state,
            *view_config,
            pbr_stats.as_deref().copied(),
            render_scale.as_deref(),
            diag.as_deref(),
            &camera,
            win_ref,
            TerminationStatus::EarlyExit,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    match runner.phase {
        BenchPhase::ColdLoad => {
            let visible = sync.visible_mesh_count();
            if runner.is_world_settled(&sync)
                && visible > 0
                && render.gpu_ready_meshes >= visible
                && render.main_opaque_batches > 0
            {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }

            if runner.settled_ticks >= 3 {
                let stats = sync.stats();
                #[cfg(test)]
                let loaded_chunks = if runner.test_assume_settled {
                    stats.loaded_chunks.max(visible)
                } else {
                    stats.loaded_chunks
                };
                #[cfg(not(test))]
                let loaded_chunks = stats.loaded_chunks;
                let inflation = if sync.total_input_vertices > 0 {
                    sync.total_output_vertices as f64 / sync.total_input_vertices as f64
                } else {
                    1.0
                };
                runner.cold = ColdLoadReport {
                    wall_ms: now_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000.0,
                    chunks_installed: sync.chunks_installed_total,
                    chunks_unloaded: sync.chunks_unloaded_total,
                    loaded_chunks,
                    uniform_chunks: stats.uniform_chunks,
                    mixed_chunks: stats.mixed_chunks,
                    non_empty_meshes: visible,
                    lod_chunks: stats.lod_chunks,
                    lod_meshes: sync.lod_mesh_counts(),
                    input_vertices: sync.total_input_vertices,
                    gpu_vertices: sync.total_output_vertices,
                    vertex_inflation: inflation,
                    triangles: sync.total_triangles,
                    chunk_mib: stats.total_chunk_bytes as f64 / (1024.0 * 1024.0),
                    bytes_per_voxel: stats.bytes_per_voxel,
                    gpu_geom_mib: render.gpu_geom_bytes as f64 / (1024.0 * 1024.0),
                    cpu_cache_mib: sync.cpu_mesh_cache_bytes() as f64 / (1024.0 * 1024.0),
                    main_opaque_batches: render.main_opaque_batches,
                    shadow_batches: render.shadow_batches,
                    end_pipeline: PipelineEndSnapshot::capture(&sync),
                };
                runner.cold_complete = true;
                if runner.warmup_left > 0 {
                    runner.phase = BenchPhase::StableWarmup;
                } else {
                    runner.phase = BenchPhase::StableAnchor;
                }
            }
        }
        BenchPhase::StableWarmup => {
            if runner.warmup_left == 0 {
                runner.phase = BenchPhase::StableAnchor;
            } else {
                runner.warmup_left -= 1;
            }
        }
        BenchPhase::SettlingDestination => {
            #[cfg(test)]
            let require_ack = adapter_details.has_render_app() || runner.test_require_render_ack;
            #[cfg(not(test))]
            let require_ack = adapter_details.has_render_app();

            let ack_seq = diag
                .as_deref()
                .map_or(0, FrameDiagnostics::max_render_acked_seq);
            let render_acked = !require_ack || ack_seq >= runner.dest_target_render_seq;
            let wait_secs = runner
                .dest_wait_started_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000_000.0);

            if runner.dest_settled_moves >= 1 && render_acked {
                runner.destination_acked_opaque_batches =
                    Some(match runner.destination_acked_opaque_batches {
                        Some(0) => 0,
                        _ => render.main_opaque_batches,
                    });
                let close_ns = runner.moving.end_ns.unwrap_or(now_ns);
                let need_more_laps = runner.config.profile == BenchProfile::Formal
                    && runner.moving.ms.len() < runner.config.min_formal_samples
                    && runner.laps_completed < FORMAL_MAX_LAPS;
                if need_more_laps {
                    runner.reset_camera_to_start(&cam_state, &mut camera.0);
                    runner.settled_ticks = 0;
                    runner.dest_wait_started_ns = None;
                    runner.phase = BenchPhase::MovingLapReset;
                } else {
                    finalize_and_emit(
                        &mut runner,
                        &sync,
                        &telemetry,
                        &adapter_details,
                        &cam_state,
                        *view_config,
                        pbr_stats.as_deref().copied(),
                        render_scale.as_deref(),
                        diag.as_deref(),
                        &camera,
                        win_ref,
                        TerminationStatus::Completed,
                        close_ns,
                        Some(&mut exit),
                    );
                }
            } else if require_ack && wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "timed out waiting {:.2}s for RenderSystems::PostCleanup ack >= {} (latest ack={})",
                    wait_secs, runner.dest_target_render_seq, ack_seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &sync,
                    &telemetry,
                    &adapter_details,
                    &cam_state,
                    *view_config,
                    pbr_stats.as_deref().copied(),
                    render_scale.as_deref(),
                    diag.as_deref(),
                    &camera,
                    win_ref,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
            }
        }
        BenchPhase::MovingLapReset => {
            if runner.is_world_settled(&sync) && sync.visible_mesh_count() > 0 {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }
            if runner.settled_ticks >= 2 {
                runner.phase = BenchPhase::MovingAnchor;
            }
        }
        BenchPhase::StableAnchor
        | BenchPhase::StableMeasure
        | BenchPhase::MovingAnchor
        | BenchPhase::MovingMeasure
        | BenchPhase::Done => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "提前退出保护系统需在 AppExit 触发时补全并落盘部分基准结果"
)]
fn handle_bench_early_exit(
    mut runner: ResMut<BenchRunner>,
    sync: Res<WorldSyncState>,
    telemetry: Res<SharedRenderTelemetry>,
    adapter_details: Res<SharedGpuAdapterDetails>,
    cam_state: Res<CameraState>,
    pbr_stats: Option<Res<PbrAtlasStats>>,
    view_config: Res<ViewConfig>,
    render_scale: Option<Res<RenderScalePresenter>>,
    diag: Option<Res<FrameDiagnostics>>,
    camera: BenchCameraQuery,
    windows: Query<&Window, With<PrimaryWindow>>,
    app_exits: MessageReader<AppExit>,
) {
    if runner.finalized || runner.phase == BenchPhase::Done || app_exits.is_empty() {
        return;
    }
    let now_ns = runner.current_monotonic_ns(&telemetry);
    let render = telemetry.0.snapshot();
    let win_ref = windows.single().ok();
    settle_active_phase_tail(&mut runner, &sync, &render, now_ns);
    finalize_and_emit(
        &mut runner,
        &sync,
        &telemetry,
        &adapter_details,
        &cam_state,
        *view_config,
        pbr_stats.as_deref().copied(),
        render_scale.as_deref(),
        diag.as_deref(),
        &camera,
        win_ref,
        TerminationStatus::EarlyExit,
        now_ns,
        None,
    );
}

/// 超时或提前退出时，严格保持已完成帧序号单调不重复、不推进未呈现位移，并将帧内残余时长单独记入 `tail_partial_ms`。
fn settle_active_phase_tail(
    runner: &mut BenchRunner,
    _sync: &WorldSyncState,
    render: &RenderSnapshot,
    now_ns: u64,
) {
    let diag_seq = runner.current_diag_seq;
    match runner.phase {
        BenchPhase::StableMeasure => {
            let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
            let tail_ms = now_ns.saturating_sub(close_ns) as f64 / 1_000_000.0;
            runner.steady.record_tail_partial(tail_ms);
            runner.steady.record_render_stats(render);
            runner.steady.close_window_at_last_move(close_ns, diag_seq);
        }
        BenchPhase::MovingMeasure => {
            let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
            let tail_ms = now_ns.saturating_sub(close_ns) as f64 / 1_000_000.0;
            runner.moving.record_tail_partial(tail_ms);
            runner.moving.record_render_stats(render);
            runner.moving.close_window_at_last_move(close_ns, diag_seq);
        }
        BenchPhase::SettlingDestination
        | BenchPhase::ColdLoad
        | BenchPhase::StableWarmup
        | BenchPhase::StableAnchor
        | BenchPhase::MovingAnchor
        | BenchPhase::MovingLapReset
        | BenchPhase::Done => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "构造逐帧原始采样记录需同步对齐诊断序列与渲染遥测"
)]
fn build_raw_sample(
    phase: &'static str,
    lap: usize,
    frame_seq: u64,
    main_timer: Option<&MainCpuFrameTimer>,
    timestamp_ns: u64,
    dt_ms: f64,
    pos_m: [f64; 3],
    lap_distance_m: f32,
    total_distance_m: f32,
    overshoot_m: f32,
    focused: Option<bool>,
    sync: &WorldSyncState,
    render: &RenderSnapshot,
) -> RawFrameSample {
    RawFrameSample {
        phase,
        lap,
        frame_seq,
        diag_completed_seq: main_timer.and_then(MainCpuFrameTimer::last_completed_seq),
        timestamp_ns,
        dt_ms,
        diag_first_interval_ms: main_timer.and_then(MainCpuFrameTimer::last_interval_ms),
        diag_main_cpu_ms: main_timer.map(MainCpuFrameTimer::last_completed_ms),
        pos_m,
        lap_distance_m,
        total_distance_m,
        overshoot_m,
        focused,
        installed_total: sync.chunks_installed_total,
        unloaded_total: sync.chunks_unloaded_total,
        visible_meshes: sync.visible_mesh_count(),
        main_batches: render.main_opaque_batches,
        shadow_batches: render.shadow_batches,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "结算与输出基准产物需汇聚配置、实效清单、三段耗时与退出码"
)]
fn finalize_and_emit(
    runner: &mut BenchRunner,
    sync: &WorldSyncState,
    telemetry: &SharedRenderTelemetry,
    adapter_details: &SharedGpuAdapterDetails,
    cam_state: &CameraState,
    view_config: ViewConfig,
    pbr_stats: Option<PbrAtlasStats>,
    render_scale: Option<&RenderScalePresenter>,
    diag: Option<&FrameDiagnostics>,
    camera: &BenchCameraQuery,
    window: Option<&Window>,
    termination: TerminationStatus,
    now_ns: u64,
    exit: Option<&mut MessageWriter<AppExit>>,
) {
    if runner.finalized {
        return;
    }
    let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
    if runner.phase == BenchPhase::StableMeasure {
        if let Some(last) = runner.last_render.clone() {
            runner.steady.record_render_stats(&last);
        }
        runner
            .steady
            .close_window_at_last_move(close_ns, runner.current_diag_seq);
    } else if runner.phase == BenchPhase::MovingMeasure {
        if let Some(last) = runner.last_render.clone() {
            runner.moving.record_render_stats(&last);
        }
        runner
            .moving
            .close_window_at_last_move(close_ns, runner.current_diag_seq);
    }

    let mut report = build_report(
        runner,
        sync,
        adapter_details,
        cam_state,
        view_config,
        pbr_stats,
        render_scale,
        diag,
        camera,
        window,
        termination,
    );

    let (report_path, raw_path) = if runner.config.write_artifacts {
        let target_path = runner
            .config
            .output_path
            .clone()
            .unwrap_or_else(|| default_bench_report_path(runner.config.profile));
        let csv_path = derive_raw_csv_path(&target_path);
        report.raw_samples_path = Some(csv_path.display().to_string());
        if let Err(err) =
            write_bench_artifacts(&report, &runner.raw_samples, &target_path, &csv_path)
        {
            eprintln!("[Verdantor] Failed to write benchmark artifacts: {err}");
            report.validity.is_valid = false;
            report.validity.formal_acceptance_eligible = false;
            report.validity.failure_reasons.push(ValidityFailure {
                code: "artifact_write_failed".to_owned(),
                detail: err,
            });
            (None, None)
        } else {
            (Some(target_path), Some(csv_path))
        }
    } else {
        (None, None)
    };

    print!("{}", format_human_summary(&report, report_path.as_deref()));

    let exit_success = match runner.config.profile {
        BenchProfile::Formal => report.validity.is_valid && report.correctness.passed,
        BenchProfile::Quick => {
            report.correctness.passed
                && matches!(termination, TerminationStatus::Completed)
                && !runner.steady.ms.is_empty()
                && !runner.moving.ms.is_empty()
        }
    };
    let failure_codes = report
        .validity
        .failure_reasons
        .iter()
        .map(|r| r.code.clone())
        .collect();

    if let Ok(mut guard) = runner.outcome_sink.lock() {
        *guard = Some(BenchOutcome {
            report_path,
            raw_samples_path: raw_path,
            is_valid: report.validity.is_valid,
            exit_success,
            termination: report.validity.termination,
            failure_codes,
        });
    }

    runner.finalized = true;
    runner.phase = BenchPhase::Done;
    telemetry.0.set_bench_inventory_active(false);
    if let Some(exit) = exit {
        if exit_success {
            exit.write(AppExit::Success);
        } else {
            exit.write(AppExit::Error(NonZeroU8::MIN));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "同源 BenchReport 聚合运行清单、有效性、正确性与冷载/稳态/移动指标"
)]
fn build_report(
    runner: &BenchRunner,
    sync: &WorldSyncState,
    adapter_details: &SharedGpuAdapterDetails,
    _cam_state: &CameraState,
    view_config: ViewConfig,
    pbr_stats: Option<PbrAtlasStats>,
    render_scale: Option<&RenderScalePresenter>,
    diag: Option<&FrameDiagnostics>,
    camera: &BenchCameraQuery,
    window: Option<&Window>,
    termination: TerminationStatus,
) -> BenchReport {
    let target_lap_distance_m = moving_target_distance(view_config.lod_max);
    let steady = runner.steady.finalize_metrics(diag);
    let moving_base = runner.moving.finalize_metrics(diag);
    let route_completed =
        runner.laps_completed >= 1 && runner.lap_distance_m >= target_lap_distance_m;
    let sufficient_samples = moving_base.frames >= runner.config.min_formal_samples;

    let render = runner.last_render.as_ref();
    let gpu_geom_end_mib = render.map_or(0.0, |r| r.gpu_geom_bytes as f64 / (1024.0 * 1024.0));
    let moving = MovingPhaseMetrics {
        base: moving_base,
        target_lap_distance_m,
        laps_completed: runner.laps_completed,
        actual_lap_distance_m: runner.lap_distance_m,
        total_distance_m: runner.total_distance_m,
        last_lap_overshoot_m: runner.last_lap_overshoot_m,
        total_overshoot_m: runner.total_overshoot_m,
        speed_mps: runner.config.speed_mps,
        completed_route: route_completed,
        sufficient_samples,
        superseded_max: runner.moving_superseded_max,
        pending_despawn_max: runner.moving_pending_despawn_max,
        gpu_geom_end_mib,
        gpu_geom_peak_mib: runner.moving_gpu_geom_max_bytes as f64 / (1024.0 * 1024.0),
        cpu_mesh_cache_peak_mib: runner.moving_cpu_cache_max_bytes as f64 / (1024.0 * 1024.0),
    };

    let manifest = build_manifest(
        runner,
        sync,
        adapter_details,
        view_config,
        pbr_stats,
        render_scale,
        camera,
        window,
        target_lap_distance_m,
    );

    let correctness = evaluate_correctness(runner, &steady, &moving, camera.0.translation);
    let validity = evaluate_validity(
        runner,
        &manifest,
        &correctness,
        &steady,
        &moving,
        termination,
    );
    let final_validity =
        if !correctness.passed && validity.termination == TerminationStatus::Completed {
            RunValidity {
                termination: TerminationStatus::CorrectnessFailed,
                ..validity
            }
        } else {
            validity
        };

    BenchReport {
        raw_samples_path: None,
        manifest,
        validity: final_validity,
        correctness,
        cold_load: runner.cold.clone(),
        steady,
        moving,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "运行清单需将请求参数与引擎实效状态逐项对照"
)]
fn build_manifest(
    runner: &BenchRunner,
    sync: &WorldSyncState,
    adapter_details: &SharedGpuAdapterDetails,
    view_config: ViewConfig,
    pbr_stats: Option<PbrAtlasStats>,
    render_scale: Option<&RenderScalePresenter>,
    camera: &BenchCameraQuery,
    window: Option<&Window>,
    target_lap_distance_m: f32,
) -> RunManifest {
    let cfg = &runner.config;
    let render = runner.last_render.as_ref();
    let adapter_full = adapter_details.0.adapter.get().cloned();
    let (gpu_adapter, gpu_backend) = match (&adapter_full, render.and_then(|r| r.adapter.as_ref()))
    {
        (Some(full), _) => (Some(full.name.clone()), Some(full.backend.clone())),
        (None, Some((name, backend))) => (Some(name.clone()), Some(backend.clone())),
        (None, None) => (None, None),
    };

    let (projection_kind, fov_y_deg, near_clip, far_clip) = match camera.1 {
        Some(Projection::Perspective(p)) => (
            "perspective".to_owned(),
            Some(p.fov.to_degrees()),
            Some(p.near),
            Some(p.far),
        ),
        Some(Projection::Orthographic(_)) => ("orthographic".to_owned(), None, None, None),
        Some(Projection::Custom(_)) => ("custom".to_owned(), None, None, None),
        None => ("missing".to_owned(), None, None, None),
    };

    let window_mode = window.map(|w| window_mode_label(w.mode).to_owned());
    let window_physical = window.map(|w| [w.physical_width(), w.physical_height()]);
    let (scale, aa, applied_aa, internal_3d_resolution) = match render_scale {
        Some(p) => {
            let internal = window_physical.map(|[w, h]| {
                let (iw, ih) = p.effective_internal_3d_size((w, h));
                [iw, ih]
            });
            (
                p.scale,
                p.anti_aliasing,
                p.last_applied_anti_aliasing().map(|a| a.label().to_owned()),
                internal,
            )
        }
        None => (
            cfg.render_scale,
            cfg.anti_aliasing,
            None,
            window_physical.map(|[w, h]| {
                let (iw, ih) = scaled_3d_size((w, h), cfg.render_scale);
                [iw, ih]
            }),
        ),
    };

    let window_present_mode_configured = window.map(|w| format!("{:?}", w.present_mode));
    let focus_maintained = if runner.focus_observed_frames > 0 {
        Some(runner.focus_lost_frames == 0)
    } else {
        None
    };

    let preprocess = render.map(|r| match r.preprocessing_mode {
        0 => "None".to_owned(),
        1 => "PreprocessingOnly".to_owned(),
        2 => "Culling".to_owned(),
        _ => "Unknown".to_owned(),
    });
    let active_seed = sync.active_seed();
    let requested_budget_mode = if cfg.max_throughput {
        "max-throughput"
    } else {
        "honest"
    };
    let effective_budget_mode = if sync.burst_load_budget {
        "max-throughput"
    } else {
        "honest"
    };

    RunManifest {
        schema_version: BENCH_SCHEMA_VERSION,
        scenario_id: SCENARIO_ID.to_owned(),
        scenario_version: SCENARIO_VERSION,
        profile: cfg.profile,
        scope_note: cfg.profile.scope_note().to_owned(),
        timestamp_unix_secs: unix_secs_now(),
        runner_identity: cfg.runner_identity.clone(),
        timing_contract: TimingContract {
            clock_source: "RenderTelemetry::clock_epoch (std::time::Instant monotonic)".to_owned(),
            frame_seq_source: runner.diag_seq_source.to_owned(),
            move_vs_frame_boundary: "ClientStep::Move unifies wall_clock_dt sampling, camera stepping, phase boundary anchoring, and installed/unloaded snapshots; SettlingDestination waits in an isolated post-window phase until RenderSystems::PostCleanup acknowledges dest_target_render_seq (via RenderTelemetry); MainCpuFrameTimer completed seq N-1 aligns 1:1 with Move[N-1]->Move[N], while timeout/early-exit intra-frame residuals go to tail_partial_ms".to_owned(),
            steady_target_secs: cfg.steady_secs,
            moving_target_lap_distance_m: target_lap_distance_m,
            moving_speed_mps: cfg.speed_mps,
            over_budget_threshold_ms: OVER_BUDGET_THRESHOLD_MS,
            severe_frame_threshold_ms: SEVERE_FRAME_THRESHOLD_MS,
            timeout_secs: cfg.timeout_secs,
            min_formal_samples: cfg.min_formal_samples,
        },
        requested: RequestedConfig {
            world_seed: cfg.world_seed_requested.to_string(),
            world_seed_hex: format!("0x{:016x}", cfg.world_seed_requested),
            pack_dir: cfg.pack_dir_requested.clone(),
            lod_max: cfg.view_config.lod_max,
            lod_quality: cfg.view_config.lod_quality.label().to_owned(),
            radius_chunks: cfg.view_config.radius_chunks,
            budget_mode: requested_budget_mode.to_owned(),
            window_mode: cfg.window_mode_requested.clone(),
            resolution: cfg.resolution_requested.map(|(w, h)| [w, h]),
            expected_resolution: cfg.expected_resolution.map(|(w, h)| [w, h]),
            render_scale_percent: cfg.render_scale.percent(),
            anti_aliasing: cfg.anti_aliasing.label().to_owned(),
            vsync: cfg.vsync_requested,
            frame_cap_mode: if cfg.vsync_requested {
                "vsync_requested".to_owned()
            } else {
                "uncapped_requested".to_owned()
            },
            start_pos: cfg.start_pos,
            start_yaw: cfg.start_yaw,
            start_pitch: cfg.start_pitch,
            speed_mps: cfg.speed_mps,
        },
        effective: EffectiveConfig {
            world_seed: active_seed.to_string(),
            world_seed_hex: format!("0x{active_seed:016x}"),
            pbr_stats_present: pbr_stats.is_some(),
            pbr_textures_loaded: pbr_stats.is_some_and(|p| p.loaded_maps > 0),
            pbr_fallback_1x1: pbr_stats.is_none_or(|p| p.is_fallback_1x1()),
            pbr_from_pack_dir: pbr_stats.is_some_and(|p| p.from_pack_dir),
            pbr_expected_maps: pbr_stats.map_or(0, |p| p.expected_maps),
            pbr_loaded_maps: pbr_stats.map_or(0, |p| p.loaded_maps),
            pbr_dims: pbr_stats.map(|p| [p.width, p.height]),
            pbr_layers: pbr_stats.map(|p| p.layer_count),
            pbr_mips: pbr_stats.map(|p| p.mip_level_count),
            pbr_vram_mib: pbr_stats.map(|p| p.vram_bytes as f64 / (1024.0 * 1024.0)),
            pbr_build_ms: pbr_stats.map(|p| p.build_ms),
            projection_kind,
            fov_y_deg,
            near_clip,
            far_clip,
            radius_chunks: view_config.radius_chunks,
            l0_radius_m: view_config.l0_radius_meters(),
            effective_radius_m: view_config.effective_radius_meters(),
            lod_max: view_config.lod_max,
            lod_quality: view_config.lod_quality.label().to_owned(),
            window_mode,
            window_physical,
            internal_3d_resolution,
            resolution_observed_frames: runner.resolution_observed_frames,
            resolution_mismatch_frames: runner.resolution_mismatch_frames,
            first_resolution_mismatch: runner.first_resolution_mismatch.clone(),
            render_scale_percent: scale.percent(),
            anti_aliasing: aa.label().to_owned(),
            applied_anti_aliasing: applied_aa,
            depth_prepass: Some(camera.2),
            occlusion_culling: Some(camera.3),
            budget_mode: effective_budget_mode.to_owned(),
            burst_load_budget: sync.burst_load_budget,
            window_present_mode_configured,
            vsync_proven_effective: None,
            frame_cap_proven: "unverified (swapchain present mode not provable from Window)"
                .to_owned(),
            pipelined_rendering: cfg.pipelined_rendering,
            gpu_preprocessing: preprocess,
            multi_draw_indirect_count: render.map(|r| r.multi_draw_indirect_count),
            gpu_adapter,
            gpu_backend,
            gpu_driver: adapter_full.as_ref().map(|a| a.driver.clone()),
            gpu_driver_info: adapter_full.as_ref().map(|a| a.driver_info.clone()),
            gpu_device_type: adapter_full.as_ref().map(|a| a.device_type.clone()),
            gpu_vendor: adapter_full.as_ref().map(|a| a.vendor),
            gpu_device: adapter_full.as_ref().map(|a| a.device),
            focus_observed_frames: runner.focus_observed_frames,
            focus_lost_frames: runner.focus_lost_frames,
            focus_maintained,
            moving_start_pose: runner.moving_start_pose,
        },
    }
}

fn evaluate_correctness(
    runner: &BenchRunner,
    steady: &PhaseMetrics,
    moving: &MovingPhaseMetrics,
    camera_translation: Vec3,
) -> CorrectnessReport {
    let mut issues = Vec::new();
    let terrain_loaded =
        runner.cold_complete && runner.cold.loaded_chunks > 0 && runner.cold.non_empty_meshes > 0;
    if !terrain_loaded {
        issues.push("terrain failed to finish cold load with visible meshes".to_owned());
    }

    let render_batches_observed = runner.cold.main_opaque_batches > 0
        && steady.main_opaque_batches_max > 0
        && steady.main_opaque_batches_latest.unwrap_or(0) > 0
        && moving.base.main_opaque_batches_max > 0
        && moving.base.main_opaque_batches_latest.unwrap_or(0) > 0
        && runner
            .destination_acked_opaque_batches
            .is_none_or(|b| b > 0);
    if !render_batches_observed {
        issues.push(format!(
            "missing opaque render batches across phases (cold={}, steady_max={}, steady_latest={:?}, moving_max={}, moving_latest={:?}, dest_acked={:?})",
            runner.cold.main_opaque_batches,
            steady.main_opaque_batches_max,
            steady.main_opaque_batches_latest,
            moving.base.main_opaque_batches_max,
            moving.base.main_opaque_batches_latest,
            runner.destination_acked_opaque_batches
        ));
    }

    let finite_pose = camera_translation.is_finite()
        && moving.total_distance_m.is_finite()
        && moving.actual_lap_distance_m.is_finite();
    if !finite_pose {
        issues.push("non-finite camera translation or route distance observed".to_owned());
    }

    let route_completed = moving.completed_route && finite_pose;
    if !route_completed {
        issues.push(format!(
            "spatial route incomplete ({:.2}/{:.2} m, laps={})",
            moving.actual_lap_distance_m, moving.target_lap_distance_m, moving.laps_completed
        ));
    }

    let monotonic_raw_seq = runner
        .raw_samples
        .windows(2)
        .all(|w| w[1].frame_seq > w[0].frame_seq);
    let cross_phase_counters_consistent = steady.end_clock_ns >= steady.start_clock_ns
        && moving.base.end_clock_ns >= moving.base.start_clock_ns
        && monotonic_raw_seq
        && runner
            .raw_samples
            .iter()
            .all(|s| s.dt_ms.is_finite() && s.dt_ms >= 0.0);
    if !cross_phase_counters_consistent {
        issues.push("cross-phase monotonic clock or sample consistency check failed".to_owned());
    }

    CorrectnessReport {
        passed: issues.is_empty(),
        terrain_loaded,
        render_batches_observed,
        route_completed,
        cross_phase_counters_consistent,
        issues,
    }
}

fn evaluate_validity(
    runner: &BenchRunner,
    manifest: &RunManifest,
    correctness: &CorrectnessReport,
    steady: &PhaseMetrics,
    moving: &MovingPhaseMetrics,
    termination: TerminationStatus,
) -> RunValidity {
    let mut reasons = Vec::new();
    let push = |reasons: &mut Vec<ValidityFailure>, code: &str, detail: String| {
        reasons.push(ValidityFailure {
            code: code.to_owned(),
            detail,
        });
    };

    if let Some(detail) = &runner.render_ack_timeout_detail {
        push(&mut reasons, "render_ack_timeout", detail.clone());
    }

    match termination {
        TerminationStatus::ControlledTimeout if runner.render_ack_timeout_detail.is_none() => {
            push(
                &mut reasons,
                "controlled_timeout",
                format!(
                    "exceeded wall-clock timeout {:.1}s",
                    runner.config.timeout_secs
                ),
            );
        }
        TerminationStatus::ControlledTimeout => {}
        TerminationStatus::EarlyExit => push(
            &mut reasons,
            "early_exit",
            "benchmark received window close or early AppExit before completion".to_owned(),
        ),
        TerminationStatus::Completed | TerminationStatus::CorrectnessFailed => {}
    }

    if steady.frames == 0 || moving.base.frames == 0 {
        push(
            &mut reasons,
            "empty_samples",
            format!(
                "missing phase samples (steady={}, moving={})",
                steady.frames, moving.base.frames
            ),
        );
    }

    if manifest.effective.focus_maintained == Some(false) {
        push(
            &mut reasons,
            "lost_focus",
            format!(
                "window lost focus during {} of {} measured frames",
                manifest.effective.focus_lost_frames, manifest.effective.focus_observed_frames
            ),
        );
    } else if runner.config.profile == BenchProfile::Formal
        && manifest.effective.focus_maintained.is_none()
    {
        push(
            &mut reasons,
            "lost_focus",
            "window focus could not be proven (no PrimaryWindow focus samples)".to_owned(),
        );
    }

    if manifest.effective.pbr_fallback_1x1
        || (manifest.effective.pbr_expected_maps > 0
            && manifest.effective.pbr_loaded_maps < manifest.effective.pbr_expected_maps)
    {
        push(
            &mut reasons,
            "asset_fallback",
            format!(
                "PBR texture atlas fallback or incomplete load (present={}, fallback_1x1={}, loaded={}/{})",
                manifest.effective.pbr_stats_present,
                manifest.effective.pbr_fallback_1x1,
                manifest.effective.pbr_loaded_maps,
                manifest.effective.pbr_expected_maps
            ),
        );
    }

    if runner.resolution_mismatch_frames > 0 {
        push(
            &mut reasons,
            "resolution_mismatch",
            format!(
                "resolution/internal-3D deviated in {}/{} measured frames ({})",
                runner.resolution_mismatch_frames,
                runner.resolution_observed_frames,
                runner
                    .first_resolution_mismatch
                    .as_deref()
                    .unwrap_or("unknown")
            ),
        );
    } else if let Some(expected_res) = manifest.requested.expected_resolution {
        match manifest.effective.window_physical {
            Some(actual) if actual == expected_res => {}
            Some(actual) => push(
                &mut reasons,
                "resolution_mismatch",
                format!(
                    "expected {}x{}, effective window {}x{}",
                    expected_res[0], expected_res[1], actual[0], actual[1]
                ),
            ),
            None => push(
                &mut reasons,
                "resolution_mismatch",
                format!(
                    "expected {}x{}, window physical resolution unavailable",
                    expected_res[0], expected_res[1]
                ),
            ),
        }
    } else if manifest.effective.window_physical == Some([0, 0])
        || (runner.config.profile == BenchProfile::Formal
            && manifest.effective.window_physical.is_none())
    {
        push(
            &mut reasons,
            "resolution_mismatch",
            "effective physical window resolution missing or zero".to_owned(),
        );
    }

    if runner.config.profile == BenchProfile::Formal && !moving.sufficient_samples {
        push(
            &mut reasons,
            "insufficient_samples",
            format!(
                "moving samples {} < formal minimum {} after {} lap(s)",
                moving.base.frames, runner.config.min_formal_samples, moving.laps_completed
            ),
        );
    }

    if !correctness.passed {
        push(
            &mut reasons,
            "correctness_failure",
            correctness.issues.join("; "),
        );
    }

    let is_valid = match runner.config.profile {
        BenchProfile::Formal => reasons.is_empty(),
        BenchProfile::Quick => {
            termination == TerminationStatus::Completed
                && correctness.passed
                && steady.frames > 0
                && moving.base.frames > 0
        }
    };
    let formal_acceptance_eligible = runner.config.profile == BenchProfile::Formal
        && reasons.is_empty()
        && !manifest.effective.burst_load_budget;

    RunValidity {
        is_valid,
        formal_acceptance_eligible,
        termination,
        failure_reasons: reasons,
    }
}

fn default_bench_report_path(profile: BenchProfile) -> PathBuf {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    PathBuf::from("saves")
        .join("benchmarks")
        .join(format!("bench-{}-{ms}.toml", profile.as_str()))
}

fn derive_raw_csv_path(report_path: &Path) -> PathBuf {
    let stem = report_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bench");
    let file_name = format!("{stem}.frames.csv");
    match report_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

fn write_bench_artifacts(
    report: &BenchReport,
    samples: &[RawFrameSample],
    report_path: &Path,
    csv_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = report_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create dir '{}' failed: {e}", parent.display()))?;
    }
    if let Some(parent) = csv_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create dir '{}' failed: {e}", parent.display()))?;
    }

    let mut csv = String::with_capacity(samples.len() * 144 + 256);
    csv.push_str("phase,lap,frame_seq,diag_completed_seq,timestamp_ns,dt_ms,diag_first_interval_ms,diag_main_cpu_ms,pos_x,pos_y,pos_z,lap_distance_m,total_distance_m,overshoot_m,focused,installed_total,unloaded_total,visible_meshes,main_batches,shadow_batches\n");
    for s in samples {
        let diag_seq = s
            .diag_completed_seq
            .map_or_else(String::new, |v| v.to_string());
        let diag_dt = s
            .diag_first_interval_ms
            .map_or_else(String::new, |v| format!("{v:.4}"));
        let diag_cpu = s
            .diag_main_cpu_ms
            .map_or_else(String::new, |v| format!("{v:.4}"));
        let focused_s = s.focused.map_or("", |b| if b { "true" } else { "false" });
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{:.6},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{}",
            s.phase,
            s.lap,
            s.frame_seq,
            diag_seq,
            s.timestamp_ns,
            s.dt_ms,
            diag_dt,
            diag_cpu,
            s.pos_m[0],
            s.pos_m[1],
            s.pos_m[2],
            s.lap_distance_m,
            s.total_distance_m,
            s.overshoot_m,
            focused_s,
            s.installed_total,
            s.unloaded_total,
            s.visible_meshes,
            s.main_batches,
            s.shadow_batches,
        );
    }
    fs::write(csv_path, csv)
        .map_err(|e| format!("write raw samples '{}' failed: {e}", csv_path.display()))?;

    let toml_text =
        toml::to_string_pretty(report).map_err(|e| format!("serialize BenchReport failed: {e}"))?;
    fs::write(report_path, toml_text)
        .map_err(|e| format!("write report '{}' failed: {e}", report_path.display()))?;
    Ok(())
}

fn format_opt_f64(val: Option<f64>, decimals: usize) -> String {
    match val {
        Some(v) => format!("{v:.decimals$}"),
        None => "MISSING".to_owned(),
    }
}

fn format_human_summary(report: &BenchReport, report_path: Option<&Path>) -> String {
    let m = &report.manifest;
    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "=== Verdantor Client Benchmark [{} | {}] ===",
        m.scenario_id,
        m.profile.as_str().to_uppercase()
    );
    let _ = writeln!(out, "scope_note          : {}", m.scope_note);
    let _ = writeln!(
        out,
        "validity            : valid={} | formal_eligible={} | termination={}",
        report.validity.is_valid,
        report.validity.formal_acceptance_eligible,
        report.validity.termination.as_str()
    );
    if !report.validity.failure_reasons.is_empty() {
        let joined: Vec<String> = report
            .validity
            .failure_reasons
            .iter()
            .map(|r| format!("{}: {}", r.code, r.detail))
            .collect();
        let _ = writeln!(out, "validity_failures   : {}", joined.join(" | "));
    }
    let _ = writeln!(
        out,
        "correctness         : passed={} | terrain={} | batches={} | route={} | counters={}",
        report.correctness.passed,
        report.correctness.terrain_loaded,
        report.correctness.render_batches_observed,
        report.correctness.route_completed,
        report.correctness.cross_phase_counters_consistent
    );
    if !report.correctness.issues.is_empty() {
        let _ = writeln!(
            out,
            "correctness_issues  : {}",
            report.correctness.issues.join(" | ")
        );
    }
    let _ = writeln!(
        out,
        "budget_mode         : requested={} | effective={} (burst_load_budget={})",
        m.requested.budget_mode, m.effective.budget_mode, m.effective.burst_load_budget
    );
    let _ = writeln!(
        out,
        "scenario_seed       : v{} | seed={}",
        m.scenario_version, m.effective.world_seed_hex
    );
    let _ = writeln!(
        out,
        "runner_identity     : commit={} | dirty={:?} | profile={} | features={:?}",
        m.runner_identity.git_commit.as_deref().unwrap_or("MISSING"),
        m.runner_identity.git_dirty,
        m.runner_identity.build_profile,
        m.runner_identity.build_features
    );
    let _ = writeln!(
        out,
        "lod_and_projection  : lod_max={} ({:.0}m) | quality={} | radius={} | proj={} fov={:?}",
        m.effective.lod_max,
        m.effective.effective_radius_m,
        m.effective.lod_quality,
        m.effective.radius_chunks,
        m.effective.projection_kind,
        m.effective.fov_y_deg
    );
    let _ = writeln!(
        out,
        "display_and_aa      : window={:?} ({:?}) | internal_3d={:?} ({}%) | res_mismatch={}/{} | aa={} | present_cfg={:?} | vsync_proven={:?} | focus={:?}",
        m.effective.window_physical,
        m.effective.window_mode,
        m.effective.internal_3d_resolution,
        m.effective.render_scale_percent,
        m.effective.resolution_mismatch_frames,
        m.effective.resolution_observed_frames,
        m.effective.anti_aliasing,
        m.effective.window_present_mode_configured,
        m.effective.vsync_proven_effective,
        m.effective.focus_maintained
    );
    let _ = writeln!(
        out,
        "gpu_and_pipeline    : adapter={:?} ({:?}) | driver={:?} | pipelined={} | preprocess={:?}",
        m.effective.gpu_adapter,
        m.effective.gpu_backend,
        m.effective.gpu_driver,
        m.effective.pipelined_rendering,
        m.effective.gpu_preprocessing
    );
    let _ = writeln!(
        out,
        "pbr_assets          : loaded={} | fallback_1x1={} | maps={}/{} | dims={:?}",
        m.effective.pbr_textures_loaded,
        m.effective.pbr_fallback_1x1,
        m.effective.pbr_loaded_maps,
        m.effective.pbr_expected_maps,
        m.effective.pbr_dims
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "[cold_load]");
    let _ = writeln!(
        out,
        "wall_ms             : {:.2} | installed={} | unloaded={}",
        report.cold_load.wall_ms,
        report.cold_load.chunks_installed,
        report.cold_load.chunks_unloaded
    );
    let _ = writeln!(
        out,
        "chunks_and_meshes   : loaded={} ({} uniform / {} mixed) | meshes={} {:?}",
        report.cold_load.loaded_chunks,
        report.cold_load.uniform_chunks,
        report.cold_load.mixed_chunks,
        report.cold_load.non_empty_meshes,
        report.cold_load.lod_meshes
    );
    let _ = writeln!(
        out,
        "memory              : voxel={:.2} MiB ({:.4} B/voxel) | gpu_geom={:.2} MiB | cpu_cache={:.2} MiB",
        report.cold_load.chunk_mib,
        report.cold_load.bytes_per_voxel,
        report.cold_load.gpu_geom_mib,
        report.cold_load.cpu_cache_mib
    );

    write_phase_summary(&mut out, "steady", &report.steady);
    write_phase_summary(&mut out, "moving", &report.moving.base);
    let _ = writeln!(
        out,
        "moving_route        : completed={} | laps={} | lap_dist={:.2}/{:.2} m | overshoot={:.2} m (total={:.2} m) | speed={:.1} m/s",
        report.moving.completed_route,
        report.moving.laps_completed,
        report.moving.actual_lap_distance_m,
        report.moving.target_lap_distance_m,
        report.moving.last_lap_overshoot_m,
        report.moving.total_overshoot_m,
        report.moving.speed_mps
    );
    let _ = writeln!(
        out,
        "moving_memory_peak  : gpu_geom_end={:.2} MiB | gpu_geom_peak={:.2} MiB | cpu_cache_peak={:.2} MiB",
        report.moving.gpu_geom_end_mib,
        report.moving.gpu_geom_peak_mib,
        report.moving.cpu_mesh_cache_peak_mib
    );

    if let Some(p) = report_path {
        let _ = writeln!(out, "artifact_report     : {}", p.display());
    }
    if let Some(raw) = report.raw_samples_path.as_deref() {
        let _ = writeln!(out, "artifact_raw_csv    : {raw}");
    }
    out
}

fn write_phase_summary(out: &mut String, name: &str, phase: &PhaseMetrics) {
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "[{name}] (frames={}, wall_ms={:.2}, tail_partial_ms={}, avg_fps={})",
        phase.frames,
        phase.wall_ms,
        format_opt_f64(phase.tail_partial_ms, 2),
        format_opt_f64(phase.avg_fps, 1)
    );
    match &phase.frame_time_ms {
        Some(ft) => {
            let _ = writeln!(
                out,
                "frame_time_ms       : mean={:.3} | p50={:.3} | p95={:.3} | p99={:.3} | max={:.3}",
                ft.mean_ms, ft.p50_ms, ft.p95_ms, ft.p99_ms, ft.max_ms
            );
        }
        None => {
            let _ = writeln!(out, "frame_time_ms       : MISSING (0 samples)");
        }
    }
    let _ = writeln!(
        out,
        "over_budget         : count={} | longest_streak={} | severe_long_frames={}",
        phase.over_budget_frames,
        phase.longest_over_budget_streak,
        phase.severe_long_frames.len()
    );
    let _ = writeln!(
        out,
        "streamed_chunks     : installed={} | unloaded={} | settled={}",
        phase.chunks_installed, phase.chunks_unloaded, phase.end_pipeline.is_settled
    );
    let _ = writeln!(
        out,
        "batches_and_end_q   : main_max={} | shadow_max={} | pending_pack={} | pending_install={} | superseded={}",
        phase.main_opaque_batches_max,
        phase.shadow_batches_max,
        phase.end_pipeline.pending_pack,
        phase.end_pipeline.pending_install,
        phase.end_pipeline.superseded
    );
}

#[inline]
const fn moving_target_distance(lod_max: u8) -> f32 {
    if lod_max > 0 {
        MOVING_TARGET_DISTANCE_LOD_M
    } else {
        MOVING_TARGET_DISTANCE_L0_M
    }
}

fn advance_bench_flight(camera: &mut Transform, speed_mps: f32, frame_ms: Option<f64>) -> f32 {
    // 严格按真实墙钟帧耗时推进位移，禁止单帧步长截断为慢帧提供“位移减免”。
    let dt = frame_ms.map_or(0.0, |ms| (ms.max(0.0) / 1000.0) as f32);
    let forward = Vec3::new(0.25, 0.0, -0.968_245_8).normalize();
    let dist = speed_mps * dt;
    camera.translation += forward * dist;
    dist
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

fn window_mode_label(mode: WindowMode) -> &'static str {
    match mode {
        WindowMode::BorderlessFullscreen(_) => "Borderless",
        WindowMode::Fullscreen(_, _) => "Fullscreen",
        WindowMode::Windowed => "Windowed",
    }
}

#[inline]
fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

const EDIT_BENCH_WARMUP_FRAMES: usize = 60;
const EDIT_BENCH_INTERVAL_FRAMES: usize = 10;
const EDIT_BENCH_SCULPT_RADIUS_M: f32 = 1.5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditBenchPhase {
    ColdLoad,
    Warmup,
    BlockEdits,
    WaitBlockBatches,
    SculptEdits,
    WaitFinish,
    Done,
}

struct PendingEditSample {
    seq: u64,
    frame_begin_ns: u64,
    cpu_edit_ms: f64,
    gpu_pack_swap_cpu_ms: f64,
    is_block: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct EditBenchSample {
    pub(crate) cpu_edit_ms: f64,
    pub(crate) gpu_pack_swap_cpu_ms: f64,
    pub(crate) render_schedule_ack_ms: f64,
}

#[derive(Resource)]
struct EditBenchRunner {
    phase: EditBenchPhase,
    pipelined_rendering: bool,
    content: Arc<ContentRegistry>,
    settled_ticks: usize,
    warmup_left: usize,
    cooldown_left: usize,
    frame_begin_ns: u64,
    block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    sculpt_ops: Vec<([f32; 3], i16, NaturalId)>,
    sculpt_idx: usize,
    pending: Option<PendingEditSample>,
    block_samples: Vec<EditBenchSample>,
    sculpt_samples: Vec<EditBenchSample>,
    block_main_batches: usize,
    block_shadow_batches: usize,
    edit_main_batches_max: usize,
    edit_shadow_batches_max: usize,
}

impl EditBenchRunner {
    fn new(pipelined_rendering: bool, content: Arc<ContentRegistry>) -> Self {
        Self {
            phase: EditBenchPhase::ColdLoad,
            pipelined_rendering,
            content,
            settled_ticks: 0,
            warmup_left: EDIT_BENCH_WARMUP_FRAMES,
            cooldown_left: 0,
            frame_begin_ns: 0,
            block_ops: Vec::with_capacity(12),
            block_idx: 0,
            sculpt_ops: Vec::with_capacity(6),
            sculpt_idx: 0,
            pending: None,
            block_samples: Vec::with_capacity(12),
            sculpt_samples: Vec::with_capacity(6),
            block_main_batches: 0,
            block_shadow_batches: 0,
            edit_main_batches_max: 0,
            edit_shadow_batches_max: 0,
        }
    }
}

pub struct EditBenchPlugin {
    pub pipelined_rendering: bool,
    pub content: Arc<ContentRegistry>,
}

impl Plugin for EditBenchPlugin {
    fn build(&self, app: &mut App) {
        let pipelined =
            self.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        if let Some(telemetry) = app.world().get_resource::<SharedRenderTelemetry>() {
            telemetry.0.set_bench_inventory_active(true);
        }
        app.insert_resource(EditBenchRunner::new(pipelined, Arc::clone(&self.content)))
            .add_systems(First, mark_edit_frame_begin)
            .add_systems(Update, step_edit_bench_update.in_set(ClientStep::Edit))
            .add_systems(Last, step_edit_bench_collect.before(OnAppExitSystems));
    }
}

fn mark_edit_frame_begin(
    mut runner: ResMut<EditBenchRunner>,
    telemetry: Res<SharedRenderTelemetry>,
) {
    runner.frame_begin_ns = telemetry.0.elapsed_ns();
}

#[expect(
    clippy::too_many_arguments,
    reason = "基准步进系统需在同一帧协调世界流、编辑与 GPU 替换"
)]
fn step_edit_bench_update(
    mut commands: Commands,
    mut runner: ResMut<EditBenchRunner>,
    cam_state: Res<CameraState>,
    shared_mat: Res<SharedTerrainMaterial>,
    telemetry: Res<SharedRenderTelemetry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
    mut light_volume: Option<ResMut<LightVolumeState>>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    let render = telemetry.0.snapshot();
    match runner.phase {
        EditBenchPhase::ColdLoad => {
            let visible = sync.visible_mesh_count();
            if sync.is_settled()
                && visible > 0
                && render.gpu_ready_meshes >= visible
                && render.main_opaque_batches > 0
            {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }

            if runner.settled_ticks >= 3 {
                let collider = streamer_host
                    .streamer
                    .as_ref()
                    .expect("编辑基准必须存在活跃 WorldStreamer")
                    .collider();
                let center_hit = collider
                    .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
                    .expect("近景地表命中以构建编辑基准目标");
                let vx = center_hit.place_voxel[0];
                let vz = center_hit.place_voxel[2];
                let mut col_y = [center_hit.place_voxel[1]; 3];
                for (i, dx) in [-1_i64, 0, 1].into_iter().enumerate() {
                    let rx = (vx + dx) as f32 * 0.5 + 0.25;
                    let rz = vz as f32 * 0.5 + 0.25;
                    if let Some(h) = collider.raycast([rx, 24.0, rz], [0.0, -1.0, 0.0], 32.0) {
                        col_y[i] = h.place_voxel[1];
                    }
                }
                let brick = runner
                    .content
                    .block_id_by_name("core:brick")
                    .expect("内容包必须包含 core:brick");
                let stone = runner
                    .content
                    .block_id_by_name("core:stone")
                    .expect("内容包必须包含 core:stone");
                let wood = runner
                    .content
                    .block_id_by_name("core:wood")
                    .expect("内容包必须包含 core:wood");
                let rock = TerrainPalette::from_registry(&runner.content)
                    .expect("内容包必须包含基础岩石材质")
                    .rock;

                runner.block_ops = vec![
                    ([vx - 1, col_y[0], vz], brick),
                    ([vx, col_y[1], vz], brick),
                    ([vx + 1, col_y[2], vz], brick),
                    ([vx - 1, col_y[0] + 1, vz], brick),
                    ([vx, col_y[1] + 1, vz], stone),
                    ([vx + 1, col_y[2] + 1, vz], brick),
                    ([vx - 1, col_y[0] + 2, vz], wood),
                    ([vx, col_y[1] + 2, vz], stone),
                    ([vx, col_y[1] + 1, vz], BLOCK_AIR),
                    ([vx - 1, col_y[0] + 2, vz], BLOCK_AIR),
                    ([vx + 1, col_y[2] + 2, vz], wood),
                    ([vx + 1, col_y[2] + 3, vz], brick),
                ];

                let sculpt_hit = collider
                    .raycast(
                        [center_hit.point_m[0] - 3.0, 24.0, center_hit.point_m[2]],
                        [0.0, -1.0, 0.0],
                        32.0,
                    )
                    .unwrap_or(center_hit);
                let sp = sculpt_hit.point_m;
                runner.sculpt_ops = vec![
                    (sp, 255, NaturalId(0)),
                    ([sp[0], sp[1] - 0.5, sp[2]], 255, NaturalId(0)),
                    ([sp[0], sp[1] - 0.5, sp[2]], -255, rock),
                    (sp, -255, rock),
                    ([sp[0], sp[1] + 0.5, sp[2]], -255, rock),
                    ([sp[0], sp[1] + 0.5, sp[2]], 255, NaturalId(0)),
                ];

                let look_target = cam_state.local_from_world([
                    center_hit.point_m[0] - 1.2,
                    center_hit.point_m[1] + 0.35,
                    center_hit.point_m[2],
                ]);
                let cam_pos = cam_state.local_from_world([
                    center_hit.point_m[0] - 0.5,
                    center_hit.point_m[1] + 3.8,
                    center_hit.point_m[2] + 7.2,
                ]);
                **camera = Transform::from_translation(cam_pos).looking_at(look_target, Vec3::Y);

                runner.phase = EditBenchPhase::Warmup;
                runner.warmup_left = EDIT_BENCH_WARMUP_FRAMES;
            }
        }
        EditBenchPhase::Warmup => {
            if runner.warmup_left > 0 {
                runner.warmup_left -= 1;
            } else if sync.is_settled() {
                runner.phase = EditBenchPhase::BlockEdits;
                runner.cooldown_left = 0;
            }
        }
        EditBenchPhase::BlockEdits => {
            if runner.pending.is_some() {
                return;
            }
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
                return;
            }
            if runner.block_idx < runner.block_ops.len() {
                let (voxel, block) = runner.block_ops[runner.block_idx];
                runner.block_idx += 1;
                submit_bench_edit(
                    &mut commands,
                    &mut runner,
                    &cam_state,
                    &shared_mat,
                    &telemetry,
                    &mut meshes,
                    &mut streamer_host,
                    &mut sync,
                    light_volume.as_deref_mut(),
                    true,
                    |s| s.edit_block(voxel, block),
                );
            } else {
                runner.phase = EditBenchPhase::WaitBlockBatches;
                runner.cooldown_left = 4;
            }
        }
        EditBenchPhase::WaitBlockBatches => {
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
            } else {
                runner.block_main_batches = render.main_opaque_batches;
                runner.block_shadow_batches = render.shadow_batches;
                runner.phase = EditBenchPhase::SculptEdits;
                runner.cooldown_left = 0;
            }
        }
        EditBenchPhase::SculptEdits => {
            if runner.pending.is_some() {
                return;
            }
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
                return;
            }
            if runner.sculpt_idx < runner.sculpt_ops.len() {
                let (center, delta, mat) = runner.sculpt_ops[runner.sculpt_idx];
                runner.sculpt_idx += 1;
                submit_bench_edit(
                    &mut commands,
                    &mut runner,
                    &cam_state,
                    &shared_mat,
                    &telemetry,
                    &mut meshes,
                    &mut streamer_host,
                    &mut sync,
                    light_volume.as_deref_mut(),
                    false,
                    |s| s.edit_natural_sphere(center, EDIT_BENCH_SCULPT_RADIUS_M, delta, mat),
                );
            } else {
                runner.phase = EditBenchPhase::WaitFinish;
                runner.cooldown_left = 6;
            }
        }
        EditBenchPhase::WaitFinish => {
            if runner.cooldown_left > 0 {
                runner.cooldown_left -= 1;
            }
        }
        EditBenchPhase::Done => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "共享编辑基准执行与当帧同步替换计时助手"
)]
fn submit_bench_edit(
    commands: &mut Commands,
    runner: &mut EditBenchRunner,
    cam_state: &CameraState,
    shared_mat: &SharedTerrainMaterial,
    telemetry: &SharedRenderTelemetry,
    meshes: &mut Assets<Mesh>,
    streamer_host: &mut StreamerHost,
    sync: &mut WorldSyncState,
    light_volume: Option<&mut LightVolumeState>,
    is_block: bool,
    op: impl FnOnce(&mut world::WorldStreamer) -> world::EditOutcome,
) {
    let t0 = Instant::now();
    let streamer = streamer_host
        .streamer
        .as_mut()
        .expect("编辑基准必须存在活跃 WorldStreamer");
    let outcome = op(streamer);
    let cpu_edit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(outcome.modified_voxels > 0, "编辑基准操作必须真实修改体素");
    let t1 = Instant::now();
    sync.apply_edit_lights_immediately(&outcome.updated_lights, commands, light_volume);
    sync.apply_edit_meshes_immediately(
        streamer,
        &outcome.updated_meshes,
        commands,
        meshes,
        shared_mat,
        cam_state.anchor,
    );
    let gpu_pack_swap_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let seq = telemetry
        .0
        .submitted_edit_seq
        .fetch_add(1, Ordering::Release)
        + 1;
    runner.pending = Some(PendingEditSample {
        seq,
        frame_begin_ns: runner.frame_begin_ns,
        cpu_edit_ms,
        gpu_pack_swap_cpu_ms,
        is_block,
    });
    runner.cooldown_left = EDIT_BENCH_INTERVAL_FRAMES;
}

fn step_edit_bench_collect(
    mut runner: ResMut<EditBenchRunner>,
    telemetry: Res<SharedRenderTelemetry>,
    view_config: Res<ViewConfig>,
    render_scale: Option<Res<RenderScalePresenter>>,
    camera: Query<(Has<DepthPrepass>, Has<OcclusionCulling>), With<FlyCamera>>,
    windows: Query<&Window>,
    mut exit: MessageWriter<AppExit>,
) {
    let render = telemetry.0.snapshot();
    if matches!(
        runner.phase,
        EditBenchPhase::BlockEdits
            | EditBenchPhase::WaitBlockBatches
            | EditBenchPhase::SculptEdits
            | EditBenchPhase::WaitFinish
    ) {
        runner.edit_main_batches_max = runner.edit_main_batches_max.max(render.main_opaque_batches);
        runner.edit_shadow_batches_max = runner.edit_shadow_batches_max.max(render.shadow_batches);
    }

    if let Some(pending) = &runner.pending
        && telemetry.0.render_ack_edit_seq.load(Ordering::Acquire) >= pending.seq
    {
        let done_ns = telemetry.0.render_ack_edit_ns.load(Ordering::Acquire);
        let render_schedule_ack_ms =
            done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
        let sample = EditBenchSample {
            cpu_edit_ms: pending.cpu_edit_ms,
            gpu_pack_swap_cpu_ms: pending.gpu_pack_swap_cpu_ms,
            render_schedule_ack_ms,
        };
        if pending.is_block {
            runner.block_samples.push(sample);
        } else {
            runner.sculpt_samples.push(sample);
        }
        runner.pending = None;
    }

    if runner.phase == EditBenchPhase::WaitFinish
        && runner.cooldown_left == 0
        && runner.pending.is_none()
    {
        let (width, height, window_mode) = windows.single().map_or((1280, 720, "Windowed"), |w| {
            (
                w.physical_width(),
                w.physical_height(),
                window_mode_label(w.mode),
            )
        });
        let (scale, anti_aliasing) = render_scale
            .as_deref()
            .map_or((RenderScale::Scale100, AntiAliasing::default()), |p| {
                (p.scale, p.anti_aliasing)
            });
        let (depth_prepass, occlusion_culling) = camera.single().unwrap_or((false, false));
        print_edit_report(
            &runner,
            &render,
            *view_config,
            (width, height),
            window_mode,
            scale,
            anti_aliasing,
            depth_prepass,
            occlusion_culling,
        );
        runner.phase = EditBenchPhase::Done;
        telemetry.0.set_bench_inventory_active(false);
        exit.write(AppExit::Success);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "编辑基准报告汇总场景、硬件、抗锯齿与采样分组统计"
)]
fn print_edit_report(
    runner: &EditBenchRunner,
    render: &RenderSnapshot,
    view_config: ViewConfig,
    resolution: (u32, u32),
    window_mode: &str,
    render_scale: RenderScale,
    anti_aliasing: AntiAliasing,
    depth_prepass: bool,
    occlusion_culling: bool,
) {
    let (gpu_name, backend) = render
        .adapter
        .as_ref()
        .map_or(("unknown", "unknown"), |(n, b)| (n.as_str(), b.as_str()));
    let (render_w, render_h) = scaled_3d_size(resolution, render_scale);
    println!("=== Verdantor Client Edit Latency Benchmark ===");
    println!(
        "lod_max             : {} ({:.0} m effective, radius={})",
        view_config.lod_max,
        view_config.effective_radius_meters(),
        view_config.radius_chunks
    );
    println!(
        "window_resolution   : {}x{} ({window_mode})",
        resolution.0, resolution.1
    );
    println!(
        "render_scale        : {}% ({render_w}x{render_h})",
        render_scale.percent()
    );
    println!("anti_aliasing       : {}", anti_aliasing.label());
    println!(
        "depth_prepass       : {} | occlusion_culling={}",
        depth_prepass, occlusion_culling
    );
    println!("gpu_adapter         : {gpu_name} ({backend})");
    println!("pipelined_rendering : {}", runner.pipelined_rendering);
    println!(
        "ack_endpoint        : RenderSystems::PostCleanup (global extract seq; uncoupled from mesh version / swapchain present)"
    );
    println!();

    print_edit_group("block_edits", &runner.block_samples);
    println!(
        "block_wall_batches  : main_opaque_batches={} (max={}) | shadow_batches={} (max={})",
        runner.block_main_batches,
        runner.edit_main_batches_max,
        runner.block_shadow_batches,
        runner.edit_shadow_batches_max
    );
    println!();
    print_edit_group("sculpt_edits", &runner.sculpt_samples);
    println!(
        "post_edit_batches   : main_opaque_batches={} (bins={}) | shadow_batches={} ({} views)",
        render.main_opaque_batches,
        render.main_opaque_bins,
        render.shadow_batches,
        render.shadow_views
    );
}

pub(crate) fn print_edit_group(name: &str, samples: &[EditBenchSample]) {
    let cpu: Vec<f64> = samples.iter().map(|s| s.cpu_edit_ms).collect();
    let swap: Vec<f64> = samples.iter().map(|s| s.gpu_pack_swap_cpu_ms).collect();
    let ack: Vec<f64> = samples.iter().map(|s| s.render_schedule_ack_ms).collect();
    println!("[{name}] (ops={})", samples.len());
    match (summarize(&cpu), summarize(&swap), summarize(&ack)) {
        (Some(cpu_s), Some(swap_s), Some(ack_s)) => {
            println!(
                "cpu_edit_ms            : median={:.3} | p95={:.3} | max={:.3}",
                cpu_s.p50_ms, cpu_s.p95_ms, cpu_s.max_ms
            );
            println!(
                "gpu_pack_swap_cpu_ms   : median={:.3} | p95={:.3} | max={:.3}",
                swap_s.p50_ms, swap_s.p95_ms, swap_s.max_ms
            );
            println!(
                "render_schedule_ack_ms : median={:.3} | p95={:.3} | max={:.3}",
                ack_s.p50_ms, ack_s.p95_ms, ack_s.max_ms
            );
        }
        _ => {
            println!("cpu_edit_ms            : MISSING (0 samples)");
            println!("gpu_pack_swap_cpu_ms   : MISSING (0 samples)");
            println!("render_schedule_ack_ms : MISSING (0 samples)");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use bevy::window::{PresentMode, WindowResolution};
    use world::LodCoord;

    use super::*;
    use crate::world_sync::RenderTelemetry;

    struct TempBenchDir(PathBuf);

    impl TempBenchDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "verdantor_bench_test_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempBenchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct BenchHarnessOpts {
        config: BenchConfig,
        focused: bool,
        window_res: Option<(u32, u32)>,
        pbr_stats: Option<PbrAtlasStats>,
        visible_mesh: bool,
        main_batches: usize,
        with_diag: bool,
    }

    impl Default for BenchHarnessOpts {
        fn default() -> Self {
            let mut cfg = BenchConfig::for_profile(BenchProfile::Formal, 4, 48.0);
            cfg.steady_secs = 2.0;
            cfg.warmup_frames = 3;
            cfg.expected_resolution = Some((1280, 720));
            cfg.write_artifacts = false;
            Self {
                config: cfg,
                focused: true,
                window_res: Some((1280, 720)),
                pbr_stats: Some(PbrAtlasStats {
                    width: 1024,
                    height: 1024,
                    layer_count: 15,
                    mip_level_count: 11,
                    vram_bytes: 251_658_180,
                    loaded_maps: 60,
                    expected_maps: 60,
                    from_pack_dir: true,
                    build_ms: 12.0,
                }),
                visible_mesh: true,
                main_batches: 1,
                with_diag: true,
            }
        }
    }

    #[derive(Resource, Default)]
    struct StreamObserved {
        samples: Vec<(BenchPhase, Vec3, f32, usize)>,
    }

    fn observe_stream_step(
        runner: Res<BenchRunner>,
        camera: Single<&Transform, With<FlyCamera>>,
        exits: Res<Messages<AppExit>>,
        mut obs: ResMut<StreamObserved>,
    ) {
        obs.samples.push((
            runner.phase,
            camera.translation,
            runner.lap_distance_m,
            exits.len(),
        ));
    }

    fn build_headless_bench_app(
        opts: BenchHarnessOpts,
        outcome: Arc<Mutex<Option<BenchOutcome>>>,
    ) -> App {
        let mut app = App::new();
        let telemetry = Arc::new(RenderTelemetry::default());
        telemetry.clock_epoch.get_or_init(Instant::now);
        telemetry
            .main_opaque_batches
            .store(opts.main_batches, Ordering::Relaxed);
        telemetry.shadow_batches.store(4, Ordering::Relaxed);
        telemetry
            .gpu_ready_meshes
            .store(usize::from(opts.visible_mesh), Ordering::Relaxed);
        telemetry
            .gpu_geom_bytes
            .store(if opts.visible_mesh { 4096 } else { 0 }, Ordering::Relaxed);

        let mut sync = WorldSyncState::new(opts.config.max_throughput);
        if opts.visible_mesh {
            sync.seed_test_installed_bytes(LodCoord::new(0, voxel::ChunkCoord::new(0, 0, 0)), 4096);
        }
        sync.set_active_world(None, opts.config.world_seed_requested);

        app.add_plugins(MinimalPlugins)
            .configure_sets(
                Update,
                (
                    ClientStep::Menu,
                    ClientStep::Look,
                    ClientStep::Move,
                    ClientStep::Rebase,
                    ClientStep::Stream,
                    ClientStep::Edit,
                    ClientStep::Hud,
                )
                    .chain(),
            )
            .init_resource::<ButtonInput<KeyCode>>()
            .insert_resource(sync)
            .insert_resource(SharedRenderTelemetry(telemetry))
            .insert_resource(opts.config.view_config)
            .insert_resource(CameraState::from_pose(
                false,
                opts.config.start_pos,
                opts.config.start_yaw,
                opts.config.start_pitch,
            ))
            .insert_resource(
                RenderScalePresenter::new(opts.config.render_scale)
                    .with_anti_aliasing(opts.config.anti_aliasing),
            )
            .insert_resource(StreamObserved::default());

        if let Some(pbr) = opts.pbr_stats {
            app.insert_resource(pbr);
        }
        if opts.with_diag {
            app.add_plugins(crate::diagnostics::DiagnosticsPlugin);
        }

        let cam_state = app.world().resource::<CameraState>();
        let local_pos = cam_state.local_from_world(opts.config.start_pos);
        app.world_mut().spawn((
            FlyCamera,
            DepthPrepass,
            Projection::Perspective(PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                near: 0.25,
                far: opts.config.view_config.far_clip(),
                ..default()
            }),
            Transform::from_translation(local_pos),
        ));

        if let Some((w, h)) = opts.window_res {
            app.world_mut().spawn((
                PrimaryWindow,
                Window {
                    focused: opts.focused,
                    mode: WindowMode::Windowed,
                    present_mode: if opts.config.vsync_requested {
                        PresentMode::AutoVsync
                    } else {
                        PresentMode::AutoNoVsync
                    },
                    resolution: WindowResolution::new(w, h).with_scale_factor_override(1.0),
                    ..default()
                },
            ));
        }

        app.add_plugins(BenchPlugin {
            config: opts.config,
            outcome,
        })
        .add_systems(Update, observe_stream_step.in_set(ClientStep::Stream));

        {
            let mut runner = app.world_mut().resource_mut::<BenchRunner>();
            runner.test_clock_ns = Some(0);
            runner.test_assume_settled = opts.visible_mesh;
        }
        app
    }

    fn step_app_with_dt(app: &mut App, dt_ns: u64) {
        {
            let mut runner = app.world_mut().resource_mut::<BenchRunner>();
            let cur = runner.test_clock_ns.unwrap_or(0);
            runner.test_clock_ns = Some(cur + dt_ns);
        }
        app.update();
    }

    fn run_until_done(app: &mut App, dt_ns: u64, max_steps: usize) -> usize {
        let mut steps = 0;
        let mut prev_phase = app.world().resource::<BenchRunner>().phase;
        while app.world().resource::<BenchRunner>().phase != BenchPhase::Done && steps < max_steps {
            step_app_with_dt(app, dt_ns);
            steps += 1;
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase != prev_phase {
                prev_phase = phase;
            }
        }
        steps
    }

    #[test]
    fn summarize_returns_none_on_empty_and_exact_percentiles_on_non_empty() {
        assert!(summarize(&[]).is_none());
        let data: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        let s = summarize(&data).expect("non-empty summary");
        assert_eq!(s.samples, 100);
        assert!((s.p50_ms - 50.0).abs() < 1e-9);
        assert!((s.p95_ms - 95.0).abs() < 1e-9);
        assert!((s.p99_ms - 99.0).abs() < 1e-9);
        assert!((s.max_ms - 100.0).abs() < 1e-9);
    }

    #[test]
    fn advance_bench_flight_uses_unclamped_wall_clock_dt() {
        let mut tf = Transform::default();
        assert_eq!(advance_bench_flight(&mut tf, 48.0, None), 0.0);
        assert_eq!(tf.translation, Vec3::ZERO);

        let stutter_dist = advance_bench_flight(&mut tf, 48.0, Some(250.0));
        assert!((stutter_dist - 12.0).abs() < 1e-4);
        assert!((tf.translation.length() - 12.0).abs() < 1e-4);

        let normal_dist = advance_bench_flight(&mut tf, 48.0, Some(8.0));
        assert!((normal_dist - 0.384).abs() < 1e-4);
    }

    #[test]
    fn equivalent_stepping_across_60_225_240_300_fps_and_1s_stall_isolates_phases_and_matches_csv()
    {
        let dir = TempBenchDir::new("fps_equiv");

        for fps in [60_u64, 225, 240, 300] {
            let dt_ns = 1_000_000_000 / fps;
            let report_path = dir.0.join(format!("bench_{fps}fps.toml"));
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 2.0;
            opts.config.min_formal_samples = 100;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());

            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));

            // 模拟预热期发生 5 次安装、2 次卸载，必须严格隔离不得渗入稳态或移动段。
            let mut injected_warmup = false;
            let mut injected_steady = false;
            let mut injected_moving = false;
            for _ in 0..3_000 {
                let phase = app.world().resource::<BenchRunner>().phase;
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::StableWarmup && !injected_warmup {
                    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                    sync.chunks_installed_total += 5;
                    sync.chunks_unloaded_total += 2;
                    injected_warmup = true;
                } else if phase == BenchPhase::StableMeasure && !injected_steady {
                    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                    sync.chunks_installed_total += 3;
                    sync.chunks_unloaded_total += 1;
                    injected_steady = true;
                } else if phase == BenchPhase::MovingMeasure && !injected_moving {
                    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                    sync.chunks_installed_total += 17;
                    sync.chunks_unloaded_total += 9;
                    injected_moving = true;
                }
                step_app_with_dt(&mut app, dt_ns);
            }

            let out = outcome.lock().unwrap().take().expect("bench outcome");
            assert!(out.is_valid, "{fps} FPS formal run must be valid");
            assert!(out.exit_success);
            let csv_path = out.raw_samples_path.expect("csv path");

            let toml_text = fs::read_to_string(&report_path).unwrap();
            let parsed: toml::Value = toml::from_str(&toml_text).unwrap();
            assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
            assert_eq!(parsed["steady"]["chunks_installed"].as_integer(), Some(3));
            assert_eq!(parsed["steady"]["chunks_unloaded"].as_integer(), Some(1));
            assert_eq!(
                parsed["moving"]["base"]["chunks_installed"].as_integer(),
                Some(17)
            );
            assert_eq!(
                parsed["moving"]["base"]["chunks_unloaded"].as_integer(),
                Some(9)
            );
            assert_eq!(parsed["moving"]["laps_completed"].as_integer(), Some(1));
            let lap_dist = parsed["moving"]["actual_lap_distance_m"]
                .as_float()
                .unwrap();
            assert!(
                (128.0..129.0).contains(&lap_dist),
                "{fps} FPS must finish exact 128m route, got {lap_dist}"
            );

            // 验证官方起点未被预热改变。
            let mpose = parsed["manifest"]["effective"]["moving_start_pose"]
                .as_array()
                .unwrap();
            assert!(
                (mpose[0].as_float().unwrap() - f64::from(CameraState::DEFAULT_SPAWN_POS[0])).abs()
                    < 1e-4
            );

            // 从原始 CSV 复算稳态和移动分位数与 TOML 严格一致，且 sum(dt_ms) == wall_ms。
            let csv_text = fs::read_to_string(&csv_path).unwrap();
            let mut steady_csv = Vec::new();
            let mut moving_csv = Vec::new();
            for line in csv_text.lines().skip(1) {
                let cols: Vec<&str> = line.split(',').collect();
                let dt: f64 = cols[5].parse().unwrap();
                match cols[0] {
                    "steady" => steady_csv.push(dt),
                    "moving" => moving_csv.push(dt),
                    other => panic!("unexpected phase in csv: {other}"),
                }
            }
            let s_sum = summarize(&steady_csv).unwrap();
            let m_sum = summarize(&moving_csv).unwrap();
            let steady_wall: f64 = steady_csv.iter().sum();
            let moving_wall: f64 = moving_csv.iter().sum();
            assert!(
                (parsed["steady"]["wall_ms"].as_float().unwrap() - steady_wall).abs() < 1e-3,
                "steady wall_ms must match sum(dt_ms)"
            );
            assert!(
                (parsed["moving"]["base"]["wall_ms"].as_float().unwrap() - moving_wall).abs()
                    < 1e-3,
                "moving wall_ms must match sum(dt_ms)"
            );
            assert!(
                (parsed["steady"]["frame_time_ms"]["p99_ms"]
                    .as_float()
                    .unwrap()
                    - s_sum.p99_ms)
                    .abs()
                    < 1e-4
            );
            assert!(
                (parsed["moving"]["base"]["frame_time_ms"]["p99_ms"]
                    .as_float()
                    .unwrap()
                    - m_sum.p99_ms)
                    .abs()
                    < 1e-4
            );
        }

        // 终点前（100m 处）注入 1.0 秒停顿：48 m/s * 1.0s = +48m -> 148m (overshoot ~20m)。
        let stall_report = dir.0.join("bench_1s_stall.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.steady_secs = 1.0;
        opts.config.min_formal_samples = 10;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(stall_report.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let dt_60 = 16_666_667_u64;
        let mut stalled = false;
        for _ in 0..1_000 {
            let (phase, dist) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.lap_distance_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !stalled && dist >= 100.0 {
                stalled = true;
                step_app_with_dt(&mut app, 1_000_000_000);
            } else {
                step_app_with_dt(&mut app, dt_60);
            }
        }
        assert!(stalled);
        let out = outcome.lock().unwrap().take().expect("stall outcome");
        assert!(out.is_valid);
        let toml_text = fs::read_to_string(&stall_report).unwrap();
        let parsed: toml::Value = toml::from_str(&toml_text).unwrap();
        let actual_dist = parsed["moving"]["actual_lap_distance_m"]
            .as_float()
            .unwrap();
        let overshoot = parsed["moving"]["last_lap_overshoot_m"].as_float().unwrap();
        assert!(actual_dist >= 147.9 && overshoot >= 19.9);
        assert_eq!(
            parsed["moving"]["base"]["severe_long_frames"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        // ClientStep::Stream 必须在 SettlingDestination/Done 前观测到包含 1s 长帧后的位置且当时尚未退出。
        let obs = &app.world().resource::<StreamObserved>().samples;
        let last_settling_stream = obs
            .iter()
            .rev()
            .find(|(p, _, _, _)| *p == BenchPhase::SettlingDestination)
            .expect("settling destination stream sample");
        assert!(last_settling_stream.2 >= 147.9);
        assert_eq!(last_settling_stream.3, 0);
    }

    #[test]
    fn cross_boundary_intra_frame_stalls_and_timeout_settle_cleanly_without_leakage() {
        #[derive(Resource, Default)]
        struct BoundaryInjectState {
            inject_warmup_end: bool,
            inject_steady_end: bool,
            inject_dest_stall: bool,
            stream_install_on_dest: bool,
            inject_moving_timeout: bool,
            stream_before_timeout_done: bool,
        }

        fn inject_post_move_boundaries(
            mut state: ResMut<BoundaryInjectState>,
            mut runner: ResMut<BenchRunner>,
        ) {
            // 1. 预热末帧 Move 之后、Last 切 StableAnchor 前注入 1s 停顿。
            if !state.inject_warmup_end
                && runner.phase == BenchPhase::StableWarmup
                && runner.warmup_left == 0
            {
                let cur = runner.test_clock_ns.unwrap_or(0);
                runner.test_clock_ns = Some(cur + 1_000_000_000);
                state.inject_warmup_end = true;
            }
            // 2. 稳态末帧 Move 刚闭窗切到 MovingAnchor 的当帧注入 1s 帧内停顿。
            if !state.inject_steady_end && runner.phase == BenchPhase::MovingAnchor {
                let cur = runner.test_clock_ns.unwrap_or(0);
                runner.test_clock_ns = Some(cur + 1_000_000_000);
                state.inject_steady_end = true;
            }
            // 3. 到达终点 Move 当帧且在 ClientStep::Stream 已过之后标记已完成流式模拟。
            if state.inject_dest_stall && runner.phase == BenchPhase::SettlingDestination {
                state.stream_install_on_dest = true;
            }
            // 4. 飞行中段 Move 之后、Last 之前注入 2s 帧内停顿触发受控超时。
            if state.inject_moving_timeout
                && runner.phase == BenchPhase::MovingMeasure
                && runner.lap_distance_m >= 80.0
            {
                let cur = runner.test_clock_ns.unwrap_or(0);
                runner.test_clock_ns = Some(cur + 2_000_000_000);
                state.inject_moving_timeout = false;
            }
        }

        fn simulate_stream_after_move(
            mut state: ResMut<BoundaryInjectState>,
            runner: Res<BenchRunner>,
            mut sync: ResMut<WorldSyncState>,
        ) {
            if state.inject_dest_stall
                && runner.phase == BenchPhase::SettlingDestination
                && !state.stream_install_on_dest
            {
                // 模拟终点当帧 Move 之后 ClientStep::Stream 新安装 2 个区块与卸载 1 个区块：
                // 绝不得混入已于 Move 边界结算的 moving 阶段统计中。
                sync.chunks_installed_total += 2;
                sync.chunks_unloaded_total += 1;
            }
            if state.inject_moving_timeout
                && runner.phase == BenchPhase::MovingMeasure
                && runner.lap_distance_m >= 80.0
                && !state.stream_before_timeout_done
            {
                // 模拟超时当帧 Move 之后、Last 之前 ClientStep::Stream 新增安装/卸载：
                // 超时结算必须沿用末次 Move 边界快照，严禁被后续 Stream 污染。
                sync.chunks_installed_total += 4;
                sync.chunks_unloaded_total += 2;
                state.stream_before_timeout_done = true;
            }
        }

        let dir = TempBenchDir::new("boundary_clean");
        let report_path = dir.0.join("boundary.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.warmup_frames = 3;
        opts.config.steady_secs = 0.1;
        opts.config.min_formal_samples = 10;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.init_resource::<BoundaryInjectState>().add_systems(
            Update,
            (
                simulate_stream_after_move.in_set(ClientStep::Stream),
                inject_post_move_boundaries.in_set(ClientStep::Edit),
            ),
        );

        let dt_60 = 16_666_667_u64;
        for _ in 0..1_000 {
            let (phase, dist) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.lap_distance_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure
                && dist >= 100.0
                && !app
                    .world()
                    .resource::<BoundaryInjectState>()
                    .inject_dest_stall
            {
                // 在冲线帧 Move 之前注入 1s 停顿：该帧 dt_ms >= 1000ms 并以终点样本闭窗。
                app.world_mut()
                    .resource_mut::<BoundaryInjectState>()
                    .inject_dest_stall = true;
                step_app_with_dt(&mut app, 1_000_000_000);
                continue;
            }
            step_app_with_dt(&mut app, dt_60);
        }

        let state = app.world().resource::<BoundaryInjectState>();
        assert!(
            state.inject_warmup_end
                && state.inject_steady_end
                && state.inject_dest_stall
                && state.stream_install_on_dest
        );
        let out = outcome.lock().unwrap().take().expect("boundary outcome");
        assert!(out.is_valid);
        let r = app.world().resource::<BenchRunner>();
        // 1. 预热末帧 1s 停顿绝不渗入稳态。
        assert!(
            r.steady.ms.iter().all(|&ms| ms < 50.0),
            "warmup stall leaked into steady: {:?}",
            r.steady.ms
        );
        // 2. 稳态末帧 Move 后的 1s 停顿绝不污染飞行首步位移与首样本时长。
        assert!(
            r.moving.ms[0] < 50.0,
            "steady-end stall leaked into first moving dt_ms: {}",
            r.moving.ms[0]
        );
        let first_moving_row = r
            .raw_samples
            .iter()
            .find(|s| s.phase == "moving")
            .expect("first moving row");
        assert!(
            first_moving_row.lap_distance_m < 2.0,
            "steady-end stall leaked into flight step 1: {}",
            first_moving_row.lap_distance_m
        );
        // 3. 终点停顿进入 moving 末行样本，且 TOML chunks_installed/unloaded 与末行 CSV 严格同边界一致（不含 Stream 后增）。
        let last_moving_row = r
            .raw_samples
            .iter()
            .rfind(|s| s.phase == "moving")
            .expect("last moving row");
        assert!(last_moving_row.dt_ms >= 1000.0);
        assert_eq!(last_moving_row.frame_seq, r.moving.end_seq.unwrap());
        assert_eq!(
            r.moving.accum_installed,
            last_moving_row
                .installed_total
                .saturating_sub(r.moving.install_start)
        );
        assert_eq!(
            r.moving.accum_unloaded,
            last_moving_row
                .unloaded_total
                .saturating_sub(r.moving.unload_start)
        );
        let toml_text = fs::read_to_string(&report_path).unwrap();
        let parsed: toml::Value = toml::from_str(&toml_text).unwrap();
        assert_eq!(
            parsed["moving"]["base"]["chunks_installed"]
                .as_integer()
                .unwrap() as u64,
            r.moving.accum_installed
        );
        assert!(parsed["moving"]["base"].get("tail_partial_ms").is_none());
        let steady_sum: f64 = r.steady.ms.iter().sum();
        let moving_sum: f64 = r.moving.ms.iter().sum();
        assert!((r.steady.accum_wall_ms - steady_sum).abs() < 1e-3);
        assert!((r.moving.accum_wall_ms - moving_sum).abs() < 1e-3);

        // 4. 帧内触发受控超时：残余时长进 tail_partial_ms，绝不生成重复 frame_seq 或提前进位移完赛。
        let outcome_to = Arc::new(Mutex::new(None));
        let to_path = dir.0.join("boundary_timeout.toml");
        let mut opts_to = BenchHarnessOpts::default();
        opts_to.config.warmup_frames = 3;
        opts_to.config.steady_secs = 0.05;
        opts_to.config.timeout_secs = 2.5;
        opts_to.config.write_artifacts = true;
        opts_to.config.output_path = Some(to_path.clone());
        let mut app_to = build_headless_bench_app(opts_to, Arc::clone(&outcome_to));
        app_to
            .insert_resource(BoundaryInjectState {
                inject_warmup_end: true,
                inject_steady_end: true,
                inject_moving_timeout: true,
                ..Default::default()
            })
            .add_systems(
                Update,
                (
                    simulate_stream_after_move.in_set(ClientStep::Stream),
                    inject_post_move_boundaries.in_set(ClientStep::Edit),
                ),
            );
        run_until_done(&mut app_to, dt_60, 400);
        let to_state = app_to.world().resource::<BoundaryInjectState>();
        assert!(!to_state.inject_moving_timeout && to_state.stream_before_timeout_done);
        let out_to = outcome_to.lock().unwrap().take().expect("timeout outcome");
        assert_eq!(out_to.termination, TerminationStatus::ControlledTimeout);
        let r_to = app_to.world().resource::<BenchRunner>();
        assert!(
            r_to.moving.ms.iter().all(|&ms| ms < 50.0),
            "timeout tail must not enter completed samples: {:?}",
            r_to.moving.ms
        );
        assert!(
            r_to.moving.tail_partial_ms.is_some_and(|t| t >= 1999.0),
            "tail_partial_ms={:?}",
            r_to.moving.tail_partial_ms
        );
        assert!(
            r_to.raw_samples
                .windows(2)
                .all(|w| w[1].frame_seq > w[0].frame_seq)
        );
        assert!(r_to.lap_distance_m < 128.0);
        let last_moving_to = r_to
            .raw_samples
            .iter()
            .rfind(|s| s.phase == "moving")
            .expect("last moving row on timeout");
        let parsed_to: toml::Value =
            toml::from_str(&fs::read_to_string(&to_path).unwrap()).unwrap();
        assert!(!parsed_to["moving"]["completed_route"].as_bool().unwrap());
        assert_eq!(
            parsed_to["moving"]["base"]["chunks_installed"]
                .as_integer()
                .unwrap() as u64,
            last_moving_to
                .installed_total
                .saturating_sub(r_to.moving.install_start)
        );
        assert_eq!(
            parsed_to["moving"]["base"]["chunks_unloaded"]
                .as_integer()
                .unwrap() as u64,
            last_moving_to
                .unloaded_total
                .saturating_sub(r_to.moving.unload_start)
        );
        assert!(
            app_to
                .world()
                .resource::<WorldSyncState>()
                .chunks_installed_total
                > last_moving_to.installed_total
        );
        assert!(
            parsed_to["moving"]["base"]["tail_partial_ms"]
                .as_float()
                .unwrap()
                >= 1999.0
        );
        let moving_to_sum: f64 = r_to.moving.ms.iter().sum();
        assert!((r_to.moving.accum_wall_ms - moving_to_sum).abs() < 1e-3);

        // 5. 早退同样保留 tail_partial_ms、严格单调无重复帧号且不篡改完赛判定。
        let outcome_ee = Arc::new(Mutex::new(None));
        let mut opts_ee = BenchHarnessOpts::default();
        opts_ee.config.steady_secs = 0.05;
        let mut app_ee = build_headless_bench_app(opts_ee, Arc::clone(&outcome_ee));
        app_ee.init_resource::<BoundaryInjectState>().add_systems(
            Update,
            (|mut runner: ResMut<BenchRunner>| {
                if runner.phase == BenchPhase::MovingMeasure && runner.lap_distance_m >= 60.0 {
                    let cur = runner.test_clock_ns.unwrap_or(0);
                    runner.test_clock_ns = Some(cur + 40_000_000);
                }
            })
            .in_set(ClientStep::Edit),
        );
        for _ in 0..300 {
            let (phase, dist) = {
                let r = app_ee.world().resource::<BenchRunner>();
                (r.phase, r.lap_distance_m)
            };
            if phase == BenchPhase::MovingMeasure && dist >= 60.0 {
                app_ee.world_mut().write_message(AppExit::Success);
                step_app_with_dt(&mut app_ee, dt_60);
                break;
            }
            step_app_with_dt(&mut app_ee, dt_60);
        }
        let out_ee = outcome_ee.lock().unwrap().take().expect("early outcome");
        assert_eq!(out_ee.termination, TerminationStatus::EarlyExit);
        let r_ee = app_ee.world().resource::<BenchRunner>();
        assert!(r_ee.moving.tail_partial_ms.is_some_and(|t| t >= 39.0));
        assert!(
            r_ee.raw_samples
                .windows(2)
                .all(|w| w[1].frame_seq > w[0].frame_seq)
        );
        assert!(r_ee.lap_distance_m < 128.0);
    }

    #[test]
    fn diag_spike_seq_aligns_with_frame_diagnostics_and_destination_waits_for_render_ack() {
        use std::time::Duration;

        let dir = TempBenchDir::new("diag_align");
        let report_path = dir.0.join("diag_align.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.warmup_frames = 65;
        opts.config.steady_secs = 0.2;
        opts.config.min_formal_samples = 10;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;

        let dt_60 = 16_666_667_u64;
        let mut injected_spike = false;
        let mut observed_waiting_ack = false;
        let mut frozen_len_on_dest = None;
        for _ in 0..1_000 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !injected_spike {
                let mut timer = app
                    .world_mut()
                    .resource_mut::<crate::diagnostics::MainCpuFrameTimer>();
                timer.rewind_prev_first(Duration::from_millis(65));
                step_app_with_dt(&mut app, 65_000_000);
                injected_spike = true;
                continue;
            }
            if phase == BenchPhase::SettlingDestination && !observed_waiting_ack {
                observed_waiting_ack = true;
                let snap = {
                    let r = app.world().resource::<BenchRunner>();
                    (
                        r.moving.ms.len(),
                        r.raw_samples.len(),
                        r.moving.accum_installed,
                        r.dest_target_render_seq,
                    )
                };
                frozen_len_on_dest = Some(snap);

                // 延迟回签期间走过两帧等待：测量窗口长度与安装数严禁增长，且不得提前完成。
                app.world_mut()
                    .resource_mut::<WorldSyncState>()
                    .chunks_installed_total += 3;
                step_app_with_dt(&mut app, dt_60);
                step_app_with_dt(&mut app, dt_60);
                let r_wait = app.world().resource::<BenchRunner>();
                assert_eq!(r_wait.phase, BenchPhase::SettlingDestination);
                assert_eq!(r_wait.moving.ms.len(), snap.0);
                assert_eq!(r_wait.raw_samples.len(), snap.1);
                assert_eq!(r_wait.moving.accum_installed, snap.2);

                // 推送 RenderSystems::PostCleanup 回签：下帧 DiagnosticStep::Sample 回填后应立即完成。
                app.world()
                    .resource::<SharedRenderTelemetry>()
                    .0
                    .push_render_cpu_sample(snap.3, 4_200_000);
            }
            step_app_with_dt(&mut app, dt_60);
        }
        assert!(injected_spike && observed_waiting_ack && frozen_len_on_dest.is_some());
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid);

        let toml_text = fs::read_to_string(&report_path).unwrap();
        let parsed: toml::Value = toml::from_str(&toml_text).unwrap();
        let severe = parsed["moving"]["base"]["severe_long_frames"]
            .as_array()
            .unwrap();
        assert_eq!(severe.len(), 1);
        assert!(
            severe[0].get("diag_spike_ref").is_some(),
            "N-1 帧序号对齐后 severe_long_frames 必须精确关联到 FrameDiagnostics SpikeEvent"
        );

        // 渲染回签超等待上限时必须触发受控超时而非无限挂死。
        let outcome_ack_to = Arc::new(Mutex::new(None));
        let mut opts_ack_to = BenchHarnessOpts::default();
        opts_ack_to.config.steady_secs = 0.05;
        opts_ack_to.config.timeout_secs = 30.0;
        let mut app_ack_to = build_headless_bench_app(opts_ack_to, Arc::clone(&outcome_ack_to));
        app_ack_to
            .world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;
        for _ in 0..800 {
            let phase = app_ack_to.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::SettlingDestination {
                step_app_with_dt(&mut app_ack_to, 5_100_000_000);
            } else {
                step_app_with_dt(&mut app_ack_to, dt_60);
            }
        }
        let out_ack_to = outcome_ack_to.lock().unwrap().take().unwrap();
        assert_eq!(out_ack_to.termination, TerminationStatus::ControlledTimeout);
        assert!(
            out_ack_to
                .failure_codes
                .contains(&"render_ack_timeout".to_owned())
        );
        assert!(
            !out_ack_to
                .failure_codes
                .contains(&"controlled_timeout".to_owned())
        );

        // 冲线前保持正批次，但在推送终点渲染回签时 main_opaque_batches 跌为 0 -> 必须判 correctness_failure。
        let zero_ack_path = dir.0.join("zero_ack_batches.toml");
        let outcome_zero_ack = Arc::new(Mutex::new(None));
        let mut opts_zero_ack = BenchHarnessOpts::default();
        opts_zero_ack.config.warmup_frames = 3;
        opts_zero_ack.config.steady_secs = 0.05;
        opts_zero_ack.config.min_formal_samples = 10;
        opts_zero_ack.config.write_artifacts = true;
        opts_zero_ack.config.output_path = Some(zero_ack_path.clone());
        let mut app_zero_ack =
            build_headless_bench_app(opts_zero_ack, Arc::clone(&outcome_zero_ack));
        app_zero_ack
            .world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;
        let mut pushed_zero_ack = false;
        for _ in 0..800 {
            let phase = app_zero_ack.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::SettlingDestination && !pushed_zero_ack {
                pushed_zero_ack = true;
                step_app_with_dt(&mut app_zero_ack, dt_60);
                let target_seq = app_zero_ack
                    .world()
                    .resource::<BenchRunner>()
                    .dest_target_render_seq;
                let telemetry = &app_zero_ack.world().resource::<SharedRenderTelemetry>().0;
                telemetry.main_opaque_batches.store(0, Ordering::Release);
                telemetry.push_render_cpu_sample(target_seq, 3_500_000);
            }
            step_app_with_dt(&mut app_zero_ack, dt_60);
        }
        assert!(pushed_zero_ack);
        let out_zero_ack = outcome_zero_ack.lock().unwrap().take().unwrap();
        assert!(!out_zero_ack.is_valid);
        assert!(!out_zero_ack.exit_success);
        assert!(
            out_zero_ack
                .failure_codes
                .contains(&"correctness_failure".to_owned())
        );
        let parsed_zero: toml::Value =
            toml::from_str(&fs::read_to_string(&zero_ack_path).unwrap()).unwrap();
        assert!(!parsed_zero["correctness"]["passed"].as_bool().unwrap());
        assert!(
            !parsed_zero["correctness"]["render_batches_observed"]
                .as_bool()
                .unwrap()
        );
    }

    #[test]
    fn mid_run_resolution_drift_moving_zero_batches_and_u64_max_seed_are_handled_honestly() {
        let dir = TempBenchDir::new("res_seed");

        // 1. 中段改分辨率再恢复：必须记录 resolution_mismatch 并判正式运行无效。
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.2;
            opts.config.min_formal_samples = 10;
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            let mut drifted = false;
            let mut restored = false;
            for _ in 0..500 {
                let phase = app.world().resource::<BenchRunner>().phase;
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::MovingMeasure && !drifted {
                    let mut w = app
                        .world_mut()
                        .query_filtered::<&mut Window, With<PrimaryWindow>>()
                        .single_mut(app.world_mut())
                        .unwrap();
                    w.resolution = WindowResolution::new(800, 600).with_scale_factor_override(1.0);
                    drifted = true;
                } else if drifted && !restored {
                    let mut w = app
                        .world_mut()
                        .query_filtered::<&mut Window, With<PrimaryWindow>>()
                        .single_mut(app.world_mut())
                        .unwrap();
                    w.resolution = WindowResolution::new(1280, 720).with_scale_factor_override(1.0);
                    restored = true;
                }
                step_app_with_dt(&mut app, 16_666_667);
            }
            assert!(drifted && restored);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(
                out.failure_codes
                    .contains(&"resolution_mismatch".to_owned())
            );
        }

        // 2. 移动阶段批次跌为 0：evaluate_correctness 不得仅凭冷载有批次放行。
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.2;
            opts.config.min_formal_samples = 10;
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            let mut zeroed = false;
            for _ in 0..500 {
                let phase = app.world().resource::<BenchRunner>().phase;
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::MovingMeasure && !zeroed {
                    app.world()
                        .resource::<SharedRenderTelemetry>()
                        .0
                        .main_opaque_batches
                        .store(0, Ordering::Relaxed);
                    zeroed = true;
                }
                step_app_with_dt(&mut app, 16_666_667);
            }
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(
                out.failure_codes
                    .contains(&"correctness_failure".to_owned())
            );
        }

        // 3. u64::MAX 种子在 TOML 往返解析中不得因超出 i64::MAX 失败，且 AutoNoVsync 不得伪装成实效 uncapped。
        {
            let report_path = dir.0.join("u64_max_seed.toml");
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.2;
            opts.config.min_formal_samples = 10;
            opts.config.world_seed_requested = u64::MAX;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 500);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(out.is_valid);
            let toml_text = fs::read_to_string(&report_path).unwrap();
            let parsed: toml::Value = toml::from_str(&toml_text).unwrap();
            assert_eq!(
                parsed["manifest"]["effective"]["world_seed"].as_str(),
                Some("18446744073709551615")
            );
            assert_eq!(
                parsed["manifest"]["effective"]["world_seed_hex"].as_str(),
                Some("0xffffffffffffffff")
            );
            assert!(
                parsed["manifest"]["effective"]
                    .get("vsync_proven_effective")
                    .is_none()
            );
        }
    }

    #[test]
    fn formal_repeats_complete_identical_lap_when_samples_insufficient_and_marks_insufficient_if_exhausted()
     {
        // 高速 128 m/s @ 60 FPS -> 每圈 ~60 样本 < 100，应自动重复完整路线第 2 圈达到 >= 100 样本。
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.speed_mps = 128.0;
        opts.config.steady_secs = 0.5;
        opts.config.min_formal_samples = 100;
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        run_until_done(&mut app, 16_666_667, 1_500);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid);
        let r = app.world().resource::<BenchRunner>();
        assert_eq!(r.laps_completed, 2);
        assert!(r.moving.ms.len() >= 100);

        // 极端高速 400 m/s @ 30 FPS -> 每圈 ~10 样本，跑满 4 圈仍 < 100，应显式标为 insufficient_samples 失败。
        let outcome2 = Arc::new(Mutex::new(None));
        let mut opts2 = BenchHarnessOpts::default();
        opts2.config.speed_mps = 400.0;
        opts2.config.steady_secs = 0.5;
        opts2.config.min_formal_samples = 100;
        let mut app2 = build_headless_bench_app(opts2, Arc::clone(&outcome2));
        run_until_done(&mut app2, 33_333_333, 1_500);
        let out2 = outcome2.lock().unwrap().take().unwrap();
        assert!(!out2.is_valid);
        assert!(!out2.exit_success);
        assert!(
            out2.failure_codes
                .contains(&"insufficient_samples".to_owned())
        );
        assert_eq!(
            app2.world().resource::<BenchRunner>().laps_completed,
            FORMAL_MAX_LAPS
        );
    }

    #[test]
    fn formal_rejects_all_seven_failure_modes_while_preserving_partial_artifacts() {
        let dir = TempBenchDir::new("failures");

        // 1. empty_samples + early_exit (在 StableWarmup 期间触发 WindowCloseRequested)
        {
            let report_path = dir.0.join("empty_early.toml");
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.warmup_frames = 10;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            for _ in 0..5 {
                step_app_with_dt(&mut app, 16_666_667);
            }
            let win_entity = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>()
                .single(app.world())
                .unwrap();
            app.world_mut()
                .write_message(WindowCloseRequested { window: win_entity });
            step_app_with_dt(&mut app, 16_666_667);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert_eq!(out.termination, TerminationStatus::EarlyExit);
            assert!(out.failure_codes.contains(&"early_exit".to_owned()));
            assert!(out.failure_codes.contains(&"empty_samples".to_owned()));
            let toml_text = fs::read_to_string(&report_path).unwrap();
            let parsed: toml::Value = toml::from_str(&toml_text).unwrap();
            assert!(parsed["steady"].get("frame_time_ms").is_none());
            assert!(parsed["steady"].get("avg_fps").is_none());
        }

        // 2. lost_focus
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts {
                focused: false,
                ..Default::default()
            };
            opts.config.steady_secs = 0.5;
            opts.config.min_formal_samples = 10;
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 1_000);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert!(out.failure_codes.contains(&"lost_focus".to_owned()));
        }

        // 3. asset_fallback
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.5;
            opts.config.min_formal_samples = 10;
            opts.pbr_stats = Some(PbrAtlasStats {
                width: 1,
                height: 1,
                layer_count: 1,
                mip_level_count: 1,
                vram_bytes: 12,
                loaded_maps: 0,
                expected_maps: 60,
                from_pack_dir: true,
                build_ms: 0.1,
            });
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 1_000);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert!(out.failure_codes.contains(&"asset_fallback".to_owned()));
        }

        // 4. resolution_mismatch
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.5;
            opts.config.min_formal_samples = 10;
            opts.config.expected_resolution = Some((2560, 1440));
            opts.window_res = Some((1280, 720));
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 1_000);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert!(
                out.failure_codes
                    .contains(&"resolution_mismatch".to_owned())
            );
        }

        // 5. controlled_timeout
        {
            let report_path = dir.0.join("timeout.toml");
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.5;
            opts.config.timeout_secs = 1.5;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 500);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert_eq!(out.termination, TerminationStatus::ControlledTimeout);
            assert!(out.failure_codes.contains(&"controlled_timeout".to_owned()));
            assert!(report_path.is_file());
        }

        // 6. early_exit via AppExit message during MovingMeasure
        {
            let report_path = dir.0.join("app_exit_early.toml");
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.2;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            for _ in 0..200 {
                if app.world().resource::<BenchRunner>().phase == BenchPhase::MovingMeasure {
                    break;
                }
                step_app_with_dt(&mut app, 16_666_667);
            }
            app.world_mut().write_message(AppExit::Success);
            step_app_with_dt(&mut app, 16_666_667);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert_eq!(out.termination, TerminationStatus::EarlyExit);
            assert!(report_path.is_file());
        }

        // 7. correctness_failure (无任何可见网格 / 渲染批次=0，触发超时或提前结束)
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts {
                visible_mesh: false,
                main_batches: 0,
                ..Default::default()
            };
            opts.config.timeout_secs = 0.3;
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 100);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(!out.is_valid);
            assert!(!out.exit_success);
            assert!(
                out.failure_codes
                    .contains(&"correctness_failure".to_owned())
            );
        }

        // Quick 档清楚标明非正式验收适用范围。
        {
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts::default();
            opts.config.profile = BenchProfile::Quick;
            opts.config.steady_secs = 0.2;
            opts.config.min_formal_samples = 0;
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, 16_666_667, 500);
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(out.exit_success);
            assert!(
                BenchProfile::Quick
                    .scope_note()
                    .contains("NOT valid for formal acceptance")
            );
        }
    }
}
