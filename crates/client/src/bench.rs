use std::fmt::Write as _;
use std::fs;
use std::num::NonZeroU8;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::core_pipeline::prepass::DepthPrepass;
#[cfg(any(feature = "gpu-timing", test))]
use bevy::diagnostic::DiagnosticsStore;
use bevy::ecs::system::{NonSendMarker, SystemParam};
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::renderer::{RenderAdapter, RenderAdapterInfo, RenderInstance};
use bevy::render::view::Msaa;
use bevy::render::view::window::{ExtractedWindow, SurfaceData};
use bevy::render::{Extract, ExtractSchedule, RenderApp};
use bevy::window::{PresentMode, PrimaryWindow, WindowCloseRequested, WindowMode};
use bevy_framepace::{FramepaceSettings, Limiter};

use voxel::{BlockId, NaturalId};
use world::serde::Serialize;
use world::{BLOCK_AIR, ContentRegistry, LOD_LEVEL_COUNT, TerrainPalette, WorldStreamer, toml};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::diagnostics::{BenchActivity, DiagnosticStep, FrameDiagnostics, MainCpuFrameTimer};
#[cfg(any(feature = "gpu-timing", test))]
use crate::diagnostics::{GpuPassBatch, collect_fresh_gpu_pass_batch, latest_gpu_batch_time};
use crate::light_volume::LightVolumeState;
use crate::material::SharedTerrainMaterial;
use crate::pbr_atlas::PbrAtlasStats;
use crate::settings::{AntiAliasing, MaxFps, RenderScale, scaled_3d_size};
use crate::world_sync::{
    RenderSnapshot, SharedRenderTelemetry, SpatialDemandSnapshot, SpatialProbeStatus, StreamerHost,
    SyncQueueSnapshot, WorldSyncState,
};

pub(crate) const BENCH_SCHEMA_VERSION: u32 = 2;
pub(crate) const SCENARIO_ID: &str = "ground_steady_straight_flight";
pub(crate) const SCENARIO_TURNAROUND_ID: &str = "turnaround_384m";
pub(crate) const SCENARIO_ROOT_JITTER_ID: &str = "root_cell_jitter";

const WARMUP_FRAMES: usize = 20;
const QUICK_STEADY_SECS: f64 = 2.0;
const FORMAL_STEADY_SECS: f64 = 10.0;
const QUICK_TIMEOUT_SECS: f64 = 45.0;
const FORMAL_TIMEOUT_SECS: f64 = 120.0;
const FORMAL_MIN_SAMPLES: usize = 100;
const FORMAL_MAX_LAPS: usize = 4;
const MOVING_TARGET_DISTANCE_L0_M: f32 = 64.0;
const MOVING_TARGET_DISTANCE_LOD_M: f32 = 128.0;
pub(crate) const TURNAROUND_LEG_DISTANCE_M: f32 = 384.0;
pub(crate) const ROOT_JITTER_SPAN_M: f32 = 0.20;
pub(crate) const ROOT_JITTER_HALF_SPAN_M: f32 = 0.10;
pub(crate) const ROOT_JITTER_CROSSINGS: usize = 16;
pub(crate) const ROOT_JITTER_TARGET_DISTANCE_M: f32 =
    ROOT_JITTER_SPAN_M * ROOT_JITTER_CROSSINGS as f32;
const OVER_BUDGET_THRESHOLD_MS: f64 = 16.666_7;
const SEVERE_FRAME_THRESHOLD_MS: f64 = 50.0;
const DEST_RENDER_ACK_TIMEOUT_SECS: f64 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum BenchRoute {
    #[default]
    StraightFlight,
    Turnaround,
    RootJitter,
}

impl BenchRoute {
    #[inline]
    #[must_use]
    pub const fn scenario_id(self) -> &'static str {
        match self {
            Self::StraightFlight => SCENARIO_ID,
            Self::Turnaround => SCENARIO_TURNAROUND_ID,
            Self::RootJitter => SCENARIO_ROOT_JITTER_ID,
        }
    }

    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "straight" | SCENARIO_ID => Ok(Self::StraightFlight),
            "turnaround" | SCENARIO_TURNAROUND_ID => Ok(Self::Turnaround),
            "root_jitter" | "root-jitter" | SCENARIO_ROOT_JITTER_ID => Ok(Self::RootJitter),
            other => Err(format!(
                "--bench-route 参数 '{other}' 无效（应为 straight、turnaround 或 root_jitter）"
            )),
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_speed_mps(self, lod_max: u8) -> f32 {
        match self {
            Self::StraightFlight => {
                if lod_max > 0 {
                    48.0
                } else {
                    24.0
                }
            }
            Self::Turnaround => 48.0,
            Self::RootJitter => 1.0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_start_pos(self) -> [f32; 3] {
        match self {
            Self::StraightFlight | Self::Turnaround => CameraState::DEFAULT_SPAWN_POS,
            // 紧贴所有 LOD 级别共同的 z = 0.0 根格边界正侧 +0.10 m，避免冷加载后瞬间传送。
            Self::RootJitter => [
                CameraState::DEFAULT_SPAWN_POS[0],
                CameraState::DEFAULT_SPAWN_POS[1],
                ROOT_JITTER_HALF_SPAN_M,
            ],
        }
    }

    #[inline]
    #[must_use]
    const fn uses_catch_up(self) -> bool {
        matches!(self, Self::Turnaround | Self::RootJitter)
    }
}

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
    pub git_commit: String,
    pub git_dirty: bool,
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
        let binary_path = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "verdantor".to_owned());
        let mut build_features = Vec::new();
        if cfg!(feature = "gpu-timing") {
            build_features.push("gpu-timing".to_owned());
        }
        if cfg!(feature = "profile-tracy") {
            build_features.push("profile-tracy".to_owned());
        }
        Self {
            git_commit: env!("VERDANTOR_GIT_COMMIT").to_owned(),
            git_dirty: env!("VERDANTOR_GIT_DIRTY") == "true",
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
    pub route: BenchRoute,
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
    pub max_fps_requested: MaxFps,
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
    #[cfg(test)]
    #[must_use]
    pub fn for_profile(profile: BenchProfile, lod_max: u8, speed_mps: f32) -> Self {
        Self::for_profile_and_route(profile, BenchRoute::StraightFlight, lod_max, speed_mps)
    }

    #[must_use]
    pub fn for_profile_and_route(
        profile: BenchProfile,
        route: BenchRoute,
        lod_max: u8,
        speed_mps: f32,
    ) -> Self {
        Self {
            profile,
            route,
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
            max_fps_requested: MaxFps::UNLIMITED,
            pack_dir_requested: None,
            world_seed_requested: world::TerrainConfig::default().seed,
            start_pos: route.default_start_pos(),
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

    /// 解析最终基准报告输出路径：显式指定 `--bench-out` 时原样使用，否则回退至仓库根 `.local/benchmarks/`。
    #[must_use]
    pub(crate) fn resolve_output_path(&self) -> PathBuf {
        self.resolve_output_path_in(&default_bench_output_dir())
    }

    #[must_use]
    fn resolve_output_path_in(&self, default_dir: &Path) -> PathBuf {
        self.output_path
            .clone()
            .unwrap_or_else(|| default_bench_report_path_in(default_dir, self.profile))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ResolvedPresentMode {
    #[default]
    Unknown,
    Immediate,
    Mailbox,
    Fifo,
    FifoRelaxed,
}

impl ResolvedPresentMode {
    #[inline]
    fn from_debug_name(name: &str) -> Option<Self> {
        match name {
            "Immediate" => Some(Self::Immediate),
            "Mailbox" => Some(Self::Mailbox),
            "Fifo" => Some(Self::Fifo),
            "FifoRelaxed" => Some(Self::FifoRelaxed),
            _ => None,
        }
    }

    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Immediate => "Immediate",
            Self::Mailbox => "Mailbox",
            Self::Fifo => "Fifo",
            Self::FifoRelaxed => "FifoRelaxed",
        }
    }

    #[inline]
    const fn is_known(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    #[inline]
    const fn caps_frame_rate(self) -> Option<bool> {
        match self {
            Self::Immediate | Self::Mailbox => Some(false),
            Self::Fifo | Self::FifoRelaxed => Some(true),
            Self::Unknown => None,
        }
    }
}

/// 窗口 swapchain 配置键：与 `bevy_render-0.20.1/src/view/window/mod.rs:352-358,453-468`
/// 触发 `create_surfaces` 重选 `PresentMode` 的输入完全对齐（窗口实体 + 物理尺寸 + 请求模式）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SurfacePresentModeKey {
    window_entity: Entity,
    physical_width: u32,
    physical_height: u32,
    requested_mode: PresentMode,
}

impl SurfacePresentModeKey {
    #[inline]
    fn from_window(window_entity: Entity, window: &Window) -> Self {
        Self {
            window_entity,
            physical_width: window.physical_width().max(1),
            physical_height: window.physical_height().max(1),
            requested_mode: window.present_mode,
        }
    }
}

/// 严格对齐 `bevy_render-0.20.1/src/view/window/mod.rs:472-512` 的回退优先级，
/// 根据 swapchain 实际支持的 `SurfaceCapabilities.present_modes` 计算生效的呈现模式。
fn resolve_present_mode_from_supported(
    requested: PresentMode,
    supported: &[ResolvedPresentMode],
) -> ResolvedPresentMode {
    let fallbacks: &[ResolvedPresentMode] = match requested {
        PresentMode::AutoVsync => &[ResolvedPresentMode::FifoRelaxed, ResolvedPresentMode::Fifo],
        PresentMode::AutoNoVsync => &[
            ResolvedPresentMode::Immediate,
            ResolvedPresentMode::Mailbox,
            ResolvedPresentMode::Fifo,
        ],
        PresentMode::Mailbox => &[
            ResolvedPresentMode::Mailbox,
            ResolvedPresentMode::Immediate,
            ResolvedPresentMode::Fifo,
        ],
        PresentMode::Immediate => &[ResolvedPresentMode::Immediate, ResolvedPresentMode::Fifo],
        PresentMode::Fifo => &[ResolvedPresentMode::Fifo],
        PresentMode::FifoRelaxed => &[ResolvedPresentMode::FifoRelaxed, ResolvedPresentMode::Fifo],
    };
    fallbacks
        .iter()
        .copied()
        .find(|candidate| supported.contains(candidate))
        .unwrap_or(ResolvedPresentMode::Unknown)
}

fn probe_winit_surface_present_mode(
    window_entity: Entity,
    requested: PresentMode,
    instance: &RenderInstance,
    adapter: &RenderAdapter,
) -> ResolvedPresentMode {
    bevy::winit::WINIT_WINDOWS.with(|cell| {
        let Ok(winit_windows) = cell.try_borrow() else {
            return ResolvedPresentMode::Unknown;
        };
        let Some(winit_window) = winit_windows.get_window(window_entity) else {
            return ResolvedPresentMode::Unknown;
        };
        // 仅查询 SurfaceCapabilities（不调用 configure_surface，零 swapchain 副作用），查询完毕立即释放临时 Surface。
        let Ok(surface) = instance.create_surface(&**winit_window) else {
            return ResolvedPresentMode::Unknown;
        };
        let caps = surface.get_capabilities(adapter);
        let supported: Vec<ResolvedPresentMode> = caps
            .present_modes
            .iter()
            .filter_map(|mode| ResolvedPresentMode::from_debug_name(&format!("{mode:?}")))
            .collect();
        resolve_present_mode_from_supported(requested, &supported)
    })
}

#[derive(Debug, Clone, Default)]
struct GpuAdapterDetails {
    name: String,
    backend: String,
    driver: String,
}

#[derive(Debug, Default)]
struct BenchRenderBridgeInner {
    adapter: OnceLock<GpuAdapterDetails>,
    has_render_app: AtomicBool,
    /// 按 `(window_entity, physical_width, physical_height, requested_mode)` 键缓存实测解析后的
    /// `ResolvedPresentMode`；窗口重建、缩放或 surface 重配置时立即失效并重新探测。
    resolved_present_mode: Mutex<Option<(SurfacePresentModeKey, ResolvedPresentMode)>>,
}

#[derive(Resource, Clone, Default)]
struct SharedGpuAdapterDetails(Arc<BenchRenderBridgeInner>);

impl SharedGpuAdapterDetails {
    #[inline]
    fn has_render_app(&self) -> bool {
        self.0.has_render_app.load(Ordering::Acquire)
    }

    fn set_resolved_present_mode(&self, key: SurfacePresentModeKey, resolved: ResolvedPresentMode) {
        if let Ok(mut guard) = self.0.resolved_present_mode.lock() {
            *guard = Some((key, resolved));
        }
    }

    fn clear_resolved_present_mode(&self) {
        if let Ok(mut guard) = self.0.resolved_present_mode.lock() {
            *guard = None;
        }
    }

    fn resolved_present_mode_for(&self, key: Option<SurfacePresentModeKey>) -> ResolvedPresentMode {
        let Some(key) = key else {
            return ResolvedPresentMode::Unknown;
        };
        self.0
            .resolved_present_mode
            .lock()
            .ok()
            .and_then(|guard| {
                guard
                    .as_ref()
                    .filter(|(cached_key, _)| *cached_key == key)
                    .map(|(_, resolved)| *resolved)
            })
            .unwrap_or(ResolvedPresentMode::Unknown)
    }

    fn refresh_present_mode(
        &self,
        key: SurfacePresentModeKey,
        surface_reconfiguring: bool,
        probe: impl FnOnce() -> ResolvedPresentMode,
    ) -> ResolvedPresentMode {
        if !surface_reconfiguring {
            let cached = self.resolved_present_mode_for(Some(key));
            if cached.is_known() {
                return cached;
            }
        }
        // 重建或重配置前先将当前配置键置回 Unknown，避免旧的 Immediate 在重探测失败时残留。
        self.set_resolved_present_mode(key, ResolvedPresentMode::Unknown);
        let resolved = probe();
        self.set_resolved_present_mode(key, resolved);
        resolved
    }
}

fn collect_bench_adapter_details(
    info: Option<Res<RenderAdapterInfo>>,
    render_instance: Option<Res<RenderInstance>>,
    render_adapter: Option<Res<RenderAdapter>>,
    primary_windows: Extract<Query<(Entity, &Window), With<PrimaryWindow>>>,
    extracted_surfaces: Query<(&ExtractedWindow, Has<SurfaceData>), With<PrimaryWindow>>,
    shared: Res<SharedGpuAdapterDetails>,
    _main_thread: NonSendMarker,
) {
    if let Some(info) = info {
        shared.0.adapter.get_or_init(|| GpuAdapterDetails {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            driver: info.driver.clone(),
        });
    }
    let Ok((window_entity, window)) = primary_windows.single() else {
        shared.clear_resolved_present_mode();
        return;
    };
    let key = SurfacePresentModeKey::from_window(window_entity, window);
    let surface_reconfiguring = match extracted_surfaces.single() {
        Ok((extracted, has_surface)) => {
            !has_surface
                || extracted.size_changed
                || extracted.present_mode_changed
                || extracted.physical_width != key.physical_width
                || extracted.physical_height != key.physical_height
                || extracted.present_mode != key.requested_mode
        }
        Err(_) => true,
    };
    let (Some(instance), Some(adapter)) = (render_instance.as_deref(), render_adapter.as_deref())
    else {
        shared.refresh_present_mode(key, surface_reconfiguring, || ResolvedPresentMode::Unknown);
        return;
    };
    shared.refresh_present_mode(key, surface_reconfiguring, || {
        probe_winit_surface_present_mode(window_entity, key.requested_mode, instance, adapter)
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BenchPhase {
    ColdLoad,
    StableWarmup,
    StableAnchor,
    StableMeasure,
    MovingAnchor,
    MovingMeasure,
    OutboundMeasure,
    ReturnMeasure,
    CatchUpMeasure,
    SettlingDestination,
    MovingLapReset,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SamplePhase {
    Steady,
    Moving,
    Outbound,
    Return,
    CatchUp,
}

impl SamplePhase {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Steady => "steady",
            Self::Moving => "moving",
            Self::Outbound => "outbound",
            Self::Return => "return",
            Self::CatchUp => "catch_up",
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

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct StreamingDeliveryProbeReport {
    pub(crate) route_kind: BenchRoute,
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
    pub(crate) end_pipeline: PipelineEndSnapshot,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct SevereFrame {
    pub(crate) frame_seq: u64,
    pub(crate) timestamp_ns: u64,
    pub(crate) frame_ms: f64,
    pub(crate) diag_spike_seq: Option<u64>,
    pub(crate) main_cpu_ms: Option<f32>,
    pub(crate) render_cpu_ms: Option<f32>,
    pub(crate) gpu_pass_ms: Option<f32>,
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
    const fn unavailable(reason: &'static str) -> Self {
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
    pub(crate) steady_target_secs: f64,
    pub(crate) timeout_secs: f64,
    pub(crate) min_formal_samples: usize,
    pub(crate) speed_mps: f32,
    pub(crate) start_pos: [f32; 3],
    pub(crate) start_yaw: f32,
    pub(crate) start_pitch: f32,
    pub(crate) moving_start_pose: Option<[f64; 3]>,
    pub(crate) route: BenchRoute,
    pub(crate) frame_seq_source: &'static str,
    pub(crate) runner: RunnerIdentity,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ValidityReport {
    pub(crate) is_valid: bool,
    pub(crate) formal_acceptance_eligible: bool,
    pub(crate) termination: TerminationStatus,
    pub(crate) correctness_passed: bool,
    pub(crate) terrain_loaded: bool,
    pub(crate) render_batches_observed: bool,
    pub(crate) route_completed: bool,
    pub(crate) counters_consistent: bool,
    pub(crate) failure_codes: Vec<String>,
    pub(crate) failure_details: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct BenchReport {
    pub(crate) schema_version: u32,
    pub(crate) scenario: &'static str,
    pub(crate) profile: BenchProfile,
    pub(crate) scope_note: &'static str,
    pub(crate) timestamp_unix_secs: u64,
    pub(crate) raw_samples_path: Option<String>,
    pub(crate) meta: BenchMeta,
    pub(crate) validity: ValidityReport,
    pub(crate) cold_load: ColdLoadReport,
    pub(crate) steady: PhaseMetrics,
    pub(crate) moving: PhaseMetrics,
    pub(crate) outbound: Option<PhaseMetrics>,
    pub(crate) return_leg: Option<PhaseMetrics>,
    pub(crate) catch_up: Option<PhaseMetrics>,
    pub(crate) delivery_probe: Option<StreamingDeliveryProbeReport>,
}

#[derive(Debug, Clone)]
pub(crate) struct RawFrameSample {
    pub(crate) phase: SamplePhase,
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

#[cfg(any(feature = "gpu-timing", test))]
const MAX_GPU_PASS_SAMPLES_PER_PHASE: usize = 4096;

/// 编码基准源阶段与圈次标签，通过 `DiagnosticsRecorder::record_u32` 随同批 GPU 时间戳一起回读；
/// 0 保留给非测量态（冷载/预热/终点回签等待/换圈复位/结束），任何迟到跨阶段或跨圈批次均按源标签精确隔离。
#[cfg(any(feature = "gpu-timing", test))]
#[inline]
const fn encode_bench_gpu_phase_tag(phase: SamplePhase, lap: usize) -> u32 {
    match phase {
        SamplePhase::Steady => 1,
        SamplePhase::Moving => {
            let lap_u32 = if lap == 0 { 1 } else { lap as u32 };
            (lap_u32 << 2) | 2
        }
        SamplePhase::Outbound => (1 << 2) | 3,
        SamplePhase::Return => (2 << 2) | 3,
        SamplePhase::CatchUp => (3 << 2) | 3,
    }
}

#[cfg(any(feature = "gpu-timing", test))]
#[derive(Default)]
struct GpuPhaseAccum {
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

    fn record_batch(&mut self, batch: GpuPassBatch, expected_source_tag: u32) {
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

#[derive(Default)]
struct PhaseAccum {
    sample_count: usize,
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
    #[cfg(any(feature = "gpu-timing", test))]
    gpu_batches: GpuPhaseAccum,
}

impl PhaseAccum {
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
        self.close_window_with(
            now_ns,
            frame_seq,
            sync.chunks_installed_total,
            sync.chunks_unloaded_total,
            PipelineEndSnapshot::capture(sync),
        );
    }

    fn close_window_at_last_move(&mut self, now_ns: u64, frame_seq: u64) {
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

    fn record_sample(&mut self, frame_seq: u64, sync: &WorldSyncState) {
        self.sample_count += 1;
        self.start_seq.get_or_insert(frame_seq);
        self.last_move_installed_total = sync.chunks_installed_total;
        self.last_move_unloaded_total = sync.chunks_unloaded_total;
        self.last_move_pipeline = Some(PipelineEndSnapshot::capture(sync));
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

    fn finalize(
        &self,
        phase: SamplePhase,
        raw_samples: &[RawFrameSample],
        diag: Option<&FrameDiagnostics>,
        route: Option<MovingRouteMetrics>,
        gpu_timing_enabled: bool,
        timestamp_query_supported: Option<bool>,
    ) -> PhaseMetrics {
        self.finalize_matching(
            |p| p == phase,
            raw_samples,
            diag,
            route,
            gpu_timing_enabled,
            timestamp_query_supported,
        )
    }

    fn finalize_matching(
        &self,
        matches_phase: impl Fn(SamplePhase) -> bool,
        raw_samples: &[RawFrameSample],
        diag: Option<&FrameDiagnostics>,
        route: Option<MovingRouteMetrics>,
        gpu_timing_enabled: bool,
        timestamp_query_supported: Option<bool>,
    ) -> PhaseMetrics {
        let dts: Vec<f64> = raw_samples
            .iter()
            .filter(|s| matches_phase(s.phase))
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

        let spikes = diag.map(|d| d.spikes_in_seq_range(self.start_seq, self.end_seq));
        let severe_long_frames = raw_samples
            .iter()
            .filter(|s| matches_phase(s.phase) && s.dt_ms >= SEVERE_FRAME_THRESHOLD_MS)
            .map(|s| {
                let matched = spikes
                    .as_ref()
                    .and_then(|list| list.iter().find(|ev| ev.frame_index == s.frame_seq));
                SevereFrame {
                    frame_seq: s.frame_seq,
                    timestamp_ns: s.timestamp_ns,
                    frame_ms: s.dt_ms,
                    diag_spike_seq: matched.map(|ev| ev.frame_index),
                    main_cpu_ms: matched.map(|ev| ev.main_cpu_ms),
                    render_cpu_ms: matched.and_then(|ev| ev.render_cpu_ms),
                    gpu_pass_ms: matched.and_then(|ev| ev.gpu_pass_ms),
                }
            })
            .collect();

        #[cfg(any(feature = "gpu-timing", test))]
        let gpu_pass_ms = self
            .gpu_batches
            .finalize(gpu_timing_enabled, timestamp_query_supported);
        #[cfg(not(any(feature = "gpu-timing", test)))]
        let gpu_pass_ms = {
            let _ = (gpu_timing_enabled, timestamp_query_supported);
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
struct DeliveryProbeTracker {
    move_start_lru_restores: u64,
    gpu_lru_restores_during_move: u64,
    outbound_end: Option<DeliveryLegSnapshot>,
    return_end: Option<DeliveryLegSnapshot>,
    move_end: Option<DeliveryLegSnapshot>,
    catch_up_end: Option<DeliveryLegSnapshot>,
    catch_up_anchor_pos_m: Option<[f32; 3]>,
    catch_up_start_ns: Option<u64>,
    coverage_recovery_ms: Option<f64>,
    global_settle_ms: Option<f64>,
    catch_up_settled_ticks: usize,
    root_boundary_z_m: f32,
    jitter_phase_m: f64,
    jitter_last_side: i8,
    jitter_crossings: usize,
    jitter_max_excursion_m: f32,
}

#[derive(Default)]
struct MovingTracker {
    current_lap: usize,
    laps_completed: usize,
    lap_distance_m: f32,
    total_distance_m: f32,
    last_lap_overshoot_m: f32,
    total_overshoot_m: f32,
    start_pose: Option<[f64; 3]>,
    gpu_geom_max_bytes: usize,
    cpu_cache_max_bytes: usize,
    superseded_max: usize,
    pending_despawn_max: usize,
}

#[derive(Default)]
struct EnvAuditTracker {
    focus_observed_frames: usize,
    focus_lost_frames: usize,
    resolution_observed_frames: usize,
    resolution_mismatch_frames: usize,
    first_resolution_mismatch: Option<String>,
    fps_cap_observed_frames: usize,
    vsync_cap_observed_frames: usize,
    present_mode_unconfirmed_frames: usize,
    first_frame_cap_observed: Option<String>,
}

#[derive(Resource)]
struct BenchRunner {
    config: BenchConfig,
    phase: BenchPhase,
    started_ns: u64,
    phase_last_sample_ns: Option<u64>,
    tick_seq: u64,
    current_diag_seq: u64,
    diag_seq_source: &'static str,
    warmup_left: usize,
    settled_ticks: usize,
    steady_closed_this_frame: bool,
    moving_closed_this_frame: bool,
    outbound_closed_this_frame: bool,
    return_closed_this_frame: bool,
    catch_up_closed_this_frame: bool,
    dest_target_render_seq: u64,
    dest_wait_started_ns: Option<u64>,
    destination_acked_opaque_batches: Option<usize>,
    render_ack_timeout_detail: Option<String>,
    dest_settled_moves: usize,
    cold: ColdLoadReport,
    cold_complete: bool,
    steady: PhaseAccum,
    moving: PhaseAccum,
    outbound: PhaseAccum,
    return_leg: PhaseAccum,
    catch_up: PhaseAccum,
    mv: MovingTracker,
    outbound_mv: MovingTracker,
    return_mv: MovingTracker,
    probe: DeliveryProbeTracker,
    audit: EnvAuditTracker,
    last_render: Option<RenderSnapshot>,
    raw_samples: Vec<RawFrameSample>,
    finalized: bool,
    outcome_sink: Arc<Mutex<Option<BenchOutcome>>>,
    #[cfg(any(feature = "gpu-timing", test))]
    last_gpu_batch_time: Option<Instant>,
    #[cfg(test)]
    test_clock_ns: Option<u64>,
    #[cfg(test)]
    test_assume_settled: bool,
    #[cfg(test)]
    test_require_render_ack: bool,
    #[cfg(test)]
    test_gpu_timing_enabled: Option<bool>,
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
            diag_seq_source: "bench_tick_fallback (tick-1)",
            warmup_left,
            settled_ticks: 0,
            steady_closed_this_frame: false,
            moving_closed_this_frame: false,
            outbound_closed_this_frame: false,
            return_closed_this_frame: false,
            catch_up_closed_this_frame: false,
            dest_target_render_seq: 0,
            dest_wait_started_ns: None,
            destination_acked_opaque_batches: None,
            render_ack_timeout_detail: None,
            dest_settled_moves: 0,
            cold: ColdLoadReport::default(),
            cold_complete: false,
            steady: PhaseAccum::default(),
            moving: PhaseAccum::default(),
            outbound: PhaseAccum::default(),
            return_leg: PhaseAccum::default(),
            catch_up: PhaseAccum::default(),
            mv: MovingTracker::default(),
            outbound_mv: MovingTracker::default(),
            return_mv: MovingTracker::default(),
            probe: DeliveryProbeTracker::default(),
            audit: EnvAuditTracker::default(),
            last_render: None,
            raw_samples: Vec::with_capacity(1024),
            finalized: false,
            outcome_sink,
            #[cfg(any(feature = "gpu-timing", test))]
            last_gpu_batch_time: None,
            #[cfg(test)]
            test_clock_ns: None,
            #[cfg(test)]
            test_assume_settled: false,
            #[cfg(test)]
            test_require_render_ack: false,
            #[cfg(test)]
            test_gpu_timing_enabled: None,
        }
    }

    #[inline]
    fn is_gpu_timing_enabled(&self) -> bool {
        #[cfg(test)]
        if let Some(enabled) = self.test_gpu_timing_enabled {
            return enabled;
        }
        cfg!(feature = "gpu-timing")
    }

    #[cfg(any(feature = "gpu-timing", test))]
    #[inline]
    fn active_gpu_phase_tag(&self) -> u32 {
        match self.phase {
            BenchPhase::StableMeasure => encode_bench_gpu_phase_tag(SamplePhase::Steady, 0),
            BenchPhase::MovingMeasure => {
                encode_bench_gpu_phase_tag(SamplePhase::Moving, self.mv.current_lap)
            }
            BenchPhase::OutboundMeasure => encode_bench_gpu_phase_tag(SamplePhase::Outbound, 1),
            BenchPhase::ReturnMeasure => encode_bench_gpu_phase_tag(SamplePhase::Return, 1),
            BenchPhase::CatchUpMeasure => encode_bench_gpu_phase_tag(SamplePhase::CatchUp, 0),
            _ => 0,
        }
    }

    #[cfg(any(feature = "gpu-timing", test))]
    fn flush_gpu_pass_baseline(&mut self, store: Option<&DiagnosticsStore>) {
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
    fn collect_gpu_pass_for_phase(&mut self, phase: SamplePhase, store: Option<&DiagnosticsStore>) {
        if !self.is_gpu_timing_enabled() {
            return;
        }
        let Some(store) = store else {
            return;
        };
        let expected_tag = match phase {
            SamplePhase::Steady => encode_bench_gpu_phase_tag(SamplePhase::Steady, 0),
            SamplePhase::Moving => {
                encode_bench_gpu_phase_tag(SamplePhase::Moving, self.mv.current_lap)
            }
            SamplePhase::Outbound => encode_bench_gpu_phase_tag(SamplePhase::Outbound, 1),
            SamplePhase::Return => encode_bench_gpu_phase_tag(SamplePhase::Return, 1),
            SamplePhase::CatchUp => encode_bench_gpu_phase_tag(SamplePhase::CatchUp, 0),
        };
        if let Some(batch) = collect_fresh_gpu_pass_batch(store, &mut self.last_gpu_batch_time) {
            match phase {
                SamplePhase::Steady => self.steady.gpu_batches.record_batch(batch, expected_tag),
                SamplePhase::Moving => self.moving.gpu_batches.record_batch(batch, expected_tag),
                SamplePhase::Outbound => {
                    self.moving
                        .gpu_batches
                        .record_batch(batch.clone(), expected_tag);
                    self.outbound.gpu_batches.record_batch(batch, expected_tag);
                }
                SamplePhase::Return => {
                    self.moving
                        .gpu_batches
                        .record_batch(batch.clone(), expected_tag);
                    self.return_leg
                        .gpu_batches
                        .record_batch(batch, expected_tag);
                }
                SamplePhase::CatchUp => self.catch_up.gpu_batches.record_batch(batch, expected_tag),
            }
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

    fn record_frame_cap_check(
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
                "phase={:?} diag_seq={} max_fps_effective={} present_mode={} present_mode_effective={}",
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

    fn push_sample(
        &mut self,
        phase: SamplePhase,
        lap: usize,
        overshoot_m: f32,
        ctx: &MoveSampleCtx<'_>,
    ) {
        let frame_seq = self.current_diag_seq;
        let lap_distance_m = match phase {
            SamplePhase::Steady => {
                self.steady.record_sample(frame_seq, ctx.sync);
                self.mv.lap_distance_m
            }
            SamplePhase::Moving => {
                self.moving.record_sample(frame_seq, ctx.sync);
                self.mv.lap_distance_m
            }
            SamplePhase::Outbound => {
                self.moving.record_sample(frame_seq, ctx.sync);
                self.outbound.record_sample(frame_seq, ctx.sync);
                self.outbound_mv.lap_distance_m
            }
            SamplePhase::Return => {
                self.moving.record_sample(frame_seq, ctx.sync);
                self.return_leg.record_sample(frame_seq, ctx.sync);
                self.return_mv.lap_distance_m
            }
            SamplePhase::CatchUp => {
                self.catch_up.record_sample(frame_seq, ctx.sync);
                0.0
            }
        };
        self.raw_samples.push(RawFrameSample {
            phase,
            lap,
            frame_seq,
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
            main_batches: ctx.render.main_opaque_batches,
            shadow_batches: ctx.render.shadow_batches,
        });
    }

    fn begin_catch_up(&mut self, now_ns: u64, anchor_pos_m: [f32; 3], sync: &WorldSyncState) {
        self.probe.catch_up_anchor_pos_m = Some(anchor_pos_m);
        self.probe.catch_up_start_ns = Some(now_ns);
        self.probe.coverage_recovery_ms = None;
        self.probe.global_settle_ms = None;
        self.probe.catch_up_settled_ticks = 0;
        self.catch_up.begin_window(now_ns, sync);
        self.phase = BenchPhase::CatchUpMeasure;
    }

    fn enter_settling_destination(&mut self, now_ns: u64, main_timer: Option<&MainCpuFrameTimer>) {
        self.dest_target_render_seq =
            main_timer.map_or_else(|| self.tick_seq.max(1), MainCpuFrameTimer::current_seq);
        self.dest_wait_started_ns = Some(now_ns);
        self.dest_settled_moves = 0;
        self.phase = BenchPhase::SettlingDestination;
    }
}

struct MoveSampleCtx<'a> {
    now_ns: u64,
    dt_ms: f64,
    pos_m: [f64; 3],
    focused: Option<bool>,
    main_timer: Option<&'a MainCpuFrameTimer>,
    sync: &'a WorldSyncState,
    render: &'a RenderSnapshot,
}

pub struct BenchPlugin {
    pub config: BenchConfig,
    pub outcome: Arc<Mutex<Option<BenchOutcome>>>,
}

#[cfg(feature = "gpu-timing")]
#[derive(Resource, Default)]
struct ExtractedBenchGpuPhaseTag(u32);

#[cfg(feature = "gpu-timing")]
fn extract_bench_gpu_phase_tag(
    runner: bevy::render::Extract<Option<Res<BenchRunner>>>,
    mut extracted: ResMut<ExtractedBenchGpuPhaseTag>,
) {
    extracted.0 = runner
        .as_deref()
        .map_or(0, BenchRunner::active_gpu_phase_tag);
}

#[cfg(feature = "gpu-timing")]
fn record_bench_gpu_phase_tag(
    extracted: Res<ExtractedBenchGpuPhaseTag>,
    recorder: Option<Res<bevy::render::diagnostic::DiagnosticsRecorder>>,
    render_device: Res<bevy::render::renderer::RenderDevice>,
    render_queue: Res<bevy::render::renderer::RenderQueue>,
    mut pending_buffers: ResMut<bevy::render::renderer::PendingCommandBuffers>,
    mut tag_buffer: Local<Option<bevy::render::render_resource::Buffer>>,
) {
    use bevy::render::diagnostic::RecordDiagnostics;
    use bevy::render::render_resource::{
        BufferDescriptor, BufferUsages, CommandEncoderDescriptor, WgpuFeatures,
    };

    let Some(recorder) = recorder else {
        return;
    };
    // 无 TIMESTAMP_QUERY 硬件能力时 Bevy 0.20.1 DiagnosticsRecorder 无 read_buffer，
    // 若仍调用 record_u32 会在当帧立即 get_mapped_range().unwrap() 触发 NotMapped panic；
    // 跳过打标以保持无硬件支持时普通帧时零影响。
    if !render_device
        .features()
        .contains(WgpuFeatures::TIMESTAMP_QUERY)
    {
        return;
    }
    let buf = tag_buffer.get_or_insert_with(|| {
        render_device.create_buffer(&BufferDescriptor {
            label: Some("verdantor_bench_gpu_phase_tag_src"),
            size: 4,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    render_queue.write_buffer(buf, 0, &extracted.0.to_le_bytes());
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("verdantor_bench_gpu_phase_tag_encoder"),
    });
    recorder.record_u32(
        &mut encoder,
        &buf.slice(..),
        crate::diagnostics::BENCH_GPU_PHASE_TAG_NAME,
    );
    pending_buffers.push_encoder(encoder, "verdantor_bench_gpu_phase_tag");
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
            #[cfg(feature = "gpu-timing")]
            render_app
                .init_resource::<ExtractedBenchGpuPhaseTag>()
                .add_systems(ExtractSchedule, extract_bench_gpu_phase_tag)
                .add_systems(
                    bevy::render::renderer::RenderGraph,
                    record_bench_gpu_phase_tag
                        .after(bevy::render::renderer::RenderGraphSystems::Render)
                        .before(bevy::render::diagnostic::resolve_encoder),
                );
        }
        if !app
            .world()
            .contains_resource::<Messages<WindowCloseRequested>>()
        {
            app.add_message::<WindowCloseRequested>();
        }
        if let Some(mut diag) = app.world_mut().get_resource_mut::<FrameDiagnostics>() {
            diag.set_bench_activity(BenchActivity::ColdLoad);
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

type CameraMetaQuery<'w, 's> = Single<
    'w,
    's,
    (
        Option<&'static Projection>,
        Has<DepthPrepass>,
        Has<OcclusionCulling>,
        Option<&'static Msaa>,
    ),
    With<FlyCamera>,
>;

#[derive(SystemParam)]
struct BenchEnv<'w, 's> {
    sync: Res<'w, WorldSyncState>,
    streamer_host: Option<NonSend<'w, StreamerHost>>,
    telemetry: Res<'w, SharedRenderTelemetry>,
    adapter_details: Res<'w, SharedGpuAdapterDetails>,
    cam_state: Res<'w, CameraState>,
    view_config: Res<'w, ViewConfig>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    framepace: Option<Res<'w, FramepaceSettings>>,
    diag: Option<ResMut<'w, FrameDiagnostics>>,
    camera_meta: CameraMetaQuery<'w, 's>,
    windows: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
}

/// 在 `ClientStep::Move` 按统一单调时钟边界采集并结算稳态/飞行帧耗、位移、队列计数与相机步进。
#[expect(
    clippy::too_many_arguments,
    reason = "统一在 ClientStep::Move 边界对齐帧耗采样、轨迹锚定、位移推进与跨段计数结算"
)]
fn step_benchmark_move(
    mut runner: ResMut<BenchRunner>,
    sync: Res<WorldSyncState>,
    streamer_host: Option<NonSend<StreamerHost>>,
    telemetry: Res<SharedRenderTelemetry>,
    cam_state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    main_timer: Option<Res<MainCpuFrameTimer>>,
    #[cfg(any(feature = "gpu-timing", test))] diag_store: Option<Res<DiagnosticsStore>>,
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

    let (diag_seq, seq_src) = match main_timer.as_deref() {
        Some(t) => (
            t.last_completed_seq()
                .unwrap_or_else(|| t.current_seq().saturating_sub(1)),
            "main_cpu_frame_timer (completed N-1)",
        ),
        None => (
            runner.tick_seq.saturating_sub(1),
            "bench_tick_fallback (tick-1)",
        ),
    };
    runner.current_diag_seq = diag_seq;
    runner.diag_seq_source = seq_src;

    let render = telemetry.0.snapshot();
    let focused = windows.single().ok().map(|w| w.focused);
    let streamer_ref = streamer_host.as_deref().and_then(|h| h.streamer.as_ref());

    match runner.phase {
        BenchPhase::StableAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.steady.begin_window(now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.phase = BenchPhase::StableMeasure;
        }
        BenchPhase::StableMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(SamplePhase::Steady, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
            };
            runner.push_sample(SamplePhase::Steady, 0, 0.0, &ctx);
            let steady_elapsed_ms = runner
                .steady
                .start_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
            if steady_elapsed_ms >= runner.config.steady_secs * 1000.0
                && runner.steady.sample_count > 0
            {
                runner.steady.close_window(now_ns, diag_seq, &sync);
                runner.steady_closed_this_frame = true;
                runner.phase = BenchPhase::MovingAnchor;
            }
        }
        BenchPhase::MovingAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.mv.start_pose = Some(cam_state.world_meters(camera.translation));
            runner.moving.begin_window(now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.mv.current_lap = runner.mv.laps_completed + 1;
            runner.mv.lap_distance_m = 0.0;
            runner.dest_wait_started_ns = None;
            runner.probe.move_start_lru_restores = sync.gpu_lru_restores_total;
            match runner.config.route {
                BenchRoute::StraightFlight => {
                    runner.phase = BenchPhase::MovingMeasure;
                }
                BenchRoute::Turnaround => {
                    runner.outbound.begin_window(now_ns, &sync);
                    runner.outbound_mv = MovingTracker {
                        current_lap: 1,
                        start_pose: runner.mv.start_pose,
                        ..MovingTracker::default()
                    };
                    runner.return_mv = MovingTracker::default();
                    runner.phase = BenchPhase::OutboundMeasure;
                }
                BenchRoute::RootJitter => {
                    let root_size_m =
                        crate::mesh_pack::CHUNK_SIZE_METERS * (1_u32 << view_config.lod_max) as f32;
                    let start_world = cam_state.world_meters_f32(camera.translation);
                    let boundary_z = (start_world[2] / root_size_m).round() * root_size_m;
                    let z_start = boundary_z + ROOT_JITTER_HALF_SPAN_M;
                    camera.translation.z = cam_state
                        .local_from_world([start_world[0], start_world[1], z_start])
                        .z;
                    runner.probe.root_boundary_z_m = boundary_z;
                    runner.probe.jitter_phase_m = 0.0;
                    runner.probe.jitter_last_side = 1;
                    runner.probe.jitter_crossings = 0;
                    runner.probe.jitter_max_excursion_m = 0.0;
                    runner.phase = BenchPhase::MovingMeasure;
                }
            }
        }
        BenchPhase::MovingMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(SamplePhase::Moving, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);

            let (step, target_dist) = match runner.config.route {
                BenchRoute::RootJitter => {
                    let step = advance_root_jitter(
                        &mut camera,
                        &cam_state,
                        runner.config.speed_mps,
                        Some(dt_ms),
                        &mut runner.probe,
                    );
                    (step, ROOT_JITTER_TARGET_DISTANCE_M)
                }
                BenchRoute::StraightFlight | BenchRoute::Turnaround => (
                    advance_bench_flight(&mut camera, runner.config.speed_mps, Some(dt_ms)),
                    moving_target_distance(view_config.lod_max),
                ),
            };
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;

            let overshoot = (runner.mv.lap_distance_m - target_dist).max(0.0);
            let pos_m = cam_state.world_meters(camera.translation);
            let lap = runner.mv.current_lap;
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
            };
            runner.push_sample(SamplePhase::Moving, lap, overshoot, &ctx);
            if runner.mv.lap_distance_m >= target_dist {
                runner.mv.laps_completed += 1;
                runner.mv.last_lap_overshoot_m = overshoot;
                runner.mv.total_overshoot_m += overshoot;
                runner.moving.close_window(now_ns, diag_seq, &sync);
                runner.moving_closed_this_frame = true;
                runner.probe.gpu_lru_restores_during_move = sync
                    .gpu_lru_restores_total
                    .saturating_sub(runner.probe.move_start_lru_restores);
                if runner.config.route.uses_catch_up() {
                    let anchor = [pos_m[0] as f32, pos_m[1] as f32, pos_m[2] as f32];
                    runner.probe.move_end = Some(capture_delivery_leg_snapshot(
                        &sync,
                        streamer_ref,
                        anchor,
                        *view_config,
                    ));
                    runner.begin_catch_up(now_ns, anchor, &sync);
                } else {
                    runner.enter_settling_destination(now_ns, main_timer.as_deref());
                }
            }
        }
        BenchPhase::OutboundMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(SamplePhase::Outbound, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let step = advance_bench_flight(&mut camera, runner.config.speed_mps, Some(dt_ms));
            runner.outbound_mv.lap_distance_m += step;
            runner.outbound_mv.total_distance_m += step;
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;

            let overshoot =
                (runner.outbound_mv.lap_distance_m - TURNAROUND_LEG_DISTANCE_M).max(0.0);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
            };
            runner.push_sample(SamplePhase::Outbound, 1, overshoot, &ctx);
            if runner.outbound_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M {
                runner.outbound_mv.laps_completed = 1;
                runner.outbound_mv.last_lap_overshoot_m = overshoot;
                runner.outbound_mv.total_overshoot_m = overshoot;
                runner.outbound.close_window(now_ns, diag_seq, &sync);
                runner.outbound_closed_this_frame = true;
                let anchor = [pos_m[0] as f32, pos_m[1] as f32, pos_m[2] as f32];
                runner.probe.outbound_end = Some(capture_delivery_leg_snapshot(
                    &sync,
                    streamer_ref,
                    anchor,
                    *view_config,
                ));
                camera.rotation = Quat::from_euler(
                    EulerRot::YXZ,
                    runner.config.start_yaw + std::f32::consts::PI,
                    runner.config.start_pitch,
                    0.0,
                );
                runner.return_leg.begin_window(now_ns, &sync);
                runner.return_mv = MovingTracker {
                    current_lap: 1,
                    start_pose: Some(pos_m),
                    ..MovingTracker::default()
                };
                runner.phase = BenchPhase::ReturnMeasure;
            }
        }
        BenchPhase::ReturnMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(SamplePhase::Return, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let step = advance_bench_flight_dir(
                &mut camera,
                -bench_flight_forward(),
                runner.config.speed_mps,
                Some(dt_ms),
            );
            runner.return_mv.lap_distance_m += step;
            runner.return_mv.total_distance_m += step;
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;

            let overshoot = (runner.return_mv.lap_distance_m - TURNAROUND_LEG_DISTANCE_M).max(0.0);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
            };
            runner.push_sample(SamplePhase::Return, 1, overshoot, &ctx);
            if runner.return_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M {
                runner.return_mv.laps_completed = 1;
                runner.return_mv.last_lap_overshoot_m = overshoot;
                runner.return_mv.total_overshoot_m = overshoot;
                runner.mv.laps_completed = 1;
                runner.mv.lap_distance_m =
                    runner.outbound_mv.lap_distance_m + runner.return_mv.lap_distance_m;
                runner.mv.total_distance_m = runner.mv.lap_distance_m;
                runner.mv.last_lap_overshoot_m = overshoot;
                runner.mv.total_overshoot_m = runner.outbound_mv.total_overshoot_m + overshoot;
                runner.return_leg.close_window(now_ns, diag_seq, &sync);
                runner.moving.close_window(now_ns, diag_seq, &sync);
                runner.return_closed_this_frame = true;
                runner.moving_closed_this_frame = true;
                runner.probe.gpu_lru_restores_during_move = sync
                    .gpu_lru_restores_total
                    .saturating_sub(runner.probe.move_start_lru_restores);
                let anchor = [pos_m[0] as f32, pos_m[1] as f32, pos_m[2] as f32];
                runner.probe.return_end = Some(capture_delivery_leg_snapshot(
                    &sync,
                    streamer_ref,
                    anchor,
                    *view_config,
                ));
                runner.begin_catch_up(now_ns, anchor, &sync);
            }
        }
        BenchPhase::CatchUpMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(SamplePhase::CatchUp, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
            };
            runner.push_sample(SamplePhase::CatchUp, 0, 0.0, &ctx);

            let settled_done = runner.probe.global_settle_ms.is_some()
                && runner.probe.catch_up_settled_ticks >= 1
                && (runner.probe.coverage_recovery_ms.is_some()
                    || runner.probe.catch_up_settled_ticks >= 2);
            if settled_done {
                let anchor = runner.probe.catch_up_anchor_pos_m.unwrap_or([
                    pos_m[0] as f32,
                    pos_m[1] as f32,
                    pos_m[2] as f32,
                ]);
                let final_snap =
                    capture_delivery_leg_snapshot(&sync, streamer_ref, anchor, *view_config);
                if runner.probe.coverage_recovery_ms.is_none()
                    && final_snap.spatial_probes.all_target_or_valid_empty()
                {
                    let elapsed_ms = runner
                        .probe
                        .catch_up_start_ns
                        .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
                    runner.probe.coverage_recovery_ms = Some(elapsed_ms);
                }
                runner.probe.catch_up_end = Some(final_snap);
                runner.catch_up.close_window(now_ns, diag_seq, &sync);
                runner.catch_up_closed_this_frame = true;
                runner.enter_settling_destination(now_ns, main_timer.as_deref());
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

fn step_benchmark(
    mut runner: ResMut<BenchRunner>,
    mut env: BenchEnv,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    close_requests: MessageReader<WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&env.telemetry);
    let render = env.telemetry.0.snapshot();
    runner.last_render = Some(render.clone());
    let win_pair = env.windows.single().ok();
    let win_ref = win_pair.map(|(_, w)| w);
    let focused = win_ref.map(|w| w.focused);

    let in_measured_frame = matches!(
        runner.phase,
        BenchPhase::StableMeasure
            | BenchPhase::MovingMeasure
            | BenchPhase::OutboundMeasure
            | BenchPhase::ReturnMeasure
            | BenchPhase::CatchUpMeasure
            | BenchPhase::SettlingDestination
    ) || runner.steady_closed_this_frame
        || runner.moving_closed_this_frame
        || runner.outbound_closed_this_frame
        || runner.return_closed_this_frame
        || runner.catch_up_closed_this_frame;
    if in_measured_frame {
        if let Some(f) = focused {
            runner.audit.focus_observed_frames += 1;
            if !f {
                runner.audit.focus_lost_frames += 1;
            }
        }
        runner.record_resolution_check(win_ref, env.render_scale.as_deref());
        let surface_key = win_pair.map(|(entity, w)| SurfacePresentModeKey::from_window(entity, w));
        let resolved_present_mode = env.adapter_details.resolved_present_mode_for(surface_key);
        runner.record_frame_cap_check(win_ref, env.framepace.as_deref(), resolved_present_mode);
    }

    if runner.phase == BenchPhase::StableMeasure || runner.steady_closed_this_frame {
        runner.steady.record_render_stats(&render);
        runner.steady_closed_this_frame = false;
    }
    let record_peaks = |mv: &mut MovingTracker, render: &RenderSnapshot, sync: &WorldSyncState| {
        mv.gpu_geom_max_bytes = mv.gpu_geom_max_bytes.max(render.gpu_geom_bytes);
        mv.cpu_cache_max_bytes = mv.cpu_cache_max_bytes.max(sync.cpu_mesh_cache_bytes());
        mv.superseded_max = mv.superseded_max.max(sync.superseded_count());
        mv.pending_despawn_max = mv.pending_despawn_max.max(sync.pending_despawn_count());
    };
    if runner.phase == BenchPhase::OutboundMeasure || runner.outbound_closed_this_frame {
        runner.outbound.record_render_stats(&render);
        record_peaks(&mut runner.outbound_mv, &render, &env.sync);
        runner.outbound_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::ReturnMeasure || runner.return_closed_this_frame {
        runner.return_leg.record_render_stats(&render);
        record_peaks(&mut runner.return_mv, &render, &env.sync);
        runner.return_closed_this_frame = false;
    }
    if matches!(
        runner.phase,
        BenchPhase::MovingMeasure | BenchPhase::OutboundMeasure | BenchPhase::ReturnMeasure
    ) || runner.moving_closed_this_frame
    {
        runner.moving.record_render_stats(&render);
        record_peaks(&mut runner.mv, &render, &env.sync);
        runner.moving_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::CatchUpMeasure || runner.catch_up_closed_this_frame {
        runner.catch_up.record_render_stats(&render);
        runner.catch_up_closed_this_frame = false;
    }

    let total_elapsed_secs = now_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000_000.0;
    if total_elapsed_secs >= runner.config.timeout_secs {
        settle_active_phase_tail(&mut runner, &render, now_ns);
        finalize_and_emit(
            &mut runner,
            &env,
            camera.translation,
            TerminationStatus::ControlledTimeout,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    if !close_requests.is_empty() {
        settle_active_phase_tail(&mut runner, &render, now_ns);
        finalize_and_emit(
            &mut runner,
            &env,
            camera.translation,
            TerminationStatus::EarlyExit,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    match runner.phase {
        BenchPhase::ColdLoad => {
            let visible = env.sync.visible_mesh_count();
            if runner.is_world_settled(&env.sync)
                && visible > 0
                && render.gpu_ready_meshes >= visible
                && render.main_opaque_batches > 0
            {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }

            if runner.settled_ticks >= 3 {
                let stats = env.sync.stats();
                #[cfg(test)]
                let loaded_chunks = if runner.test_assume_settled {
                    stats.loaded_chunks.max(visible)
                } else {
                    stats.loaded_chunks
                };
                #[cfg(not(test))]
                let loaded_chunks = stats.loaded_chunks;
                let inflation = if env.sync.total_input_vertices > 0 {
                    env.sync.total_output_vertices as f64 / env.sync.total_input_vertices as f64
                } else {
                    1.0
                };
                runner.cold = ColdLoadReport {
                    wall_ms: now_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000.0,
                    chunks_installed: env.sync.chunks_installed_total,
                    chunks_unloaded: env.sync.chunks_unloaded_total,
                    loaded_chunks,
                    uniform_chunks: stats.uniform_chunks,
                    mixed_chunks: stats.mixed_chunks,
                    non_empty_meshes: visible,
                    lod_chunks: stats.lod_chunks,
                    lod_meshes: env.sync.lod_mesh_counts(),
                    input_vertices: env.sync.total_input_vertices,
                    gpu_vertices: env.sync.total_output_vertices,
                    vertex_inflation: inflation,
                    triangles: env.sync.total_triangles,
                    chunk_mib: stats.total_chunk_bytes as f64 / (1024.0 * 1024.0),
                    bytes_per_voxel: stats.bytes_per_voxel,
                    gpu_geom_mib: render.gpu_geom_bytes as f64 / (1024.0 * 1024.0),
                    cpu_cache_mib: env.sync.cpu_mesh_cache_bytes() as f64 / (1024.0 * 1024.0),
                    main_opaque_batches: render.main_opaque_batches,
                    shadow_batches: render.shadow_batches,
                    end_pipeline: PipelineEndSnapshot::capture(&env.sync),
                };
                runner.cold_complete = true;
                runner.phase = if runner.warmup_left > 0 {
                    BenchPhase::StableWarmup
                } else {
                    BenchPhase::StableAnchor
                };
            }
        }
        BenchPhase::StableWarmup => {
            if runner.warmup_left == 0 {
                runner.phase = BenchPhase::StableAnchor;
            } else {
                runner.warmup_left -= 1;
            }
        }
        BenchPhase::CatchUpMeasure => {
            // 在 ClientStep::Stream 运行后统一采样追赶恢复与全局收敛时刻，避免停下当帧漏检末尾切分。
            let elapsed_ms = if runner.catch_up.sample_count == 0 {
                0.0
            } else {
                runner
                    .probe
                    .catch_up_start_ns
                    .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0)
            };
            if runner.probe.coverage_recovery_ms.is_none()
                && let Some(anchor) = runner.probe.catch_up_anchor_pos_m
            {
                let streamer_ref = env
                    .streamer_host
                    .as_deref()
                    .and_then(|h| h.streamer.as_ref());
                let probes =
                    sample_spatial_probes(&env.sync, streamer_ref, anchor, *env.view_config);
                if probes.all_target_or_valid_empty() {
                    runner.probe.coverage_recovery_ms = Some(elapsed_ms);
                }
            }
            if runner.is_world_settled(&env.sync) {
                if runner.probe.global_settle_ms.is_none() {
                    runner.probe.global_settle_ms = Some(elapsed_ms);
                }
                runner.probe.catch_up_settled_ticks += 1;
            } else {
                runner.probe.catch_up_settled_ticks = 0;
            }
        }
        BenchPhase::SettlingDestination => {
            #[cfg(test)]
            let require_ack =
                env.adapter_details.has_render_app() || runner.test_require_render_ack;
            #[cfg(not(test))]
            let require_ack = env.adapter_details.has_render_app();

            let ack_seq = env
                .diag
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
                let close_ns = runner
                    .catch_up
                    .end_ns
                    .or(runner.moving.end_ns)
                    .unwrap_or(now_ns);
                let need_more_laps = runner.config.route == BenchRoute::StraightFlight
                    && runner.config.profile == BenchProfile::Formal
                    && runner.moving.sample_count < runner.config.min_formal_samples
                    && runner.mv.laps_completed < FORMAL_MAX_LAPS;
                if need_more_laps {
                    runner.reset_camera_to_start(&env.cam_state, &mut camera);
                    runner.settled_ticks = 0;
                    runner.dest_wait_started_ns = None;
                    runner.phase = BenchPhase::MovingLapReset;
                } else {
                    finalize_and_emit(
                        &mut runner,
                        &env,
                        camera.translation,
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
                    &env,
                    camera.translation,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
            }
        }
        BenchPhase::MovingLapReset => {
            if runner.is_world_settled(&env.sync) && env.sync.visible_mesh_count() > 0 {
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
        | BenchPhase::OutboundMeasure
        | BenchPhase::ReturnMeasure
        | BenchPhase::Done => {}
    }

    if let Some(diag) = env.diag.as_deref_mut() {
        let activity = match runner.phase {
            BenchPhase::ColdLoad | BenchPhase::MovingLapReset | BenchPhase::Done => {
                BenchActivity::ColdLoad
            }
            BenchPhase::StableWarmup
            | BenchPhase::StableAnchor
            | BenchPhase::StableMeasure
            | BenchPhase::MovingAnchor
            | BenchPhase::MovingMeasure
            | BenchPhase::OutboundMeasure
            | BenchPhase::ReturnMeasure
            | BenchPhase::CatchUpMeasure
            | BenchPhase::SettlingDestination => BenchActivity::Active,
        };
        diag.set_bench_activity(activity);
    }
}

fn handle_bench_early_exit(
    mut runner: ResMut<BenchRunner>,
    env: BenchEnv,
    camera: Single<&Transform, With<FlyCamera>>,
    app_exits: MessageReader<AppExit>,
) {
    if runner.finalized || runner.phase == BenchPhase::Done || app_exits.is_empty() {
        return;
    }
    let now_ns = runner.current_monotonic_ns(&env.telemetry);
    let render = env.telemetry.0.snapshot();
    settle_active_phase_tail(&mut runner, &render, now_ns);
    finalize_and_emit(
        &mut runner,
        &env,
        camera.translation,
        TerminationStatus::EarlyExit,
        now_ns,
        None,
    );
}

/// 超时或提前退出时，严格保持已完成帧序号单调不重复、不推进未呈现位移，并将帧内残余时长单独记入 `tail_partial_ms`。
fn settle_active_phase_tail(runner: &mut BenchRunner, render: &RenderSnapshot, now_ns: u64) {
    let diag_seq = runner.current_diag_seq;
    let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
    let tail_ms = now_ns.saturating_sub(close_ns) as f64 / 1_000_000.0;
    let close_one = |accum: &mut PhaseAccum| {
        accum.record_tail_partial(tail_ms);
        accum.record_render_stats(render);
        accum.close_window_at_last_move(close_ns, diag_seq);
    };
    match runner.phase {
        BenchPhase::StableMeasure => close_one(&mut runner.steady),
        BenchPhase::MovingMeasure => close_one(&mut runner.moving),
        BenchPhase::OutboundMeasure => {
            close_one(&mut runner.outbound);
            close_one(&mut runner.moving);
        }
        BenchPhase::ReturnMeasure => {
            close_one(&mut runner.return_leg);
            close_one(&mut runner.moving);
        }
        BenchPhase::CatchUpMeasure => close_one(&mut runner.catch_up),
        _ => {}
    }
}

fn finalize_and_emit(
    runner: &mut BenchRunner,
    env: &BenchEnv,
    camera_translation: Vec3,
    termination: TerminationStatus,
    now_ns: u64,
    exit: Option<&mut MessageWriter<AppExit>>,
) {
    if runner.finalized {
        return;
    }
    let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
    let last_render = runner.last_render.clone();
    let close_open = |accum: &mut PhaseAccum| {
        if let Some(last) = &last_render {
            accum.record_render_stats(last);
        }
        accum.close_window_at_last_move(close_ns, runner.current_diag_seq);
    };
    match runner.phase {
        BenchPhase::StableMeasure => close_open(&mut runner.steady),
        BenchPhase::MovingMeasure => close_open(&mut runner.moving),
        BenchPhase::OutboundMeasure => {
            close_open(&mut runner.outbound);
            close_open(&mut runner.moving);
        }
        BenchPhase::ReturnMeasure => {
            close_open(&mut runner.return_leg);
            close_open(&mut runner.moving);
        }
        BenchPhase::CatchUpMeasure => close_open(&mut runner.catch_up),
        _ => {}
    }

    let mut report = build_report(runner, env, camera_translation, termination);

    let (report_path, raw_path) = if runner.config.write_artifacts {
        let target_path = runner.config.resolve_output_path();
        let csv_path = derive_raw_csv_path(&target_path);
        report.raw_samples_path = Some(csv_path.display().to_string());
        if let Err(err) =
            write_bench_artifacts(&report, &runner.raw_samples, &target_path, &csv_path)
        {
            eprintln!("[Verdantor] Failed to write benchmark artifacts: {err}");
            report.validity.is_valid = false;
            report.validity.formal_acceptance_eligible = false;
            report
                .validity
                .failure_codes
                .push("artifact_write_failed".to_owned());
            report
                .validity
                .failure_details
                .push(format!("artifact_write_failed: {err}"));
            (None, None)
        } else {
            (Some(target_path), Some(csv_path))
        }
    } else {
        (None, None)
    };

    print!("{}", format_human_summary(&report, report_path.as_deref()));

    let exit_success = match runner.config.profile {
        BenchProfile::Formal => report.validity.is_valid && report.validity.correctness_passed,
        BenchProfile::Quick => {
            report.validity.is_valid
                && report.validity.correctness_passed
                && matches!(termination, TerminationStatus::Completed)
                && runner.steady.sample_count > 0
                && runner.moving.sample_count > 0
        }
    };

    if let Ok(mut guard) = runner.outcome_sink.lock() {
        *guard = Some(BenchOutcome {
            report_path,
            raw_samples_path: raw_path,
            is_valid: report.validity.is_valid,
            exit_success,
            termination: report.validity.termination,
            failure_codes: report.validity.failure_codes.clone(),
        });
    }

    runner.finalized = true;
    runner.phase = BenchPhase::Done;
    env.telemetry.0.set_bench_inventory_active(false);
    if let Some(exit) = exit {
        exit.write(if exit_success {
            AppExit::Success
        } else {
            AppExit::Error(NonZeroU8::MIN)
        });
    }
}

fn build_route_metrics(
    mv: &MovingTracker,
    target_lap_distance_m: f32,
    speed_mps: f32,
    sample_count: usize,
    min_formal_samples: usize,
    completed_route: bool,
    last_render: Option<&RenderSnapshot>,
) -> MovingRouteMetrics {
    MovingRouteMetrics {
        target_lap_distance_m,
        laps_completed: mv.laps_completed,
        actual_lap_distance_m: mv.lap_distance_m,
        total_distance_m: mv.total_distance_m,
        last_lap_overshoot_m: mv.last_lap_overshoot_m,
        total_overshoot_m: mv.total_overshoot_m,
        speed_mps,
        completed_route,
        sufficient_samples: sample_count >= min_formal_samples,
        superseded_max: mv.superseded_max,
        pending_despawn_max: mv.pending_despawn_max,
        gpu_geom_end_mib: last_render.map_or(0.0, |r| r.gpu_geom_bytes as f64 / (1024.0 * 1024.0)),
        gpu_geom_peak_mib: mv.gpu_geom_max_bytes as f64 / (1024.0 * 1024.0),
        cpu_mesh_cache_peak_mib: mv.cpu_cache_max_bytes as f64 / (1024.0 * 1024.0),
    }
}

fn build_report(
    runner: &BenchRunner,
    env: &BenchEnv,
    camera_translation: Vec3,
    termination: TerminationStatus,
) -> BenchReport {
    let diag = env.diag.as_deref();
    let gpu_timing_enabled = runner.is_gpu_timing_enabled();
    let timestamp_query_supported = runner
        .last_render
        .as_ref()
        .map(|r| r.timestamp_query_supported);
    let steady = runner.steady.finalize(
        SamplePhase::Steady,
        &runner.raw_samples,
        diag,
        None,
        gpu_timing_enabled,
        timestamp_query_supported,
    );

    let (moving, outbound, return_leg, catch_up, delivery_probe) = match runner.config.route {
        BenchRoute::StraightFlight => {
            let target_lap_distance_m = moving_target_distance(env.view_config.lod_max);
            let route_completed =
                runner.mv.laps_completed >= 1 && runner.mv.lap_distance_m >= target_lap_distance_m;
            let route = build_route_metrics(
                &runner.mv,
                target_lap_distance_m,
                runner.config.speed_mps,
                runner.moving.sample_count,
                runner.config.min_formal_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving.finalize(
                SamplePhase::Moving,
                &runner.raw_samples,
                diag,
                Some(route),
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            (moving, None, None, None, None)
        }
        BenchRoute::Turnaround => {
            let out_done = runner.outbound_mv.laps_completed >= 1
                && runner.outbound_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M;
            let ret_done = runner.return_mv.laps_completed >= 1
                && runner.return_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M;
            let out_route = build_route_metrics(
                &runner.outbound_mv,
                TURNAROUND_LEG_DISTANCE_M,
                runner.config.speed_mps,
                runner.outbound.sample_count,
                0,
                out_done,
                runner.outbound.end_render.as_ref(),
            );
            let ret_route = build_route_metrics(
                &runner.return_mv,
                TURNAROUND_LEG_DISTANCE_M,
                runner.config.speed_mps,
                runner.return_leg.sample_count,
                0,
                ret_done,
                runner.return_leg.end_render.as_ref(),
            );
            let combined_route = build_route_metrics(
                &runner.mv,
                TURNAROUND_LEG_DISTANCE_M * 2.0,
                runner.config.speed_mps,
                runner.moving.sample_count,
                runner.config.min_formal_samples,
                out_done && ret_done,
                runner.last_render.as_ref(),
            );
            let outbound = runner.outbound.finalize(
                SamplePhase::Outbound,
                &runner.raw_samples,
                diag,
                Some(out_route),
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            let return_leg = runner.return_leg.finalize(
                SamplePhase::Return,
                &runner.raw_samples,
                diag,
                Some(ret_route),
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            let moving = runner.moving.finalize_matching(
                |p| matches!(p, SamplePhase::Outbound | SamplePhase::Return),
                &runner.raw_samples,
                diag,
                Some(combined_route),
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            let catch_up = runner.catch_up.finalize(
                SamplePhase::CatchUp,
                &runner.raw_samples,
                diag,
                None,
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            let probe = StreamingDeliveryProbeReport {
                route_kind: BenchRoute::Turnaround,
                coverage_recovery_ms: runner.probe.coverage_recovery_ms,
                coverage_recovered: runner.probe.coverage_recovery_ms.is_some(),
                global_settle_ms: runner.probe.global_settle_ms,
                global_settled: runner.probe.global_settle_ms.is_some(),
                gpu_lru_restores_during_move: runner.probe.gpu_lru_restores_during_move,
                boundary_crossings: None,
                max_excursion_m: None,
                root_boundary_z_m: None,
                outbound_end: runner.probe.outbound_end.clone(),
                return_end: runner.probe.return_end.clone(),
                move_end: None,
                catch_up_end: runner.probe.catch_up_end.clone(),
            };
            (
                moving,
                Some(outbound),
                Some(return_leg),
                Some(catch_up),
                Some(probe),
            )
        }
        BenchRoute::RootJitter => {
            let route_completed = runner.mv.laps_completed >= 1
                && runner.mv.lap_distance_m >= ROOT_JITTER_TARGET_DISTANCE_M;
            let route = build_route_metrics(
                &runner.mv,
                ROOT_JITTER_TARGET_DISTANCE_M,
                runner.config.speed_mps,
                runner.moving.sample_count,
                runner.config.min_formal_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving.finalize(
                SamplePhase::Moving,
                &runner.raw_samples,
                diag,
                Some(route),
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            let catch_up = runner.catch_up.finalize(
                SamplePhase::CatchUp,
                &runner.raw_samples,
                diag,
                None,
                gpu_timing_enabled,
                timestamp_query_supported,
            );
            let probe = StreamingDeliveryProbeReport {
                route_kind: BenchRoute::RootJitter,
                coverage_recovery_ms: runner.probe.coverage_recovery_ms,
                coverage_recovered: runner.probe.coverage_recovery_ms.is_some(),
                global_settle_ms: runner.probe.global_settle_ms,
                global_settled: runner.probe.global_settle_ms.is_some(),
                gpu_lru_restores_during_move: runner.probe.gpu_lru_restores_during_move,
                boundary_crossings: Some(runner.probe.jitter_crossings),
                max_excursion_m: Some(runner.probe.jitter_max_excursion_m),
                root_boundary_z_m: Some(runner.probe.root_boundary_z_m),
                outbound_end: None,
                return_end: None,
                move_end: runner.probe.move_end.clone(),
                catch_up_end: runner.probe.catch_up_end.clone(),
            };
            (moving, None, None, Some(catch_up), Some(probe))
        }
    };

    let meta = build_meta(runner, env);
    let validity = evaluate_validity(
        runner,
        &meta,
        &steady,
        &moving,
        outbound.as_ref(),
        return_leg.as_ref(),
        catch_up.as_ref(),
        delivery_probe.as_ref(),
        camera_translation,
        termination,
    );

    BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        scenario: runner.config.route.scenario_id(),
        profile: runner.config.profile,
        scope_note: runner.config.profile.scope_note(),
        timestamp_unix_secs: unix_secs_now(),
        raw_samples_path: None,
        meta,
        validity,
        cold_load: runner.cold.clone(),
        steady,
        moving,
        outbound,
        return_leg,
        catch_up,
        delivery_probe,
    }
}

fn build_meta(runner: &BenchRunner, env: &BenchEnv) -> BenchMeta {
    let cfg = &runner.config;
    let render = runner.last_render.as_ref();
    let window_pair = env.windows.single().ok();
    let window = window_pair.map(|(_, w)| w);
    let pbr = env.pbr_stats.as_deref().copied();
    let adapter_full = env.adapter_details.0.adapter.get().cloned();
    let (gpu_adapter, gpu_backend) = match (&adapter_full, render.and_then(|r| r.adapter.as_ref()))
    {
        (Some(full), _) => (Some(full.name.clone()), Some(full.backend.clone())),
        (None, Some((name, backend))) => (Some(name.clone()), Some(backend.clone())),
        (None, None) => (None, None),
    };
    let (projection_kind, fov_y_deg) = match env.camera_meta.0 {
        Some(Projection::Perspective(p)) => ("perspective", Some(p.fov.to_degrees())),
        Some(Projection::Orthographic(_)) => ("orthographic", None),
        Some(Projection::Custom(_)) => ("custom", None),
        None => ("missing", None),
    };
    let window_physical = window.map(|w| [w.physical_width(), w.physical_height()]);
    let (scale, applied_aa, internal_3d_resolution) = match env.render_scale.as_deref() {
        Some(p) => (
            p.scale,
            p.last_applied_anti_aliasing().map(|a| a.label().to_owned()),
            window_physical.map(|[w, h]| {
                let (iw, ih) = p.effective_internal_3d_size((w, h));
                [iw, ih]
            }),
        ),
        None => (
            cfg.render_scale,
            None,
            window_physical.map(|[w, h]| {
                let (iw, ih) = scaled_3d_size((w, h), cfg.render_scale);
                [iw, ih]
            }),
        ),
    };
    let active_seed = env.sync.active_seed();
    let max_fps_effective = env
        .framepace
        .as_deref()
        .map(|fp| format_framepace_limiter_effective(&fp.limiter));
    let requested_present_mode = window.map(|w| w.present_mode);
    let surface_key = window_pair.map(|(entity, w)| SurfacePresentModeKey::from_window(entity, w));
    let resolved_present_mode = env.adapter_details.resolved_present_mode_for(surface_key);
    let vsync_effective = effective_vsync_state(requested_present_mode, resolved_present_mode);
    let fps_cap_active = cfg.max_fps_requested.is_capped()
        || env
            .framepace
            .as_deref()
            .is_some_and(|fp| framepace_limiter_is_capped(&fp.limiter))
        || runner.audit.fps_cap_observed_frames > 0;
    let vsync_cap_active = cfg.vsync_requested
        || vsync_effective == Some(true)
        || runner.audit.vsync_cap_observed_frames > 0;
    let frame_rate_capped = fps_cap_active || vsync_cap_active;
    BenchMeta {
        seed_requested: cfg.world_seed_requested.to_string(),
        seed_effective: active_seed.to_string(),
        seed_hex: format!("0x{active_seed:016x}"),
        pack_dir_requested: cfg.pack_dir_requested.clone(),
        lod_max: env.view_config.lod_max,
        lod_quality: env.view_config.lod_quality.label().to_owned(),
        radius_chunks: env.view_config.radius_chunks,
        effective_radius_m: env.view_config.effective_radius_meters(),
        budget_requested: if cfg.max_throughput {
            "max-throughput"
        } else {
            "honest"
        },
        budget_effective: if env.sync.burst_load_budget {
            "max-throughput"
        } else {
            "honest"
        },
        burst_load_budget: env.sync.burst_load_budget,
        window_mode_requested: cfg.window_mode_requested.clone(),
        window_mode_effective: window.map(|w| window_mode_label(w.mode).to_owned()),
        resolution_requested: cfg.resolution_requested.map(|(w, h)| [w, h]),
        expected_resolution: cfg.expected_resolution.map(|(w, h)| [w, h]),
        window_physical,
        internal_3d_resolution,
        resolution_observed_frames: runner.audit.resolution_observed_frames,
        resolution_mismatch_frames: runner.audit.resolution_mismatch_frames,
        first_resolution_mismatch: runner.audit.first_resolution_mismatch.clone(),
        render_scale_percent: scale.percent(),
        anti_aliasing_requested: cfg.anti_aliasing.label().to_owned(),
        anti_aliasing_effective: applied_aa,
        msaa_effective: env
            .camera_meta
            .3
            .map(|m| format_msaa_effective(*m).to_owned()),
        vsync_requested: cfg.vsync_requested,
        present_mode: requested_present_mode.map(|m| format!("{m:?}")),
        present_mode_effective: resolved_present_mode.as_str().to_owned(),
        vsync_effective,
        vsync_proven: None,
        max_fps_requested: cfg.max_fps_requested.config_value_string(),
        max_fps_effective,
        fps_cap_active,
        vsync_cap_active,
        frame_rate_capped,
        pipelined_rendering: cfg.pipelined_rendering,
        depth_prepass: Some(env.camera_meta.1),
        occlusion_culling: Some(env.camera_meta.2),
        projection_kind,
        fov_y_deg,
        gpu_adapter,
        gpu_backend,
        gpu_driver: adapter_full.map(|a| a.driver),
        gpu_preprocessing: render.map(|r| match r.preprocessing_mode {
            0 => "None",
            1 => "PreprocessingOnly",
            2 => "Culling",
            _ => "Unknown",
        }),
        multi_draw_indirect_count: render.map(|r| r.multi_draw_indirect_count),
        timestamp_query_supported: render.map(|r| r.timestamp_query_supported),
        pbr_stats_present: pbr.is_some(),
        pbr_fallback_1x1: pbr.is_none_or(|p| p.is_fallback_1x1()),
        pbr_loaded_maps: pbr.map_or(0, |p| p.loaded_maps),
        pbr_expected_maps: pbr.map_or(0, |p| p.expected_maps),
        pbr_dims: pbr.map(|p| [p.width, p.height]),
        pbr_vram_mib: pbr.map(|p| p.vram_bytes as f64 / (1024.0 * 1024.0)),
        focus_observed_frames: runner.audit.focus_observed_frames,
        focus_lost_frames: runner.audit.focus_lost_frames,
        focus_maintained: (runner.audit.focus_observed_frames > 0)
            .then_some(runner.audit.focus_lost_frames == 0),
        steady_target_secs: cfg.steady_secs,
        timeout_secs: cfg.timeout_secs,
        min_formal_samples: cfg.min_formal_samples,
        speed_mps: cfg.speed_mps,
        start_pos: cfg.start_pos,
        start_yaw: cfg.start_yaw,
        start_pitch: cfg.start_pitch,
        moving_start_pose: runner.mv.start_pose,
        route: cfg.route,
        frame_seq_source: runner.diag_seq_source,
        runner: cfg.runner_identity.clone(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "汇总各阶段指标与路由完成状态进行统一有效性裁决"
)]
fn evaluate_validity(
    runner: &BenchRunner,
    meta: &BenchMeta,
    steady: &PhaseMetrics,
    moving: &PhaseMetrics,
    outbound: Option<&PhaseMetrics>,
    return_leg: Option<&PhaseMetrics>,
    catch_up: Option<&PhaseMetrics>,
    delivery_probe: Option<&StreamingDeliveryProbeReport>,
    camera_translation: Vec3,
    mut termination: TerminationStatus,
) -> ValidityReport {
    let mut codes = Vec::new();
    let mut details = Vec::new();
    let mut push = |code: &str, detail: String| {
        codes.push(code.to_owned());
        details.push(format!("{code}: {detail}"));
    };

    let route = moving
        .route
        .as_ref()
        .expect("moving phase always has route");
    let terrain_loaded =
        runner.cold_complete && runner.cold.loaded_chunks > 0 && runner.cold.non_empty_meshes > 0;
    let extra_batches_ok = outbound.is_none_or(|p| {
        p.main_opaque_batches_max > 0 && p.main_opaque_batches_latest.unwrap_or(0) > 0
    }) && return_leg.is_none_or(|p| {
        p.main_opaque_batches_max > 0 && p.main_opaque_batches_latest.unwrap_or(0) > 0
    });
    let render_batches_observed = runner.cold.main_opaque_batches > 0
        && steady.main_opaque_batches_max > 0
        && steady.main_opaque_batches_latest.unwrap_or(0) > 0
        && moving.main_opaque_batches_max > 0
        && moving.main_opaque_batches_latest.unwrap_or(0) > 0
        && extra_batches_ok
        && runner
            .destination_acked_opaque_batches
            .is_none_or(|b| b > 0);
    let finite_pose = camera_translation.is_finite()
        && route.total_distance_m.is_finite()
        && route.actual_lap_distance_m.is_finite();
    let route_completed = route.completed_route && finite_pose;
    let counters_consistent = steady.end_clock_ns >= steady.start_clock_ns
        && moving.end_clock_ns >= moving.start_clock_ns
        && outbound.is_none_or(|p| p.end_clock_ns >= p.start_clock_ns)
        && return_leg.is_none_or(|p| p.end_clock_ns >= p.start_clock_ns)
        && catch_up.is_none_or(|p| p.end_clock_ns >= p.start_clock_ns)
        && runner
            .raw_samples
            .windows(2)
            .all(|w| w[1].frame_seq > w[0].frame_seq)
        && runner
            .raw_samples
            .iter()
            .all(|s| s.dt_ms.is_finite() && s.dt_ms >= 0.0);

    let mut issues = Vec::new();
    if !terrain_loaded {
        issues.push("terrain failed to finish cold load with visible meshes".to_owned());
    }
    if !render_batches_observed {
        issues.push(format!(
            "missing opaque render batches (cold={}, steady_max={}, steady_latest={:?}, moving_max={}, moving_latest={:?}, dest_acked={:?})",
            runner.cold.main_opaque_batches,
            steady.main_opaque_batches_max,
            steady.main_opaque_batches_latest,
            moving.main_opaque_batches_max,
            moving.main_opaque_batches_latest,
            runner.destination_acked_opaque_batches
        ));
    }
    if !route_completed {
        issues.push(format!(
            "spatial route incomplete ({:.2}/{:.2} m, laps={})",
            route.actual_lap_distance_m, route.target_lap_distance_m, route.laps_completed
        ));
    }
    if !counters_consistent {
        issues.push("cross-phase monotonic clock or sample consistency check failed".to_owned());
    }
    if let Some(dp) = delivery_probe
        && (dp.global_settled || termination == TerminationStatus::Completed)
        && !dp.coverage_recovered
    {
        let bad = dp
            .catch_up_end
            .as_ref()
            .map_or(0, |s| s.spatial_probes.missing_or_overlapping);
        let parent = dp
            .catch_up_end
            .as_ref()
            .map_or(0, |s| s.spatial_probes.valid_parent_fallback);
        push(
            "unrecovered_coverage",
            format!(
                "catch-up settled without recovering spatial probes (global_settled={}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                dp.global_settled
            ),
        );
        issues.push(format!(
            "spatial probe coverage never recovered after catch-up settle (missing_or_overlapping={bad}, valid_parent_fallback={parent})"
        ));
    }
    let correctness_passed = issues.is_empty();

    if let Some(detail) = &runner.render_ack_timeout_detail {
        push("render_ack_timeout", detail.clone());
    } else if termination == TerminationStatus::ControlledTimeout {
        push(
            "controlled_timeout",
            format!("exceeded wall-clock timeout {:.1}s", meta.timeout_secs),
        );
    } else if termination == TerminationStatus::EarlyExit {
        push(
            "early_exit",
            "benchmark received window close or early AppExit before completion".to_owned(),
        );
    }

    let missing_extra = outbound.is_some_and(|p| p.frames == 0)
        || return_leg.is_some_and(|p| p.frames == 0)
        || catch_up.is_some_and(|p| p.frames == 0);
    if steady.frames == 0 || moving.frames == 0 || missing_extra {
        push(
            "empty_samples",
            format!(
                "missing phase samples (steady={}, moving={}, outbound={:?}, return={:?}, catch_up={:?})",
                steady.frames,
                moving.frames,
                outbound.map(|p| p.frames),
                return_leg.map(|p| p.frames),
                catch_up.map(|p| p.frames),
            ),
        );
    }

    if meta.focus_maintained == Some(false) {
        push(
            "lost_focus",
            format!(
                "window lost focus during {} of {} measured frames",
                meta.focus_lost_frames, meta.focus_observed_frames
            ),
        );
    } else if runner.config.profile == BenchProfile::Formal && meta.focus_maintained.is_none() {
        push(
            "lost_focus",
            "window focus could not be proven (no PrimaryWindow focus samples)".to_owned(),
        );
    }

    if meta.pbr_fallback_1x1
        || (meta.pbr_expected_maps > 0 && meta.pbr_loaded_maps < meta.pbr_expected_maps)
    {
        push(
            "asset_fallback",
            format!(
                "PBR texture atlas fallback or incomplete load (present={}, fallback_1x1={}, loaded={}/{})",
                meta.pbr_stats_present,
                meta.pbr_fallback_1x1,
                meta.pbr_loaded_maps,
                meta.pbr_expected_maps
            ),
        );
    }

    if meta.resolution_mismatch_frames > 0 {
        push(
            "resolution_mismatch",
            format!(
                "resolution/internal-3D deviated in {}/{} measured frames ({})",
                meta.resolution_mismatch_frames,
                meta.resolution_observed_frames,
                meta.first_resolution_mismatch
                    .as_deref()
                    .unwrap_or("unknown")
            ),
        );
    } else if let Some(expected_res) = meta.expected_resolution {
        match meta.window_physical {
            Some(actual) if actual == expected_res => {}
            Some(actual) => push(
                "resolution_mismatch",
                format!(
                    "expected {}x{}, effective window {}x{}",
                    expected_res[0], expected_res[1], actual[0], actual[1]
                ),
            ),
            None => push(
                "resolution_mismatch",
                format!(
                    "expected {}x{}, window physical resolution unavailable",
                    expected_res[0], expected_res[1]
                ),
            ),
        }
    } else if meta.window_physical == Some([0, 0])
        || (runner.config.profile == BenchProfile::Formal && meta.window_physical.is_none())
    {
        push(
            "resolution_mismatch",
            "effective physical window resolution missing or zero".to_owned(),
        );
    }

    if meta.frame_rate_capped {
        let mut cap_causes = Vec::new();
        if meta.fps_cap_active {
            cap_causes.push(format!(
                "max_fps_requested={}, max_fps_effective={}",
                meta.max_fps_requested,
                meta.max_fps_effective.as_deref().unwrap_or("absent"),
            ));
        }
        if meta.vsync_cap_active {
            cap_causes.push(format!(
                "vsync_requested={}, present_mode={}, present_mode_effective={}",
                meta.vsync_requested,
                meta.present_mode.as_deref().unwrap_or("absent"),
                meta.present_mode_effective,
            ));
        }
        if let Some(first) = &runner.audit.first_frame_cap_observed {
            cap_causes.push(format!("first_observed=({first})"));
        }
        push(
            "frame_rate_capped",
            format!(
                "frame rate cap active ({}); not eligible for standard formal performance acceptance",
                cap_causes.join("; ")
            ),
        );
    }
    if runner.config.profile == BenchProfile::Formal
        && !meta.vsync_cap_active
        && (meta.vsync_effective != Some(false) || runner.audit.present_mode_unconfirmed_frames > 0)
    {
        push(
            "present_mode_unconfirmed",
            format!(
                "effective swapchain present_mode could not be confirmed uncapped (requested={}, effective={}, unconfirmed_frames={}); fail-closed for standard formal performance acceptance",
                meta.present_mode.as_deref().unwrap_or("absent"),
                meta.present_mode_effective,
                runner.audit.present_mode_unconfirmed_frames,
            ),
        );
    }

    if runner.config.profile == BenchProfile::Formal && !route.sufficient_samples {
        push(
            "insufficient_samples",
            format!(
                "moving samples {} < formal minimum {} after {} lap(s)",
                moving.frames, meta.min_formal_samples, route.laps_completed
            ),
        );
    }

    if !correctness_passed {
        push("correctness_failure", issues.join("; "));
        if termination == TerminationStatus::Completed {
            termination = TerminationStatus::CorrectnessFailed;
        }
    }

    let is_valid = match runner.config.profile {
        BenchProfile::Formal => codes.is_empty(),
        BenchProfile::Quick => {
            termination == TerminationStatus::Completed
                && correctness_passed
                && steady.frames > 0
                && moving.frames > 0
                && !meta.frame_rate_capped
        }
    };
    let formal_acceptance_eligible = runner.config.profile == BenchProfile::Formal
        && codes.is_empty()
        && !meta.burst_load_budget
        && !meta.frame_rate_capped;

    ValidityReport {
        is_valid,
        formal_acceptance_eligible,
        termination,
        correctness_passed,
        terrain_loaded,
        render_batches_observed,
        route_completed,
        counters_consistent,
        failure_codes: codes,
        failure_details: details,
    }
}

/// 场景基准产物的默认输出根目录（与 `./saves` 玩家存档目录完全解耦）。
///
/// 从 `current_dir()` 向上查找同时包含 `Cargo.toml` 与 `.git`（目录或 worktree 文件）的仓库根，
/// 锚定至 `<repo_root>/.local/benchmarks`，确保从 `crates/client/` 等子目录执行时仍落入根
/// `.gitignore` 忽略的 `/.local/`；未处于源码仓库内时回退至相对路径 `.local/benchmarks`。
pub(crate) fn default_bench_output_dir() -> PathBuf {
    match std::env::current_dir() {
        Ok(cwd) => default_bench_output_dir_from(&cwd),
        Err(_) => PathBuf::from(".local").join("benchmarks"),
    }
}

fn default_bench_output_dir_from(start_dir: &Path) -> PathBuf {
    for ancestor in start_dir.ancestors() {
        if ancestor.join("Cargo.toml").is_file() && ancestor.join(".git").exists() {
            return ancestor.join(".local").join("benchmarks");
        }
    }
    PathBuf::from(".local").join("benchmarks")
}

/// 生成默认场景基准报告路径：`<default_dir>/bench-<profile>-<epoch_ms>.toml`。
fn default_bench_report_path_in(default_dir: &Path, profile: BenchProfile) -> PathBuf {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    default_dir.join(format!("bench-{}-{ms}.toml", profile.as_str()))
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
    for path in [report_path, csv_path] {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir '{}' failed: {e}", parent.display()))?;
        }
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
            s.phase.as_str(),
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

fn format_human_summary(report: &BenchReport, report_path: Option<&Path>) -> String {
    let m = &report.meta;
    let v = &report.validity;
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "=== Verdantor Bench [{} | {}] valid={} formal={} term={} ===",
        report.scenario,
        report.profile.as_str().to_uppercase(),
        v.is_valid,
        v.formal_acceptance_eligible,
        v.termination.as_str()
    );
    if !v.failure_details.is_empty() {
        let _ = writeln!(out, "failures    : {}", v.failure_details.join(" | "));
    }
    let _ = writeln!(
        out,
        "env         : seed={} | lod={} ({:.0}m, {}) | win={:?} internal={:?} ({}%) aa={} | max_fps={:?} present={:?}->{} capped={} | budget={} | adapter={:?} | pbr_ok={} | focus={:?}",
        m.seed_hex,
        m.lod_max,
        m.effective_radius_m,
        m.lod_quality,
        m.window_physical,
        m.internal_3d_resolution,
        m.render_scale_percent,
        m.anti_aliasing_requested,
        m.max_fps_effective
            .as_deref()
            .unwrap_or(&m.max_fps_requested),
        m.present_mode,
        m.present_mode_effective,
        m.frame_rate_capped,
        m.budget_effective,
        m.gpu_adapter,
        !m.pbr_fallback_1x1 && m.pbr_loaded_maps >= m.pbr_expected_maps,
        m.focus_maintained,
    );
    let c = &report.cold_load;
    let _ = writeln!(
        out,
        "cold_load   : {:.2}ms | chunks={} meshes={} | voxel={:.2}MiB ({:.4} B/vox) | gpu={:.2}MiB",
        c.wall_ms,
        c.loaded_chunks,
        c.non_empty_meshes,
        c.chunk_mib,
        c.bytes_per_voxel,
        c.gpu_geom_mib,
    );
    write_phase_line(&mut out, "steady", &report.steady);
    write_phase_line(&mut out, "moving", &report.moving);
    if let Some(p) = &report.outbound {
        write_phase_line(&mut out, "outbound", p);
    }
    if let Some(p) = &report.return_leg {
        write_phase_line(&mut out, "return", p);
    }
    if let Some(p) = &report.catch_up {
        write_phase_line(&mut out, "catch_up", p);
    }
    if let Some(r) = &report.moving.route {
        let _ = writeln!(
            out,
            "moving_route: done={} laps={} dist={:.2}/{:.2}m overshoot={:.2}m gpu_peak={:.2}MiB cpu_peak={:.2}MiB",
            r.completed_route,
            r.laps_completed,
            r.actual_lap_distance_m,
            r.target_lap_distance_m,
            r.last_lap_overshoot_m,
            r.gpu_geom_peak_mib,
            r.cpu_mesh_cache_peak_mib,
        );
    }
    if let Some(dp) = &report.delivery_probe {
        let cov = dp
            .coverage_recovery_ms
            .map_or_else(|| "UNRECOVERED".to_owned(), |v| format!("{v:.2}ms"));
        let settle = dp
            .global_settle_ms
            .map_or_else(|| "UNSETTLED".to_owned(), |v| format!("{v:.2}ms"));
        let jitter_info = dp.boundary_crossings.map_or_else(String::new, |c| {
            format!(
                " | crossings={} excursion={:.3}m boundary_z={:.1}m",
                c,
                dp.max_excursion_m.unwrap_or(0.0),
                dp.root_boundary_z_m.unwrap_or(0.0)
            )
        });
        let _ = writeln!(
            out,
            "delivery    : cov_recovery={} (ok={}) | global_settle={} (ok={}) | lru_restores={}{}",
            cov,
            dp.coverage_recovered,
            settle,
            dp.global_settled,
            dp.gpu_lru_restores_during_move,
            jitter_info,
        );
        for (label, snap) in [
            ("probe_out", dp.outbound_end.as_ref()),
            ("probe_ret", dp.return_end.as_ref()),
            ("probe_move", dp.move_end.as_ref()),
            ("probe_settle", dp.catch_up_end.as_ref()),
        ] {
            if let Some(s) = snap {
                let p = &s.pipeline;
                let d = &s.spatial_demand;
                let pr = &s.spatial_probes;
                let _ = writeln!(
                    out,
                    "{label:<12}: backlog={} (gen={}/{} mesh={}/{} pack={}/{} inst={} sup={} desp={}) demand={}/{} probes=[ready={} parent={} air={} bad={}]",
                    s.unfinished_work_total,
                    p.pending_gen,
                    p.in_flight_gen,
                    p.pending_mesh,
                    p.in_flight_mesh,
                    p.pending_pack,
                    p.in_flight_pack,
                    p.pending_install,
                    p.superseded,
                    p.pending_despawn,
                    d.delivered_target_chunks,
                    d.desired_chunks,
                    pr.target_precision_ready,
                    pr.valid_parent_fallback,
                    pr.valid_empty_air,
                    pr.missing_or_overlapping,
                );
            }
        }
    }
    if let Some(p) = report_path {
        let _ = writeln!(
            out,
            "artifacts   : report={} csv={}",
            p.display(),
            report.raw_samples_path.as_deref().unwrap_or("-")
        );
    }
    out
}

fn write_phase_line(out: &mut String, name: &str, phase: &PhaseMetrics) {
    let ft = phase.frame_time_ms.as_ref().map_or_else(
        || "MISSING".to_owned(),
        |s| {
            format!(
                "p50={:.3} p95={:.3} p99={:.3} max={:.3}ms",
                s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms
            )
        },
    );
    let gpu = phase.gpu_pass_ms.main_opaque_pass.as_ref().map_or_else(
        || {
            format!(
                "MISSING({})",
                phase.gpu_pass_ms.missing_reason.unwrap_or("unknown")
            )
        },
        |s| {
            let depth = phase
                .gpu_pass_ms
                .depth_prepass
                .as_ref()
                .map_or_else(|| "-".to_owned(), |d| format!("{:.3}", d.p50_ms));
            let shadow = phase
                .gpu_pass_ms
                .shadow_pass
                .as_ref()
                .map_or_else(|| "-".to_owned(), |d| format!("{:.3}", d.p50_ms));
            let total = phase
                .gpu_pass_ms
                .gpu_total
                .as_ref()
                .map_or_else(|| "-".to_owned(), |d| format!("{:.3}", d.p50_ms));
            format!(
                "opaque={:.3}/{:.3}ms(n={}) depth={} shadow={} total={}",
                s.p50_ms, s.p95_ms, s.samples, depth, shadow, total
            )
        },
    );
    let _ = writeln!(
        out,
        "{name:<12}: n={} wall={:.1}ms tail={:.1}ms {} gpu=[{}] over={} severe={} inst/un={}/{} batches={}/{}",
        phase.frames,
        phase.wall_ms,
        phase.tail_partial_ms.unwrap_or(0.0),
        ft,
        gpu,
        phase.over_budget_frames,
        phase.severe_long_frames.len(),
        phase.chunks_installed,
        phase.chunks_unloaded,
        phase.main_opaque_batches_max,
        phase.shadow_batches_max,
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

#[inline]
fn bench_flight_forward() -> Vec3 {
    Vec3::new(0.25, 0.0, -0.968_245_8).normalize()
}

fn advance_bench_flight(camera: &mut Transform, speed_mps: f32, frame_ms: Option<f64>) -> f32 {
    advance_bench_flight_dir(camera, bench_flight_forward(), speed_mps, frame_ms)
}

fn advance_bench_flight_dir(
    camera: &mut Transform,
    dir: Vec3,
    speed_mps: f32,
    frame_ms: Option<f64>,
) -> f32 {
    // 严格按真实墙钟帧耗时推进位移，禁止单帧步长截断为慢帧提供“位移减免”。
    let dt = frame_ms.map_or(0.0, |ms| (ms.max(0.0) / 1000.0) as f32);
    let dist = speed_mps * dt;
    camera.translation += dir * dist;
    dist
}

fn advance_root_jitter(
    camera: &mut Transform,
    cam_state: &CameraState,
    speed_mps: f32,
    frame_ms: Option<f64>,
    probe: &mut DeliveryProbeTracker,
) -> f32 {
    let dt = frame_ms.map_or(0.0, |ms| ms.max(0.0) / 1000.0);
    let step_f64 = f64::from(speed_mps) * dt;
    let prev_phase = probe.jitter_phase_m;
    let new_phase = prev_phase + step_f64;
    probe.jitter_phase_m = new_phase;

    let span = 0.20_f64;
    let half_span = 0.10_f64;
    debug_assert!((span as f32 - ROOT_JITTER_SPAN_M).abs() < 1e-6);
    debug_assert!((half_span as f32 - ROOT_JITTER_HALF_SPAN_M).abs() < 1e-6);
    let period = 2.0 * span;
    let u = new_phase.rem_euclid(period);
    let offset_z = if u <= span {
        half_span - u
    } else {
        -half_span + (u - span)
    };
    let target_world_z = probe.root_boundary_z_m + offset_z as f32;
    let cur_world = cam_state.world_meters_f32(camera.translation);
    camera.translation.z = cam_state
        .local_from_world([cur_world[0], cur_world[1], target_world_z])
        .z;

    let z_start = probe.root_boundary_z_m + ROOT_JITTER_HALF_SPAN_M;
    probe.jitter_max_excursion_m = probe
        .jitter_max_excursion_m
        .max((target_world_z - z_start).abs());
    let prev_turns = (prev_phase / span).floor() as u64;
    let new_turns = (new_phase / span).floor() as u64;
    if new_turns > prev_turns {
        probe.jitter_max_excursion_m = probe.jitter_max_excursion_m.max(ROOT_JITTER_SPAN_M);
    }

    // 精确解析三角波在 [prev_phase, new_phase] 内跨过根格边界的次数，避免长帧双次跨界被漏计为 0。
    let prev_crossings = ((prev_phase + half_span) / span).floor() as u64;
    let new_crossings = ((new_phase + half_span) / span).floor() as u64;
    probe.jitter_crossings += new_crossings.saturating_sub(prev_crossings) as usize;
    probe.jitter_last_side = if target_world_z >= probe.root_boundary_z_m {
        1_i8
    } else {
        -1_i8
    };
    step_f64 as f32
}

fn build_spatial_probe_points(anchor_pos_m: [f32; 3], view_config: ViewConfig) -> Vec<[f32; 3]> {
    let forward = bench_flight_forward();
    let right = Vec3::new(-forward.z, 0.0, forward.x);
    let eff_r = view_config.effective_radius_meters();
    let mut points = Vec::with_capacity(13);

    // 近景 L0 环带（每处抽查 y=4m 与 y=-4m，覆盖默认程序化地表 [-7m, +13m] 起伏带）。
    let near_d = 32.0_f32.min((eff_r * 0.45).max(0.0));
    let near_offsets = [
        Vec3::ZERO,
        forward * near_d,
        -forward * near_d,
        right * near_d,
        -right * near_d,
    ];
    for off in near_offsets {
        let x = anchor_pos_m[0] + off.x;
        let z = anchor_pos_m[2] + off.z;
        points.push([x, 4.0, z]);
        if view_config.lod_max > 0 || view_config.radius_chunks >= 2 {
            points.push([x, -4.0, z]);
        }
    }

    // 中景 LOD 抽查点（仅在 L1+ 且严格位于当前有效视距内时加入）。
    if view_config.lod_max >= 1 && eff_r >= 220.0 {
        let mid_d = 160.0_f32.min(eff_r * 0.6);
        for dir in [forward, -forward] {
            points.push([
                anchor_pos_m[0] + dir.x * mid_d,
                4.0,
                anchor_pos_m[2] + dir.z * mid_d,
            ]);
        }
    }

    // 高空纯空域参考点（严格高于程序化最大地表高度且位于根网格垂直界内）。
    let sky_y = if view_config.lod_max > 0 {
        84.0
    } else {
        let max_y = (view_config.radius_chunks.saturating_sub(1).max(1) as f32) * 16.0;
        anchor_pos_m[1].max(48.0).min(anchor_pos_m[1] + max_y - 8.0)
    };
    points.push([anchor_pos_m[0], sky_y, anchor_pos_m[2]]);
    points
}

fn sample_spatial_probes(
    sync: &WorldSyncState,
    streamer: Option<&WorldStreamer>,
    anchor_pos_m: [f32; 3],
    view_config: ViewConfig,
) -> SpatialProbeSummary {
    let points = build_spatial_probe_points(anchor_pos_m, view_config);
    let mut summary = SpatialProbeSummary {
        total_points: points.len(),
        anchor_pos_m,
        ..SpatialProbeSummary::default()
    };
    for pt in points {
        match sync.probe_spatial_point(pt, streamer) {
            SpatialProbeStatus::TargetPrecisionReady => summary.target_precision_ready += 1,
            SpatialProbeStatus::ValidParentFallback => summary.valid_parent_fallback += 1,
            SpatialProbeStatus::ValidEmptyAir => summary.valid_empty_air += 1,
            SpatialProbeStatus::MissingOrOverlapping => summary.missing_or_overlapping += 1,
        }
    }
    summary
}

fn capture_delivery_leg_snapshot(
    sync: &WorldSyncState,
    streamer: Option<&WorldStreamer>,
    anchor_pos_m: [f32; 3],
    view_config: ViewConfig,
) -> DeliveryLegSnapshot {
    let pipeline = PipelineEndSnapshot::capture(sync);
    let unfinished_work_total = pipeline.total_unfinished_work();
    let spatial_demand = sync.spatial_demand_snapshot(streamer);
    let spatial_probes = sample_spatial_probes(sync, streamer, anchor_pos_m, view_config);
    DeliveryLegSnapshot {
        unfinished_work_total,
        pipeline,
        spatial_demand,
        spatial_probes,
    }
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

#[inline]
const fn present_mode_always_caps_frame_rate(mode: PresentMode) -> bool {
    matches!(
        mode,
        PresentMode::AutoVsync | PresentMode::Fifo | PresentMode::FifoRelaxed
    )
}

#[inline]
const fn effective_vsync_state(
    requested: Option<PresentMode>,
    resolved: ResolvedPresentMode,
) -> Option<bool> {
    match resolved.caps_frame_rate() {
        Some(capped) => Some(capped),
        None => match requested {
            Some(mode) if present_mode_always_caps_frame_rate(mode) => Some(true),
            _ => None,
        },
    }
}

#[inline]
fn framepace_limiter_is_capped(limiter: &Limiter) -> bool {
    match limiter {
        Limiter::Off => false,
        Limiter::Auto => true,
        Limiter::Manual(duration) => !duration.is_zero(),
    }
}

fn format_framepace_limiter_effective(limiter: &Limiter) -> String {
    match limiter {
        Limiter::Off => "unlimited".to_owned(),
        Limiter::Auto => "auto".to_owned(),
        Limiter::Manual(duration) if duration.is_zero() => "unlimited".to_owned(),
        Limiter::Manual(duration) => {
            let fps = 1.0 / duration.as_secs_f64();
            let rounded = fps.round();
            if (fps - rounded).abs() < 1e-3 && rounded >= 1.0 {
                format!("{}", rounded as u32)
            } else {
                format!("{fps:.2}")
            }
        }
    }
}

#[inline]
const fn format_msaa_effective(msaa: Msaa) -> &'static str {
    match msaa {
        Msaa::Off => "Off",
        Msaa::Sample2 => "2x",
        Msaa::Sample4 => "4x",
        Msaa::Sample8 => "8x",
    }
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
        if let Some(mut diag) = app.world_mut().get_resource_mut::<FrameDiagnostics>() {
            diag.set_bench_activity(BenchActivity::ColdLoad);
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
    mut diag: Option<ResMut<FrameDiagnostics>>,
) {
    runner.frame_begin_ns = telemetry.0.elapsed_ns();
    if let Some(diag) = diag.as_deref_mut() {
        let activity = match runner.phase {
            EditBenchPhase::ColdLoad | EditBenchPhase::Done => BenchActivity::ColdLoad,
            _ => BenchActivity::Active,
        };
        diag.set_bench_activity(activity);
    }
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
    use std::time::Duration;

    use bevy::window::WindowResolution;
    use world::LodCoord;

    use super::*;
    use crate::world_sync::RenderTelemetry;

    const DT_60: u64 = 16_666_667;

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
        resolved_present_mode: Option<ResolvedPresentMode>,
        with_camera_plugin: bool,
        pbr_stats: Option<PbrAtlasStats>,
        visible_mesh: bool,
        main_batches: usize,
        with_diag: bool,
    }

    impl Default for BenchHarnessOpts {
        fn default() -> Self {
            let mut cfg = BenchConfig::for_profile(BenchProfile::Formal, 4, 48.0);
            cfg.steady_secs = 0.2;
            cfg.warmup_frames = 3;
            cfg.min_formal_samples = 10;
            cfg.expected_resolution = Some((1280, 720));
            cfg.write_artifacts = false;
            Self {
                config: cfg,
                focused: true,
                window_res: Some((1280, 720)),
                resolved_present_mode: None,
                with_camera_plugin: false,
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
        samples: Vec<(BenchPhase, f32, usize)>,
    }

    fn observe_stream_step(
        runner: Res<BenchRunner>,
        exits: Res<Messages<AppExit>>,
        mut obs: ResMut<StreamObserved>,
    ) {
        obs.samples
            .push((runner.phase, runner.mv.lap_distance_m, exits.len()));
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
            .insert_resource(FramepaceSettings {
                limiter: opts.config.max_fps_requested.to_framepace_limiter(),
            })
            .insert_resource(StreamObserved::default());

        if let Some(pbr) = opts.pbr_stats {
            app.insert_resource(pbr);
        }
        if opts.with_diag {
            app.add_plugins(crate::diagnostics::DiagnosticsPlugin);
        }

        if opts.with_camera_plugin {
            app.init_resource::<ButtonInput<MouseButton>>()
                .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
                .init_resource::<Assets<Image>>()
                .add_plugins(crate::camera::CameraPlugin);
        } else {
            let local_pos = app
                .world()
                .resource::<CameraState>()
                .local_from_world(opts.config.start_pos);
            app.world_mut().spawn((
                FlyCamera,
                DepthPrepass,
                opts.config.anti_aliasing.to_bevy_msaa(),
                Projection::Perspective(PerspectiveProjection {
                    fov: std::f32::consts::FRAC_PI_4,
                    near: 0.25,
                    far: opts.config.view_config.far_clip(),
                    ..default()
                }),
                Transform::from_translation(local_pos),
            ));
        }

        let requested_present_mode = if opts.config.vsync_requested {
            PresentMode::AutoVsync
        } else {
            PresentMode::AutoNoVsync
        };
        let spawned_window_key = opts.window_res.map(|(w, h)| {
            let win = Window {
                focused: opts.focused,
                mode: WindowMode::Windowed,
                present_mode: requested_present_mode,
                resolution: WindowResolution::new(w, h).with_scale_factor_override(1.0),
                ..default()
            };
            let entity = app
                .world_mut()
                .spawn((PrimaryWindow, win, bevy::window::CursorOptions::default()))
                .id();
            SurfacePresentModeKey {
                window_entity: entity,
                physical_width: w.max(1),
                physical_height: h.max(1),
                requested_mode: requested_present_mode,
            }
        });

        app.add_plugins(BenchPlugin {
            config: opts.config,
            outcome,
        })
        .add_systems(Update, observe_stream_step.in_set(ClientStep::Stream));

        if let Some(surface_key) = spawned_window_key {
            let resolved_pm = opts.resolved_present_mode.unwrap_or(
                if requested_present_mode == PresentMode::AutoVsync {
                    ResolvedPresentMode::Fifo
                } else {
                    ResolvedPresentMode::Immediate
                },
            );
            app.world()
                .resource::<SharedGpuAdapterDetails>()
                .set_resolved_present_mode(surface_key, resolved_pm);
        }

        let mut runner = app.world_mut().resource_mut::<BenchRunner>();
        runner.test_clock_ns = Some(0);
        runner.test_assume_settled = opts.visible_mesh;
        app
    }

    fn step_dt(app: &mut App, dt_ns: u64) {
        {
            let mut runner = app.world_mut().resource_mut::<BenchRunner>();
            runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + dt_ns);
        }
        app.update();
    }

    fn run_until_done(app: &mut App, dt_ns: u64, max_steps: usize) {
        for _ in 0..max_steps {
            if app.world().resource::<BenchRunner>().phase == BenchPhase::Done {
                break;
            }
            step_dt(app, dt_ns);
        }
    }

    fn run_opts(opts: BenchHarnessOpts, dt_ns: u64, max_steps: usize) -> (App, BenchOutcome) {
        let outcome = Arc::new(Mutex::new(None));
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        run_until_done(&mut app, dt_ns, max_steps);
        let out = outcome.lock().unwrap().take().expect("bench outcome");
        (app, out)
    }

    fn parse_toml(path: &Path) -> toml::Value {
        toml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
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
        assert!((advance_bench_flight(&mut tf, 48.0, Some(250.0)) - 12.0).abs() < 1e-4);
        assert!((tf.translation.length() - 12.0).abs() < 1e-4);
        assert!((advance_bench_flight(&mut tf, 48.0, Some(8.0)) - 0.384).abs() < 1e-4);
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
            let (mut inj_w, mut inj_s, mut inj_m) = (false, false, false);
            for _ in 0..3_000 {
                let phase = app.world().resource::<BenchRunner>().phase;
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::StableWarmup && !inj_w {
                    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                    sync.chunks_installed_total += 5;
                    sync.chunks_unloaded_total += 2;
                    inj_w = true;
                } else if phase == BenchPhase::StableMeasure && !inj_s {
                    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                    sync.chunks_installed_total += 3;
                    sync.chunks_unloaded_total += 1;
                    inj_s = true;
                } else if phase == BenchPhase::MovingMeasure && !inj_m {
                    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                    sync.chunks_installed_total += 17;
                    sync.chunks_unloaded_total += 9;
                    inj_m = true;
                }
                step_dt(&mut app, dt_ns);
            }

            let out = outcome.lock().unwrap().take().unwrap();
            assert!(out.is_valid && out.exit_success);
            let parsed = parse_toml(&report_path);
            assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
            assert_eq!(parsed["steady"]["chunks_installed"].as_integer(), Some(3));
            assert_eq!(parsed["steady"]["chunks_unloaded"].as_integer(), Some(1));
            assert_eq!(parsed["moving"]["chunks_installed"].as_integer(), Some(17));
            assert_eq!(parsed["moving"]["chunks_unloaded"].as_integer(), Some(9));
            assert_eq!(
                parsed["moving"]["route"]["laps_completed"].as_integer(),
                Some(1)
            );
            let lap_dist = parsed["moving"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap();
            assert!((128.0..129.0).contains(&lap_dist));

            let mpose = parsed["meta"]["moving_start_pose"].as_array().unwrap();
            assert!(
                (mpose[0].as_float().unwrap() - f64::from(CameraState::DEFAULT_SPAWN_POS[0])).abs()
                    < 1e-4
            );

            let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
            let (mut steady_csv, mut moving_csv) = (Vec::new(), Vec::new());
            for line in csv_text.lines().skip(1) {
                let cols: Vec<&str> = line.split(',').collect();
                let dt: f64 = cols[5].parse().unwrap();
                match cols[0] {
                    "steady" => steady_csv.push(dt),
                    "moving" => moving_csv.push(dt),
                    other => panic!("unexpected csv phase: {other}"),
                }
            }
            let s_sum = summarize(&steady_csv).unwrap();
            let m_sum = summarize(&moving_csv).unwrap();
            assert!(
                (parsed["steady"]["wall_ms"].as_float().unwrap() - steady_csv.iter().sum::<f64>())
                    .abs()
                    < 1e-3
            );
            assert!(
                (parsed["moving"]["wall_ms"].as_float().unwrap() - moving_csv.iter().sum::<f64>())
                    .abs()
                    < 1e-3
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
                (parsed["moving"]["frame_time_ms"]["p99_ms"]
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
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(stall_report.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut stalled = false;
        for _ in 0..1_000 {
            let (phase, dist) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.mv.lap_distance_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !stalled && dist >= 100.0 {
                stalled = true;
                step_dt(&mut app, 1_000_000_000);
            } else {
                step_dt(&mut app, DT_60);
            }
        }
        assert!(stalled);
        assert!(outcome.lock().unwrap().take().unwrap().is_valid);
        let parsed = parse_toml(&stall_report);
        assert!(
            parsed["moving"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
                >= 147.9
        );
        assert!(
            parsed["moving"]["route"]["last_lap_overshoot_m"]
                .as_float()
                .unwrap()
                >= 19.9
        );
        assert_eq!(
            parsed["moving"]["severe_long_frames"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let last_settling = app
            .world()
            .resource::<StreamObserved>()
            .samples
            .iter()
            .rev()
            .find(|(p, _, _)| *p == BenchPhase::SettlingDestination)
            .expect("settling stream sample");
        assert!(last_settling.1 >= 147.9 && last_settling.2 == 0);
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

        fn inject_post_move(
            mut state: ResMut<BoundaryInjectState>,
            mut runner: ResMut<BenchRunner>,
        ) {
            if !state.inject_warmup_end
                && runner.phase == BenchPhase::StableWarmup
                && runner.warmup_left == 0
            {
                runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 1_000_000_000);
                state.inject_warmup_end = true;
            }
            if !state.inject_steady_end && runner.phase == BenchPhase::MovingAnchor {
                runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 1_000_000_000);
                state.inject_steady_end = true;
            }
            if state.inject_dest_stall && runner.phase == BenchPhase::SettlingDestination {
                state.stream_install_on_dest = true;
            }
            if state.inject_moving_timeout
                && runner.phase == BenchPhase::MovingMeasure
                && runner.mv.lap_distance_m >= 80.0
            {
                runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 2_000_000_000);
                state.inject_moving_timeout = false;
            }
        }

        fn simulate_stream(
            mut state: ResMut<BoundaryInjectState>,
            runner: Res<BenchRunner>,
            mut sync: ResMut<WorldSyncState>,
        ) {
            if state.inject_dest_stall
                && runner.phase == BenchPhase::SettlingDestination
                && !state.stream_install_on_dest
            {
                sync.chunks_installed_total += 2;
                sync.chunks_unloaded_total += 1;
            }
            if state.inject_moving_timeout
                && runner.phase == BenchPhase::MovingMeasure
                && runner.mv.lap_distance_m >= 80.0
                && !state.stream_before_timeout_done
            {
                sync.chunks_installed_total += 4;
                sync.chunks_unloaded_total += 2;
                state.stream_before_timeout_done = true;
            }
        }

        let dir = TempBenchDir::new("boundary_clean");
        let report_path = dir.0.join("boundary.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.steady_secs = 0.1;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.init_resource::<BoundaryInjectState>().add_systems(
            Update,
            (
                simulate_stream.in_set(ClientStep::Stream),
                inject_post_move.in_set(ClientStep::Edit),
            ),
        );

        for _ in 0..1_000 {
            let (phase, dist) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.mv.lap_distance_m)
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
                app.world_mut()
                    .resource_mut::<BoundaryInjectState>()
                    .inject_dest_stall = true;
                step_dt(&mut app, 1_000_000_000);
            } else {
                step_dt(&mut app, DT_60);
            }
        }

        let state = app.world().resource::<BoundaryInjectState>();
        assert!(
            state.inject_warmup_end
                && state.inject_steady_end
                && state.inject_dest_stall
                && state.stream_install_on_dest
        );
        assert!(outcome.lock().unwrap().take().unwrap().is_valid);
        let r = app.world().resource::<BenchRunner>();
        assert!(
            r.raw_samples
                .iter()
                .filter(|s| s.phase == SamplePhase::Steady)
                .all(|s| s.dt_ms < 50.0)
        );
        let first_moving = r
            .raw_samples
            .iter()
            .find(|s| s.phase == SamplePhase::Moving)
            .unwrap();
        assert!(first_moving.dt_ms < 50.0 && first_moving.lap_distance_m < 2.0);
        let last_moving = r
            .raw_samples
            .iter()
            .rfind(|s| s.phase == SamplePhase::Moving)
            .unwrap();
        assert!(last_moving.dt_ms >= 1000.0);
        assert_eq!(last_moving.frame_seq, r.moving.end_seq.unwrap());
        assert_eq!(
            r.moving.accum_installed,
            last_moving
                .installed_total
                .saturating_sub(r.moving.install_start)
        );
        assert_eq!(
            r.moving.accum_unloaded,
            last_moving
                .unloaded_total
                .saturating_sub(r.moving.unload_start)
        );
        let parsed = parse_toml(&report_path);
        assert_eq!(
            parsed["moving"]["chunks_installed"].as_integer().unwrap() as u64,
            r.moving.accum_installed
        );
        assert!(parsed["moving"].get("tail_partial_ms").is_none());
        let steady_sum: f64 = r
            .raw_samples
            .iter()
            .filter(|s| s.phase == SamplePhase::Steady)
            .map(|s| s.dt_ms)
            .sum();
        let moving_sum: f64 = r
            .raw_samples
            .iter()
            .filter(|s| s.phase == SamplePhase::Moving)
            .map(|s| s.dt_ms)
            .sum();
        assert!((r.steady.accum_wall_ms - steady_sum).abs() < 1e-3);
        assert!((r.moving.accum_wall_ms - moving_sum).abs() < 1e-3);

        // 帧内触发受控超时：残余时长进 tail_partial_ms，绝不生成重复 frame_seq 或被 Stream 后增污染。
        let outcome_to = Arc::new(Mutex::new(None));
        let to_path = dir.0.join("boundary_timeout.toml");
        let mut opts_to = BenchHarnessOpts::default();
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
                    simulate_stream.in_set(ClientStep::Stream),
                    inject_post_move.in_set(ClientStep::Edit),
                ),
            );
        run_until_done(&mut app_to, DT_60, 400);
        assert_eq!(
            outcome_to.lock().unwrap().take().unwrap().termination,
            TerminationStatus::ControlledTimeout
        );
        let r_to = app_to.world().resource::<BenchRunner>();
        assert!(
            r_to.raw_samples
                .iter()
                .filter(|s| s.phase == SamplePhase::Moving)
                .all(|s| s.dt_ms < 50.0)
        );
        assert!(r_to.moving.tail_partial_ms.is_some_and(|t| t >= 1999.0));
        assert!(
            r_to.raw_samples
                .windows(2)
                .all(|w| w[1].frame_seq > w[0].frame_seq)
        );
        assert!(r_to.mv.lap_distance_m < 128.0);
        let last_to = r_to
            .raw_samples
            .iter()
            .rfind(|s| s.phase == SamplePhase::Moving)
            .unwrap();
        let parsed_to = parse_toml(&to_path);
        assert!(
            !parsed_to["moving"]["route"]["completed_route"]
                .as_bool()
                .unwrap()
        );
        assert_eq!(
            parsed_to["moving"]["chunks_installed"]
                .as_integer()
                .unwrap() as u64,
            last_to
                .installed_total
                .saturating_sub(r_to.moving.install_start)
        );
        assert_eq!(
            parsed_to["moving"]["chunks_unloaded"].as_integer().unwrap() as u64,
            last_to
                .unloaded_total
                .saturating_sub(r_to.moving.unload_start)
        );
        assert!(
            app_to
                .world()
                .resource::<WorldSyncState>()
                .chunks_installed_total
                > last_to.installed_total
        );
        assert!(parsed_to["moving"]["tail_partial_ms"].as_float().unwrap() >= 1999.0);
        let moving_to_sum: f64 = r_to
            .raw_samples
            .iter()
            .filter(|s| s.phase == SamplePhase::Moving)
            .map(|s| s.dt_ms)
            .sum();
        assert!((r_to.moving.accum_wall_ms - moving_to_sum).abs() < 1e-3);
        assert!((parsed_to["moving"]["wall_ms"].as_float().unwrap() - moving_to_sum).abs() < 1e-3);

        // 早退同样保留 tail_partial_ms、严格单调无重复帧号。
        let outcome_ee = Arc::new(Mutex::new(None));
        let mut opts_ee = BenchHarnessOpts::default();
        opts_ee.config.steady_secs = 0.05;
        let mut app_ee = build_headless_bench_app(opts_ee, Arc::clone(&outcome_ee));
        app_ee.add_systems(
            Update,
            (|mut runner: ResMut<BenchRunner>| {
                if runner.phase == BenchPhase::MovingMeasure && runner.mv.lap_distance_m >= 60.0 {
                    runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 40_000_000);
                }
            })
            .in_set(ClientStep::Edit),
        );
        for _ in 0..300 {
            let (phase, dist) = {
                let r = app_ee.world().resource::<BenchRunner>();
                (r.phase, r.mv.lap_distance_m)
            };
            if phase == BenchPhase::MovingMeasure && dist >= 60.0 {
                app_ee.world_mut().write_message(AppExit::Success);
                step_dt(&mut app_ee, DT_60);
                break;
            }
            step_dt(&mut app_ee, DT_60);
        }
        assert_eq!(
            outcome_ee.lock().unwrap().take().unwrap().termination,
            TerminationStatus::EarlyExit
        );
        let r_ee = app_ee.world().resource::<BenchRunner>();
        assert!(r_ee.moving.tail_partial_ms.is_some_and(|t| t >= 39.0));
        assert!(
            r_ee.raw_samples
                .windows(2)
                .all(|w| w[1].frame_seq > w[0].frame_seq)
        );
    }

    #[test]
    fn diag_spike_seq_aligns_with_frame_diagnostics_and_destination_waits_for_render_ack() {
        let dir = TempBenchDir::new("diag_align");
        let report_path = dir.0.join("diag_align.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.warmup_frames = 65;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;

        let (mut injected_spike, mut waited_ack) = (false, false);
        for _ in 0..1_000 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !injected_spike {
                app.world_mut()
                    .resource_mut::<MainCpuFrameTimer>()
                    .rewind_prev_first(Duration::from_millis(65));
                step_dt(&mut app, 65_000_000);
                injected_spike = true;
                continue;
            }
            if phase == BenchPhase::SettlingDestination && !waited_ack {
                waited_ack = true;
                let (len, inst, seq) = {
                    let r = app.world().resource::<BenchRunner>();
                    (
                        r.raw_samples.len(),
                        r.moving.accum_installed,
                        r.dest_target_render_seq,
                    )
                };
                app.world_mut()
                    .resource_mut::<WorldSyncState>()
                    .chunks_installed_total += 3;
                step_dt(&mut app, DT_60);
                step_dt(&mut app, DT_60);
                let r_wait = app.world().resource::<BenchRunner>();
                assert_eq!(r_wait.phase, BenchPhase::SettlingDestination);
                assert_eq!(
                    (r_wait.raw_samples.len(), r_wait.moving.accum_installed),
                    (len, inst)
                );
                app.world()
                    .resource::<SharedRenderTelemetry>()
                    .0
                    .push_render_cpu_sample(seq, 4_200_000);
            }
            step_dt(&mut app, DT_60);
        }
        assert!(injected_spike && waited_ack);
        assert!(outcome.lock().unwrap().take().unwrap().is_valid);
        let parsed = parse_toml(&report_path);
        let severe = parsed["moving"]["severe_long_frames"].as_array().unwrap();
        assert_eq!(severe.len(), 1);
        assert!(severe[0].get("diag_spike_seq").is_some());

        // 渲染回签超等待上限 -> render_ack_timeout。
        let outcome_ack_to = Arc::new(Mutex::new(None));
        let mut opts_ack = BenchHarnessOpts::default();
        opts_ack.config.steady_secs = 0.05;
        opts_ack.config.timeout_secs = 30.0;
        let mut app_ack = build_headless_bench_app(opts_ack, Arc::clone(&outcome_ack_to));
        app_ack
            .world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;
        for _ in 0..800 {
            let phase = app_ack.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            step_dt(
                &mut app_ack,
                if phase == BenchPhase::SettlingDestination {
                    5_100_000_000
                } else {
                    DT_60
                },
            );
        }
        let out_ack = outcome_ack_to.lock().unwrap().take().unwrap();
        assert_eq!(out_ack.termination, TerminationStatus::ControlledTimeout);
        assert!(
            out_ack
                .failure_codes
                .contains(&"render_ack_timeout".to_owned())
        );
        assert!(
            !out_ack
                .failure_codes
                .contains(&"controlled_timeout".to_owned())
        );

        // 终点回签时 main_opaque_batches 跌为 0 -> correctness_failure。
        let zero_path = dir.0.join("zero_ack.toml");
        let outcome_zero = Arc::new(Mutex::new(None));
        let mut opts_zero = BenchHarnessOpts::default();
        opts_zero.config.steady_secs = 0.05;
        opts_zero.config.write_artifacts = true;
        opts_zero.config.output_path = Some(zero_path.clone());
        let mut app_zero = build_headless_bench_app(opts_zero, Arc::clone(&outcome_zero));
        app_zero
            .world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;
        let mut pushed_zero = false;
        for _ in 0..800 {
            let phase = app_zero.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::SettlingDestination && !pushed_zero {
                pushed_zero = true;
                step_dt(&mut app_zero, DT_60);
                let seq = app_zero
                    .world()
                    .resource::<BenchRunner>()
                    .dest_target_render_seq;
                let t = &app_zero.world().resource::<SharedRenderTelemetry>().0;
                t.main_opaque_batches.store(0, Ordering::Release);
                t.push_render_cpu_sample(seq, 3_500_000);
            }
            step_dt(&mut app_zero, DT_60);
        }
        let out_zero = outcome_zero.lock().unwrap().take().unwrap();
        assert!(!out_zero.is_valid && !out_zero.exit_success);
        assert!(
            out_zero
                .failure_codes
                .contains(&"correctness_failure".to_owned())
        );
        let parsed_zero = parse_toml(&zero_path);
        assert_eq!(
            parsed_zero["validity"]["correctness_passed"].as_bool(),
            Some(false)
        );
        assert_eq!(
            parsed_zero["validity"]["render_batches_observed"].as_bool(),
            Some(false)
        );
    }

    #[test]
    fn mid_run_resolution_drift_moving_zero_batches_and_u64_max_seed_are_handled_honestly() {
        let dir = TempBenchDir::new("res_seed");

        // 1. 中段改分辨率再恢复 -> resolution_mismatch。
        let outcome = Arc::new(Mutex::new(None));
        let mut app = build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome));
        let (mut drifted, mut restored) = (false, false);
        for _ in 0..500 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !drifted {
                app.world_mut()
                    .query_filtered::<&mut Window, With<PrimaryWindow>>()
                    .single_mut(app.world_mut())
                    .unwrap()
                    .resolution = WindowResolution::new(800, 600).with_scale_factor_override(1.0);
                drifted = true;
            } else if drifted && !restored {
                app.world_mut()
                    .query_filtered::<&mut Window, With<PrimaryWindow>>()
                    .single_mut(app.world_mut())
                    .unwrap()
                    .resolution = WindowResolution::new(1280, 720).with_scale_factor_override(1.0);
                restored = true;
            }
            step_dt(&mut app, DT_60);
        }
        assert!(drifted && restored);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            !out.is_valid
                && !out.exit_success
                && out
                    .failure_codes
                    .contains(&"resolution_mismatch".to_owned())
        );

        // 2. 移动阶段批次跌为 0 -> correctness_failure。
        let outcome2 = Arc::new(Mutex::new(None));
        let mut app2 = build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome2));
        let mut zeroed = false;
        for _ in 0..500 {
            let phase = app2.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !zeroed {
                app2.world()
                    .resource::<SharedRenderTelemetry>()
                    .0
                    .main_opaque_batches
                    .store(0, Ordering::Relaxed);
                zeroed = true;
            }
            step_dt(&mut app2, DT_60);
        }
        let out2 = outcome2.lock().unwrap().take().unwrap();
        assert!(
            !out2.is_valid
                && !out2.exit_success
                && out2
                    .failure_codes
                    .contains(&"correctness_failure".to_owned())
        );

        // 3. u64::MAX 种子与非默认起始朝向（yaw/pitch）TOML 往返解析且 AutoNoVsync 不伪装为 proven。
        let report_path = dir.0.join("u64_max_seed.toml");
        let mut opts3 = BenchHarnessOpts::default();
        opts3.config.world_seed_requested = u64::MAX;
        opts3.config.start_yaw = -2.15;
        opts3.config.start_pitch = -0.37;
        opts3.config.write_artifacts = true;
        opts3.config.output_path = Some(report_path.clone());
        let (_, out3) = run_opts(opts3, DT_60, 500);
        assert!(out3.is_valid);
        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["schema_version"].as_integer(), Some(2));
        assert_eq!(
            parsed["meta"]["seed_effective"].as_str(),
            Some("18446744073709551615")
        );
        assert_eq!(
            parsed["meta"]["seed_hex"].as_str(),
            Some("0xffffffffffffffff")
        );
        assert!((parsed["meta"]["start_yaw"].as_float().unwrap() - (-2.15)).abs() < 1e-4);
        assert!((parsed["meta"]["start_pitch"].as_float().unwrap() - (-0.37)).abs() < 1e-4);
        assert!(parsed["meta"].get("vsync_proven").is_none());
    }

    #[test]
    fn formal_repeats_complete_identical_lap_when_samples_insufficient_and_marks_insufficient_if_exhausted()
     {
        let mut opts = BenchHarnessOpts::default();
        opts.config.speed_mps = 128.0;
        opts.config.steady_secs = 0.5;
        opts.config.min_formal_samples = 100;
        let (app, out) = run_opts(opts, DT_60, 1_500);
        assert!(out.is_valid);
        let r = app.world().resource::<BenchRunner>();
        assert_eq!(r.mv.laps_completed, 2);
        assert!(r.moving.sample_count >= 100);

        let mut opts2 = BenchHarnessOpts::default();
        opts2.config.speed_mps = 400.0;
        opts2.config.steady_secs = 0.5;
        opts2.config.min_formal_samples = 100;
        let (app2, out2) = run_opts(opts2, 33_333_333, 1_500);
        assert!(!out2.is_valid && !out2.exit_success);
        assert!(
            out2.failure_codes
                .contains(&"insufficient_samples".to_owned())
        );
        assert_eq!(
            app2.world().resource::<BenchRunner>().mv.laps_completed,
            FORMAL_MAX_LAPS
        );
    }

    #[test]
    fn formal_rejects_all_seven_failure_modes_while_preserving_partial_artifacts() {
        let dir = TempBenchDir::new("failures");

        // 1. empty_samples + early_exit (WindowCloseRequested during Warmup)
        let empty_path = dir.0.join("empty_early.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.warmup_frames = 10;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(empty_path.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        for _ in 0..5 {
            step_dt(&mut app, DT_60);
        }
        let win = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        app.world_mut()
            .write_message(WindowCloseRequested { window: win });
        step_dt(&mut app, DT_60);
        let out1 = outcome.lock().unwrap().take().unwrap();
        assert!(
            !out1.is_valid
                && !out1.exit_success
                && out1.termination == TerminationStatus::EarlyExit
        );
        assert!(out1.failure_codes.contains(&"early_exit".to_owned()));
        assert!(out1.failure_codes.contains(&"empty_samples".to_owned()));
        let parsed_empty = parse_toml(&empty_path);
        assert!(parsed_empty["steady"].get("frame_time_ms").is_none());
        assert!(parsed_empty["steady"].get("avg_fps").is_none());

        // 2-5, 7: focused / asset_fallback / resolution_mismatch / controlled_timeout / correctness_failure
        let case_opts = BenchHarnessOpts {
            focused: false,
            ..Default::default()
        };
        let (_, out_focus) = run_opts(case_opts, DT_60, 1_000);
        assert!(
            !out_focus.is_valid
                && !out_focus.exit_success
                && out_focus.failure_codes.contains(&"lost_focus".to_owned())
        );

        let asset_opts = BenchHarnessOpts {
            pbr_stats: Some(PbrAtlasStats {
                width: 1,
                height: 1,
                layer_count: 1,
                mip_level_count: 1,
                vram_bytes: 12,
                loaded_maps: 0,
                expected_maps: 60,
                from_pack_dir: true,
                build_ms: 0.1,
            }),
            ..Default::default()
        };
        let (_, out_asset) = run_opts(asset_opts, DT_60, 1_000);
        assert!(
            !out_asset.is_valid
                && !out_asset.exit_success
                && out_asset
                    .failure_codes
                    .contains(&"asset_fallback".to_owned())
        );

        let mut res_opts = BenchHarnessOpts::default();
        res_opts.config.expected_resolution = Some((2560, 1440));
        let (_, out_res) = run_opts(res_opts, DT_60, 1_000);
        assert!(
            !out_res.is_valid
                && !out_res.exit_success
                && out_res
                    .failure_codes
                    .contains(&"resolution_mismatch".to_owned())
        );

        let to_path = dir.0.join("timeout.toml");
        let mut to_opts = BenchHarnessOpts::default();
        to_opts.config.steady_secs = 0.5;
        to_opts.config.timeout_secs = 1.5;
        to_opts.config.write_artifacts = true;
        to_opts.config.output_path = Some(to_path.clone());
        let (_, out_to) = run_opts(to_opts, DT_60, 500);
        assert!(
            !out_to.is_valid
                && !out_to.exit_success
                && out_to.termination == TerminationStatus::ControlledTimeout
        );
        assert!(
            out_to
                .failure_codes
                .contains(&"controlled_timeout".to_owned())
                && to_path.is_file()
        );

        // 6. early_exit via AppExit during MovingMeasure
        let ee_path = dir.0.join("app_exit_early.toml");
        let outcome_ee = Arc::new(Mutex::new(None));
        let mut ee_opts = BenchHarnessOpts::default();
        ee_opts.config.write_artifacts = true;
        ee_opts.config.output_path = Some(ee_path.clone());
        let mut app_ee = build_headless_bench_app(ee_opts, Arc::clone(&outcome_ee));
        for _ in 0..200 {
            if app_ee.world().resource::<BenchRunner>().phase == BenchPhase::MovingMeasure {
                break;
            }
            step_dt(&mut app_ee, DT_60);
        }
        app_ee.world_mut().write_message(AppExit::Success);
        step_dt(&mut app_ee, DT_60);
        let out_ee = outcome_ee.lock().unwrap().take().unwrap();
        assert!(
            !out_ee.is_valid
                && !out_ee.exit_success
                && out_ee.termination == TerminationStatus::EarlyExit
                && ee_path.is_file()
        );

        // 7. correctness_failure (0 visible meshes / batches)
        let mut corr_opts = BenchHarnessOpts {
            visible_mesh: false,
            main_batches: 0,
            ..Default::default()
        };
        corr_opts.config.timeout_secs = 0.3;
        let (_, out_corr) = run_opts(corr_opts, DT_60, 100);
        assert!(
            !out_corr.is_valid
                && !out_corr.exit_success
                && out_corr
                    .failure_codes
                    .contains(&"correctness_failure".to_owned())
        );

        // Quick profile passes and stays marked non-formal
        let mut quick_opts = BenchHarnessOpts::default();
        quick_opts.config.profile = BenchProfile::Quick;
        quick_opts.config.min_formal_samples = 0;
        let (_, out_q) = run_opts(quick_opts, DT_60, 500);
        assert!(out_q.exit_success);
        assert!(
            BenchProfile::Quick
                .scope_note()
                .contains("NOT valid for formal acceptance")
        );
    }

    #[test]
    fn gpu_pass_metrics_isolate_phases_separate_views_and_report_honest_missing_reasons() {
        use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

        let dir = TempBenchDir::new("gpu_pass_phases");

        // 1. 默认关闭 gpu-timing 时必须明确标为 gpu_timing_feature_disabled，绝不伪造 0.0。
        let disabled_path = dir.0.join("disabled.toml");
        let mut opts_off = BenchHarnessOpts::default();
        opts_off.config.steady_secs = 0.1;
        opts_off.config.write_artifacts = true;
        opts_off.config.output_path = Some(disabled_path.clone());
        let outcome_off = Arc::new(Mutex::new(None));
        let mut app_off = build_headless_bench_app(opts_off, Arc::clone(&outcome_off));
        app_off
            .world_mut()
            .resource_mut::<BenchRunner>()
            .test_gpu_timing_enabled = Some(false);
        run_until_done(&mut app_off, DT_60, 400);
        let parsed_off = parse_toml(&disabled_path);
        assert_eq!(
            parsed_off["steady"]["gpu_pass_ms"]["available"].as_bool(),
            Some(false)
        );
        assert_eq!(
            parsed_off["steady"]["gpu_pass_ms"]["missing_reason"].as_str(),
            Some("gpu_timing_feature_disabled")
        );
        assert!(
            parsed_off["steady"]["gpu_pass_ms"]
                .get("main_opaque_pass")
                .is_none()
        );

        // 2. 开启剖析但硬件不支持 TIMESTAMP_QUERY 且无样本时标为 timestamp_query_unsupported；
        //    支持但无新样本时标为 no_fresh_samples。
        let mut accum_empty = GpuPhaseAccum::default();
        let unsupported = accum_empty.finalize(true, Some(false));
        assert!(!unsupported.available);
        assert_eq!(
            unsupported.missing_reason,
            Some("timestamp_query_unsupported")
        );
        let no_samples = accum_empty.finalize(true, Some(true));
        assert!(!no_samples.available);
        assert_eq!(no_samples.missing_reason, Some("no_fresh_samples"));
        let steady_tag_check = encode_bench_gpu_phase_tag(SamplePhase::Steady, 0);
        accum_empty.record_batch(
            GpuPassBatch {
                source_phase_tag: Some(steady_tag_check),
                ..Default::default()
            },
            steady_tag_check,
        );
        assert_eq!(accum_empty.batch_count, 1);

        // 3. 端到端阶段隔离：预热帧 GPU 批次绝不串入 steady；steady 批次绝不串入 moving；
        //    多相机/嵌套子 Pass 不盲目累加。
        let prof_path = dir.0.join("profiled.toml");
        let outcome_on = Arc::new(Mutex::new(None));
        let mut opts_on = BenchHarnessOpts::default();
        opts_on.config.steady_secs = 0.15;
        opts_on.config.write_artifacts = true;
        opts_on.config.output_path = Some(prof_path.clone());
        let mut app_on = build_headless_bench_app(opts_on, Arc::clone(&outcome_on));
        app_on
            .world_mut()
            .resource_mut::<BenchRunner>()
            .test_gpu_timing_enabled = Some(true);
        app_on.init_resource::<DiagnosticsStore>();
        app_on
            .world()
            .resource::<SharedRenderTelemetry>()
            .0
            .timestamp_query_supported
            .store(true, Ordering::Relaxed);

        let push_batch = |app: &mut App,
                          t: Instant,
                          source_tag: Option<u32>,
                          opaque: &[f64],
                          depth: &[f64],
                          shadow: &[f64],
                          ui: f64| {
            let mut store = app.world_mut().resource_mut::<DiagnosticsStore>();
            let upsert = |store: &mut DiagnosticsStore, path: &'static str, vals: &[f64]| {
                let dp = DiagnosticPath::new(path);
                if store.get(&dp).is_none() {
                    store.add(Diagnostic::new(dp.clone()));
                }
                let d = store.get_mut(&dp).unwrap();
                for &v in vals {
                    d.add_measurement(DiagnosticMeasurement { time: t, value: v });
                }
            };
            if let Some(tag) = source_tag {
                upsert(
                    &mut store,
                    crate::diagnostics::BENCH_GPU_PHASE_TAG_PATH,
                    &[tag as f64],
                );
            }
            upsert(&mut store, "render/main_opaque_pass_3d/elapsed_gpu", opaque);
            upsert(&mut store, "render/early prepass/elapsed_gpu", depth);
            upsert(
                &mut store,
                "render/per_view_shadow_pass/elapsed_gpu",
                shadow,
            );
            upsert(&mut store, "render/ui/elapsed_gpu", &[ui]);
            upsert(&mut store, "render/auxiliary_views/elapsed_gpu", &[0.12]);
            upsert(&mut store, "render/cas/cas_pass/elapsed_gpu", &[50.0]);
        };

        let steady_tag = encode_bench_gpu_phase_tag(SamplePhase::Steady, 0);
        let moving_lap1_tag = encode_bench_gpu_phase_tag(SamplePhase::Moving, 1);
        let moving_lap2_tag = encode_bench_gpu_phase_tag(SamplePhase::Moving, 2);
        assert_eq!(
            app_on
                .world()
                .resource::<BenchRunner>()
                .active_gpu_phase_tag(),
            0
        );

        let t_base = Instant::now();
        let mut warmup_injected = false;
        let mut steady_count = 0_usize;
        let mut moving_count = 0_usize;
        for step_idx in 0..800 {
            let phase = app_on.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            let t = t_base + Duration::from_millis((step_idx as u64 + 1) * 16);
            match phase {
                BenchPhase::StableWarmup if !warmup_injected => {
                    warmup_injected = true;
                    // 故意注入极端预热脏值 99.0ms（源标签 0），验证进入 steady 时必须被清洗丢弃。
                    push_batch(&mut app_on, t, Some(0), &[99.0], &[20.0], &[10.0], 5.0);
                }
                BenchPhase::StableMeasure if steady_count < 8 => {
                    steady_count += 1;
                    // 前 4 批模拟来自预热期的 4 批迟到在途回读（超过旧 3 批上界！），第 5 批缺失源标签：
                    // 全部 5 批必须按源标签精确隔离丢弃，绝不串入 steady！
                    // 第 6–8 批为真实 steady 样本（含单相机 EARLY+LATE 两条 per_view_shadow_pass）。
                    if steady_count <= 4 {
                        push_batch(&mut app_on, t, Some(0), &[88.0], &[18.0], &[9.0], 4.0);
                    } else if steady_count == 5 {
                        push_batch(&mut app_on, t, None, &[88.0], &[18.0], &[9.0], 4.0);
                    } else {
                        let idx = steady_count - 5;
                        push_batch(
                            &mut app_on,
                            t,
                            Some(steady_tag),
                            &[2.0 + idx as f64 * 0.1],
                            &[0.5],
                            &[0.45, 0.15],
                            0.2,
                        );
                    }
                }
                BenchPhase::MovingMeasure if moving_count < 8 => {
                    moving_count += 1;
                    // 前 4 批模拟来自 steady 的 4 批迟到回读（源标签 steady_tag），第 5 批模拟异圈标签：
                    // 全部 5 批必须按源标签隔离丢弃，第 6–8 批为真实 moving(lap 1) 样本。
                    if moving_count <= 4 {
                        push_batch(
                            &mut app_on,
                            t,
                            Some(steady_tag),
                            &[77.0],
                            &[15.0],
                            &[8.0],
                            3.0,
                        );
                    } else if moving_count == 5 {
                        push_batch(
                            &mut app_on,
                            t,
                            Some(moving_lap2_tag),
                            &[77.0],
                            &[15.0],
                            &[8.0],
                            3.0,
                        );
                    } else {
                        let idx = moving_count - 5;
                        push_batch(
                            &mut app_on,
                            t,
                            Some(moving_lap1_tag),
                            &[3.0 + idx as f64 * 0.2],
                            &[0.8],
                            &[0.50, 0.20],
                            0.25,
                        );
                    }
                }
                _ => {}
            }
            step_dt(&mut app_on, DT_60);
        }

        let out_on = outcome_on.lock().unwrap().take().unwrap();
        assert!(out_on.is_valid && out_on.exit_success);
        let parsed_on = parse_toml(&prof_path);
        assert_eq!(
            parsed_on["meta"]["timestamp_query_supported"].as_bool(),
            Some(true)
        );
        let sg = &parsed_on["steady"]["gpu_pass_ms"];
        assert_eq!(sg["available"].as_bool(), Some(true));
        assert!(sg.get("missing_reason").is_none());
        assert_eq!(sg["discarded_transition_batches"].as_integer(), Some(5));
        assert_eq!(sg["main_opaque_pass"]["samples"].as_integer(), Some(3));
        // steady 中位值应为 2.20ms（绝不包含预热 99.0ms、第 4 批迟到 88.0ms 或无标签批次），早晚阴影合计 0.60ms。
        assert!((sg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 2.2).abs() < 1e-6);
        assert!((sg["depth_prepass"]["p50_ms"].as_float().unwrap() - 0.5).abs() < 1e-6);
        assert!((sg["shadow_pass"]["p50_ms"].as_float().unwrap() - 0.6).abs() < 1e-6);
        assert!((sg["post_process_ui"]["p50_ms"].as_float().unwrap() - 0.2).abs() < 1e-6);
        assert!((sg["other_passes"]["p50_ms"].as_float().unwrap() - 0.12).abs() < 1e-6);
        assert!((sg["gpu_total"]["p50_ms"].as_float().unwrap() - 3.62).abs() < 1e-6);

        let mg = &parsed_on["moving"]["gpu_pass_ms"];
        assert_eq!(mg["discarded_transition_batches"].as_integer(), Some(5));
        assert_eq!(mg["main_opaque_pass"]["samples"].as_integer(), Some(3));
        assert!((mg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 3.4).abs() < 1e-6);

        // 4. 全部有效批次均为歧义双 3D 相机时，必须明确标为 ambiguous_multi_view 而拒绝错归属。
        let mut amb_accum = GpuPhaseAccum::default();
        amb_accum.record_batch(
            GpuPassBatch {
                multi_view_main_opaque_count: 2,
                ambiguous_multi_view: true,
                source_phase_tag: Some(steady_tag),
                raw_paths: vec!["render/main_opaque_pass_3d/elapsed_gpu".to_owned()],
                ..Default::default()
            },
            steady_tag,
        );
        let amb_metrics = amb_accum.finalize(true, Some(true));
        assert!(!amb_metrics.available);
        assert_eq!(amb_metrics.missing_reason, Some("ambiguous_multi_view"));
        assert_eq!(amb_metrics.ambiguous_multi_view_batches, 1);
    }

    fn seed_mock_probe_coverage(app: &mut App, anchor_pos_m: [f32; 3], view_config: ViewConfig) {
        let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
        for pt in build_spatial_probe_points(anchor_pos_m, view_config) {
            let coord = voxel::ChunkCoord::new(
                (pt[0] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                (pt[1] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                (pt[2] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
            );
            sync.seed_test_installed_bytes(LodCoord::l0(coord), 4096);
        }
        let visible = sync.visible_mesh_count();
        app.world()
            .resource::<SharedRenderTelemetry>()
            .0
            .gpu_ready_meshes
            .store(visible, Ordering::Relaxed);
    }

    #[test]
    fn turnaround_route_advances_outbound_return_and_catch_up_with_toml_csv_roundtrip() {
        let dir = TempBenchDir::new("turnaround_roundtrip");
        let report_path = dir.0.join("turnaround.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_profile_and_route(
                BenchProfile::Formal,
                BenchRoute::Turnaround,
                4,
                48.0,
            ),
            ..Default::default()
        };
        opts.config.steady_secs = 0.2;
        opts.config.warmup_frames = 2;
        opts.config.min_formal_samples = 100;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let (mut inj_s, mut inj_o, mut inj_r, mut inj_c) = (false, false, false, false);
        for _ in 0..2_000 {
            let (phase, catch_anchor) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::StableMeasure && !inj_s {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 2;
                sync.chunks_unloaded_total += 1;
                inj_s = true;
            } else if phase == BenchPhase::OutboundMeasure && !inj_o {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 11;
                sync.chunks_unloaded_total += 4;
                inj_o = true;
            } else if phase == BenchPhase::ReturnMeasure && !inj_r {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 7;
                sync.chunks_unloaded_total += 3;
                inj_r = true;
            } else if phase == BenchPhase::CatchUpMeasure && !inj_c {
                if let Some(anchor) = catch_anchor {
                    seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                }
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 5;
                sync.chunks_unloaded_total += 2;
                inj_c = true;
            }
            step_dt(&mut app, DT_60);
        }
        assert!(inj_s && inj_o && inj_r && inj_c);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            out.is_valid && out.exit_success,
            "turnaround failed: {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["scenario"].as_str(), Some(SCENARIO_TURNAROUND_ID));
        assert_eq!(parsed["meta"]["route"].as_str(), Some("turnaround"));
        assert_eq!(parsed["steady"]["chunks_installed"].as_integer(), Some(2));
        assert_eq!(
            parsed["outbound"]["chunks_installed"].as_integer(),
            Some(11)
        );
        assert_eq!(parsed["outbound"]["chunks_unloaded"].as_integer(), Some(4));
        assert_eq!(
            parsed["return_leg"]["chunks_installed"].as_integer(),
            Some(7)
        );
        assert_eq!(
            parsed["return_leg"]["chunks_unloaded"].as_integer(),
            Some(3)
        );
        assert_eq!(parsed["moving"]["chunks_installed"].as_integer(), Some(18));
        assert_eq!(parsed["moving"]["chunks_unloaded"].as_integer(), Some(7));
        assert_eq!(parsed["catch_up"]["chunks_installed"].as_integer(), Some(5));

        let out_dist = parsed["outbound"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap();
        let ret_dist = parsed["return_leg"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap();
        let tot_dist = parsed["moving"]["route"]["total_distance_m"]
            .as_float()
            .unwrap();
        assert!((384.0..385.5).contains(&out_dist), "outbound={out_dist}");
        assert!((384.0..385.5).contains(&ret_dist), "return={ret_dist}");
        assert!((tot_dist - (out_dist + ret_dist)).abs() < 1e-3);

        // 回程后相机必须返回起点附近。
        let final_pos = {
            let translation = app
                .world_mut()
                .query_filtered::<&Transform, With<FlyCamera>>()
                .single(app.world())
                .unwrap()
                .translation;
            app.world()
                .resource::<CameraState>()
                .world_meters(translation)
        };
        let dx = final_pos[0] - f64::from(CameraState::DEFAULT_SPAWN_POS[0]);
        let dz = final_pos[2] - f64::from(CameraState::DEFAULT_SPAWN_POS[2]);
        assert!((dx * dx + dz * dz).sqrt() < 2.0);

        let dp = &parsed["delivery_probe"];
        assert!(dp.get("outbound_end").is_some());
        assert!(dp.get("return_end").is_some());
        assert!(dp.get("catch_up_end").is_some());
        assert!(dp["global_settled"].as_bool() == Some(true));

        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        let (mut steady_dt, mut out_dt, mut ret_dt, mut catch_dt) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for line in csv_text.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let dt: f64 = cols[5].parse().unwrap();
            match cols[0] {
                "steady" => steady_dt.push(dt),
                "outbound" => out_dt.push(dt),
                "return" => ret_dt.push(dt),
                "catch_up" => catch_dt.push(dt),
                other => panic!("unexpected turnaround csv phase: {other}"),
            }
        }
        assert!(
            !steady_dt.is_empty()
                && !out_dt.is_empty()
                && !ret_dt.is_empty()
                && !catch_dt.is_empty()
        );
        assert!(
            (parsed["outbound"]["wall_ms"].as_float().unwrap() - out_dt.iter().sum::<f64>()).abs()
                < 1e-3
        );
        assert!(
            (parsed["return_leg"]["wall_ms"].as_float().unwrap() - ret_dt.iter().sum::<f64>())
                .abs()
                < 1e-3
        );
        assert!(
            (parsed["catch_up"]["wall_ms"].as_float().unwrap() - catch_dt.iter().sum::<f64>())
                .abs()
                < 1e-3
        );
        assert!(
            (parsed["moving"]["wall_ms"].as_float().unwrap()
                - (out_dt.iter().sum::<f64>() + ret_dt.iter().sum::<f64>()))
            .abs()
                < 1e-3
        );
    }

    #[test]
    fn spatial_probe_classifies_all_four_states_against_real_streamer() {
        use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

        let generator = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );
        let mut sync = WorldSyncState::new(false);
        let view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 3,
        };
        streamer.update_view(view);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);
        let mut surface_l0 = None;
        for ev in events.drain(..) {
            if let world::WorldEvent::MeshReady { coord, geometry } = &ev
                && coord.level == 0
                && !geometry.is_empty()
                && surface_l0.is_none()
            {
                surface_l0 = Some((coord.coord, Arc::clone(geometry)));
            }
            sync.test_apply_mesh_event(ev, false);
        }
        sync.test_sync_from_streamer(&streamer);
        let (l0_c, geom_arc) =
            surface_l0.expect("real streamer must yield at least one non-empty L0 surface chunk");
        let surface_pt = [
            (l0_c.x as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
            (l0_c.y as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
            (l0_c.z as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        ];
        let sky_pt = [8.0, 84.0, 8.0];

        // 1. TargetPrecisionReady & 2. ValidEmptyAir
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::TargetPrecisionReady
        );
        assert_eq!(
            sync.probe_spatial_point(sky_pt, Some(&streamer)),
            SpatialProbeStatus::ValidEmptyAir
        );
        let demand_ok = sync.spatial_demand_snapshot(Some(&streamer));
        assert!(demand_ok.desired_chunks > 0);
        assert_eq!(demand_ok.undelivered_target_chunks, 0);

        // 3. MissingOrOverlapping (父子双层重叠)
        let l1_parent = LodCoord::l0(l0_c).parent();
        sync.seed_test_installed_bytes(l1_parent, 4096);
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );

        // 4. ValidParentFallback (目标 L0 滞留待安装队列，父级 L1 仍在可见覆盖中)
        // 先卸载 L0 实体再置入待安装队列，仅留父级 L1 可见。
        sync.test_apply_mesh_event(world::WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
        sync.test_apply_mesh_event(
            world::WorldEvent::MeshReady {
                coord: LodCoord::l0(l0_c),
                geometry: Arc::clone(&geom_arc),
            },
            true,
        );
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::ValidParentFallback
        );
        let demand_lag = sync.spatial_demand_snapshot(Some(&streamer));
        assert_eq!(demand_lag.undelivered_target_chunks, 1);

        // 5. MissingOrOverlapping (既无目标安装也无父级代替，真实空洞)
        sync.test_apply_mesh_event(world::WorldEvent::MeshUnloaded(l1_parent), false);
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );
    }

    #[test]
    fn controlled_delayed_delivery_exposes_backlog_degraded_probes_and_catch_up_latency() {
        use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

        #[derive(Resource)]
        struct ControlledStreamDriver {
            delayed_mode: bool,
            stage: u8,
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "受控流式测试驱动系统需同步访问相机、视距、流式宿主与同步队列"
        )]
        fn drive_controlled_stream(
            runner: Res<BenchRunner>,
            cam_state: Res<CameraState>,
            view_config: Res<ViewConfig>,
            camera: Single<&Transform, With<FlyCamera>>,
            telemetry: Res<SharedRenderTelemetry>,
            mut driver: ResMut<ControlledStreamDriver>,
            mut host: NonSendMut<StreamerHost>,
            mut sync: ResMut<WorldSyncState>,
        ) {
            let Some(streamer) = host.streamer.as_mut() else {
                return;
            };
            let apply_view = |streamer: &mut WorldStreamer,
                              sync: &mut WorldSyncState,
                              pos: [f32; 3],
                              defer: bool| {
                let view = LodViewParams {
                    camera_pos: pos,
                    camera_forward: [0.0, 0.0, -1.0],
                    fov_y_rad: std::f32::consts::FRAC_PI_4,
                    viewport_height_px: 720.0,
                    max_lod: view_config.lod_max,
                    quality: view_config.lod_quality,
                    root_radius: view_config.radius_chunks,
                };
                streamer.update_view(view);
                let mut events = Vec::new();
                streamer.wait_until_idle(&mut events);
                for ev in events {
                    sync.test_apply_mesh_event(ev, defer);
                }
                sync.test_sync_from_streamer(streamer);
            };

            let cam_pos = cam_state.world_meters_f32(camera.translation);
            match runner.phase {
                BenchPhase::ColdLoad if driver.stage == 0 => {
                    apply_view(streamer, &mut sync, cam_pos, false);
                    driver.stage = 1;
                }
                BenchPhase::OutboundMeasure
                    if driver.stage == 1 && runner.outbound_mv.lap_distance_m >= 360.0 =>
                {
                    // 去程末端：延迟模式刻意压住安装，制造真实未安装欠账与缺失探针。
                    apply_view(streamer, &mut sync, cam_pos, driver.delayed_mode);
                    driver.stage = 2;
                }
                BenchPhase::ReturnMeasure
                    if driver.stage == 2 && runner.return_mv.lap_distance_m >= 270.0 =>
                {
                    // 回程中段（距起点 ~110m）：先载入覆盖起点的粗层 L1 父块，供回程细化时观察父级回退。
                    if driver.delayed_mode {
                        sync.test_drain_pending_installs(usize::MAX);
                    }
                    apply_view(streamer, &mut sync, cam_pos, false);
                    driver.stage = 3;
                }
                BenchPhase::ReturnMeasure
                    if driver.stage == 3 && runner.return_mv.lap_distance_m >= 360.0 =>
                {
                    // 回程末端（抵近起点）：L1 -> L0 细化；延迟模式暂缓 L0 安装并保留 L1 superseded。
                    apply_view(streamer, &mut sync, cam_pos, driver.delayed_mode);
                    driver.stage = 4;
                }
                BenchPhase::CatchUpMeasure if driver.delayed_mode => {
                    sync.test_drain_pending_installs(2);
                    sync.test_sync_from_streamer(streamer);
                }
                _ => {}
            }
            telemetry
                .0
                .gpu_ready_meshes
                .store(sync.visible_mesh_count(), Ordering::Relaxed);
        }

        let dir = TempBenchDir::new("delayed_vs_normal");
        let run_case = |tag: &str, delayed_mode: bool, move_dt_ns: u64| -> toml::Value {
            let report_path = dir.0.join(format!("{tag}.toml"));
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts {
                config: BenchConfig::for_profile_and_route(
                    BenchProfile::Formal,
                    BenchRoute::Turnaround,
                    1,
                    48.0,
                ),
                ..Default::default()
            };
            opts.config.view_config = ViewConfig {
                radius_chunks: 4,
                lod_max: 1,
                lod_quality: LodQuality::Low,
            };
            opts.config.steady_secs = 0.1;
            opts.config.warmup_frames = 2;
            opts.config.min_formal_samples = 100;
            opts.config.expected_resolution = Some((1280, 720));
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());

            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            let generator = TerrainGenerator::new(TerrainConfig {
                caves: false,
                ..TerrainConfig::default()
            });
            let streamer = WorldStreamer::new(
                generator,
                StreamerConfig {
                    max_lod: 1,
                    ..StreamerConfig::default()
                },
            );
            app.insert_non_send(StreamerHost::from_streamer(streamer))
                .insert_resource(ControlledStreamDriver {
                    delayed_mode,
                    stage: 0,
                })
                .add_systems(Update, drive_controlled_stream.in_set(ClientStep::Stream));
            // 清除初始占位块并启用真实 is_settled() 判定。
            app.world_mut()
                .resource_mut::<WorldSyncState>()
                .test_apply_mesh_event(
                    world::WorldEvent::MeshUnloaded(LodCoord::new(
                        0,
                        voxel::ChunkCoord::new(0, 0, 0),
                    )),
                    false,
                );
            app.world_mut()
                .resource_mut::<BenchRunner>()
                .test_assume_settled = false;

            for _ in 0..4_000 {
                let phase = app.world().resource::<BenchRunner>().phase;
                if phase == BenchPhase::Done {
                    break;
                }
                let dt = match phase {
                    BenchPhase::OutboundMeasure | BenchPhase::ReturnMeasure => move_dt_ns,
                    _ => 12_000_000,
                };
                step_dt(&mut app, dt);
            }
            let out = outcome.lock().unwrap().take().unwrap();
            assert!(
                out.is_valid && out.exit_success,
                "{tag} failed: {:?}",
                out.failure_codes
            );
            parse_toml(&report_path)
        };

        // 正常交付移动帧时 12ms；受控延迟交付人为压帧时至 6ms（表面帧率翻倍），探针必须揭穿其欠账与追赶耗时。
        let normal = run_case("normal", false, 12_000_000);
        let delayed = run_case("delayed", true, 6_000_000);

        let normal_p50 = normal["moving"]["frame_time_ms"]["p50_ms"]
            .as_float()
            .unwrap();
        let delayed_p50 = delayed["moving"]["frame_time_ms"]["p50_ms"]
            .as_float()
            .unwrap();
        assert!(
            delayed_p50 < normal_p50,
            "delayed must appear faster in frame time ({delayed_p50} vs {normal_p50})"
        );

        let n_dp = &normal["delivery_probe"];
        let d_dp = &delayed["delivery_probe"];
        assert_eq!(
            n_dp["outbound_end"]["unfinished_work_total"].as_integer(),
            Some(0)
        );
        assert_eq!(
            n_dp["return_end"]["unfinished_work_total"].as_integer(),
            Some(0)
        );
        assert_eq!(
            n_dp["return_end"]["spatial_demand"]["undelivered_target_chunks"].as_integer(),
            Some(0)
        );
        assert_eq!(
            n_dp["return_end"]["spatial_probes"]["missing_or_overlapping"].as_integer(),
            Some(0)
        );
        assert_eq!(
            n_dp["return_end"]["spatial_probes"]["valid_parent_fallback"].as_integer(),
            Some(0)
        );
        assert!(
            n_dp["return_end"]["spatial_probes"]["target_precision_ready"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            n_dp["return_end"]["spatial_probes"]["valid_empty_air"]
                .as_integer()
                .unwrap()
                > 0
        );

        // 延迟交付在去程与回程末端均暴露非零欠账、未交付唯一需求缺口与退化探针分类。
        assert!(
            d_dp["outbound_end"]["unfinished_work_total"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["outbound_end"]["pipeline"]["pending_install"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["outbound_end"]["spatial_probes"]["missing_or_overlapping"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["return_end"]["unfinished_work_total"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["return_end"]["pipeline"]["pending_install"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["return_end"]["pipeline"]["superseded"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["return_end"]["spatial_demand"]["undelivered_target_chunks"]
                .as_integer()
                .unwrap()
                > 0
        );
        assert!(
            d_dp["return_end"]["spatial_probes"]["valid_parent_fallback"]
                .as_integer()
                .unwrap()
                > 0
        );

        // 停下追赶耗时严格高于正常交付，且全局收敛耗时 >= 目标覆盖恢复耗时。
        let n_cov = n_dp["coverage_recovery_ms"].as_float().unwrap();
        let n_settle = n_dp["global_settle_ms"].as_float().unwrap();
        let d_cov = d_dp["coverage_recovery_ms"].as_float().unwrap();
        let d_settle = d_dp["global_settle_ms"].as_float().unwrap();
        assert!(d_cov > n_cov, "d_cov={d_cov} must exceed n_cov={n_cov}");
        assert!(
            d_settle > n_settle,
            "d_settle={d_settle} must exceed n_settle={n_settle}"
        );
        assert!(d_settle >= d_cov, "d_settle={d_settle} < d_cov={d_cov}");

        // 追赶收敛后欠账清零且全部探针恢复为目标精度或合法空域。
        assert_eq!(
            d_dp["catch_up_end"]["unfinished_work_total"].as_integer(),
            Some(0)
        );
        assert_eq!(
            d_dp["catch_up_end"]["spatial_probes"]["valid_parent_fallback"].as_integer(),
            Some(0)
        );
        assert_eq!(
            d_dp["catch_up_end"]["spatial_probes"]["missing_or_overlapping"].as_integer(),
            Some(0)
        );
        assert_eq!(d_dp["coverage_recovered"].as_bool(), Some(true));
        assert_eq!(d_dp["global_settled"].as_bool(), Some(true));
    }

    #[test]
    fn root_jitter_route_crosses_root_boundary_accurately_and_reports_churn() {
        let dir = TempBenchDir::new("root_jitter");
        let report_path = dir.0.join("root_jitter.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_profile_and_route(
                BenchProfile::Formal,
                BenchRoute::RootJitter,
                4,
                BenchRoute::RootJitter.default_speed_mps(4),
            ),
            ..Default::default()
        };
        opts.config.steady_secs = 0.2;
        opts.config.warmup_frames = 2;
        opts.config.min_formal_samples = 100;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let (mut inj_lru, mut seeded_probes) = (false, false);
        for _ in 0..1_000 {
            let (phase, catch_anchor) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !inj_lru {
                app.world_mut()
                    .resource_mut::<WorldSyncState>()
                    .gpu_lru_restores_total += 7;
                inj_lru = true;
            } else if phase == BenchPhase::CatchUpMeasure && !seeded_probes {
                if let Some(anchor) = catch_anchor {
                    seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                }
                seeded_probes = true;
            }
            step_dt(&mut app, DT_60);
        }
        assert!(inj_lru && seeded_probes);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            out.is_valid && out.exit_success,
            "root_jitter failed: {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["scenario"].as_str(), Some(SCENARIO_ROOT_JITTER_ID));
        assert_eq!(parsed["meta"]["route"].as_str(), Some("root_jitter"));
        let dist = parsed["moving"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap();
        assert!(dist >= f64::from(ROOT_JITTER_TARGET_DISTANCE_M));
        let dp = &parsed["delivery_probe"];
        assert_eq!(
            dp["boundary_crossings"].as_integer(),
            Some(ROOT_JITTER_CROSSINGS as i64)
        );
        let excursion = dp["max_excursion_m"].as_float().unwrap();
        assert!(
            (0.19..=0.205).contains(&excursion),
            "expected ~0.2m excursion, got {excursion}"
        );
        assert_eq!(dp["root_boundary_z_m"].as_float(), Some(0.0));
        assert_eq!(dp["gpu_lru_restores_during_move"].as_integer(), Some(7));
        assert!(dp.get("move_end").is_some());
        assert!(dp.get("catch_up_end").is_some());
        assert_eq!(dp["coverage_recovered"].as_bool(), Some(true));
        assert!(parsed["catch_up"]["frames"].as_integer().unwrap() >= 1);

        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        assert!(csv_text.lines().skip(1).any(|l| l.starts_with("moving,")));
        assert!(csv_text.lines().skip(1).any(|l| l.starts_with("catch_up,")));
    }

    #[test]
    fn spatial_probe_rejects_dropped_non_empty_chunk_and_distinguishes_air_from_solid() {
        use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

        let generator = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );
        let mut sync = WorldSyncState::new(false);
        let view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 3,
        };
        streamer.update_view(view);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);
        let mut surface_l0 = None;
        for ev in events.drain(..) {
            if let world::WorldEvent::MeshReady { coord, geometry } = &ev
                && coord.level == 0
                && !geometry.is_empty()
                && surface_l0.is_none()
            {
                surface_l0 = Some(coord.coord);
            }
            sync.test_apply_mesh_event(ev, false);
        }
        sync.test_sync_from_streamer(&streamer);
        let l0_c = surface_l0.expect("real streamer must yield a non-empty L0 surface chunk");
        let surface_pt = [
            (l0_c.x as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
            (l0_c.y as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
            (l0_c.z as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        ];

        // 1. 正常安装时为 TargetPrecisionReady；若客户端缺失/丢弃该非空地表块且无排队，
        //    绝不可盲目归为 ValidEmptyAir，必须明确判为 MissingOrOverlapping。
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::TargetPrecisionReady
        );
        sync.test_apply_mesh_event(world::WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
        assert!(sync.is_settled());
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );

        // 2. 纯空天参考点为 ValidEmptyAir；地下纯实心（无表面三角形但体素为实心岩石）判为 TargetPrecisionReady 而非 ValidEmptyAir。
        assert_eq!(
            sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
            SpatialProbeStatus::ValidEmptyAir
        );
        assert_eq!(
            sync.probe_spatial_point([8.0, -40.0, 8.0], Some(&streamer)),
            SpatialProbeStatus::TargetPrecisionReady
        );

        // 3. 无权威流式器（streamer: None）且无可见网格时，即便 y >= 48m 也绝不得凭高度启发式伪造 ValidEmptyAir。
        let empty_sync = WorldSyncState::new(false);
        assert_eq!(
            empty_sync.probe_spatial_point([8.0, 80.0, 8.0], None),
            SpatialProbeStatus::MissingOrOverlapping
        );
        assert_eq!(
            empty_sync.probe_spatial_point([8.0, 4.0, 8.0], None),
            SpatialProbeStatus::MissingOrOverlapping
        );
    }

    #[test]
    fn spatial_probe_respects_persisted_edit_in_uniform_sky_chunk_outside_desired() {
        use voxel::{ChunkCoord, LocalPos};
        use world::{
            LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator,
            WorldStorage,
        };

        let dir = TempBenchDir::new("persisted_sky_probe");
        let generator = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let sky_coord = ChunkCoord::new(0, 20, 0); // y ∈ [320m, 336m)，严格位于程序化纯空天且超出 active desired 根界
        assert!(generator.is_chunk_uniform_sky(sky_coord));

        let storage = Arc::new(
            WorldStorage::create_new(
                &dir.0,
                world::WorldMeta::with_seed(TerrainConfig::default().seed),
            )
            .unwrap(),
        );
        let mut editor = generator.generate_chunk(sky_coord).edit();
        let local = LocalPos::new(4, 4, 4).unwrap();
        editor.set_block(local.index(), BlockId(1));
        storage.mark_dirty(sky_coord, Arc::new(editor.finish()));
        storage.flush().unwrap();

        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
            Arc::clone(&storage),
        );
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 3,
        });
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);
        let sync = WorldSyncState::new(false);

        // 该高空块未载入内存 chunks 且 desired == None，但持久化盘面存在实心方块编辑，绝不得判为 ValidEmptyAir。
        assert!(streamer.chunk(sky_coord).is_none());
        let edited_pt = [2.25_f32, 322.25_f32, 2.25_f32];
        let (desired, _, _, _, is_point_air) = streamer.probe_point_coverage(edited_pt);
        assert!(desired.is_none());
        assert!(!is_point_air);
        assert_eq!(
            sync.probe_spatial_point(edited_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );

        // 相邻未编辑纯空天块（无持久化记录且无脏叠加）仍正确识别为 ValidEmptyAir。
        let clean_sky_pt = [2.25_f32, 338.25_f32, 2.25_f32];
        let (clean_desired, _, _, _, clean_air) = streamer.probe_point_coverage(clean_sky_pt);
        assert!(clean_desired.is_none());
        assert!(clean_air);
        assert_eq!(
            sync.probe_spatial_point(clean_sky_pt, Some(&streamer)),
            SpatialProbeStatus::ValidEmptyAir
        );

        streamer.shutdown().unwrap();
    }

    #[test]
    fn advance_root_jitter_counts_exact_multi_crossings_during_long_frames() {
        let cam_state = CameraState::from_pose(
            false,
            BenchRoute::RootJitter.default_start_pos(),
            CameraState::DEFAULT_YAW,
            CameraState::DEFAULT_PITCH,
        );
        let start_tf = || {
            Transform::from_translation(
                cam_state.local_from_world(BenchRoute::RootJitter.default_start_pos()),
            )
        };
        let fresh_probe = || DeliveryProbeTracker {
            root_boundary_z_m: 0.0,
            jitter_phase_m: 0.0,
            jitter_last_side: 1,
            jitter_crossings: 0,
            jitter_max_excursion_m: 0.0,
            ..DeliveryProbeTracker::default()
        };

        // 1. 步长为 0 不产生跨界；分步 0.1m -> 1、0.3m -> 2、0.4m -> 2。
        let mut tf = start_tf();
        let mut p = fresh_probe();
        assert_eq!(
            advance_root_jitter(&mut tf, &cam_state, 1.0, None, &mut p),
            0.0
        );
        assert_eq!(
            advance_root_jitter(&mut tf, &cam_state, 1.0, Some(0.0), &mut p),
            0.0
        );
        assert_eq!(p.jitter_crossings, 0);
        advance_root_jitter(&mut tf, &cam_state, 1.0, Some(100.0), &mut p);
        assert_eq!(p.jitter_crossings, 1);
        advance_root_jitter(&mut tf, &cam_state, 1.0, Some(200.0), &mut p);
        assert_eq!(p.jitter_crossings, 2);
        advance_root_jitter(&mut tf, &cam_state, 1.0, Some(100.0), &mut p);
        assert_eq!(p.jitter_crossings, 2);

        // 2. 单帧 400ms 卡顿 @ 1 m/s（往返 0.4m 回到起始同侧）必须精确计为 2 次跨界而非 0。
        let mut tf_stall = start_tf();
        let mut p_stall = fresh_probe();
        let dist = advance_root_jitter(&mut tf_stall, &cam_state, 1.0, Some(400.0), &mut p_stall);
        assert!((dist - 0.4).abs() < 1e-6);
        assert_eq!(p_stall.jitter_crossings, 2);
        assert_eq!(p_stall.jitter_last_side, 1);
        assert!(p_stall.jitter_max_excursion_m >= ROOT_JITTER_SPAN_M - 1e-6);

        // 3. 单帧 1000ms @ 1 m/s（1.0m）精确跨界 5 次。
        let mut tf_long = start_tf();
        let mut p_long = fresh_probe();
        advance_root_jitter(&mut tf_long, &cam_state, 1.0, Some(1000.0), &mut p_long);
        assert_eq!(p_long.jitter_crossings, 5);

        // 4. 精确边界落点（0.10）、折返拐点（0.20）与拐点邻域步进（0.19 -> 0.21 零误计；0.29 -> 0.31 精确 +1）。
        let mut tf_rev = start_tf();
        let mut p_rev = fresh_probe();
        advance_root_jitter(&mut tf_rev, &cam_state, 1.0, Some(100.0), &mut p_rev);
        assert_eq!(p_rev.jitter_crossings, 1);
        advance_root_jitter(&mut tf_rev, &cam_state, 1.0, Some(100.0), &mut p_rev);
        assert_eq!(p_rev.jitter_crossings, 1);
        assert!((cam_state.world_meters_f32(tf_rev.translation)[2] - (-0.10)).abs() < 1e-5);

        let mut tf_adj = start_tf();
        let mut p_adj = fresh_probe();
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(190.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 1);
        // 跨越 0.20 折返拐点（0.19 -> 0.21）：仍在负侧，不得产生虚假跨界。
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(20.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 1);
        assert_eq!(p_adj.jitter_last_side, -1);
        // 逼近第二次边界（0.21 -> 0.29）：仍未跨界。
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(80.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 1);
        // 跨过 0.30 边界（0.29 -> 0.31）：精确 +1 次跨界。
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(20.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 2);
        assert_eq!(p_adj.jitter_last_side, 1);
    }

    #[test]
    fn settled_but_never_recovered_catch_up_keeps_recovery_none_and_fails_validity() {
        use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

        #[derive(Resource, Default)]
        struct DropSurfaceDriver {
            stage: u8,
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "测试驱动系统需同步访问相机、视距、流式宿主与同步队列"
        )]
        fn drive_dropped_surface(
            runner: Res<BenchRunner>,
            cam_state: Res<CameraState>,
            view_config: Res<ViewConfig>,
            camera: Single<&Transform, With<FlyCamera>>,
            telemetry: Res<SharedRenderTelemetry>,
            mut driver: ResMut<DropSurfaceDriver>,
            mut host: NonSendMut<StreamerHost>,
            mut sync: ResMut<WorldSyncState>,
        ) {
            let Some(streamer) = host.streamer.as_mut() else {
                return;
            };
            let cam_pos = cam_state.world_meters_f32(camera.translation);
            let update_all = |streamer: &mut WorldStreamer, sync: &mut WorldSyncState| {
                let view = LodViewParams {
                    camera_pos: cam_pos,
                    camera_forward: [0.0, 0.0, -1.0],
                    fov_y_rad: std::f32::consts::FRAC_PI_4,
                    viewport_height_px: 720.0,
                    max_lod: view_config.lod_max,
                    quality: view_config.lod_quality,
                    root_radius: view_config.radius_chunks,
                };
                streamer.update_view(view);
                let mut events = Vec::new();
                streamer.wait_until_idle(&mut events);
                for ev in events {
                    sync.test_apply_mesh_event(ev, false);
                }
                sync.test_sync_from_streamer(streamer);
            };
            if runner.phase == BenchPhase::ColdLoad && driver.stage == 0 {
                update_all(streamer, &mut sync);
                driver.stage = 1;
            } else if runner.phase == BenchPhase::ReturnMeasure
                && driver.stage == 1
                && runner.return_mv.lap_distance_m >= 360.0
            {
                update_all(streamer, &mut sync);
                // 刻意移除落点探针处已由流式器交付的非空地表 L0 网格，模拟“管线已静止但覆盖从未恢复”。
                for pt in build_spatial_probe_points(cam_pos, *view_config) {
                    if pt[1] >= 48.0 {
                        continue;
                    }
                    let c = voxel::ChunkCoord::new(
                        (pt[0] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                        (pt[1] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                        (pt[2] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    );
                    sync.test_apply_mesh_event(
                        world::WorldEvent::MeshUnloaded(LodCoord::l0(c)),
                        false,
                    );
                }
                driver.stage = 2;
            }
            telemetry
                .0
                .gpu_ready_meshes
                .store(sync.visible_mesh_count(), Ordering::Relaxed);
        }

        let dir = TempBenchDir::new("settled_unrecovered");
        let report_path = dir.0.join("unrecovered.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_profile_and_route(
                BenchProfile::Formal,
                BenchRoute::Turnaround,
                1,
                48.0,
            ),
            ..Default::default()
        };
        opts.config.view_config = ViewConfig {
            radius_chunks: 4,
            lod_max: 1,
            lod_quality: LodQuality::Low,
        };
        opts.config.steady_secs = 0.1;
        opts.config.warmup_frames = 2;
        opts.config.min_formal_samples = 100;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let generator = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );
        app.insert_non_send(StreamerHost::from_streamer(streamer))
            .init_resource::<DropSurfaceDriver>()
            .add_systems(Update, drive_dropped_surface.in_set(ClientStep::Stream));
        app.world_mut()
            .resource_mut::<WorldSyncState>()
            .test_apply_mesh_event(
                world::WorldEvent::MeshUnloaded(LodCoord::new(0, voxel::ChunkCoord::new(0, 0, 0))),
                false,
            );
        app.world_mut()
            .resource_mut::<BenchRunner>()
            .test_assume_settled = false;

        run_until_done(&mut app, DT_60, 3_000);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(!out.is_valid && !out.exit_success);
        assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
        assert!(
            out.failure_codes
                .contains(&"unrecovered_coverage".to_owned()),
            "expected unrecovered_coverage in {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        let dp = &parsed["delivery_probe"];
        assert!(
            dp.get("coverage_recovery_ms").is_none(),
            "coverage_recovery_ms must stay None when probes never recover"
        );
        assert_eq!(dp["coverage_recovered"].as_bool(), Some(false));
        assert_eq!(dp["global_settled"].as_bool(), Some(true));
        assert!(
            dp["catch_up_end"]["spatial_probes"]["missing_or_overlapping"]
                .as_integer()
                .unwrap()
                >= 1
        );
    }

    #[test]
    fn gpu_timing_feature_decouples_build_features_and_default_runner_state_from_tracy() {
        let identity = RunnerIdentity::from_process_env();
        let has_gpu_timing = identity.build_features.iter().any(|f| f == "gpu-timing");
        let has_profile_tracy = identity.build_features.iter().any(|f| f == "profile-tracy");
        const {
            assert!(
                !cfg!(feature = "profile-tracy") || cfg!(feature = "gpu-timing"),
                "profile-tracy must transitively enable gpu-timing"
            );
        }
        assert_eq!(has_gpu_timing, cfg!(feature = "gpu-timing"));
        assert_eq!(has_profile_tracy, cfg!(feature = "profile-tracy"));
        if has_profile_tracy {
            assert!(has_gpu_timing);
        }

        let dir = TempBenchDir::new("gpu_timing_default_cfg");
        let report_path = dir.0.join("default_cfg.toml");
        let mut opts = BenchHarnessOpts::default();
        opts.config.steady_secs = 0.1;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let outcome = Arc::new(Mutex::new(None));
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        assert_eq!(
            app.world()
                .resource::<BenchRunner>()
                .is_gpu_timing_enabled(),
            cfg!(feature = "gpu-timing")
        );
        run_until_done(&mut app, DT_60, 400);
        let parsed = parse_toml(&report_path);
        assert_eq!(
            parsed["steady"]["gpu_pass_ms"]["available"].as_bool(),
            Some(false)
        );
        let expected_reason = if cfg!(feature = "gpu-timing") {
            "timestamp_query_unsupported"
        } else {
            "gpu_timing_feature_disabled"
        };
        assert_eq!(
            parsed["steady"]["gpu_pass_ms"]["missing_reason"].as_str(),
            Some(expected_reason)
        );

        #[cfg(feature = "gpu-timing")]
        {
            use bevy::app::SubApp;

            let mut render_probe_app = App::new();
            render_probe_app.insert_sub_app(RenderApp, SubApp::new());
            render_probe_app.add_plugins(BenchPlugin {
                config: BenchConfig::for_profile(BenchProfile::Quick, 0, 24.0),
                outcome: Arc::new(Mutex::new(None)),
            });
            let render_app = render_probe_app
                .get_sub_app(RenderApp)
                .expect("RenderApp present");
            assert!(
                render_app
                    .world()
                    .contains_resource::<ExtractedBenchGpuPhaseTag>()
            );
        }
    }

    #[test]
    fn default_bench_output_path_uses_local_benchmarks_decoupled_from_saves() {
        let local_rel = PathBuf::from(".local").join("benchmarks");
        let resolved_default_dir = default_bench_output_dir();
        assert!(
            resolved_default_dir.ends_with(&local_rel),
            "default bench output dir must end with .local/benchmarks: {}",
            resolved_default_dir.display()
        );

        // 真实仓库内从 crates/client 子目录解析必须向上锚定至仓库根 .local/benchmarks。
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let expected_repo_root = crate_dir
            .parent()
            .and_then(Path::parent)
            .expect("client crate lives under <repo_root>/crates/client");
        assert_eq!(
            default_bench_output_dir_from(crate_dir),
            expected_repo_root.join(&local_rel)
        );

        // 合成仓库（含 .git 目录与 .git worktree 文件两种形态）均应从深层子目录锚定至仓库根。
        let temp = TempBenchDir::new("bench_root_anchor");
        for (name, git_is_dir) in [("normal_repo", true), ("worktree_repo", false)] {
            let root = temp.0.join(name);
            let nested = root.join("crates").join("client");
            fs::create_dir_all(&nested).unwrap();
            fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
            fs::write(nested.join("Cargo.toml"), "[package]\nname = \"client\"\n").unwrap();
            if git_is_dir {
                fs::create_dir_all(root.join(".git")).unwrap();
            } else {
                fs::write(root.join(".git"), "gitdir: /fake/worktree\n").unwrap();
            }

            let expected_dir = root.join(&local_rel);
            assert_eq!(default_bench_output_dir_from(&nested), expected_dir);

            for profile in [BenchProfile::Quick, BenchProfile::Formal] {
                let cfg = BenchConfig::for_profile(profile, 4, 48.0);
                assert_eq!(cfg.output_path, None);

                let report_path =
                    cfg.resolve_output_path_in(&default_bench_output_dir_from(&nested));
                assert_eq!(report_path.parent(), Some(expected_dir.as_path()));
                let file_name = report_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .expect("utf-8 bench report file name");
                assert!(
                    file_name.starts_with(&format!("bench-{}-", profile.as_str())),
                    "unexpected default report name: {file_name}"
                );
                assert!(
                    file_name.ends_with(".toml"),
                    "unexpected default report ext: {file_name}"
                );
                assert!(
                    !report_path
                        .components()
                        .any(|c| c.as_os_str() == std::ffi::OsStr::new("saves")),
                    "default bench path must stay decoupled from saves/: {}",
                    report_path.display()
                );

                let csv_path = derive_raw_csv_path(&report_path);
                assert_eq!(csv_path.parent(), Some(expected_dir.as_path()));
                assert!(
                    csv_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.ends_with(".frames.csv"))
                );
            }

            // 显式指定的 --bench-out 路径（无论是相对路径还是绝对路径）不得被仓库根锚定改写。
            for explicit in [
                PathBuf::from("custom/run.toml"),
                temp.0.join("explicit dir").join("run.toml"),
            ] {
                let mut custom = BenchConfig::for_profile(BenchProfile::Formal, 4, 48.0);
                custom.output_path = Some(explicit.clone());
                assert_eq!(
                    custom.resolve_output_path_in(&default_bench_output_dir_from(&nested)),
                    explicit
                );
                assert_eq!(custom.resolve_output_path(), explicit);
            }
        }

        // 未处于源码仓库内（无同时包含 Cargo.toml 与 .git 的祖先）时回退至相对路径 .local/benchmarks。
        let standalone = temp.0.join("standalone_release").join("sub");
        fs::create_dir_all(&standalone).unwrap();
        let has_repo_ancestor = standalone
            .ancestors()
            .any(|a| a.join("Cargo.toml").is_file() && a.join(".git").exists());
        if !has_repo_ancestor {
            assert_eq!(default_bench_output_dir_from(&standalone), local_rel);
        }
    }

    #[test]
    fn runner_identity_embeds_compile_time_git_metadata_independently_of_cwd() {
        let identity = RunnerIdentity::from_process_env();
        let embedded_commit = env!("VERDANTOR_GIT_COMMIT");
        let embedded_dirty_raw = env!("VERDANTOR_GIT_DIRTY");
        assert!(
            matches!(embedded_dirty_raw, "true" | "false"),
            "VERDANTOR_GIT_DIRTY must be \"true\" or \"false\", got {embedded_dirty_raw:?}"
        );
        let embedded_dirty = embedded_dirty_raw == "true";
        assert_eq!(identity.git_commit, embedded_commit);
        assert_eq!(identity.git_dirty, embedded_dirty);

        if std::env::var_os("VERDANTOR_TEST_IDENTITY_CWD_PROBE").is_some() {
            let cwd = std::env::current_dir().expect("child current_dir");
            assert!(
                !cwd.ancestors().any(|dir| dir.join(".git").exists()),
                "child probe must run outside any git checkout, got {}",
                cwd.display()
            );

            // 在仓库外工作目录直接构造 BenchReport 并落盘 TOML，核对 [meta.runner] 仍写入编译期内嵌身份。
            let report_path = cwd.join("embedded_git_report.toml");
            let mut opts = BenchHarnessOpts::default();
            opts.config.steady_secs = 0.05;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let outcome = Arc::new(Mutex::new(None));
            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            run_until_done(&mut app, DT_60, 400);
            let parsed = parse_toml(&report_path);
            assert_eq!(
                parsed["meta"]["runner"]["git_commit"].as_str(),
                Some(embedded_commit)
            );
            assert_eq!(
                parsed["meta"]["runner"]["git_dirty"].as_bool(),
                Some(embedded_dirty)
            );
            return;
        }

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let git_head = std::process::Command::new("git")
            .args(["--no-optional-locks", "rev-parse", "HEAD"])
            .current_dir(manifest_dir)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let git_status_ok = std::process::Command::new("git")
            .args(["--no-optional-locks", "status", "--porcelain"])
            .current_dir(manifest_dir)
            .output()
            .is_ok_and(|o| o.status.success());

        if let Some(expected_head) = git_head.filter(|_| git_status_ok) {
            assert_eq!(
                identity.git_commit.len(),
                40,
                "git checkout build with working git must embed 40-char hex commit, got {:?}",
                identity.git_commit
            );
            assert!(
                identity.git_commit.bytes().all(|b| b.is_ascii_hexdigit()),
                "embedded git_commit must be ASCII hex, got {:?}",
                identity.git_commit
            );
            assert_eq!(identity.git_commit, expected_head);
        } else {
            assert_eq!(identity.git_commit, "unknown");
            assert!(!identity.git_dirty);
        }

        // 在仓库外工作目录且进程环境注入伪造 VERDANTOR_GIT_* 时，仍必须只读取编译期内嵌值并写入 TOML。
        let outside = TempBenchDir::new("runner_identity_cwd_probe");
        let spoofed_dirty = if embedded_dirty { "false" } else { "true" };
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "bench::tests::runner_identity_embeds_compile_time_git_metadata_independently_of_cwd",
            ])
            .current_dir(&outside.0)
            .env("VERDANTOR_TEST_IDENTITY_CWD_PROBE", "1")
            .env(
                "VERDANTOR_GIT_COMMIT",
                "0000000000000000000000000000000000000000",
            )
            .env("VERDANTOR_GIT_DIRTY", spoofed_dirty)
            .output()
            .expect("spawn child probe");
        assert!(
            output.status.success(),
            "child probe outside repo cwd failed with {}\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let parsed = parse_toml(&outside.0.join("embedded_git_report.toml"));
        assert_eq!(
            parsed["meta"]["runner"]["git_commit"].as_str(),
            Some(embedded_commit)
        );
        assert_eq!(
            parsed["meta"]["runner"]["git_dirty"].as_bool(),
            Some(embedded_dirty)
        );
    }

    #[test]
    fn bench_meta_records_complete_effective_settings_snapshot_in_toml_roundtrip() {
        let dir = TempBenchDir::new("effective_settings_snapshot");
        let report_path = dir.0.join("snapshot.toml");

        let mut opts = BenchHarnessOpts {
            window_res: Some((1920, 1080)),
            resolved_present_mode: Some(ResolvedPresentMode::Immediate),
            with_camera_plugin: true,
            ..Default::default()
        };
        opts.config.expected_resolution = Some((1920, 1080));
        opts.config.view_config = ViewConfig {
            radius_chunks: 6,
            lod_max: 3,
            lod_quality: world::LodQuality::High,
        };
        opts.config.render_scale = RenderScale::Scale75;
        opts.config.anti_aliasing = AntiAliasing::Msaa4x;
        opts.config.vsync_requested = false;
        opts.config.max_fps_requested = MaxFps::UNLIMITED;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let (_, out) = run_opts(opts, DT_60, 600);
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

        let parsed = parse_toml(&report_path);
        let meta = &parsed["meta"];
        assert_eq!(meta["radius_chunks"].as_integer(), Some(6));
        assert_eq!(meta["lod_max"].as_integer(), Some(3));
        assert_eq!(meta["lod_quality"].as_str(), Some("High"));
        assert_eq!(meta["render_scale_percent"].as_integer(), Some(75));
        assert_eq!(
            meta["window_physical"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_integer().unwrap())
                .collect::<Vec<_>>(),
            vec![1920, 1080]
        );
        assert_eq!(
            meta["internal_3d_resolution"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_integer().unwrap())
                .collect::<Vec<_>>(),
            vec![1440, 810]
        );
        assert_eq!(meta["anti_aliasing_requested"].as_str(), Some("MSAA 4x"));
        assert_eq!(meta["anti_aliasing_effective"].as_str(), Some("MSAA 4x"));
        assert_eq!(meta["msaa_effective"].as_str(), Some("4x"));
        assert_eq!(meta["vsync_requested"].as_bool(), Some(false));
        assert_eq!(meta["present_mode"].as_str(), Some("AutoNoVsync"));
        assert_eq!(meta["present_mode_effective"].as_str(), Some("Immediate"));
        assert_eq!(meta["vsync_effective"].as_bool(), Some(false));
        assert!(meta.get("vsync_proven").is_none());
        assert_eq!(meta["max_fps_requested"].as_str(), Some("unlimited"));
        assert_eq!(meta["max_fps_effective"].as_str(), Some("unlimited"));
        assert_eq!(meta["fps_cap_active"].as_bool(), Some(false));
        assert_eq!(meta["vsync_cap_active"].as_bool(), Some(false));
        assert_eq!(meta["frame_rate_capped"].as_bool(), Some(false));
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
        assert_eq!(
            parsed["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(true)
        );
    }

    #[test]
    fn bench_validity_enforces_real_present_mode_resolution_and_single_uncapped_baseline() {
        let dir = TempBenchDir::new("frame_cap_validity");

        // 0. 核对与 bevy_render-0.20.1 一致的 swapchain PresentMode 回退解析表。
        assert_eq!(
            resolve_present_mode_from_supported(
                PresentMode::AutoNoVsync,
                &[
                    ResolvedPresentMode::Fifo,
                    ResolvedPresentMode::Mailbox,
                    ResolvedPresentMode::Immediate,
                ],
            ),
            ResolvedPresentMode::Immediate
        );
        assert_eq!(
            resolve_present_mode_from_supported(
                PresentMode::AutoNoVsync,
                &[ResolvedPresentMode::Fifo, ResolvedPresentMode::Mailbox],
            ),
            ResolvedPresentMode::Mailbox
        );
        assert_eq!(
            resolve_present_mode_from_supported(
                PresentMode::AutoNoVsync,
                &[ResolvedPresentMode::Fifo],
            ),
            ResolvedPresentMode::Fifo
        );
        assert_eq!(
            resolve_present_mode_from_supported(
                PresentMode::Immediate,
                &[ResolvedPresentMode::Fifo],
            ),
            ResolvedPresentMode::Fifo
        );
        assert_eq!(
            resolve_present_mode_from_supported(
                PresentMode::AutoVsync,
                &[ResolvedPresentMode::Fifo, ResolvedPresentMode::FifoRelaxed],
            ),
            ResolvedPresentMode::FifoRelaxed
        );
        assert_eq!(
            resolve_present_mode_from_supported(PresentMode::AutoNoVsync, &[]),
            ResolvedPresentMode::Unknown
        );

        // 1a. Formal + AutoNoVsync 解析为 Immediate / Mailbox -> 不限帧且通过正式验收。
        for (tag, resolved) in [
            ("immediate", ResolvedPresentMode::Immediate),
            ("mailbox", ResolvedPresentMode::Mailbox),
        ] {
            let path = dir.0.join(format!("formal_autonovsync_{tag}.toml"));
            let mut opts = BenchHarnessOpts {
                resolved_present_mode: Some(resolved),
                ..Default::default()
            };
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(path.clone());
            let (_, out) = run_opts(opts, DT_60, 600);
            assert!(
                out.is_valid && out.exit_success,
                "{tag}: {:?}",
                out.failure_codes
            );
            let parsed = parse_toml(&path);
            assert_eq!(parsed["meta"]["present_mode"].as_str(), Some("AutoNoVsync"));
            assert_eq!(
                parsed["meta"]["present_mode_effective"].as_str(),
                Some(resolved.as_str())
            );
            assert_eq!(parsed["meta"]["vsync_effective"].as_bool(), Some(false));
            assert_eq!(parsed["meta"]["vsync_cap_active"].as_bool(), Some(false));
            assert_eq!(parsed["meta"]["frame_rate_capped"].as_bool(), Some(false));
            assert_eq!(
                parsed["validity"]["formal_acceptance_eligible"].as_bool(),
                Some(true)
            );
        }

        // 1b. Formal + AutoNoVsync 实际 swapchain 回退至 Fifo -> vsync_effective=true, frame_rate_capped=true, 正式验收失败。
        let fifo_fallback_path = dir.0.join("formal_autonovsync_fifo_fallback.toml");
        let mut fifo_fb_opts = BenchHarnessOpts {
            resolved_present_mode: Some(ResolvedPresentMode::Fifo),
            ..Default::default()
        };
        fifo_fb_opts.config.vsync_requested = false;
        fifo_fb_opts.config.write_artifacts = true;
        fifo_fb_opts.config.output_path = Some(fifo_fallback_path.clone());
        let (_, fifo_fb_out) = run_opts(fifo_fb_opts, DT_60, 600);
        assert!(!fifo_fb_out.is_valid && !fifo_fb_out.exit_success);
        assert!(
            fifo_fb_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned()),
            "expected frame_rate_capped in {:?}",
            fifo_fb_out.failure_codes
        );
        let parsed_fb = parse_toml(&fifo_fallback_path);
        assert_eq!(parsed_fb["meta"]["vsync_requested"].as_bool(), Some(false));
        assert_eq!(
            parsed_fb["meta"]["present_mode"].as_str(),
            Some("AutoNoVsync")
        );
        assert_eq!(
            parsed_fb["meta"]["present_mode_effective"].as_str(),
            Some("Fifo")
        );
        assert_eq!(parsed_fb["meta"]["vsync_effective"].as_bool(), Some(true));
        assert_eq!(parsed_fb["meta"]["vsync_cap_active"].as_bool(), Some(true));
        assert_eq!(parsed_fb["meta"]["frame_rate_capped"].as_bool(), Some(true));
        assert_eq!(parsed_fb["validity"]["is_valid"].as_bool(), Some(false));
        assert_eq!(
            parsed_fb["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(false)
        );

        // 1c. Formal + AutoNoVsync 未能确认实际 swapchain PresentMode（Unknown）-> fail-closed 拒绝正式验收。
        let unknown_path = dir.0.join("formal_autonovsync_unknown.toml");
        let mut unknown_opts = BenchHarnessOpts {
            resolved_present_mode: Some(ResolvedPresentMode::Unknown),
            ..Default::default()
        };
        unknown_opts.config.vsync_requested = false;
        unknown_opts.config.write_artifacts = true;
        unknown_opts.config.output_path = Some(unknown_path.clone());
        let (_, unknown_out) = run_opts(unknown_opts, DT_60, 600);
        assert!(!unknown_out.is_valid && !unknown_out.exit_success);
        assert!(
            unknown_out
                .failure_codes
                .contains(&"present_mode_unconfirmed".to_owned()),
            "expected present_mode_unconfirmed in {:?}",
            unknown_out.failure_codes
        );
        let parsed_unknown = parse_toml(&unknown_path);
        assert_eq!(
            parsed_unknown["meta"]["present_mode"].as_str(),
            Some("AutoNoVsync")
        );
        assert_eq!(
            parsed_unknown["meta"]["present_mode_effective"].as_str(),
            Some("Unknown")
        );
        assert!(
            parsed_unknown["meta"].get("vsync_effective").is_none(),
            "unconfirmed AutoNoVsync must not fabricate vsync_effective=false"
        );
        assert_eq!(
            parsed_unknown["validity"]["is_valid"].as_bool(),
            Some(false)
        );
        assert_eq!(
            parsed_unknown["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(false)
        );

        // 2. Formal + 限帧 max_fps=90 -> 拒绝常规性能验收。
        let fps_cap_path = dir.0.join("formal_max_fps_90.toml");
        let mut fps_opts = BenchHarnessOpts::default();
        fps_opts.config.max_fps_requested = MaxFps::from_option(Some(90));
        fps_opts.config.write_artifacts = true;
        fps_opts.config.output_path = Some(fps_cap_path.clone());
        let (_, fps_out) = run_opts(fps_opts, DT_60, 600);
        assert!(!fps_out.is_valid && !fps_out.exit_success);
        assert!(
            fps_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned()),
            "expected frame_rate_capped in {:?}",
            fps_out.failure_codes
        );
        let parsed_fps = parse_toml(&fps_cap_path);
        assert_eq!(parsed_fps["meta"]["max_fps_requested"].as_str(), Some("90"));
        assert_eq!(parsed_fps["meta"]["max_fps_effective"].as_str(), Some("90"));
        assert_eq!(parsed_fps["meta"]["fps_cap_active"].as_bool(), Some(true));
        assert_eq!(
            parsed_fps["meta"]["vsync_cap_active"].as_bool(),
            Some(false)
        );
        assert_eq!(
            parsed_fps["meta"]["frame_rate_capped"].as_bool(),
            Some(true)
        );
        assert_eq!(parsed_fps["validity"]["is_valid"].as_bool(), Some(false));
        assert_eq!(
            parsed_fps["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(false)
        );

        // 3. Formal + 运行态 FramepaceSettings::Limiter::Auto（即便 requested=unlimited）-> 拒绝。
        let auto_cap_path = dir.0.join("formal_limiter_auto.toml");
        let outcome_auto = Arc::new(Mutex::new(None));
        let mut auto_opts = BenchHarnessOpts::default();
        auto_opts.config.write_artifacts = true;
        auto_opts.config.output_path = Some(auto_cap_path.clone());
        let mut app_auto = build_headless_bench_app(auto_opts, Arc::clone(&outcome_auto));
        app_auto
            .world_mut()
            .resource_mut::<FramepaceSettings>()
            .limiter = Limiter::Auto;
        run_until_done(&mut app_auto, DT_60, 600);
        let auto_out = outcome_auto.lock().unwrap().take().unwrap();
        assert!(!auto_out.is_valid && !auto_out.exit_success);
        assert!(
            auto_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );
        let parsed_auto = parse_toml(&auto_cap_path);
        assert_eq!(
            parsed_auto["meta"]["max_fps_effective"].as_str(),
            Some("auto")
        );
        assert_eq!(parsed_auto["meta"]["fps_cap_active"].as_bool(), Some(true));
        assert_eq!(
            parsed_auto["meta"]["frame_rate_capped"].as_bool(),
            Some(true)
        );

        // 4. Formal + VSync 开启（AutoVsync）-> 拒绝。
        let vsync_path = dir.0.join("formal_vsync_on.toml");
        let mut vsync_opts = BenchHarnessOpts::default();
        vsync_opts.config.vsync_requested = true;
        vsync_opts.config.write_artifacts = true;
        vsync_opts.config.output_path = Some(vsync_path.clone());
        let (_, vsync_out) = run_opts(vsync_opts, DT_60, 600);
        assert!(!vsync_out.is_valid && !vsync_out.exit_success);
        assert!(
            vsync_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );
        let parsed_vsync = parse_toml(&vsync_path);
        assert_eq!(
            parsed_vsync["meta"]["vsync_requested"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed_vsync["meta"]["present_mode"].as_str(),
            Some("AutoVsync")
        );
        assert_eq!(
            parsed_vsync["meta"]["present_mode_effective"].as_str(),
            Some("Fifo")
        );
        assert_eq!(
            parsed_vsync["meta"]["vsync_effective"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed_vsync["meta"]["vsync_cap_active"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed_vsync["meta"]["frame_rate_capped"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed_vsync["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(false)
        );

        // 5. Formal + 窗口改为 PresentMode::Fifo（即使桥接缓存原为 AutoNoVsync->Immediate）-> 拒绝。
        let outcome_fifo = Arc::new(Mutex::new(None));
        let mut app_fifo =
            build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome_fifo));
        app_fifo
            .world_mut()
            .query_filtered::<&mut Window, With<PrimaryWindow>>()
            .single_mut(app_fifo.world_mut())
            .unwrap()
            .present_mode = PresentMode::Fifo;
        run_until_done(&mut app_fifo, DT_60, 600);
        let fifo_out = outcome_fifo.lock().unwrap().take().unwrap();
        assert!(!fifo_out.is_valid && !fifo_out.exit_success);
        assert!(
            fifo_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );

        // 6. Formal + 测量中段短暂注入限帧后恢复 Off -> 帧级审计仍必须拦截。
        let outcome_mid = Arc::new(Mutex::new(None));
        let mut app_mid =
            build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome_mid));
        let (mut capped_mid, mut restored_mid) = (false, false);
        for _ in 0..600 {
            let phase = app_mid.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !capped_mid {
                app_mid
                    .world_mut()
                    .resource_mut::<FramepaceSettings>()
                    .limiter = Limiter::from_framerate(60.0);
                capped_mid = true;
            } else if capped_mid && !restored_mid {
                app_mid
                    .world_mut()
                    .resource_mut::<FramepaceSettings>()
                    .limiter = Limiter::Off;
                restored_mid = true;
            }
            step_dt(&mut app_mid, DT_60);
        }
        assert!(capped_mid && restored_mid);
        let mid_out = outcome_mid.lock().unwrap().take().unwrap();
        assert!(!mid_out.is_valid && !mid_out.exit_success);
        assert!(
            mid_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );

        // 7. Quick 模式统一遵循唯一不限帧基线：遇到运行态 Fifo 回退或限帧同样拒绝（无双标）。
        let quick_cap_path = dir.0.join("quick_fifo_fallback.toml");
        let mut quick_opts = BenchHarnessOpts {
            resolved_present_mode: Some(ResolvedPresentMode::Fifo),
            ..Default::default()
        };
        quick_opts.config.profile = BenchProfile::Quick;
        quick_opts.config.min_formal_samples = 0;
        quick_opts.config.write_artifacts = true;
        quick_opts.config.output_path = Some(quick_cap_path.clone());
        let (_, quick_out) = run_opts(quick_opts, DT_60, 600);
        assert!(!quick_out.exit_success && !quick_out.is_valid);
        assert!(
            quick_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );
        let parsed_quick = parse_toml(&quick_cap_path);
        assert_eq!(parsed_quick["validity"]["is_valid"].as_bool(), Some(false));
        assert_eq!(
            parsed_quick["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(false)
        );
        assert_eq!(
            parsed_quick["meta"]["present_mode_effective"].as_str(),
            Some("Fifo")
        );
        assert_eq!(
            parsed_quick["meta"]["frame_rate_capped"].as_bool(),
            Some(true)
        );

        // 8. 核对 RenderApp 桥接按 (window_entity, physical_size, requested_mode) 失效旧缓存，
        //    并在 surface 重配置时强制重探测（不残留旧的 Immediate）。
        let mut world = World::new();
        let win_a = world.spawn_empty().id();
        let win_b = world.spawn_empty().id();
        let key_1280 = SurfacePresentModeKey {
            window_entity: win_a,
            physical_width: 1280,
            physical_height: 720,
            requested_mode: PresentMode::AutoNoVsync,
        };
        let key_1920 = SurfacePresentModeKey {
            window_entity: win_a,
            physical_width: 1920,
            physical_height: 1080,
            requested_mode: PresentMode::AutoNoVsync,
        };
        let key_other_entity = SurfacePresentModeKey {
            window_entity: win_b,
            physical_width: 1280,
            physical_height: 720,
            requested_mode: PresentMode::AutoNoVsync,
        };
        let key_fifo = SurfacePresentModeKey {
            requested_mode: PresentMode::Fifo,
            ..key_1280
        };
        let bridge = SharedGpuAdapterDetails::default();
        assert_eq!(
            bridge.resolved_present_mode_for(Some(key_1280)),
            ResolvedPresentMode::Unknown
        );
        let mut probe_calls = 0_usize;
        assert_eq!(
            bridge.refresh_present_mode(key_1280, false, || {
                probe_calls += 1;
                ResolvedPresentMode::Immediate
            }),
            ResolvedPresentMode::Immediate
        );
        assert_eq!(probe_calls, 1);
        // 相同配置键且无重配置时走缓存快路径，不重复探测。
        assert_eq!(
            bridge.refresh_present_mode(key_1280, false, || {
                probe_calls += 1;
                ResolvedPresentMode::Fifo
            }),
            ResolvedPresentMode::Immediate
        );
        assert_eq!(probe_calls, 1);
        // 尺寸变化、窗口实体替换或请求模式变化时立即返回 Unknown，绝不复用旧 Immediate。
        assert_eq!(
            bridge.resolved_present_mode_for(Some(key_1920)),
            ResolvedPresentMode::Unknown
        );
        assert_eq!(
            bridge.resolved_present_mode_for(Some(key_other_entity)),
            ResolvedPresentMode::Unknown
        );
        assert_eq!(
            bridge.resolved_present_mode_for(Some(key_fifo)),
            ResolvedPresentMode::Unknown
        );
        // 同键同尺寸但 surface 触发重配置（例如 surface 重建）时必须绕过缓存重新探测。
        assert_eq!(
            bridge.refresh_present_mode(key_1280, true, || {
                probe_calls += 1;
                ResolvedPresentMode::Fifo
            }),
            ResolvedPresentMode::Fifo
        );
        assert_eq!(probe_calls, 2);
        assert_eq!(
            bridge.resolved_present_mode_for(Some(key_1280)),
            ResolvedPresentMode::Fifo
        );
    }

    #[test]
    fn surface_reconfiguration_invalidates_cached_present_mode_and_catches_fifo_fallback() {
        let dir = TempBenchDir::new("surface_reconfig_fifo");
        let report_path = dir.0.join("reconfig_fifo.toml");

        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            window_res: Some((1280, 720)),
            resolved_present_mode: Some(ResolvedPresentMode::Immediate),
            ..Default::default()
        };
        // 预热阶段窗口将重配置至 1920x1080（期望分辨率亦为 1920x1080），排除分辨率偏差干扰，
        // 专门验证同一 AutoNoVsync 在重配置后从 Immediate 回退至 Fifo 被 BenchValidity 捕获。
        opts.config.expected_resolution = Some((1920, 1080));
        opts.config.warmup_frames = 5;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut reconfigured = false;
        for _ in 0..800 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::StableWarmup && !reconfigured {
                let (win_entity, new_key) = {
                    let mut q = app
                        .world_mut()
                        .query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>();
                    let (entity, mut win) = q.single_mut(app.world_mut()).unwrap();
                    assert_eq!(win.present_mode, PresentMode::AutoNoVsync);
                    win.resolution =
                        WindowResolution::new(1920, 1080).with_scale_factor_override(1.0);
                    (entity, SurfacePresentModeKey::from_window(entity, &win))
                };
                assert_eq!(new_key.window_entity, win_entity);
                assert_eq!(
                    (new_key.physical_width, new_key.physical_height),
                    (1920, 1080)
                );
                assert_eq!(new_key.requested_mode, PresentMode::AutoNoVsync);

                // 尺寸变化后、尚未重探测前，旧的 Immediate 缓存必须立刻失效为 Unknown。
                let bridge = app.world().resource::<SharedGpuAdapterDetails>().clone();
                assert_eq!(
                    bridge.resolved_present_mode_for(Some(new_key)),
                    ResolvedPresentMode::Unknown
                );
                // 模拟 RenderApp 重配置后同一 AutoNoVsync 请求回退至 Fifo。
                let resolved =
                    bridge.refresh_present_mode(new_key, true, || ResolvedPresentMode::Fifo);
                assert_eq!(resolved, ResolvedPresentMode::Fifo);
                reconfigured = true;
            }
            step_dt(&mut app, DT_60);
        }
        assert!(reconfigured);

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(!out.is_valid && !out.exit_success);
        assert!(
            out.failure_codes.contains(&"frame_rate_capped".to_owned()),
            "expected frame_rate_capped after AutoNoVsync->Fifo reconfig fallback, got {:?}",
            out.failure_codes
        );
        assert!(
            !out.failure_codes
                .contains(&"resolution_mismatch".to_owned()),
            "warmup resize to expected 1920x1080 should not trigger resolution_mismatch: {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["meta"]["present_mode"].as_str(), Some("AutoNoVsync"));
        assert_eq!(
            parsed["meta"]["present_mode_effective"].as_str(),
            Some("Fifo")
        );
        assert_eq!(parsed["meta"]["vsync_effective"].as_bool(), Some(true));
        assert_eq!(parsed["meta"]["vsync_cap_active"].as_bool(), Some(true));
        assert_eq!(parsed["meta"]["frame_rate_capped"].as_bool(), Some(true));
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(false));
        assert_eq!(
            parsed["validity"]["formal_acceptance_eligible"].as_bool(),
            Some(false)
        );
    }
}
