use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::num::NonZeroU8;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

use voxel::{BlockId, ChunkCoord, LocalPos, NaturalId};
use world::serde::Serialize;
use world::{
    BLOCK_AIR, CHARACTER_EYE_HEIGHT, CharacterState, ContentRegistry, LOD_LEVEL_COUNT, LodCoord,
    MAX_LOD_LEVEL, StreamerConfig, TerrainConfig, TerrainGenerator, TerrainPalette,
    VOXEL_SIZE_METERS, WorldEvent, WorldMeta, WorldStorage, WorldStreamer, toml,
};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::diagnostics::{BenchActivity, DiagnosticStep, FrameDiagnostics, MainCpuFrameTimer};
#[cfg(any(feature = "gpu-timing", test))]
use crate::diagnostics::{GpuPassBatch, collect_fresh_gpu_pass_batch, latest_gpu_batch_time};
use crate::light_volume::LightVolumeState;
use crate::material::{SharedTerrainMaterial, TerrainGlobals};
use crate::pbr_atlas::PbrAtlasStats;
use crate::persist::{PersistExpectation, create_world_storage, save_and_shutdown_streamer};
use crate::player::{ColliderHoldState, MoveMode, PlayerState};
use crate::settings::{AntiAliasing, MaxFps, RenderScale, scaled_3d_size};
use crate::world_sync::{
    RenderSnapshot, SharedRenderTelemetry, SpatialDemandSnapshot, SpatialProbeStatus, StreamerHost,
    SyncQueueSnapshot, TerrainChunk, WorldSyncState,
};

pub(crate) const BENCH_SCHEMA_VERSION: u32 = 3;
pub(crate) const QUALITY_STANDARD_SINGLE_STRICT: &str = "single_strict";
pub(crate) const IN_PROCESS_COLD_LOAD_SCOPE: &str =
    "engine_meshing_only_not_cold_driver_shader_compile";
pub(crate) const IN_PROCESS_COLD_LOAD_NOTE: &str = "In-process stage resets measure engine terrain generation, meshing, and GPU upload cold-load while reusing the active Vulkan context and compiled shader pipelines; not cold Vulkan driver shader compilation.";
pub(crate) const IN_PROCESS_PERSIST_REOPEN_SCOPE: &str =
    "os_page_cache_warm_reopen_not_cold_boot_disk_io";
pub(crate) const IN_PROCESS_PERSIST_REOPEN_NOTE: &str = "In-process persist reopen hits OS page cache; measures persistence integrity, flush/close, and warm-cache read latency, not cold-boot disk IO.";
const ACK_ENDPOINT_DESCRIPTION: &str = "RenderSystems::PostCleanup (global extract seq; uncoupled from mesh version / swapchain present)";

pub(crate) const WARMUP_DEFAULT_SECS: f64 = 3.0;
const WARMUP_DEFAULT_MIN_FRAMES: usize = 30;
pub(crate) const STEADY_DEFAULT_SECS: f64 = 10.0;
const MIN_STEADY_SAMPLES: usize = 60;
const MIN_MOVING_SAMPLES: usize = 100;
const MAX_MOVING_LAPS: usize = 4;
const MOVING_TARGET_DISTANCE_L0_M: f32 = 64.0;
const MOVING_TARGET_DISTANCE_LOD_M: f32 = 128.0;
pub(crate) const TURNAROUND_LEG_DISTANCE_M: f32 = 384.0;
pub(crate) const EXPLORE_TARGET_DISTANCE_M: f32 = 1500.0;
pub(crate) const EXPLORE_SEGMENT_DISTANCE_M: f32 = 300.0;
pub(crate) const EXPLORE_SEGMENT_COUNT: usize = 5;
pub(crate) const ROOT_JITTER_SPAN_M: f32 = 0.20;
pub(crate) const ROOT_JITTER_HALF_SPAN_M: f32 = 0.10;
pub(crate) const ROOT_JITTER_CROSSINGS: usize = 16;
pub(crate) const ROOT_JITTER_TARGET_DISTANCE_M: f32 =
    ROOT_JITTER_SPAN_M * ROOT_JITTER_CROSSINGS as f32;
const OVER_BUDGET_THRESHOLD_MS: f64 = 16.666_7;
const SEVERE_FRAME_THRESHOLD_MS: f64 = 50.0;
const DEST_RENDER_ACK_TIMEOUT_SECS: f64 = 5.0;
const EDIT_BENCH_INTERVAL_FRAMES: usize = 10;
const EDIT_BENCH_SCULPT_RADIUS_M: f32 = 1.5;
const EDIT_BENCH_SETTLE_FRAMES: usize = 6;
const PERSIST_EDIT_INTERVAL_FRAMES: usize = 6;
const PERSIST_SCULPT_RADIUS_M: f32 = 1.5;
const PERSIST_SETTLE_FRAMES: usize = 6;
const EDIT_EXPECTED_BLOCK_OPS: usize = 12;
const EDIT_EXPECTED_SCULPT_OPS: usize = 6;

/// 基准单进程管线中的标准执行阶段。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum BenchStage {
    Warmup,
    Steady,
    Straight,
    Turnaround,
    RootJitter,
    Explore,
    Edit,
    Persist,
}

impl BenchStage {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Steady => "steady",
            Self::Straight => "straight",
            Self::Turnaround => "turnaround",
            Self::RootJitter => "root_jitter",
            Self::Explore => "explore",
            Self::Edit => "edit",
            Self::Persist => "persist",
        }
    }

    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "warmup" => Ok(Self::Warmup),
            "steady" => Ok(Self::Steady),
            "straight" | "ground_steady_straight_flight" => Ok(Self::Straight),
            "turnaround" | "turnaround_384m" => Ok(Self::Turnaround),
            "root_jitter" | "root-jitter" | "root_cell_jitter" => Ok(Self::RootJitter),
            "explore" => Ok(Self::Explore),
            "edit" => Ok(Self::Edit),
            "persist" => Ok(Self::Persist),
            other => Err(format!(
                "--bench-stages 包含未知阶段 '{other}'（可选: warmup, steady, straight, turnaround, root_jitter, explore, edit, persist）"
            )),
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_speed_mps(self, lod_max: u8) -> f32 {
        match self {
            Self::Straight => {
                if lod_max > 0 {
                    48.0
                } else {
                    24.0
                }
            }
            Self::Turnaround | Self::Explore => 48.0,
            Self::RootJitter => 1.0,
            Self::Warmup | Self::Steady | Self::Edit | Self::Persist => 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_start_pos(self) -> [f32; 3] {
        match self {
            Self::RootJitter => [
                CameraState::DEFAULT_SPAWN_POS[0],
                CameraState::DEFAULT_SPAWN_POS[1],
                ROOT_JITTER_HALF_SPAN_M,
            ],
            Self::Warmup
            | Self::Steady
            | Self::Straight
            | Self::Turnaround
            | Self::Explore
            | Self::Edit
            | Self::Persist => CameraState::DEFAULT_SPAWN_POS,
        }
    }

    #[inline]
    #[must_use]
    const fn default_timeout_budget_secs(self) -> f64 {
        match self {
            Self::Warmup | Self::Steady | Self::Edit => 45.0,
            Self::Straight | Self::RootJitter | Self::Persist => 60.0,
            Self::Turnaround => 90.0,
            Self::Explore => 150.0,
        }
    }

    #[inline]
    #[must_use]
    const fn is_measured(self) -> bool {
        !matches!(self, Self::Warmup)
    }

    #[cfg(any(feature = "gpu-timing", test))]
    #[inline]
    const fn gpu_tag_id(self) -> u32 {
        match self {
            Self::Warmup => 1,
            Self::Steady => 2,
            Self::Straight => 3,
            Self::Turnaround => 4,
            Self::RootJitter => 5,
            Self::Explore => 6,
            Self::Edit => 7,
            Self::Persist => 8,
        }
    }
}

/// 命名基准套件（通过缩减覆盖阶段范围而非降低单阶段质量实现日常快速反馈）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum BenchSuite {
    #[default]
    Render,
    Streaming,
    Edit,
    Persist,
    Full,
}

impl BenchSuite {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Render => "render",
            Self::Streaming => "streaming",
            Self::Edit => "edit",
            Self::Persist => "persist",
            Self::Full => "full",
        }
    }

    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "render" => Ok(Self::Render),
            "streaming" => Ok(Self::Streaming),
            "edit" => Ok(Self::Edit),
            "persist" => Ok(Self::Persist),
            "full" => Ok(Self::Full),
            other => Err(format!(
                "--bench-suite 参数 '{other}' 无效（可选: render, streaming, edit, persist, full）"
            )),
        }
    }

    #[inline]
    #[must_use]
    pub const fn stages(self) -> &'static [BenchStage] {
        match self {
            Self::Render => &[BenchStage::Warmup, BenchStage::Steady],
            Self::Streaming => &[
                BenchStage::Warmup,
                BenchStage::Straight,
                BenchStage::Turnaround,
                BenchStage::RootJitter,
                BenchStage::Explore,
            ],
            Self::Edit => &[BenchStage::Warmup, BenchStage::Edit],
            Self::Persist => &[BenchStage::Warmup, BenchStage::Persist],
            Self::Full => &[
                BenchStage::Warmup,
                BenchStage::Steady,
                BenchStage::Straight,
                BenchStage::Turnaround,
                BenchStage::RootJitter,
                BenchStage::Explore,
                BenchStage::Edit,
                BenchStage::Persist,
            ],
        }
    }
}

/// 解析 `--bench-stages <s1,s2,...>` 有序阶段列表：拒绝空项、未知阶段、重复阶段、仅 `warmup` 及非首位的 `warmup`。
pub fn parse_bench_stages_cli(raw: &str) -> Result<Vec<BenchStage>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--bench-stages 不能为空".to_owned());
    }
    let mut stages = Vec::new();
    let mut seen = HashSet::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err(format!("--bench-stages '{raw}' 包含空阶段项"));
        }
        let stage = BenchStage::parse_cli(token)?;
        if !seen.insert(stage) {
            return Err(format!(
                "--bench-stages 不允许重复指定同一阶段 '{}'",
                stage.as_str()
            ));
        }
        if stage == BenchStage::Warmup && !stages.is_empty() {
            return Err("--bench-stages 中 warmup 阶段只能位于列表首位".to_owned());
        }
        stages.push(stage);
    }
    if !stages.iter().copied().any(BenchStage::is_measured) {
        return Err("--bench-stages 至少必须包含一个正式测量阶段（禁止仅运行 warmup）".to_owned());
    }
    Ok(stages)
}

#[inline]
#[must_use]
pub fn default_timeout_for_stages(stages: &[BenchStage]) -> f64 {
    default_timeout_for_stages_with_durations(stages, WARMUP_DEFAULT_SECS, STEADY_DEFAULT_SECS)
}

#[inline]
#[must_use]
pub fn default_timeout_for_stages_with_durations(
    stages: &[BenchStage],
    warmup_secs: f64,
    steady_secs: f64,
) -> f64 {
    let extra_warmup = if stages.contains(&BenchStage::Warmup) {
        (warmup_secs - WARMUP_DEFAULT_SECS).max(0.0)
    } else {
        0.0
    };
    let extra_steady = if stages.contains(&BenchStage::Steady) {
        (steady_secs - STEADY_DEFAULT_SECS).max(0.0)
    } else {
        0.0
    };
    (stages
        .iter()
        .map(|s| s.default_timeout_budget_secs())
        .sum::<f64>()
        + extra_warmup
        + extra_steady)
        .max(60.0)
}

/// 判断相邻两阶段之间是否必须执行进程内世界与缓存彻底重置。
/// 仅 `warmup -> steady` 且世界未被修改时复用刚就绪的冷加载世界；其余所有跨阶段切换一律强制重置，避免状态与缓存泄漏。
#[inline]
#[must_use]
const fn stage_requires_world_reset(
    prev_stage: BenchStage,
    next_stage: BenchStage,
    world_dirty: bool,
) -> bool {
    if matches!(next_stage, BenchStage::Persist) {
        return true;
    }
    !(matches!(prev_stage, BenchStage::Warmup)
        && matches!(next_stage, BenchStage::Steady)
        && !world_dirty)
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
    pub suite_label: String,
    pub stages: Vec<BenchStage>,
    pub pipelined_rendering: bool,
    pub speed_override_mps: Option<f32>,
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
    pub start_pos_override: Option<[f32; 3]>,
    pub start_yaw: f32,
    pub start_pitch: f32,
    pub warmup_secs: f64,
    pub warmup_min_frames: usize,
    pub min_warmup_secs_floor: f64,
    pub steady_secs: f64,
    pub min_steady_secs_floor: f64,
    pub min_steady_samples: usize,
    pub timeout_secs: f64,
    pub min_moving_samples: usize,
    pub edit_interval_frames: usize,
    pub output_path: Option<PathBuf>,
    pub write_artifacts: bool,
    pub runner_identity: RunnerIdentity,
}

impl BenchConfig {
    #[cfg(test)]
    #[must_use]
    pub fn for_suite(suite: BenchSuite, lod_max: u8, speed_override_mps: Option<f32>) -> Self {
        Self::for_stages(
            suite.as_str().to_owned(),
            suite.stages().to_vec(),
            lod_max,
            speed_override_mps,
        )
    }

    #[must_use]
    pub fn for_stages(
        suite_label: String,
        stages: Vec<BenchStage>,
        lod_max: u8,
        speed_override_mps: Option<f32>,
    ) -> Self {
        let timeout_secs = default_timeout_for_stages(&stages);
        Self {
            suite_label,
            stages,
            pipelined_rendering: true,
            speed_override_mps,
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
            start_pos_override: None,
            start_yaw: CameraState::DEFAULT_YAW,
            start_pitch: CameraState::DEFAULT_PITCH,
            warmup_secs: WARMUP_DEFAULT_SECS,
            warmup_min_frames: WARMUP_DEFAULT_MIN_FRAMES,
            min_warmup_secs_floor: WARMUP_DEFAULT_SECS,
            steady_secs: STEADY_DEFAULT_SECS,
            min_steady_secs_floor: STEADY_DEFAULT_SECS,
            min_steady_samples: MIN_STEADY_SAMPLES,
            timeout_secs,
            min_moving_samples: MIN_MOVING_SAMPLES,
            edit_interval_frames: EDIT_BENCH_INTERVAL_FRAMES,
            output_path: None,
            write_artifacts: true,
            runner_identity: RunnerIdentity::from_process_env(),
        }
    }

    #[inline]
    #[must_use]
    pub fn speed_for_stage(&self, stage: BenchStage) -> f32 {
        self.speed_override_mps
            .unwrap_or_else(|| stage.default_speed_mps(self.view_config.lod_max))
    }

    #[inline]
    #[must_use]
    pub fn start_pos_for_stage(&self, stage: BenchStage) -> [f32; 3] {
        self.start_pos_override
            .unwrap_or_else(|| stage.default_start_pos())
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
            .unwrap_or_else(|| default_bench_report_path_in(default_dir, &self.suite_label))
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
    const fn as_str(self) -> &'static str {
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
    const fn gpu_tag_id(self) -> u32 {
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
pub(crate) struct LatencySummary {
    pub(crate) samples: usize,
    pub(crate) mean_ms: f64,
    pub(crate) p50_ms: f64,
    pub(crate) p95_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) max_ms: f64,
}

impl LatencySummary {
    fn from_samples(samples: &[f64]) -> Option<Self> {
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
    fn from_samples(samples: &[EditBenchSample]) -> Self {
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

#[derive(Debug, Clone)]
pub(crate) struct RawFrameSample {
    pub(crate) stage: BenchStage,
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
    pub(crate) main_batches: Option<usize>,
    pub(crate) shadow_batches: Option<usize>,
}

#[cfg(any(feature = "gpu-timing", test))]
const MAX_GPU_PASS_SAMPLES_PER_PHASE: usize = 4096;

/// 编码基准源阶段、子阶段与圈次标签，随同批 GPU 时间戳回读以防止跨阶段或跨圈串台；
/// 0 保留给非测量态（冷载/跨阶段重置/终点回签等待/换圈复位/结束）。
#[cfg(any(feature = "gpu-timing", test))]
#[inline]
const fn encode_bench_gpu_phase_tag(stage: BenchStage, phase: SamplePhase, lap: usize) -> u32 {
    let lap_u32 = lap as u32;
    (lap_u32 << 8) | (phase.gpu_tag_id() << 4) | stage.gpu_tag_id()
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

#[inline]
fn render_snapshot_matches(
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
fn render_snapshot_matches_exact_frame(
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
struct PhaseAccum {
    sample_count: usize,
    start_ns: Option<u64>,
    end_ns: Option<u64>,
    start_seq: Option<u64>,
    end_seq: Option<u64>,
    min_render_frame_seq: u64,
    expected_world_epoch: u64,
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

struct PhaseFinalizeCtx<'a> {
    raw_samples: &'a [RawFrameSample],
    diag: Option<&'a FrameDiagnostics>,
    gpu_timing_enabled: bool,
    timestamp_query_supported: Option<bool>,
}

impl PhaseAccum {
    fn begin_window(&mut self, min_render_frame_seq: u64, now_ns: u64, sync: &WorldSyncState) {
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

    fn record_render_stats(&mut self, render: &RenderSnapshot, has_render_app: bool) {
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

    fn finalize_stage_phase(
        &self,
        stage: BenchStage,
        phase: SamplePhase,
        route: Option<MovingRouteMetrics>,
        ctx: &PhaseFinalizeCtx<'_>,
    ) -> PhaseMetrics {
        self.finalize_matching(|s| s.stage == stage && s.phase == phase, route, ctx)
    }

    fn finalize_matching(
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
struct ExploreSegmentTracker {
    segment_distance_m: f32,
    segments: Vec<ExploreSegmentAccum>,
}

impl ExploreSegmentTracker {
    fn new(target_distance_m: f32, segment_distance_m: f32) -> Self {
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
    fn record_frame(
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

    fn finalize(&self) -> (Vec<ExploreSegmentMetrics>, ExploreDecaySummary) {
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

struct PendingEditAck {
    seq: u64,
    frame_begin_ns: u64,
    submitted_ns: u64,
    cpu_edit_ms: f64,
    gpu_pack_swap_cpu_ms: f64,
    is_block: bool,
}

#[derive(Default)]
struct EditExecState {
    stage_start_ns: u64,
    settle_left: usize,
    cooldown_left: usize,
    block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    sculpt_ops: Vec<([f32; 3], i16, NaturalId)>,
    sculpt_idx: usize,
    pending: Option<PendingEditAck>,
    block_samples: Vec<EditBenchSample>,
    sculpt_samples: Vec<EditBenchSample>,
    block_main_batches: usize,
    block_shadow_batches: usize,
    main_batches_max: usize,
    shadow_batches_max: usize,
    error: Option<String>,
}

struct BenchPersistDir {
    path: PathBuf,
    cleaned: bool,
}

impl BenchPersistDir {
    fn prepare() -> Result<Self, String> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_bench_persist_{}_{}_{nanos}",
            std::process::id(),
            id
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|e| {
                format!(
                    "Failed to remove stale bench persist directory '{}': {e}",
                    dir.display()
                )
            })?;
        }
        fs::create_dir_all(&dir).map_err(|e| {
            format!(
                "Failed to create isolated bench persist directory '{}': {e}",
                dir.display()
            )
        })?;
        Ok(Self {
            path: dir,
            cleaned: false,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn cleanup(mut self) -> Result<(), String> {
        self.cleaned = true;
        match fs::remove_dir_all(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!(
                "Failed to clean up isolated bench persist directory '{}': {e}",
                self.path.display()
            )),
        }
    }
}

impl Drop for BenchPersistDir {
    fn drop(&mut self) {
        if !self.cleaned {
            match fs::remove_dir_all(&self.path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    eprintln!(
                        "[Verdantor] Warning: failed to remove isolated bench persist directory '{}': {e}",
                        self.path.display()
                    );
                }
            }
        }
    }
}

#[derive(Default)]
struct PersistExecState {
    temp_dir: Option<BenchPersistDir>,
    stage_start_ns: u64,
    settle_left: usize,
    cooldown_left: usize,
    block_ops: Vec<([i64; 3], BlockId)>,
    block_idx: usize,
    brick_ray_probes: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    sculpt_center: [f32; 3],
    sculpt_ray_origin: [f32; 3],
    sculpt_before_dist: f32,
    final_blocks: HashMap<[i64; 3], BlockId>,
    target_chunks: HashSet<ChunkCoord>,
    mesh_dims: HashMap<ChunkCoord, (usize, usize)>,
    pending: Option<PendingEditAck>,
    block_samples: Vec<EditBenchSample>,
    sculpt_samples: Vec<EditBenchSample>,
    main_batches_max: usize,
    shadow_batches_max: usize,
    error: Option<String>,
}

#[derive(Resource)]
struct BenchRunner {
    config: BenchConfig,
    content: Arc<ContentRegistry>,
    stage_index: usize,
    stages_completed: Vec<BenchStage>,
    phase: BenchPhase,
    started_ns: u64,
    frame_begin_ns: u64,
    stage_cold_start_ns: u64,
    stage_cold_ticks: usize,
    stage_world_reset: bool,
    stage_cold_load_kind: &'static str,
    needs_initial_persist_init: bool,
    world_dirty: bool,
    world_resets_performed: usize,
    phase_last_sample_ns: Option<u64>,
    tick_seq: u64,
    current_frame_seq: u64,
    stage_min_render_frame_seq: u64,
    current_diag_seq: u64,
    diag_seq_source: &'static str,
    settled_ticks: usize,
    warmup_closed_this_frame: bool,
    steady_closed_this_frame: bool,
    moving_closed_this_frame: bool,
    outbound_closed_this_frame: bool,
    return_closed_this_frame: bool,
    catch_up_closed_this_frame: bool,
    stage_ready_to_advance: bool,
    stage_failed_this_frame: bool,
    dest_target_render_seq: u64,
    dest_wait_started_ns: Option<u64>,
    dest_acked_opaque_batches: Option<usize>,
    render_ack_timeout_detail: Option<String>,
    dest_settled_moves: usize,
    current_stage_cold_load: Option<ColdLoadReport>,
    warmup_accum: PhaseAccum,
    steady_accum: PhaseAccum,
    moving_accum: PhaseAccum,
    outbound_accum: PhaseAccum,
    return_accum: PhaseAccum,
    catch_up_accum: PhaseAccum,
    mv: MovingTracker,
    outbound_mv: MovingTracker,
    return_mv: MovingTracker,
    explore_tracker: ExploreSegmentTracker,
    probe: DeliveryProbeTracker,
    edit_exec: EditExecState,
    persist_exec: PersistExecState,
    stages_report: StagesReport,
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
    #[cfg(test)]
    test_fail_persist_dir: bool,
}

impl BenchRunner {
    fn new(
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
            #[cfg(test)]
            test_fail_persist_dir: false,
        }
    }

    #[inline]
    fn current_stage(&self) -> Option<BenchStage> {
        self.config.stages.get(self.stage_index).copied()
    }

    fn reset_per_stage_trackers(&mut self) {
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
    fn collect_gpu_pass_for_phase(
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

    fn advance_clock_after_blocking(&mut self, blocking_elapsed_ns: u64) {
        #[cfg(test)]
        if let Some(ns) = self.test_clock_ns.as_mut() {
            *ns = ns.saturating_add(blocking_elapsed_ns);
        }
        #[cfg(not(test))]
        let _ = blocking_elapsed_ns;
    }

    fn reset_camera_for_stage(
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

    fn push_sample(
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
        let exact_render_match = render_snapshot_matches_exact_frame(
            ctx.render,
            ctx.has_render_app,
            frame_seq,
            ctx.sync.world_epoch(),
        );
        self.raw_samples.push(RawFrameSample {
            stage,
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
            main_batches: exact_render_match.then_some(ctx.render.main_opaque_batches),
            shadow_batches: exact_render_match.then_some(ctx.render.shadow_batches),
        });
    }

    fn begin_catch_up(&mut self, now_ns: u64, anchor_pos_m: [f32; 3], sync: &WorldSyncState) {
        self.probe.catch_up_anchor_pos_m = Some(anchor_pos_m);
        self.probe.catch_up_start_ns = Some(now_ns);
        self.probe.coverage_recovery_ms = None;
        self.probe.global_settle_ms = None;
        self.probe.catch_up_settled_ticks = 0;
        let min_seq = self.current_frame_seq.saturating_add(1);
        self.catch_up_accum.begin_window(min_seq, now_ns, sync);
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
    has_render_app: bool,
}

pub struct BenchPlugin {
    pub config: BenchConfig,
    pub content: Arc<ContentRegistry>,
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
        app.init_resource::<Assets<Mesh>>();
        if let Some(mut diag) = app.world_mut().get_resource_mut::<FrameDiagnostics>() {
            diag.set_bench_activity(BenchActivity::ColdLoad);
        }
        app.insert_resource(adapter_shared)
            .insert_resource(BenchRunner::new(
                cfg,
                Arc::clone(&self.content),
                Arc::clone(&self.outcome),
            ))
            .add_systems(Startup, sync_bench_initial_world_offset)
            .add_systems(First, mark_bench_frame_begin)
            .add_systems(
                Update,
                (
                    step_benchmark_move.in_set(ClientStep::Move),
                    step_benchmark_edit.in_set(ClientStep::Edit),
                ),
            )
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

fn sync_bench_initial_world_offset(
    cam_state: Res<CameraState>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    if cam_state.anchor == ChunkCoord::default() {
        return;
    }
    if let Some(globals) = terrain_globals.as_deref_mut() {
        globals.set_world_offset(cam_state.anchor);
    }
}

fn mark_bench_frame_begin(mut runner: ResMut<BenchRunner>, telemetry: Res<SharedRenderTelemetry>) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }
    runner.frame_begin_ns = runner.current_monotonic_ns(&telemetry);
}

type CameraMetaQuery<'w, 's> = Single<
    'w,
    's,
    (
        &'static mut Transform,
        Option<&'static Projection>,
        Has<DepthPrepass>,
        Has<OcclusionCulling>,
        Option<&'static Msaa>,
    ),
    With<FlyCamera>,
>;

#[derive(SystemParam)]
struct BenchWorldEnv<'w, 's> {
    commands: Commands<'w, 's>,
    meshes: ResMut<'w, Assets<Mesh>>,
    sync: ResMut<'w, WorldSyncState>,
    streamer_host: Option<NonSendMut<'w, StreamerHost>>,
    cam_state: ResMut<'w, CameraState>,
    player: Option<ResMut<'w, PlayerState>>,
    light_volume: Option<ResMut<'w, LightVolumeState>>,
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    terrain_entities: Query<'w, 's, Entity, With<TerrainChunk>>,
}

#[derive(SystemParam)]
struct BenchAuditEnv<'w, 's> {
    telemetry: Res<'w, SharedRenderTelemetry>,
    adapter_details: Res<'w, SharedGpuAdapterDetails>,
    view_config: Res<'w, ViewConfig>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    framepace: Option<Res<'w, FramepaceSettings>>,
    diag: Option<ResMut<'w, FrameDiagnostics>>,
    camera: CameraMetaQuery<'w, 's>,
    windows: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
}

/// 在 `ClientStep::Move` 按统一单调时钟边界采集并结算 warmup/steady/移动路由帧耗、位移、队列计数与相机步进。
#[expect(
    clippy::too_many_arguments,
    reason = "统一在 ClientStep::Move 边界对齐帧耗采样、轨迹锚定、位移推进与跨段计数结算"
)]
fn step_benchmark_move(
    mut runner: ResMut<BenchRunner>,
    sync: Res<WorldSyncState>,
    streamer_host: Option<NonSend<StreamerHost>>,
    telemetry: Res<SharedRenderTelemetry>,
    adapter_details: Res<SharedGpuAdapterDetails>,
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
        runner.stage_cold_start_ns = now_ns;
    }
    runner.tick_seq += 1;

    let frame_seq = main_timer
        .as_deref()
        .map_or(runner.tick_seq, MainCpuFrameTimer::current_seq);
    runner.current_frame_seq = frame_seq;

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

    let Some(stage) = runner.current_stage() else {
        return;
    };
    let has_render_app = adapter_details.has_render_app();
    let render = telemetry.0.snapshot();
    let focused = windows.single().ok().map(|w| w.focused);
    let streamer_ref = streamer_host.as_deref().and_then(|h| h.streamer.as_ref());

    match runner.phase {
        BenchPhase::WarmupAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.warmup_accum.begin_window(frame_seq, now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.phase = BenchPhase::WarmupMeasure;
        }
        BenchPhase::WarmupMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Warmup, diag_store.as_deref());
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
                has_render_app,
            };
            runner.push_sample(stage, SamplePhase::Warmup, 0, 0.0, &ctx);
            let warmup_elapsed_ms = runner
                .warmup_accum
                .start_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
            if warmup_elapsed_ms >= runner.config.warmup_secs * 1000.0
                && runner.warmup_accum.sample_count >= runner.config.warmup_min_frames.max(1)
            {
                runner.warmup_accum.close_window(now_ns, diag_seq, &sync);
                runner.warmup_closed_this_frame = true;
                runner.stage_ready_to_advance = true;
            }
        }
        BenchPhase::StableAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.steady_accum.begin_window(frame_seq, now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.phase = BenchPhase::StableMeasure;
        }
        BenchPhase::StableMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Steady, diag_store.as_deref());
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
                has_render_app,
            };
            runner.push_sample(stage, SamplePhase::Steady, 0, 0.0, &ctx);
            let steady_elapsed_ms = runner
                .steady_accum
                .start_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
            if steady_elapsed_ms >= runner.config.steady_secs * 1000.0
                && runner.steady_accum.sample_count > 0
            {
                runner.steady_accum.close_window(now_ns, diag_seq, &sync);
                runner.steady_closed_this_frame = true;
                runner.stage_ready_to_advance = true;
            }
        }
        BenchPhase::MovingAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.mv.start_pose = Some(cam_state.world_meters(camera.translation));
            runner.moving_accum.begin_window(frame_seq, now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.mv.current_lap = runner.mv.laps_completed + 1;
            runner.mv.lap_distance_m = 0.0;
            runner.dest_wait_started_ns = None;
            runner.probe.move_start_lru_restores = sync.gpu_lru_restores_total;
            match stage {
                BenchStage::Straight => {
                    runner.phase = BenchPhase::MovingMeasure;
                }
                BenchStage::Explore => {
                    runner.explore_tracker = ExploreSegmentTracker::new(
                        EXPLORE_TARGET_DISTANCE_M,
                        EXPLORE_SEGMENT_DISTANCE_M,
                    );
                    runner.phase = BenchPhase::MovingMeasure;
                }
                BenchStage::Turnaround => {
                    runner.outbound_accum.begin_window(frame_seq, now_ns, &sync);
                    runner.outbound_mv = MovingTracker {
                        current_lap: 1,
                        start_pose: runner.mv.start_pose,
                        ..MovingTracker::default()
                    };
                    runner.return_mv = MovingTracker::default();
                    runner.phase = BenchPhase::OutboundMeasure;
                }
                BenchStage::RootJitter => {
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
                _ => {}
            }
        }
        BenchPhase::MovingMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Moving, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let speed_mps = runner.config.speed_for_stage(stage);

            let prev_dist = runner.mv.lap_distance_m;
            let (step, target_dist) = match stage {
                BenchStage::RootJitter => {
                    let step = advance_root_jitter(
                        &mut camera,
                        &cam_state,
                        speed_mps,
                        Some(dt_ms),
                        &mut runner.probe,
                    );
                    (step, ROOT_JITTER_TARGET_DISTANCE_M)
                }
                BenchStage::Explore => (
                    advance_bench_flight(&mut camera, speed_mps, Some(dt_ms)),
                    EXPLORE_TARGET_DISTANCE_M,
                ),
                _ => (
                    advance_bench_flight(&mut camera, speed_mps, Some(dt_ms)),
                    moving_target_distance(view_config.lod_max),
                ),
            };
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;
            runner.world_dirty = true;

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
                has_render_app,
            };
            runner.push_sample(stage, SamplePhase::Moving, lap, overshoot, &ctx);
            if stage == BenchStage::Explore {
                let stats = sync.stats();
                let main_cpu_ms = main_timer
                    .as_deref()
                    .filter(|t| t.last_completed_seq().is_some())
                    .map(|t| f64::from(t.last_completed_ms()));
                let gpu_resident_bytes =
                    if telemetry.0.gpu_geom_bytes_is_fresh() || render.gpu_geom_bytes > 0 {
                        render.gpu_geom_bytes
                    } else {
                        sync.resident_gpu_bytes()
                    };
                runner.explore_tracker.record_frame(
                    prev_dist,
                    dt_ms,
                    main_cpu_ms,
                    stats.total_chunk_bytes,
                    stats.loaded_chunks,
                    gpu_resident_bytes,
                    sync.cpu_mesh_cache_bytes(),
                );
            }
            if runner.mv.lap_distance_m >= target_dist {
                runner.mv.laps_completed += 1;
                runner.mv.last_lap_overshoot_m = overshoot;
                runner.mv.total_overshoot_m += overshoot;
                runner.moving_accum.close_window(now_ns, diag_seq, &sync);
                runner.moving_closed_this_frame = true;
                runner.probe.gpu_lru_restores_during_move = sync
                    .gpu_lru_restores_total
                    .saturating_sub(runner.probe.move_start_lru_restores);
                if matches!(stage, BenchStage::RootJitter | BenchStage::Explore) {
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
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Outbound, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let speed_mps = runner.config.speed_for_stage(stage);
            let step = advance_bench_flight(&mut camera, speed_mps, Some(dt_ms));
            runner.outbound_mv.lap_distance_m += step;
            runner.outbound_mv.total_distance_m += step;
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;
            runner.world_dirty = true;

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
                has_render_app,
            };
            runner.push_sample(stage, SamplePhase::Outbound, 1, overshoot, &ctx);
            if runner.outbound_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M {
                runner.outbound_mv.laps_completed = 1;
                runner.outbound_mv.last_lap_overshoot_m = overshoot;
                runner.outbound_mv.total_overshoot_m = overshoot;
                runner.outbound_accum.close_window(now_ns, diag_seq, &sync);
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
                runner
                    .return_accum
                    .begin_window(frame_seq.saturating_add(1), now_ns, &sync);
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
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Return, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let speed_mps = runner.config.speed_for_stage(stage);
            let step = advance_bench_flight_dir(
                &mut camera,
                -bench_flight_forward(),
                speed_mps,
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
                has_render_app,
            };
            runner.push_sample(stage, SamplePhase::Return, 1, overshoot, &ctx);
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
                runner.return_accum.close_window(now_ns, diag_seq, &sync);
                runner.moving_accum.close_window(now_ns, diag_seq, &sync);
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
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::CatchUp, diag_store.as_deref());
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
                has_render_app,
            };
            runner.push_sample(stage, SamplePhase::CatchUp, 0, 0.0, &ctx);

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
                if final_snap.spatial_probes.all_target_or_valid_empty() {
                    if runner.probe.coverage_recovery_ms.is_none() {
                        let elapsed_ms = runner
                            .probe
                            .catch_up_start_ns
                            .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
                        runner.probe.coverage_recovery_ms = Some(elapsed_ms);
                    }
                } else if stage == BenchStage::Explore {
                    // 最终收敛快照未达全覆盖时，禁止沿用早期瞬态首次恢复时间戳掩盖退化。
                    runner.probe.coverage_recovery_ms = None;
                }
                runner.probe.catch_up_end = Some(final_snap);
                runner.catch_up_accum.close_window(now_ns, diag_seq, &sync);
                runner.catch_up_closed_this_frame = true;
                runner.enter_settling_destination(now_ns, main_timer.as_deref());
            }
        }
        BenchPhase::SettlingDestination => {
            runner.dest_settled_moves += 1;
        }
        BenchPhase::ColdLoad
        | BenchPhase::MovingLapReset
        | BenchPhase::EditSetup
        | BenchPhase::EditSettle
        | BenchPhase::EditBlockOps
        | BenchPhase::EditWaitBlockBatches
        | BenchPhase::EditSculptOps
        | BenchPhase::EditWaitFinish
        | BenchPhase::PersistSetup
        | BenchPhase::PersistSettle
        | BenchPhase::PersistBlockOps
        | BenchPhase::PersistSculptOp
        | BenchPhase::PersistWaitFinish
        | BenchPhase::Done => {}
    }
}

/// 在 `ClientStep::Edit`（流式更新之后）推进 `edit` 与 `persist` 阶段的实时体素编辑、同步打包与渲染回签提交。
#[expect(
    clippy::too_many_arguments,
    reason = "编辑与持久化基准步进系统需在同一帧协调流式器、体素编辑、光照同步与 GPU 替换"
)]
fn step_benchmark_edit(
    mut commands: Commands,
    mut runner: ResMut<BenchRunner>,
    mut cam_state: ResMut<CameraState>,
    mut player: Option<ResMut<PlayerState>>,
    shared_mat: Option<Res<SharedTerrainMaterial>>,
    telemetry: Res<SharedRenderTelemetry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: Option<NonSendMut<StreamerHost>>,
    mut sync: ResMut<WorldSyncState>,
    mut light_volume: Option<ResMut<LightVolumeState>>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&telemetry);
    let render = telemetry.0.snapshot();
    let default_mat = SharedTerrainMaterial(Handle::default());
    let mat_ref = shared_mat.as_deref().unwrap_or(&default_mat);

    match runner.phase {
        BenchPhase::EditSetup => {
            runner.edit_exec.stage_start_ns = now_ns;
            let setup_res = prepare_edit_stage_ops(
                &runner.content,
                streamer_host.as_deref().and_then(|h| h.streamer.as_ref()),
                &cam_state,
                &mut camera,
            );
            match setup_res {
                Ok((block_ops, sculpt_ops)) => {
                    runner.edit_exec.block_ops = block_ops;
                    runner.edit_exec.sculpt_ops = sculpt_ops;
                    runner.edit_exec.settle_left =
                        EDIT_BENCH_SETTLE_FRAMES.min(runner.config.edit_interval_frames.max(1));
                    runner.phase = BenchPhase::EditSettle;
                }
                Err(err) => {
                    runner.edit_exec.error = Some(err);
                    runner.stage_failed_this_frame = true;
                    runner.phase = BenchPhase::Done;
                }
            }
        }
        BenchPhase::EditSettle => {
            if runner.edit_exec.settle_left > 0 {
                runner.edit_exec.settle_left -= 1;
            } else if runner.is_world_settled(&sync) {
                runner.edit_exec.cooldown_left = 0;
                runner.phase = BenchPhase::EditBlockOps;
            }
        }
        BenchPhase::EditBlockOps => {
            if runner.edit_exec.pending.is_some() {
                return;
            }
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
                return;
            }
            if runner.edit_exec.block_idx < runner.edit_exec.block_ops.len() {
                let (voxel, block) = runner.edit_exec.block_ops[runner.edit_exec.block_idx];
                runner.edit_exec.block_idx += 1;
                let frame_begin_ns = runner.frame_begin_ns;
                let cooldown = runner.config.edit_interval_frames;
                match execute_live_edit(
                    &mut commands,
                    &cam_state,
                    mat_ref,
                    &telemetry,
                    &mut meshes,
                    streamer_host.as_deref_mut(),
                    &mut sync,
                    light_volume.as_deref_mut(),
                    |s| s.edit_block(voxel, block),
                ) {
                    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, _outcome)) => {
                        runner.world_dirty = true;
                        runner.edit_exec.pending = Some(PendingEditAck {
                            seq,
                            frame_begin_ns,
                            submitted_ns: now_ns,
                            cpu_edit_ms,
                            gpu_pack_swap_cpu_ms,
                            is_block: true,
                        });
                        runner.edit_exec.cooldown_left = cooldown;
                    }
                    Err(err) => {
                        runner.edit_exec.error = Some(err);
                        runner.stage_failed_this_frame = true;
                        runner.phase = BenchPhase::Done;
                    }
                }
            } else {
                runner.edit_exec.cooldown_left = 4.min(runner.config.edit_interval_frames.max(1));
                runner.phase = BenchPhase::EditWaitBlockBatches;
            }
        }
        BenchPhase::EditWaitBlockBatches => {
            if runner.edit_exec.pending.is_some() {
                return;
            }
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
            } else {
                runner.edit_exec.block_main_batches = render.main_opaque_batches;
                runner.edit_exec.block_shadow_batches = render.shadow_batches;
                runner.edit_exec.cooldown_left = 0;
                runner.phase = BenchPhase::EditSculptOps;
            }
        }
        BenchPhase::EditSculptOps => {
            if runner.edit_exec.pending.is_some() {
                return;
            }
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
                return;
            }
            if runner.edit_exec.sculpt_idx < runner.edit_exec.sculpt_ops.len() {
                let (center, delta, mat) = runner.edit_exec.sculpt_ops[runner.edit_exec.sculpt_idx];
                runner.edit_exec.sculpt_idx += 1;
                let frame_begin_ns = runner.frame_begin_ns;
                let cooldown = runner.config.edit_interval_frames;
                match execute_live_edit(
                    &mut commands,
                    &cam_state,
                    mat_ref,
                    &telemetry,
                    &mut meshes,
                    streamer_host.as_deref_mut(),
                    &mut sync,
                    light_volume.as_deref_mut(),
                    |s| s.edit_natural_sphere(center, EDIT_BENCH_SCULPT_RADIUS_M, delta, mat),
                ) {
                    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, _outcome)) => {
                        runner.world_dirty = true;
                        runner.edit_exec.pending = Some(PendingEditAck {
                            seq,
                            frame_begin_ns,
                            submitted_ns: now_ns,
                            cpu_edit_ms,
                            gpu_pack_swap_cpu_ms,
                            is_block: false,
                        });
                        runner.edit_exec.cooldown_left = cooldown;
                    }
                    Err(err) => {
                        runner.edit_exec.error = Some(err);
                        runner.stage_failed_this_frame = true;
                        runner.phase = BenchPhase::Done;
                    }
                }
            } else {
                runner.edit_exec.cooldown_left = 6.min(runner.config.edit_interval_frames.max(1));
                runner.phase = BenchPhase::EditWaitFinish;
            }
        }
        BenchPhase::EditWaitFinish => {
            if runner.edit_exec.cooldown_left > 0 {
                runner.edit_exec.cooldown_left -= 1;
            }
        }
        BenchPhase::PersistSetup => {
            runner.persist_exec.stage_start_ns = now_ns;
            let setup_res = prepare_persist_stage_ops(
                &runner.content,
                streamer_host.as_deref().and_then(|h| h.streamer.as_ref()),
                &mut cam_state,
                player.as_deref_mut(),
                &mut camera,
            );
            match setup_res {
                Ok(plan) => {
                    runner.persist_exec.block_ops = plan.block_ops;
                    runner.persist_exec.brick_ray_probes = plan.brick_ray_probes;
                    runner.persist_exec.sculpt_center = plan.sculpt_center;
                    runner.persist_exec.sculpt_ray_origin = plan.sculpt_ray_origin;
                    runner.persist_exec.sculpt_before_dist = plan.sculpt_before_dist;
                    runner.persist_exec.settle_left =
                        PERSIST_SETTLE_FRAMES.min(runner.config.edit_interval_frames.max(1));
                    runner.phase = BenchPhase::PersistSettle;
                }
                Err(err) => {
                    runner.persist_exec.error = Some(err);
                    runner.stage_failed_this_frame = true;
                    runner.phase = BenchPhase::Done;
                }
            }
        }
        BenchPhase::PersistSettle => {
            if runner.persist_exec.settle_left > 0 {
                runner.persist_exec.settle_left -= 1;
            } else if runner.is_world_settled(&sync) {
                runner.persist_exec.cooldown_left = 0;
                runner.phase = BenchPhase::PersistBlockOps;
            }
        }
        BenchPhase::PersistBlockOps => {
            if runner.persist_exec.pending.is_some() {
                return;
            }
            if runner.persist_exec.cooldown_left > 0 {
                runner.persist_exec.cooldown_left -= 1;
                return;
            }
            if runner.persist_exec.block_idx < runner.persist_exec.block_ops.len() {
                let (voxel, block) = runner.persist_exec.block_ops[runner.persist_exec.block_idx];
                runner.persist_exec.block_idx += 1;
                runner.persist_exec.final_blocks.insert(voxel, block);
                let frame_begin_ns = runner.frame_begin_ns;
                let cooldown = PERSIST_EDIT_INTERVAL_FRAMES.min(runner.config.edit_interval_frames);
                match execute_live_edit(
                    &mut commands,
                    &cam_state,
                    mat_ref,
                    &telemetry,
                    &mut meshes,
                    streamer_host.as_deref_mut(),
                    &mut sync,
                    light_volume.as_deref_mut(),
                    |s| s.edit_block(voxel, block),
                ) {
                    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, outcome)) => {
                        runner.world_dirty = true;
                        for &c in &outcome.dirty_chunks {
                            runner.persist_exec.target_chunks.insert(c);
                        }
                        for (lod, geom) in &outcome.updated_meshes {
                            runner
                                .persist_exec
                                .mesh_dims
                                .insert(lod.coord, (geom.vertices.len(), geom.indices.len()));
                        }
                        runner.persist_exec.pending = Some(PendingEditAck {
                            seq,
                            frame_begin_ns,
                            submitted_ns: now_ns,
                            cpu_edit_ms,
                            gpu_pack_swap_cpu_ms,
                            is_block: true,
                        });
                        runner.persist_exec.cooldown_left = cooldown;
                    }
                    Err(err) => {
                        runner.persist_exec.error = Some(err);
                        runner.stage_failed_this_frame = true;
                        runner.phase = BenchPhase::Done;
                    }
                }
            } else {
                runner.persist_exec.cooldown_left = 0;
                runner.phase = BenchPhase::PersistSculptOp;
            }
        }
        BenchPhase::PersistSculptOp => {
            if runner.persist_exec.pending.is_some() {
                return;
            }
            if runner.persist_exec.cooldown_left > 0 {
                runner.persist_exec.cooldown_left -= 1;
                return;
            }
            let center = runner.persist_exec.sculpt_center;
            let frame_begin_ns = runner.frame_begin_ns;
            let cooldown = 4.min(runner.config.edit_interval_frames.max(1));
            match execute_live_edit(
                &mut commands,
                &cam_state,
                mat_ref,
                &telemetry,
                &mut meshes,
                streamer_host.as_deref_mut(),
                &mut sync,
                light_volume.as_deref_mut(),
                |s| s.edit_natural_sphere(center, PERSIST_SCULPT_RADIUS_M, 255, NaturalId(0)),
            ) {
                Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, outcome)) => {
                    runner.world_dirty = true;
                    for &c in &outcome.dirty_chunks {
                        runner.persist_exec.target_chunks.insert(c);
                    }
                    for (lod, geom) in &outcome.updated_meshes {
                        runner
                            .persist_exec
                            .mesh_dims
                            .insert(lod.coord, (geom.vertices.len(), geom.indices.len()));
                    }
                    runner.persist_exec.pending = Some(PendingEditAck {
                        seq,
                        frame_begin_ns,
                        submitted_ns: now_ns,
                        cpu_edit_ms,
                        gpu_pack_swap_cpu_ms,
                        is_block: false,
                    });
                    runner.persist_exec.cooldown_left = cooldown;
                    runner.phase = BenchPhase::PersistWaitFinish;
                }
                Err(err) => {
                    runner.persist_exec.error = Some(err);
                    runner.stage_failed_this_frame = true;
                    runner.phase = BenchPhase::Done;
                }
            }
        }
        BenchPhase::PersistWaitFinish if runner.persist_exec.cooldown_left > 0 => {
            runner.persist_exec.cooldown_left -= 1;
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "同步执行实时体素编辑、光照/网格替换并提交渲染回签序号"
)]
fn execute_live_edit(
    commands: &mut Commands,
    cam_state: &CameraState,
    shared_mat: &SharedTerrainMaterial,
    telemetry: &SharedRenderTelemetry,
    meshes: &mut Assets<Mesh>,
    streamer_host: Option<&mut StreamerHost>,
    sync: &mut WorldSyncState,
    light_volume: Option<&mut LightVolumeState>,
    op: impl FnOnce(&mut WorldStreamer) -> world::EditOutcome,
) -> Result<(u64, f64, f64, world::EditOutcome), String> {
    let streamer = streamer_host
        .and_then(|h| h.streamer.as_mut())
        .ok_or_else(|| "编辑/持久化基准缺少活跃 WorldStreamer".to_owned())?;
    let t0 = Instant::now();
    let outcome = op(streamer);
    let cpu_edit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if outcome.modified_voxels == 0 {
        return Err("基准编辑操作未修改任何体素 (modified_voxels == 0)".to_owned());
    }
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
    Ok((seq, cpu_edit_ms, gpu_pack_swap_cpu_ms, outcome))
}

#[expect(
    clippy::type_complexity,
    reason = "编辑基准操作列表包含方块序列与自然雕刻序列"
)]
fn prepare_edit_stage_ops(
    content: &ContentRegistry,
    streamer: Option<&WorldStreamer>,
    cam_state: &CameraState,
    camera: &mut Transform,
) -> Result<(Vec<([i64; 3], BlockId)>, Vec<([f32; 3], i16, NaturalId)>), String> {
    let streamer = streamer.ok_or_else(|| "edit 阶段缺少活跃 WorldStreamer".to_owned())?;
    let collider = streamer.collider();
    let center_hit = collider
        .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
        .ok_or_else(|| "edit 阶段未能命中近景地表".to_owned())?;
    let vx = center_hit.place_voxel[0];
    let vz = center_hit.place_voxel[2];
    let mut col_y = [center_hit.place_voxel[1]; 3];
    for (i, dx) in [-1_i64, 0, 1].into_iter().enumerate() {
        let rx = (vx + dx) as f32 * VOXEL_SIZE_METERS + 0.25;
        let rz = vz as f32 * VOXEL_SIZE_METERS + 0.25;
        if let Some(h) = collider.raycast([rx, 24.0, rz], [0.0, -1.0, 0.0], 32.0) {
            col_y[i] = h.place_voxel[1];
        }
    }
    let brick = content
        .block_id_by_name("core:brick")
        .ok_or_else(|| "内容包缺少 core:brick".to_owned())?;
    let stone = content
        .block_id_by_name("core:stone")
        .ok_or_else(|| "内容包缺少 core:stone".to_owned())?;
    let wood = content
        .block_id_by_name("core:wood")
        .ok_or_else(|| "内容包缺少 core:wood".to_owned())?;
    let rock = TerrainPalette::from_registry(content)?.rock;

    let block_ops = vec![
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
    let sculpt_ops = vec![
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
    *camera = Transform::from_translation(cam_pos).looking_at(look_target, Vec3::Y);
    Ok((block_ops, sculpt_ops))
}

struct PersistStagePlan {
    block_ops: Vec<([i64; 3], BlockId)>,
    brick_ray_probes: Vec<([f32; 3], [f32; 3], [i64; 3])>,
    sculpt_center: [f32; 3],
    sculpt_ray_origin: [f32; 3],
    sculpt_before_dist: f32,
}

fn prepare_persist_stage_ops(
    content: &ContentRegistry,
    streamer: Option<&WorldStreamer>,
    cam_state: &mut CameraState,
    player: Option<&mut PlayerState>,
    camera: &mut Transform,
) -> Result<PersistStagePlan, String> {
    let streamer = streamer.ok_or_else(|| "persist 阶段缺少活跃 WorldStreamer".to_owned())?;
    let collider = streamer.collider();
    let center_hit = collider
        .raycast([8.25, 24.0, 2.25], [0.0, -1.0, 0.0], 32.0)
        .ok_or_else(|| "persist 阶段未能命中近景地表".to_owned())?;
    let vx = center_hit.place_voxel[0];
    let vz = center_hit.place_voxel[2];
    let mut col_y = [center_hit.place_voxel[1]; 3];
    for (i, dx) in [-1_i64, 0, 1].into_iter().enumerate() {
        let rx = (vx + dx) as f32 * VOXEL_SIZE_METERS + 0.25;
        let rz = vz as f32 * VOXEL_SIZE_METERS + 0.25;
        if let Some(h) = collider.raycast([rx, 24.0, rz], [0.0, -1.0, 0.0], 32.0) {
            col_y[i] = h.place_voxel[1];
        }
    }
    let brick = content
        .block_id_by_name("core:brick")
        .ok_or_else(|| "内容包缺少 core:brick".to_owned())?;
    let stone = content
        .block_id_by_name("core:stone")
        .ok_or_else(|| "内容包缺少 core:stone".to_owned())?;
    let wood = content
        .block_id_by_name("core:wood")
        .ok_or_else(|| "内容包缺少 core:wood".to_owned())?;

    let block_ops = vec![
        ([vx - 1, col_y[0], vz], brick),
        ([vx, col_y[1], vz], brick),
        ([vx + 1, col_y[2], vz], brick),
        ([vx - 1, col_y[0] + 1, vz], wood),
        ([vx, col_y[1] + 1, vz], stone),
        ([vx + 1, col_y[2] + 1, vz], brick),
        ([vx, col_y[1] + 2, vz], stone),
        ([vx + 1, col_y[2] + 2, vz], brick),
        ([vx, col_y[1] + 2, vz], BLOCK_AIR),
    ];
    let top_left = [vx - 1, col_y[0] + 1, vz];
    let top_mid = [vx, col_y[1] + 1, vz];
    let top_right = [vx + 1, col_y[2] + 2, vz];
    let brick_ray_probes = [top_left, top_mid, top_right]
        .into_iter()
        .map(|v| {
            let cx = (v[0] as f32 + 0.5) * VOXEL_SIZE_METERS;
            let cy = (v[1] as f32 + 0.5) * VOXEL_SIZE_METERS;
            let cz = (v[2] as f32 + 0.5) * VOXEL_SIZE_METERS;
            ([cx, cy + 4.0, cz], [0.0, -1.0, 0.0], v)
        })
        .collect();

    let sculpt_hit = collider
        .raycast(
            [center_hit.point_m[0] - 3.5, 24.0, center_hit.point_m[2]],
            [0.0, -1.0, 0.0],
            32.0,
        )
        .unwrap_or(center_hit);
    let sp = sculpt_hit.point_m;
    let sculpt_ray_origin = [sp[0], sp[1] + 4.0, sp[2]];
    let before = collider
        .raycast(sculpt_ray_origin, [0.0, -1.0, 0.0], 24.0)
        .ok_or_else(|| "persist 阶段雕刻前射线未命中地表".to_owned())?;

    let stand_hit = collider
        .raycast(
            [
                center_hit.point_m[0] + 1.5,
                24.0,
                center_hit.point_m[2] + 6.5,
            ],
            [0.0, -1.0, 0.0],
            32.0,
        )
        .unwrap_or(center_hit);
    let eye_pos = [
        stand_hit.point_m[0],
        stand_hit.point_m[1] + CHARACTER_EYE_HEIGHT,
        stand_hit.point_m[2],
    ];
    cam_state.yaw = 0.28;
    cam_state.pitch = -0.24;
    if let Some(p) = player {
        p.mode = MoveMode::Walk;
        p.collider_hold = ColliderHoldState::Active;
        p.character =
            CharacterState::new([eye_pos[0], eye_pos[1] - CHARACTER_EYE_HEIGHT, eye_pos[2]]);
        p.character.grounded = true;
    }
    camera.translation = cam_state.local_from_world(eye_pos);
    camera.rotation = Quat::from_euler(EulerRot::YXZ, cam_state.yaw, cam_state.pitch, 0.0);

    Ok(PersistStagePlan {
        block_ops,
        brick_ray_probes,
        sculpt_center: sp,
        sculpt_ray_origin,
        sculpt_before_dist: before.distance,
    })
}

fn step_benchmark(
    mut runner: ResMut<BenchRunner>,
    mut world_env: BenchWorldEnv,
    mut audit_env: BenchAuditEnv,
    close_requests: MessageReader<WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
) {
    if runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    if runner.stage_failed_this_frame {
        runner.stage_failed_this_frame = false;
        runner.phase = BenchPhase::Done;
        finalize_and_emit(
            &mut runner,
            &mut world_env,
            &audit_env,
            TerminationStatus::CorrectnessFailed,
            now_ns,
            Some(&mut exit),
        );
        update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
        return;
    }
    if runner.phase == BenchPhase::Done {
        return;
    }

    if runner.needs_initial_persist_init {
        runner.needs_initial_persist_init = false;
        runner.stage_world_reset = false;
        runner.stage_cold_load_kind = "uninitialized";
        if let Err(err) = reset_world_for_stage(
            BenchStage::Persist,
            &mut runner,
            &mut world_env,
            &mut audit_env,
            now_ns,
        ) {
            runner.stage_world_reset = false;
            runner.stage_cold_load_kind = "init_failed";
            runner.persist_exec.error = Some(err);
            runner.phase = BenchPhase::Done;
            finalize_and_emit(
                &mut runner,
                &mut world_env,
                &audit_env,
                TerminationStatus::CorrectnessFailed,
                now_ns,
                Some(&mut exit),
            );
            update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
            return;
        }
    }

    let has_render_app = audit_env.adapter_details.has_render_app();
    let render = audit_env.telemetry.0.snapshot();
    runner.last_render = Some(render.clone());
    let win_pair = audit_env.windows.single().ok();
    let win_ref = win_pair.map(|(_, w)| w);
    let focused = win_ref.map(|w| w.focused);

    let current_is_measured = runner.current_stage().is_some_and(BenchStage::is_measured);
    let in_measured_frame = current_is_measured
        && (matches!(
            runner.phase,
            BenchPhase::StableMeasure
                | BenchPhase::MovingMeasure
                | BenchPhase::OutboundMeasure
                | BenchPhase::ReturnMeasure
                | BenchPhase::CatchUpMeasure
                | BenchPhase::SettlingDestination
                | BenchPhase::EditBlockOps
                | BenchPhase::EditWaitBlockBatches
                | BenchPhase::EditSculptOps
                | BenchPhase::EditWaitFinish
                | BenchPhase::PersistBlockOps
                | BenchPhase::PersistSculptOp
                | BenchPhase::PersistWaitFinish
        ) || runner.steady_closed_this_frame
            || runner.moving_closed_this_frame
            || runner.outbound_closed_this_frame
            || runner.return_closed_this_frame
            || runner.catch_up_closed_this_frame);
    if in_measured_frame {
        if let Some(f) = focused {
            runner.audit.focus_observed_frames += 1;
            if !f {
                runner.audit.focus_lost_frames += 1;
            }
        }
        runner.record_resolution_check(win_ref, audit_env.render_scale.as_deref());
        let surface_key = win_pair.map(|(entity, w)| SurfacePresentModeKey::from_window(entity, w));
        let resolved_present_mode = audit_env
            .adapter_details
            .resolved_present_mode_for(surface_key);
        runner.record_frame_cap_check(
            win_ref,
            audit_env.framepace.as_deref(),
            resolved_present_mode,
        );
    }

    if runner.phase == BenchPhase::WarmupMeasure || runner.warmup_closed_this_frame {
        runner
            .warmup_accum
            .record_render_stats(&render, has_render_app);
        runner.warmup_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::StableMeasure || runner.steady_closed_this_frame {
        runner
            .steady_accum
            .record_render_stats(&render, has_render_app);
        runner.steady_closed_this_frame = false;
    }
    let record_peaks = |mv: &mut MovingTracker, render: &RenderSnapshot, sync: &WorldSyncState| {
        mv.gpu_geom_max_bytes = mv.gpu_geom_max_bytes.max(render.gpu_geom_bytes);
        mv.cpu_cache_max_bytes = mv.cpu_cache_max_bytes.max(sync.cpu_mesh_cache_bytes());
        mv.superseded_max = mv.superseded_max.max(sync.superseded_count());
        mv.pending_despawn_max = mv.pending_despawn_max.max(sync.pending_despawn_count());
    };
    if runner.phase == BenchPhase::OutboundMeasure || runner.outbound_closed_this_frame {
        runner
            .outbound_accum
            .record_render_stats(&render, has_render_app);
        record_peaks(&mut runner.outbound_mv, &render, &world_env.sync);
        runner.outbound_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::ReturnMeasure || runner.return_closed_this_frame {
        runner
            .return_accum
            .record_render_stats(&render, has_render_app);
        record_peaks(&mut runner.return_mv, &render, &world_env.sync);
        runner.return_closed_this_frame = false;
    }
    if matches!(
        runner.phase,
        BenchPhase::MovingMeasure | BenchPhase::OutboundMeasure | BenchPhase::ReturnMeasure
    ) || runner.moving_closed_this_frame
    {
        runner
            .moving_accum
            .record_render_stats(&render, has_render_app);
        record_peaks(&mut runner.mv, &render, &world_env.sync);
        runner.moving_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::CatchUpMeasure || runner.catch_up_closed_this_frame {
        runner
            .catch_up_accum
            .record_render_stats(&render, has_render_app);
        runner.catch_up_closed_this_frame = false;
    }
    let stage_render_fresh = render_snapshot_matches(
        &render,
        has_render_app,
        runner.stage_min_render_frame_seq,
        world_env.sync.world_epoch(),
    );
    if stage_render_fresh
        && matches!(
            runner.phase,
            BenchPhase::EditBlockOps
                | BenchPhase::EditWaitBlockBatches
                | BenchPhase::EditSculptOps
                | BenchPhase::EditWaitFinish
        )
    {
        runner.edit_exec.main_batches_max = runner
            .edit_exec
            .main_batches_max
            .max(render.main_opaque_batches);
        runner.edit_exec.shadow_batches_max = runner
            .edit_exec
            .shadow_batches_max
            .max(render.shadow_batches);
    }
    if stage_render_fresh
        && matches!(
            runner.phase,
            BenchPhase::PersistBlockOps
                | BenchPhase::PersistSculptOp
                | BenchPhase::PersistWaitFinish
        )
    {
        runner.persist_exec.main_batches_max = runner
            .persist_exec
            .main_batches_max
            .max(render.main_opaque_batches);
        runner.persist_exec.shadow_batches_max = runner
            .persist_exec
            .shadow_batches_max
            .max(render.shadow_batches);
    }

    let total_elapsed_secs = now_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000_000.0;
    if total_elapsed_secs >= runner.config.timeout_secs {
        settle_active_phase_tail(&mut runner, &render, has_render_app, now_ns);
        finalize_and_emit(
            &mut runner,
            &mut world_env,
            &audit_env,
            TerminationStatus::ControlledTimeout,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    if !close_requests.is_empty() {
        settle_active_phase_tail(&mut runner, &render, has_render_app, now_ns);
        finalize_and_emit(
            &mut runner,
            &mut world_env,
            &audit_env,
            TerminationStatus::EarlyExit,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    #[cfg(test)]
    let require_ack = audit_env.adapter_details.has_render_app() || runner.test_require_render_ack;
    #[cfg(not(test))]
    let require_ack = audit_env.adapter_details.has_render_app();

    // 采集 edit / persist 阶段在途编辑的渲染回签。
    if let Some(pending) = &runner.edit_exec.pending {
        let acked = !require_ack
            || audit_env
                .telemetry
                .0
                .render_ack_edit_seq
                .load(Ordering::Acquire)
                >= pending.seq;
        if acked {
            let done_ns = if require_ack {
                audit_env
                    .telemetry
                    .0
                    .render_ack_edit_ns
                    .load(Ordering::Acquire)
            } else {
                now_ns
            };
            let render_schedule_ack_ms =
                done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
            let sample = EditBenchSample {
                cpu_edit_ms: pending.cpu_edit_ms,
                gpu_pack_swap_cpu_ms: pending.gpu_pack_swap_cpu_ms,
                render_schedule_ack_ms,
            };
            if pending.is_block {
                runner.edit_exec.block_samples.push(sample);
            } else {
                runner.edit_exec.sculpt_samples.push(sample);
            }
            runner.edit_exec.pending = None;
        } else {
            let wait_secs = now_ns.saturating_sub(pending.submitted_ns) as f64 / 1_000_000_000.0;
            if wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "edit stage timed out waiting {:.2}s for RenderSystems::PostCleanup edit ack >= {}",
                    wait_secs, pending.seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &mut world_env,
                    &audit_env,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
                return;
            }
        }
    }
    if let Some(pending) = &runner.persist_exec.pending {
        let acked = !require_ack
            || audit_env
                .telemetry
                .0
                .render_ack_edit_seq
                .load(Ordering::Acquire)
                >= pending.seq;
        if acked {
            let done_ns = if require_ack {
                audit_env
                    .telemetry
                    .0
                    .render_ack_edit_ns
                    .load(Ordering::Acquire)
            } else {
                now_ns
            };
            let render_schedule_ack_ms =
                done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
            let sample = EditBenchSample {
                cpu_edit_ms: pending.cpu_edit_ms,
                gpu_pack_swap_cpu_ms: pending.gpu_pack_swap_cpu_ms,
                render_schedule_ack_ms,
            };
            if pending.is_block {
                runner.persist_exec.block_samples.push(sample);
            } else {
                runner.persist_exec.sculpt_samples.push(sample);
            }
            runner.persist_exec.pending = None;
        } else {
            let wait_secs = now_ns.saturating_sub(pending.submitted_ns) as f64 / 1_000_000_000.0;
            if wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "persist stage timed out waiting {:.2}s for RenderSystems::PostCleanup edit ack >= {}",
                    wait_secs, pending.seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &mut world_env,
                    &audit_env,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
                return;
            }
        }
    }

    if runner.stage_ready_to_advance {
        runner.stage_ready_to_advance = false;
        finish_current_stage_and_advance(
            &mut runner,
            &mut world_env,
            &mut audit_env,
            now_ns,
            &mut exit,
        );
        update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
        return;
    }

    match runner.phase {
        BenchPhase::ColdLoad => {
            runner.stage_cold_ticks += 1;
            let visible = world_env.sync.visible_mesh_count();
            if runner.stage_cold_ticks >= 1
                && stage_render_fresh
                && runner.is_world_settled(&world_env.sync)
                && visible > 0
                && render.gpu_ready_meshes >= visible
                && render.main_opaque_batches > 0
            {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }

            if runner.settled_ticks >= 3 {
                let stats = world_env.sync.stats();
                #[cfg(test)]
                let loaded_chunks = if runner.test_assume_settled {
                    stats.loaded_chunks.max(visible)
                } else {
                    stats.loaded_chunks
                };
                #[cfg(not(test))]
                let loaded_chunks = stats.loaded_chunks;
                let inflation = if world_env.sync.total_input_vertices > 0 {
                    world_env.sync.total_output_vertices as f64
                        / world_env.sync.total_input_vertices as f64
                } else {
                    1.0
                };
                runner.current_stage_cold_load = Some(ColdLoadReport {
                    wall_ms: now_ns.saturating_sub(runner.stage_cold_start_ns) as f64 / 1_000_000.0,
                    chunks_installed: world_env.sync.chunks_installed_total,
                    chunks_unloaded: world_env.sync.chunks_unloaded_total,
                    loaded_chunks,
                    uniform_chunks: stats.uniform_chunks,
                    mixed_chunks: stats.mixed_chunks,
                    non_empty_meshes: visible,
                    lod_chunks: stats.lod_chunks,
                    lod_meshes: world_env.sync.lod_mesh_counts(),
                    input_vertices: world_env.sync.total_input_vertices,
                    gpu_vertices: world_env.sync.total_output_vertices,
                    vertex_inflation: inflation,
                    triangles: world_env.sync.total_triangles,
                    chunk_mib: stats.total_chunk_bytes as f64 / (1024.0 * 1024.0),
                    bytes_per_voxel: stats.bytes_per_voxel,
                    gpu_geom_mib: render.gpu_geom_bytes as f64 / (1024.0 * 1024.0),
                    cpu_cache_mib: world_env.sync.cpu_mesh_cache_bytes() as f64 / (1024.0 * 1024.0),
                    main_opaque_batches: render.main_opaque_batches,
                    shadow_batches: render.shadow_batches,
                    shadow_views: render.shadow_views,
                    end_pipeline: PipelineEndSnapshot::capture(&world_env.sync),
                });
                runner.phase = match runner.current_stage() {
                    Some(BenchStage::Warmup) => BenchPhase::WarmupAnchor,
                    Some(BenchStage::Steady) => BenchPhase::StableAnchor,
                    Some(
                        BenchStage::Straight
                        | BenchStage::Turnaround
                        | BenchStage::RootJitter
                        | BenchStage::Explore,
                    ) => BenchPhase::MovingAnchor,
                    Some(BenchStage::Edit) => BenchPhase::EditSetup,
                    Some(BenchStage::Persist) => BenchPhase::PersistSetup,
                    None => BenchPhase::Done,
                };
            }
        }
        BenchPhase::CatchUpMeasure => {
            let elapsed_ms = if runner.catch_up_accum.sample_count == 0 {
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
                let streamer_ref = world_env
                    .streamer_host
                    .as_deref()
                    .and_then(|h| h.streamer.as_ref());
                let probes = sample_spatial_probes(
                    &world_env.sync,
                    streamer_ref,
                    anchor,
                    *audit_env.view_config,
                );
                if probes.all_target_or_valid_empty() {
                    runner.probe.coverage_recovery_ms = Some(elapsed_ms);
                }
            }
            if runner.is_world_settled(&world_env.sync) {
                if runner.probe.global_settle_ms.is_none() {
                    runner.probe.global_settle_ms = Some(elapsed_ms);
                }
                runner.probe.catch_up_settled_ticks += 1;
            } else {
                runner.probe.catch_up_settled_ticks = 0;
            }
        }
        BenchPhase::SettlingDestination => {
            let ack_seq = audit_env
                .diag
                .as_deref()
                .map_or(0, FrameDiagnostics::max_render_acked_seq);
            let render_acked = !require_ack || ack_seq >= runner.dest_target_render_seq;
            let wait_secs = runner
                .dest_wait_started_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000_000.0);

            if runner.dest_settled_moves >= 1 && render_acked {
                runner.dest_acked_opaque_batches = Some(match runner.dest_acked_opaque_batches {
                    Some(0) => 0,
                    _ => render.main_opaque_batches,
                });
                let need_more_laps = runner.current_stage() == Some(BenchStage::Straight)
                    && runner.moving_accum.sample_count < runner.config.min_moving_samples
                    && runner.mv.laps_completed < MAX_MOVING_LAPS;
                if need_more_laps {
                    runner.reset_camera_for_stage(
                        BenchStage::Straight,
                        &world_env.cam_state,
                        &mut audit_env.camera.0,
                    );
                    runner.settled_ticks = 0;
                    runner.dest_wait_started_ns = None;
                    runner.phase = BenchPhase::MovingLapReset;
                } else {
                    finish_current_stage_and_advance(
                        &mut runner,
                        &mut world_env,
                        &mut audit_env,
                        now_ns,
                        &mut exit,
                    );
                }
            } else if require_ack && wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "timed out waiting {:.2}s for RenderSystems::PostCleanup ack >= {} (latest ack={})",
                    wait_secs, runner.dest_target_render_seq, ack_seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &mut world_env,
                    &audit_env,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
            }
        }
        BenchPhase::MovingLapReset => {
            if runner.is_world_settled(&world_env.sync) && world_env.sync.visible_mesh_count() > 0 {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }
            if runner.settled_ticks >= 2 {
                runner.phase = BenchPhase::MovingAnchor;
            }
        }
        BenchPhase::EditWaitFinish => {
            if runner.edit_exec.cooldown_left == 0 && runner.edit_exec.pending.is_none() {
                finish_current_stage_and_advance(
                    &mut runner,
                    &mut world_env,
                    &mut audit_env,
                    now_ns,
                    &mut exit,
                );
            }
        }
        BenchPhase::PersistWaitFinish
            if runner.persist_exec.cooldown_left == 0 && runner.persist_exec.pending.is_none() =>
        {
            finish_current_stage_and_advance(
                &mut runner,
                &mut world_env,
                &mut audit_env,
                now_ns,
                &mut exit,
            );
        }
        _ => {}
    }

    update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
}

fn update_bench_diag_activity(runner: &BenchRunner, diag: Option<&mut FrameDiagnostics>) {
    if let Some(diag) = diag {
        let activity = match runner.phase {
            BenchPhase::ColdLoad | BenchPhase::MovingLapReset | BenchPhase::Done => {
                BenchActivity::ColdLoad
            }
            _ => BenchActivity::Active,
        };
        diag.set_bench_activity(activity);
    }
}

fn finish_current_stage_and_advance(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &mut BenchAuditEnv,
    now_ns: u64,
    exit: &mut MessageWriter<AppExit>,
) {
    let Some(stage) = runner.current_stage() else {
        finalize_and_emit(
            runner,
            world_env,
            audit_env,
            TerminationStatus::Completed,
            now_ns,
            Some(exit),
        );
        return;
    };

    let has_next_stage = runner.stage_index + 1 < runner.config.stages.len();
    finalize_stage_into_report(
        runner,
        world_env,
        audit_env,
        stage,
        now_ns,
        true,
        has_next_stage,
    );
    runner.stages_completed.push(stage);

    // 阶段收口（尤其是 persist 阻塞刷盘与原地重开）可能持续数百毫秒甚至数秒，
    // 必须重新采样单调时钟，避免阻塞耗时泄漏到下一阶段的 cold_load.wall_ms，并诚实执行总超时检查。
    let post_stage_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    let post_elapsed_secs =
        post_stage_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000_000.0;
    if post_elapsed_secs >= runner.config.timeout_secs {
        finalize_and_emit(
            runner,
            world_env,
            audit_env,
            TerminationStatus::ControlledTimeout,
            post_stage_ns,
            Some(exit),
        );
        return;
    }

    if !has_next_stage {
        let close_ns = runner
            .catch_up_accum
            .end_ns
            .or(runner.moving_accum.end_ns)
            .or(runner.steady_accum.end_ns)
            .unwrap_or(post_stage_ns);
        finalize_and_emit(
            runner,
            world_env,
            audit_env,
            TerminationStatus::Completed,
            close_ns,
            Some(exit),
        );
        return;
    }

    let prev_stage = stage;
    runner.stage_index += 1;
    let next_stage = runner.config.stages[runner.stage_index];
    let needs_reset = stage_requires_world_reset(prev_stage, next_stage, runner.world_dirty);
    runner.reset_per_stage_trackers();

    if needs_reset {
        if let Err(err) =
            reset_world_for_stage(next_stage, runner, world_env, audit_env, post_stage_ns)
        {
            runner.stage_world_reset = false;
            runner.stage_cold_load_kind = "init_failed";
            if next_stage == BenchStage::Persist {
                runner.persist_exec.error = Some(err);
            } else {
                runner.edit_exec.error = Some(err);
            }
            runner.phase = BenchPhase::Done;
            finalize_and_emit(
                runner,
                world_env,
                audit_env,
                TerminationStatus::CorrectnessFailed,
                post_stage_ns,
                Some(exit),
            );
        }
    } else {
        runner.stage_min_render_frame_seq = runner.current_frame_seq.saturating_add(1);
        runner.stage_world_reset = false;
        runner.stage_cold_load_kind = "reused_from_warmup";
        runner.phase = match next_stage {
            BenchStage::Steady => BenchPhase::StableAnchor,
            _ => BenchPhase::ColdLoad,
        };
    }
}

/// 跨阶段进程内世界与缓存彻底重置：保留窗口、Vulkan 上下文与着色器管线，清空全部实体、网格资产、GPU LRU、光照体与流式器。
fn reset_world_for_stage(
    next_stage: BenchStage,
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &mut BenchAuditEnv,
    now_ns: u64,
) -> Result<(), String> {
    #[cfg(test)]
    if next_stage == BenchStage::Persist && runner.test_fail_persist_dir {
        return Err("simulated persist temp dir creation failure".to_owned());
    }

    if let Some(host) = world_env.streamer_host.as_deref_mut()
        && let Some(prev_streamer) = host.take_and_reset_channel()
    {
        prev_streamer.shutdown_discard();
    }

    world_env.sync.clear_all(
        &mut world_env.commands,
        &mut world_env.meshes,
        &world_env.terrain_entities,
    );
    if let Some(lv) = world_env.light_volume.as_deref_mut() {
        lv.reset_for_world_change();
    }
    audit_env.telemetry.0.reset_gpu_mesh_counters();

    let start_pos = runner.config.start_pos_for_stage(next_stage);
    *world_env.cam_state = CameraState::from_pose(
        false,
        start_pos,
        runner.config.start_yaw,
        runner.config.start_pitch,
    );
    runner.reset_camera_for_stage(next_stage, &world_env.cam_state, &mut audit_env.camera.0);
    if let Some(player) = world_env.player.as_deref_mut() {
        *player = PlayerState::default();
    }
    if let Some(globals) = world_env.terrain_globals.as_deref_mut() {
        globals.set_world_offset(world_env.cam_state.anchor);
    }

    if let Some(host) = world_env.streamer_host.as_deref_mut() {
        if next_stage == BenchStage::Persist {
            let temp_dir = BenchPersistDir::prepare()?;
            let (storage, meta, bound_content) = create_world_storage(
                temp_dir.path(),
                runner.config.world_seed_requested,
                &runner.content,
            )?;
            world_env.sync.set_active_world(None, meta.seed);
            host.install_new_with_seed(
                audit_env.view_config.lod_max,
                Some(storage),
                None,
                &bound_content,
            );
            runner.persist_exec.temp_dir = Some(temp_dir);
        } else {
            world_env
                .sync
                .set_active_world(None, runner.config.world_seed_requested);
            host.install_new_with_seed(
                audit_env.view_config.lod_max,
                None,
                Some(runner.config.world_seed_requested),
                &runner.content,
            );
        }
    } else {
        world_env
            .sync
            .set_active_world(None, runner.config.world_seed_requested);
        #[cfg(test)]
        if runner.test_assume_settled {
            world_env
                .sync
                .seed_test_installed_bytes(LodCoord::new(0, ChunkCoord::new(0, 0, 0)), 4096);
            audit_env.telemetry.0.update_published_metrics(|m| {
                m.gpu_ready_meshes = 1;
                m.gpu_geom_bytes = 4096;
            });
        }
    }

    runner.world_resets_performed += 1;
    runner.world_dirty = false;
    runner.stage_world_reset = true;
    runner.stage_cold_load_kind = "in_process_engine_reset_cold_load";
    runner.stage_min_render_frame_seq = runner.current_frame_seq.saturating_add(1);
    runner.stage_cold_start_ns = now_ns;
    runner.stage_cold_ticks = 0;
    runner.settled_ticks = 0;
    runner.phase = BenchPhase::ColdLoad;
    Ok(())
}

fn finalize_stage_into_report(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    stage: BenchStage,
    now_ns: u64,
    completed_normally: bool,
    has_next_stage: bool,
) {
    let finalize_ctx = PhaseFinalizeCtx {
        raw_samples: &runner.raw_samples,
        diag: audit_env.diag.as_deref(),
        gpu_timing_enabled: runner.is_gpu_timing_enabled(),
        timestamp_query_supported: runner
            .last_render
            .as_ref()
            .map(|r| r.timestamp_query_supported),
    };
    let cold_scope_note = runner
        .stage_world_reset
        .then_some(IN_PROCESS_COLD_LOAD_NOTE);

    match stage {
        BenchStage::Warmup => {
            let metrics = runner.warmup_accum.finalize_stage_phase(
                BenchStage::Warmup,
                SamplePhase::Warmup,
                None,
                &finalize_ctx,
            );
            runner.stages_report.warmup = Some(WarmupStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                isolated_from_measured_stages: true,
                cold_load: runner.current_stage_cold_load.clone().unwrap_or_default(),
                metrics,
            });
        }
        BenchStage::Steady => {
            let metrics = runner.steady_accum.finalize_stage_phase(
                BenchStage::Steady,
                SamplePhase::Steady,
                None,
                &finalize_ctx,
            );
            runner.stages_report.steady = Some(SteadyStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                metrics,
            });
        }
        BenchStage::Straight => {
            let target_lap_distance_m = moving_target_distance(audit_env.view_config.lod_max);
            let route_completed =
                runner.mv.laps_completed >= 1 && runner.mv.lap_distance_m >= target_lap_distance_m;
            let speed_mps = runner.config.speed_for_stage(BenchStage::Straight);
            let route = build_route_metrics(
                &runner.mv,
                target_lap_distance_m,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving_accum.finalize_stage_phase(
                BenchStage::Straight,
                SamplePhase::Moving,
                Some(route),
                &finalize_ctx,
            );
            runner.stages_report.straight = Some(StraightStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                start_pos: runner.config.start_pos_for_stage(BenchStage::Straight),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
            });
        }
        BenchStage::Turnaround => {
            let out_done = runner.outbound_mv.laps_completed >= 1
                && runner.outbound_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M;
            let ret_done = runner.return_mv.laps_completed >= 1
                && runner.return_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M;
            let speed_mps = runner.config.speed_for_stage(BenchStage::Turnaround);
            let out_route = build_route_metrics(
                &runner.outbound_mv,
                TURNAROUND_LEG_DISTANCE_M,
                speed_mps,
                runner.outbound_accum.sample_count,
                0,
                out_done,
                runner.outbound_accum.end_render.as_ref(),
            );
            let ret_route = build_route_metrics(
                &runner.return_mv,
                TURNAROUND_LEG_DISTANCE_M,
                speed_mps,
                runner.return_accum.sample_count,
                0,
                ret_done,
                runner.return_accum.end_render.as_ref(),
            );
            let combined_route = build_route_metrics(
                &runner.mv,
                TURNAROUND_LEG_DISTANCE_M * 2.0,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                out_done && ret_done,
                runner.last_render.as_ref(),
            );
            let outbound = runner.outbound_accum.finalize_stage_phase(
                BenchStage::Turnaround,
                SamplePhase::Outbound,
                Some(out_route),
                &finalize_ctx,
            );
            let return_leg = runner.return_accum.finalize_stage_phase(
                BenchStage::Turnaround,
                SamplePhase::Return,
                Some(ret_route),
                &finalize_ctx,
            );
            let moving = runner.moving_accum.finalize_matching(
                |s| {
                    s.stage == BenchStage::Turnaround
                        && matches!(s.phase, SamplePhase::Outbound | SamplePhase::Return)
                },
                Some(combined_route),
                &finalize_ctx,
            );
            let catch_up = runner.catch_up_accum.finalize_stage_phase(
                BenchStage::Turnaround,
                SamplePhase::CatchUp,
                None,
                &finalize_ctx,
            );
            let delivery_probe = StreamingDeliveryProbeReport {
                stage_kind: BenchStage::Turnaround,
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
            runner.stages_report.turnaround = Some(TurnaroundStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                start_pos: runner.config.start_pos_for_stage(BenchStage::Turnaround),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
                outbound,
                return_leg,
                catch_up,
                delivery_probe,
            });
        }
        BenchStage::RootJitter => {
            let route_completed = runner.mv.laps_completed >= 1
                && runner.mv.lap_distance_m >= ROOT_JITTER_TARGET_DISTANCE_M;
            let speed_mps = runner.config.speed_for_stage(BenchStage::RootJitter);
            let route = build_route_metrics(
                &runner.mv,
                ROOT_JITTER_TARGET_DISTANCE_M,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving_accum.finalize_stage_phase(
                BenchStage::RootJitter,
                SamplePhase::Moving,
                Some(route),
                &finalize_ctx,
            );
            let catch_up = runner.catch_up_accum.finalize_stage_phase(
                BenchStage::RootJitter,
                SamplePhase::CatchUp,
                None,
                &finalize_ctx,
            );
            let delivery_probe = StreamingDeliveryProbeReport {
                stage_kind: BenchStage::RootJitter,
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
            runner.stages_report.root_jitter = Some(RootJitterStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                start_pos: runner.config.start_pos_for_stage(BenchStage::RootJitter),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
                catch_up,
                delivery_probe,
            });
        }
        BenchStage::Explore => {
            let route_completed = runner.mv.laps_completed >= 1
                && runner.mv.lap_distance_m >= EXPLORE_TARGET_DISTANCE_M;
            let speed_mps = runner.config.speed_for_stage(BenchStage::Explore);
            let route = build_route_metrics(
                &runner.mv,
                EXPLORE_TARGET_DISTANCE_M,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving_accum.finalize_stage_phase(
                BenchStage::Explore,
                SamplePhase::Moving,
                Some(route),
                &finalize_ctx,
            );
            let catch_up = runner.catch_up_accum.finalize_stage_phase(
                BenchStage::Explore,
                SamplePhase::CatchUp,
                None,
                &finalize_ctx,
            );
            let final_probes_ok = runner
                .probe
                .catch_up_end
                .as_ref()
                .is_some_and(|s| s.spatial_probes.all_target_or_valid_empty());
            let delivery_probe = StreamingDeliveryProbeReport {
                stage_kind: BenchStage::Explore,
                coverage_recovery_ms: final_probes_ok
                    .then_some(runner.probe.coverage_recovery_ms)
                    .flatten(),
                coverage_recovered: runner.probe.coverage_recovery_ms.is_some() && final_probes_ok,
                global_settle_ms: runner.probe.global_settle_ms,
                global_settled: runner.probe.global_settle_ms.is_some(),
                gpu_lru_restores_during_move: runner.probe.gpu_lru_restores_during_move,
                boundary_crossings: None,
                max_excursion_m: None,
                root_boundary_z_m: None,
                outbound_end: None,
                return_end: None,
                move_end: runner.probe.move_end.clone(),
                catch_up_end: runner.probe.catch_up_end.clone(),
            };
            let (segments, decay) = runner.explore_tracker.finalize();
            runner.stages_report.explore = Some(ExploreStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                target_distance_m: EXPLORE_TARGET_DISTANCE_M,
                segment_distance_m: EXPLORE_SEGMENT_DISTANCE_M,
                segment_count_target: EXPLORE_SEGMENT_COUNT,
                start_pos: runner.config.start_pos_for_stage(BenchStage::Explore),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
                catch_up,
                delivery_probe,
                decay,
                segments,
            });
        }
        BenchStage::Edit => {
            let render = runner.last_render.clone().unwrap_or(RenderSnapshot {
                gpu_ready_meshes: 0,
                gpu_geom_bytes: 0,
                main_opaque_batches: 0,
                main_opaque_bins: 0,
                shadow_batches: 0,
                shadow_views: 0,
                preprocessing_mode: 0,
                multi_draw_indirect_count: false,
                timestamp_query_supported: false,
                metrics_frame_seq: 0,
                metrics_world_epoch: 0,
                adapter: None,
            });
            let wall_ms = if runner.edit_exec.stage_start_ns > 0 {
                now_ns.saturating_sub(runner.edit_exec.stage_start_ns) as f64 / 1_000_000.0
            } else {
                0.0
            };
            let mut err = runner.edit_exec.error.clone();
            if err.is_none() && completed_normally {
                if runner.edit_exec.block_samples.len() != EDIT_EXPECTED_BLOCK_OPS {
                    err = Some(format!(
                        "edit stage block_ops_count={} != expected {}",
                        runner.edit_exec.block_samples.len(),
                        EDIT_EXPECTED_BLOCK_OPS
                    ));
                } else if runner.edit_exec.sculpt_samples.len() != EDIT_EXPECTED_SCULPT_OPS {
                    err = Some(format!(
                        "edit stage sculpt_ops_count={} != expected {}",
                        runner.edit_exec.sculpt_samples.len(),
                        EDIT_EXPECTED_SCULPT_OPS
                    ));
                } else if runner.edit_exec.block_main_batches == 0
                    || runner.edit_exec.main_batches_max == 0
                {
                    err = Some(format!(
                        "edit stage missing opaque batches (block_wall={}, max={})",
                        runner.edit_exec.block_main_batches, runner.edit_exec.main_batches_max
                    ));
                }
            }
            let integrity_passed = completed_normally && err.is_none();
            runner.stages_report.edit = Some(EditStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                wall_ms,
                ack_endpoint: ACK_ENDPOINT_DESCRIPTION,
                block_ops_count: runner.edit_exec.block_samples.len(),
                sculpt_ops_count: runner.edit_exec.sculpt_samples.len(),
                block_wall_main_batches: runner.edit_exec.block_main_batches,
                block_wall_shadow_batches: runner.edit_exec.block_shadow_batches,
                main_opaque_batches_max: runner.edit_exec.main_batches_max,
                shadow_batches_max: runner.edit_exec.shadow_batches_max,
                post_edit_main_batches: render.main_opaque_batches,
                post_edit_shadow_batches: render.shadow_batches,
                integrity_passed,
                error: err,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                block_edits: EditGroupMetrics::from_samples(&runner.edit_exec.block_samples),
                sculpt_edits: EditGroupMetrics::from_samples(&runner.edit_exec.sculpt_samples),
            });
        }
        BenchStage::Persist => {
            let report = finalize_persist_stage(
                runner,
                world_env,
                audit_env,
                completed_normally,
                has_next_stage,
                cold_scope_note,
            );
            runner.stages_report.persist = Some(report);
        }
    }
}

struct PersistStageBMetrics {
    reopen_ms: f64,
    reboot_reload_ms: f64,
    evict_384m_reload_ms: f64,
    saved_chunks: usize,
    db_bytes: u64,
    cold_l1_overlay_verified: bool,
}

fn finalize_persist_stage(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    completed_normally: bool,
    has_next_stage: bool,
    cold_scope_note: Option<&'static str>,
) -> PersistStageReport {
    let mut flush_close_ms = None;
    let mut reopen_ms = None;
    let mut reboot_reload_ms = None;
    let mut evict_384m_reload_ms = None;
    let mut saved_chunks = 0_usize;
    let mut db_bytes = 0_u64;
    let mut bricks_verified = 0_usize;
    let mut brick_rays_verified = 0_usize;
    let mut sculpt_voxels_verified = 0_usize;
    let mut non_empty_meshes_verified = 0_usize;
    let mut cold_l1_overlay_verified = false;
    let mut err = runner.persist_exec.error.clone();

    if completed_normally && err.is_none() {
        let stage_a_res = build_persist_expectation(
            &runner.persist_exec,
            world_env
                .streamer_host
                .as_deref()
                .and_then(|h| h.streamer.as_ref()),
            &world_env.cam_state,
            world_env.player.as_deref(),
            &audit_env.camera.0,
        );
        match stage_a_res {
            Ok(expectation) => {
                bricks_verified = expectation.brick_checks.len();
                brick_rays_verified = expectation.brick_ray_checks.len();
                sculpt_voxels_verified = expectation.sculpt_voxel_samples.len();
                non_empty_meshes_verified = expectation.expected_non_empty_meshes.len();

                if runner.persist_exec.main_batches_max != 1 {
                    err = Some(format!(
                        "persist stage main_opaque_batches_max={} != 1",
                        runner.persist_exec.main_batches_max
                    ));
                }

                // 阶段 B：同进程排空落盘关闭 -> 原地重开 WorldStorage -> L1 校验 + 384m 卸载重载校验。
                // 仅当后续没有下一阶段时在此清理 ECS 实体；有下一阶段时由 reset_world_for_stage 执行唯一一次 clear_all，避免同帧重复入队 despawn。
                let t_stage_b = Instant::now();
                let streamer = world_env
                    .streamer_host
                    .as_deref_mut()
                    .and_then(StreamerHost::take_and_reset_channel);
                let player_fallback = PlayerState::default();
                let player_ref = world_env.player.as_deref().unwrap_or(&player_fallback);
                let t_flush = Instant::now();
                let shutdown_res = match streamer {
                    Some(s) => save_and_shutdown_streamer(
                        s,
                        &world_env.cam_state,
                        player_ref,
                        Some(&audit_env.camera.0),
                        None,
                    ),
                    None => Err("persist 阶段 B 缺少活跃 WorldStreamer".to_owned()),
                };
                flush_close_ms = Some(t_flush.elapsed().as_secs_f64() * 1000.0);

                if !has_next_stage {
                    world_env.sync.clear_all(
                        &mut world_env.commands,
                        &mut world_env.meshes,
                        &world_env.terrain_entities,
                    );
                    if let Some(lv) = world_env.light_volume.as_deref_mut() {
                        lv.reset_for_world_change();
                    }
                }

                if let Err(e) = shutdown_res {
                    if err.is_none() {
                        err = Some(e);
                    }
                } else if err.is_none() {
                    if let Some(temp_dir) = runner.persist_exec.temp_dir.as_ref() {
                        match verify_persist_stage_b_in_process(
                            temp_dir.path(),
                            audit_env.view_config.lod_max,
                            &runner.content,
                            &expectation,
                        ) {
                            Ok(b) => {
                                reopen_ms = Some(b.reopen_ms);
                                reboot_reload_ms = Some(b.reboot_reload_ms);
                                evict_384m_reload_ms = Some(b.evict_384m_reload_ms);
                                saved_chunks = b.saved_chunks;
                                db_bytes = b.db_bytes;
                                cold_l1_overlay_verified = b.cold_l1_overlay_verified;
                            }
                            Err(e) => {
                                err = Some(e);
                            }
                        }
                    } else {
                        err = Some("persist 阶段缺少隔离临时存档目录".to_owned());
                    }
                }
                runner.advance_clock_after_blocking(t_stage_b.elapsed().as_nanos() as u64);
            }
            Err(e) => {
                err = Some(e);
            }
        }
    }

    // 确保无论成功或失败均先释放可能存活的 storage-backed streamer，再显式清理临时目录并报告清理错误。
    if let Some(host) = world_env.streamer_host.as_deref_mut()
        && let Some(leftover) = host.take_and_reset_channel()
    {
        leftover.shutdown_discard();
    }
    if let Some(temp_dir) = runner.persist_exec.temp_dir.take()
        && let Err(cleanup_err) = temp_dir.cleanup()
    {
        eprintln!("[Verdantor] {cleanup_err}");
        if err.is_none() {
            err = Some(cleanup_err);
        }
    }

    // 阻塞 Stage B 与目录清理完成后重新采样单调时钟，将阶段 B 耗时准确归入 persist.wall_ms。
    let after_stage_b_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    let wall_ms = if runner.persist_exec.stage_start_ns > 0 {
        after_stage_b_ns.saturating_sub(runner.persist_exec.stage_start_ns) as f64 / 1_000_000.0
    } else {
        0.0
    };
    let integrity_passed = completed_normally && err.is_none() && saved_chunks > 0;

    PersistStageReport {
        world_reset_before_stage: runner.stage_world_reset,
        cold_load_kind: runner.stage_cold_load_kind,
        cold_load_scope_note: cold_scope_note,
        reopen_io_scope: IN_PROCESS_PERSIST_REOPEN_SCOPE,
        reopen_io_note: IN_PROCESS_PERSIST_REOPEN_NOTE,
        wall_ms,
        ack_endpoint: ACK_ENDPOINT_DESCRIPTION,
        flush_close_ms,
        reopen_ms,
        reboot_reload_ms,
        evict_384m_reload_ms,
        saved_chunks,
        db_bytes,
        bricks_verified,
        brick_rays_verified,
        sculpt_voxels_verified,
        non_empty_meshes_verified,
        cold_l1_overlay_verified,
        main_opaque_batches_max: runner.persist_exec.main_batches_max,
        shadow_batches_max: runner.persist_exec.shadow_batches_max,
        integrity_passed,
        error: err,
        in_process_cold_load: runner.current_stage_cold_load.clone(),
        block_edits: EditGroupMetrics::from_samples(&runner.persist_exec.block_samples),
        sculpt_edits: EditGroupMetrics::from_samples(&runner.persist_exec.sculpt_samples),
    }
}

fn build_persist_expectation(
    exec: &PersistExecState,
    streamer: Option<&WorldStreamer>,
    cam_state: &CameraState,
    player: Option<&PlayerState>,
    camera: &Transform,
) -> Result<PersistExpectation, String> {
    let streamer = streamer.ok_or_else(|| "persist 阶段 A 缺少活跃 WorldStreamer".to_owned())?;
    let collider = streamer.collider();
    let storage = streamer
        .storage()
        .ok_or_else(|| "persist 阶段 A 必须绑定 WorldStorage".to_owned())?;

    let mut brick_ray_checks = Vec::with_capacity(exec.brick_ray_probes.len());
    for &(origin, dir, expected_voxel) in &exec.brick_ray_probes {
        let hit = collider
            .raycast(origin, dir, 24.0)
            .ok_or_else(|| format!("persist 阶段 A 硬砖块顶部射线未命中: {origin:?}"))?;
        if !hit.is_block {
            return Err(format!("persist 阶段 A 射线命中未识别为硬方块: {origin:?}"));
        }
        if hit.hit_voxel != expected_voxel {
            return Err(format!(
                "persist 阶段 A 命中体素不匹配: expected={expected_voxel:?}, actual={:?}",
                hit.hit_voxel
            ));
        }
        brick_ray_checks.push((origin, dir, expected_voxel));
    }

    let sculpt_after = collider
        .raycast(exec.sculpt_ray_origin, [0.0, -1.0, 0.0], 24.0)
        .ok_or_else(|| "persist 阶段 A 雕刻坑射线未命中坑底自然表面".to_owned())?;
    if sculpt_after.is_block {
        return Err("persist 阶段 A 雕刻坑底必须保持自然表面属性".to_owned());
    }
    if sculpt_after.distance <= exec.sculpt_before_dist + 0.25 {
        return Err(format!(
            "persist 阶段 A 雕刻后坑底深度不足: before={}, after={}",
            exec.sculpt_before_dist, sculpt_after.distance
        ));
    }

    let sc_vox = [
        (exec.sculpt_center[0] / VOXEL_SIZE_METERS).floor() as i64,
        (exec.sculpt_center[1] / VOXEL_SIZE_METERS).floor() as i64,
        (exec.sculpt_center[2] / VOXEL_SIZE_METERS).floor() as i64,
    ];
    let mut sculpt_voxel_samples = Vec::new();
    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let wv = [sc_vox[0] + dx, sc_vox[1] + dy, sc_vox[2] + dz];
                let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
                let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
                if let Some(chunk) = streamer.chunk(cc) {
                    sculpt_voxel_samples.push((wv, chunk.get(lp.index()).natural));
                }
            }
        }
    }
    if sculpt_voxel_samples.is_empty() {
        return Err("persist 阶段 A 未采集到雕刻球心周边自然体素样本".to_owned());
    }

    let expected_non_empty_meshes: HashMap<ChunkCoord, (usize, usize)> = exec
        .mesh_dims
        .iter()
        .filter(|&(_, &(verts, indices))| verts > 0 && indices > 0)
        .map(|(&c, &dims)| (c, dims))
        .collect();
    if expected_non_empty_meshes.is_empty() {
        return Err("persist 阶段 A 至少必须有非空编辑网格".to_owned());
    }

    let base_meta = storage.meta();
    let walk_mode = player.is_some_and(|p| p.mode == MoveMode::Walk);
    let expected_meta = WorldMeta {
        player_pos: cam_state.world_meters_f32(camera.translation),
        player_yaw_pitch: [cam_state.yaw, cam_state.pitch],
        walk_mode,
        ..base_meta
    };
    let focus_chunk = cam_state.chunk_coord(camera.translation);

    Ok(PersistExpectation {
        meta: expected_meta,
        focus_chunk,
        brick_checks: exec.final_blocks.iter().map(|(&k, &v)| (k, v)).collect(),
        brick_ray_checks,
        sculpt_voxel_samples,
        sculpt_ray_check: (
            exec.sculpt_ray_origin,
            [0.0, -1.0, 0.0],
            sculpt_after.point_m,
        ),
        expected_non_empty_meshes,
        target_chunks: exec.target_chunks.iter().copied().collect(),
    })
}

fn verify_persist_stage_b_in_process(
    dir: &Path,
    lod_max: u8,
    base_registry: &ContentRegistry,
    expectation: &PersistExpectation,
) -> Result<PersistStageBMetrics, String> {
    let t_open = Instant::now();
    let storage = Arc::new(
        WorldStorage::open_existing(dir)
            .map_err(|e| format!("Failed to reopen WorldStorage in persist stage B: {e}"))?,
    );
    let reopen_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let recovered_meta = storage.meta();
    if recovered_meta != expectation.meta {
        return Err(format!(
            "persist stage B WorldMeta mismatch: expected={:?}, recovered={:?}",
            expectation.meta, recovered_meta
        ));
    }

    let bound_registry = base_registry.bind_world_palette(
        &recovered_meta.natural_palette,
        &recovered_meta.block_palette,
    )?;

    let stats_after_open = storage.stats();
    if stats_after_open.saved_chunks == 0 {
        return Err("persist stage B reopened world.redb has 0 saved_chunks".to_owned());
    }
    if stats_after_open.pending_dirty != 0 {
        return Err(format!(
            "persist stage B reopened world.redb has pending_dirty={}",
            stats_after_open.pending_dirty
        ));
    }

    let generator = TerrainGenerator::from_registry(
        TerrainConfig {
            seed: recovered_meta.seed,
            ..TerrainConfig::default()
        },
        &bound_registry,
    )?;
    let _ = TerrainPalette::from_registry(&bound_registry)?;
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_lod: lod_max.min(MAX_LOD_LEVEL),
            ..StreamerConfig::default()
        },
        Arc::clone(&storage),
    )
    .with_content(Arc::new(bound_registry));
    let mut events = Vec::with_capacity(256);

    let mut cold_l1_overlay_verified = false;
    if lod_max >= 1 {
        let probe_v = expectation.brick_ray_checks[0].2;
        let brick_chunk = ChunkCoord::from_world_voxel(probe_v[0], probe_v[1], probe_v[2]);
        let l1_coord = LodCoord::l0(brick_chunk).parent();
        let l1_focus = brick_chunk
            .offset(10, 0, 0)
            .ok_or_else(|| "persist L1 远景焦点溢出".to_owned())?;
        // lod_max == 1 时每根格仅覆盖 2 个 L0 区块，需根半径 >= 6 以把 10 区块外目标纳入 L1 视野。
        let l1_root_radius = if lod_max == 1 { 6 } else { 3 };
        streamer.update_focus(l1_focus, l1_root_radius);
        streamer.wait_until_idle(&mut events);
        if streamer.chunk(brick_chunk).is_some() {
            return Err("persist L1 远景视角不应提前加载目标 L0 块".to_owned());
        }
        let l1_geom = events
            .iter()
            .rev()
            .find_map(|ev| match ev {
                WorldEvent::MeshReady { coord, geometry } if *coord == l1_coord => Some(geometry),
                WorldEvent::MeshSwap(batch) => batch
                    .install
                    .iter()
                    .find_map(|(coord, geometry)| (*coord == l1_coord).then_some(geometry)),
                _ => None,
            })
            .ok_or_else(|| "persist L1 远景未产出目标粗网格".to_owned())?;
        if !l1_geom
            .vertices
            .iter()
            .any(|v| mesher::is_block_material(v.materials[0]))
        {
            return Err("persist L1 远景网格未显现存档中的硬方块".to_owned());
        }
        cold_l1_overlay_verified = true;
        events.clear();
    }

    let t_reload = Instant::now();
    streamer.update_focus(expectation.focus_chunk, 3);
    streamer.wait_until_idle(&mut events);
    let reboot_reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    let reload_meshes = collect_l0_mesh_dims(&events);
    verify_persist_world_matches(&streamer, &reload_meshes, expectation, "reboot_reload")?;

    events.clear();
    let far_focus = expectation
        .focus_chunk
        .offset(24, 0, 0)
        .ok_or_else(|| "persist 384m 远距卸载焦点溢出".to_owned())?;
    streamer.update_focus(far_focus, 3);
    streamer.wait_until_idle(&mut events);
    for &coord in &expectation.target_chunks {
        if streamer.chunk(coord).is_some() {
            return Err(format!("移出 384m 后目标区块 {coord:?} 未从内存中卸载"));
        }
        if streamer.collider().contains(coord) {
            return Err(format!("移出 384m 后目标区块 {coord:?} 碰撞体未卸载"));
        }
    }

    events.clear();
    let t_reenter = Instant::now();
    streamer.update_focus(expectation.focus_chunk, 3);
    streamer.wait_until_idle(&mut events);
    let evict_384m_reload_ms = t_reenter.elapsed().as_secs_f64() * 1000.0;
    let reenter_meshes = collect_l0_mesh_dims(&events);
    verify_persist_world_matches(&streamer, &reenter_meshes, expectation, "evict_and_reload")?;

    streamer
        .shutdown_storage()
        .map_err(|e| format!("Failed to close storage in persist stage B: {e}"))?;

    Ok(PersistStageBMetrics {
        reopen_ms,
        reboot_reload_ms,
        evict_384m_reload_ms,
        saved_chunks: stats_after_open.saved_chunks,
        db_bytes: stats_after_open.log_bytes,
        cold_l1_overlay_verified,
    })
}

fn collect_l0_mesh_dims(events: &[WorldEvent]) -> HashMap<ChunkCoord, (usize, usize)> {
    let mut dims = HashMap::new();
    let record = |dims: &mut HashMap<ChunkCoord, (usize, usize)>,
                  coord: LodCoord,
                  geometry: &Arc<mesher::SurfaceGeometry>| {
        if coord.level != 0 {
            return;
        }
        if geometry.is_empty() {
            dims.remove(&coord.coord);
        } else {
            dims.insert(
                coord.coord,
                (geometry.vertices.len(), geometry.indices.len()),
            );
        }
    };
    for ev in events {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => record(&mut dims, *coord, geometry),
            WorldEvent::MeshUnloaded(coord) if coord.level == 0 => {
                dims.remove(&coord.coord);
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    record(&mut dims, *coord, geometry);
                }
                for coord in &batch.unload {
                    if coord.level == 0 {
                        dims.remove(&coord.coord);
                    }
                }
            }
            _ => {}
        }
    }
    dims
}

fn verify_persist_world_matches(
    streamer: &WorldStreamer,
    meshes: &HashMap<ChunkCoord, (usize, usize)>,
    expectation: &PersistExpectation,
    stage: &str,
) -> Result<(), String> {
    for &(wv, expected_block) in &expectation.brick_checks {
        let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
        let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
        let chunk = streamer
            .chunk(cc)
            .ok_or_else(|| format!("[{stage}] 目标方块区块 {cc:?} 未加载"))?;
        let actual = chunk.get(lp.index()).block;
        if actual != expected_block {
            return Err(format!(
                "[{stage}] 方块 {wv:?} 持久化恢复不匹配: expected={expected_block:?}, actual={actual:?}"
            ));
        }
    }

    for &(wv, expected_nat) in &expectation.sculpt_voxel_samples {
        let cc = ChunkCoord::from_world_voxel(wv[0], wv[1], wv[2]);
        let lp = LocalPos::from_world_voxel(wv[0], wv[1], wv[2]);
        let chunk = streamer
            .chunk(cc)
            .ok_or_else(|| format!("[{stage}] 目标雕刻区块 {cc:?} 未加载"))?;
        let actual = chunk.get(lp.index()).natural;
        if actual != expected_nat {
            return Err(format!(
                "[{stage}] 雕刻体素 {wv:?} 持久化恢复不匹配: expected={expected_nat:?}, actual={actual:?}"
            ));
        }
    }

    for (&cc, &expected_dims) in &expectation.expected_non_empty_meshes {
        let actual = meshes
            .get(&cc)
            .copied()
            .ok_or_else(|| format!("[{stage}] 目标块 {cc:?} 未产出非空 SurfaceGeometry"))?;
        if actual.0 == 0 || actual.1 == 0 {
            return Err(format!("[{stage}] 目标块 {cc:?} 几何为空"));
        }
        if actual != expected_dims {
            return Err(format!(
                "[{stage}] 目标块 {cc:?} 几何顶点数/索引数不一致: expected={expected_dims:?}, actual={actual:?}"
            ));
        }
        if !streamer.collider().contains(cc) {
            return Err(format!("[{stage}] 目标块 {cc:?} 碰撞体缺失"));
        }
    }

    let collider = streamer.collider();
    for &(origin, dir, expected_voxel) in &expectation.brick_ray_checks {
        let hit = collider
            .raycast(origin, dir, 24.0)
            .ok_or_else(|| format!("[{stage}] 硬砖块射线 {origin:?} 未命中"))?;
        if !hit.is_block {
            return Err(format!("[{stage}] 砖块碰撞未识别为硬方块"));
        }
        if hit.hit_voxel != expected_voxel {
            return Err(format!(
                "[{stage}] 硬砖块射线命中体素不一致: expected={expected_voxel:?}, actual={:?}",
                hit.hit_voxel
            ));
        }
    }

    let (sc_origin, sc_dir, sc_point) = expectation.sculpt_ray_check;
    let sc_hit = collider
        .raycast(sc_origin, sc_dir, 24.0)
        .ok_or_else(|| format!("[{stage}] 雕刻坑射线未命中"))?;
    if sc_hit.is_block {
        return Err(format!("[{stage}] 雕刻坑底必须为自然曲面"));
    }
    let diff = Vec3::from_array(sc_hit.point_m).distance(Vec3::from_array(sc_point));
    if diff >= 1e-3 {
        return Err(format!(
            "[{stage}] 雕刻坑碰撞命中点偏差过大: expected={sc_point:?}, actual={:?}",
            sc_hit.point_m
        ));
    }
    Ok(())
}

fn handle_bench_early_exit(
    mut runner: ResMut<BenchRunner>,
    mut world_env: BenchWorldEnv,
    audit_env: BenchAuditEnv,
    app_exits: MessageReader<AppExit>,
) {
    if runner.finalized || runner.phase == BenchPhase::Done || app_exits.is_empty() {
        return;
    }
    let now_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    let render = audit_env.telemetry.0.snapshot();
    let has_render_app = audit_env.adapter_details.has_render_app();
    settle_active_phase_tail(&mut runner, &render, has_render_app, now_ns);
    finalize_and_emit(
        &mut runner,
        &mut world_env,
        &audit_env,
        TerminationStatus::EarlyExit,
        now_ns,
        None,
    );
}

/// 超时或提前退出时，严格保持已完成帧序号单调不重复、不推进未呈现位移，并将帧内残余时长单独记入 `tail_partial_ms`。
fn settle_active_phase_tail(
    runner: &mut BenchRunner,
    render: &RenderSnapshot,
    has_render_app: bool,
    now_ns: u64,
) {
    let diag_seq = runner.current_diag_seq;
    let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
    let tail_ms = now_ns.saturating_sub(close_ns) as f64 / 1_000_000.0;
    let close_one = |accum: &mut PhaseAccum| {
        accum.record_tail_partial(tail_ms);
        accum.record_render_stats(render, has_render_app);
        accum.close_window_at_last_move(close_ns, diag_seq);
    };
    match runner.phase {
        BenchPhase::WarmupMeasure => close_one(&mut runner.warmup_accum),
        BenchPhase::StableMeasure => close_one(&mut runner.steady_accum),
        BenchPhase::MovingMeasure => close_one(&mut runner.moving_accum),
        BenchPhase::OutboundMeasure => {
            close_one(&mut runner.outbound_accum);
            close_one(&mut runner.moving_accum);
        }
        BenchPhase::ReturnMeasure => {
            close_one(&mut runner.return_accum);
            close_one(&mut runner.moving_accum);
        }
        BenchPhase::CatchUpMeasure => close_one(&mut runner.catch_up_accum),
        _ => {}
    }
}

fn finalize_and_emit(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    termination: TerminationStatus,
    now_ns: u64,
    exit: Option<&mut MessageWriter<AppExit>>,
) {
    if runner.finalized {
        return;
    }

    // 若因超时、失败或提前退出中断在某阶段内，先收口该未完成阶段以便保留部分产物供排障。
    let has_render_app = audit_env.adapter_details.has_render_app();
    if termination != TerminationStatus::Completed
        && let Some(active_stage) = runner.current_stage()
        && !runner.stages_completed.contains(&active_stage)
    {
        let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
        let last_render = runner.last_render.clone();
        let close_open = |accum: &mut PhaseAccum| {
            if let Some(last) = &last_render {
                accum.record_render_stats(last, has_render_app);
            }
            accum.close_window_at_last_move(close_ns, runner.current_diag_seq);
        };
        match runner.phase {
            BenchPhase::WarmupMeasure => close_open(&mut runner.warmup_accum),
            BenchPhase::StableMeasure => close_open(&mut runner.steady_accum),
            BenchPhase::MovingMeasure => close_open(&mut runner.moving_accum),
            BenchPhase::OutboundMeasure => {
                close_open(&mut runner.outbound_accum);
                close_open(&mut runner.moving_accum);
            }
            BenchPhase::ReturnMeasure => {
                close_open(&mut runner.return_accum);
                close_open(&mut runner.moving_accum);
            }
            BenchPhase::CatchUpMeasure => close_open(&mut runner.catch_up_accum),
            _ => {}
        }
        finalize_stage_into_report(
            runner,
            world_env,
            audit_env,
            active_stage,
            now_ns,
            false,
            false,
        );
    }

    // 确保临时持久化目录在进程退出前不留未关闭句柄，并汇报清理异常。
    if runner.persist_exec.temp_dir.is_some() {
        if let Some(host) = world_env.streamer_host.as_deref_mut()
            && let Some(leftover) = host.take_and_reset_channel()
        {
            leftover.shutdown_discard();
        }
        if let Some(temp_dir) = runner.persist_exec.temp_dir.take()
            && let Err(cleanup_err) = temp_dir.cleanup()
        {
            eprintln!("[Verdantor] {cleanup_err}");
        }
    }

    let mut report = build_report(runner, world_env, audit_env, termination);

    let (report_path, raw_path) = if runner.config.write_artifacts {
        let target_path = runner.config.resolve_output_path();
        let csv_path = derive_raw_csv_path(&target_path);
        report.raw_samples_path = Some(csv_path.display().to_string());
        if let Err(err) =
            write_bench_artifacts(&report, &runner.raw_samples, &target_path, &csv_path)
        {
            eprintln!("[Verdantor] Failed to write benchmark artifacts: {err}");
            report.validity.is_valid = false;
            report.validity.acceptance_eligible = false;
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

    let exit_success = report.validity.is_valid && report.validity.correctness_passed;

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
    audit_env.telemetry.0.set_bench_inventory_active(false);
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
    min_moving_samples: usize,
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
        sufficient_samples: sample_count >= min_moving_samples,
        superseded_max: mv.superseded_max,
        pending_despawn_max: mv.pending_despawn_max,
        gpu_geom_end_mib: last_render.map_or(0.0, |r| r.gpu_geom_bytes as f64 / (1024.0 * 1024.0)),
        gpu_geom_peak_mib: mv.gpu_geom_max_bytes as f64 / (1024.0 * 1024.0),
        cpu_mesh_cache_peak_mib: mv.cpu_cache_max_bytes as f64 / (1024.0 * 1024.0),
    }
}

fn build_report(
    runner: &BenchRunner,
    world_env: &BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    termination: TerminationStatus,
) -> BenchReport {
    let meta = build_meta(runner, world_env, audit_env);
    let validity = evaluate_validity(
        runner,
        &meta,
        &runner.stages_report,
        audit_env.camera.0.translation,
        termination,
    );

    BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        suite: runner.config.suite_label.clone(),
        stages_requested: runner.config.stages.clone(),
        stages_completed: runner.stages_completed.clone(),
        quality_standard: QUALITY_STANDARD_SINGLE_STRICT,
        timestamp_unix_secs: unix_secs_now(),
        raw_samples_path: None,
        meta,
        validity,
        stages: runner.stages_report.clone(),
    }
}

fn build_meta(
    runner: &BenchRunner,
    world_env: &BenchWorldEnv,
    audit_env: &BenchAuditEnv,
) -> BenchMeta {
    let cfg = &runner.config;
    let render = runner.last_render.as_ref();
    let window_pair = audit_env.windows.single().ok();
    let window = window_pair.map(|(_, w)| w);
    let pbr = audit_env.pbr_stats.as_deref().copied();
    let adapter_full = audit_env.adapter_details.0.adapter.get().cloned();
    let (gpu_adapter, gpu_backend) = match (&adapter_full, render.and_then(|r| r.adapter.as_ref()))
    {
        (Some(full), _) => (Some(full.name.clone()), Some(full.backend.clone())),
        (None, Some((name, backend))) => (Some(name.clone()), Some(backend.clone())),
        (None, None) => (None, None),
    };
    let (projection_kind, fov_y_deg) = match audit_env.camera.1 {
        Some(Projection::Perspective(p)) => ("perspective", Some(p.fov.to_degrees())),
        Some(Projection::Orthographic(_)) => ("orthographic", None),
        Some(Projection::Custom(_)) => ("custom", None),
        None => ("missing", None),
    };
    let window_physical = window.map(|w| [w.physical_width(), w.physical_height()]);
    let (scale, applied_aa, internal_3d_resolution) = match audit_env.render_scale.as_deref() {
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
    let active_seed = world_env.sync.active_seed();
    let max_fps_effective = audit_env
        .framepace
        .as_deref()
        .map(|fp| format_framepace_limiter_effective(&fp.limiter));
    let requested_present_mode = window.map(|w| w.present_mode);
    let surface_key = window_pair.map(|(entity, w)| SurfacePresentModeKey::from_window(entity, w));
    let resolved_present_mode = audit_env
        .adapter_details
        .resolved_present_mode_for(surface_key);
    let vsync_effective = effective_vsync_state(requested_present_mode, resolved_present_mode);
    let fps_cap_active = cfg.max_fps_requested.is_capped()
        || audit_env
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
        lod_max: audit_env.view_config.lod_max,
        lod_quality: audit_env.view_config.lod_quality.label().to_owned(),
        radius_chunks: audit_env.view_config.radius_chunks,
        effective_radius_m: audit_env.view_config.effective_radius_meters(),
        budget_requested: if cfg.max_throughput {
            "max-throughput"
        } else {
            "honest"
        },
        budget_effective: if world_env.sync.burst_load_budget {
            "max-throughput"
        } else {
            "honest"
        },
        burst_load_budget: world_env.sync.burst_load_budget,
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
        msaa_effective: audit_env
            .camera
            .4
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
        depth_prepass: Some(audit_env.camera.2),
        occlusion_culling: Some(audit_env.camera.3),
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
        warmup_included: cfg.stages.contains(&BenchStage::Warmup),
        warmup_target_secs: cfg.warmup_secs,
        warmup_min_frames: cfg.warmup_min_frames,
        steady_target_secs: cfg.steady_secs,
        timeout_secs: cfg.timeout_secs,
        min_moving_samples: cfg.min_moving_samples,
        speed_override_mps: cfg.speed_override_mps,
        start_yaw: cfg.start_yaw,
        start_pitch: cfg.start_pitch,
        world_resets_performed: runner.world_resets_performed,
        single_process_multi_stage: true,
        in_process_cold_load_scope: IN_PROCESS_COLD_LOAD_SCOPE,
        in_process_cold_load_note: IN_PROCESS_COLD_LOAD_NOTE,
        in_process_persist_reopen_scope: IN_PROCESS_PERSIST_REOPEN_SCOPE,
        in_process_persist_reopen_note: IN_PROCESS_PERSIST_REOPEN_NOTE,
        frame_seq_source: runner.diag_seq_source,
        runner: cfg.runner_identity.clone(),
    }
}

fn check_cold_load_ok(cold: &ColdLoadReport) -> bool {
    cold.loaded_chunks > 0 && cold.non_empty_meshes > 0 && cold.main_opaque_batches > 0
}

fn check_phase_batches_ok(p: &PhaseMetrics) -> bool {
    p.main_opaque_batches_max > 0 && p.main_opaque_batches_latest.unwrap_or(0) > 0
}

fn check_phase_clock_ok(p: &PhaseMetrics) -> bool {
    p.end_clock_ns >= p.start_clock_ns
}

/// 统一高质量有效性裁决（无 quick 降级放行；每份产物均按同一严格门槛裁决）。
fn evaluate_validity(
    runner: &BenchRunner,
    meta: &BenchMeta,
    stages: &StagesReport,
    camera_translation: Vec3,
    mut termination: TerminationStatus,
) -> ValidityReport {
    let mut codes = Vec::new();
    let mut details = Vec::new();
    let mut push = |code: &str, detail: String| {
        if !codes.iter().any(|c| c == code) {
            codes.push(code.to_owned());
        }
        details.push(format!("{code}: {detail}"));
    };

    let all_stages_completed = runner.stages_completed == runner.config.stages;
    let has_measured_stage = runner
        .config
        .stages
        .iter()
        .copied()
        .any(BenchStage::is_measured);
    if !has_measured_stage {
        push(
            "no_measured_stages",
            "stage sequence contains no measured stage (warmup-only runs cannot pass acceptance)"
                .to_owned(),
        );
    }

    let mut terrain_loaded = true;
    let mut render_batches_observed = true;
    let mut routes_completed = true;
    let mut counters_consistent = runner
        .raw_samples
        .windows(2)
        .all(|w| w[1].frame_seq > w[0].frame_seq)
        && runner
            .raw_samples
            .iter()
            .all(|s| s.dt_ms.is_finite() && s.dt_ms >= 0.0);
    let mut issues = Vec::new();

    if !camera_translation.is_finite() {
        routes_completed = false;
        issues.push("camera translation became non-finite".to_owned());
    }

    for &stage in &runner.config.stages {
        match stage {
            BenchStage::Warmup => match &stages.warmup {
                Some(w) => {
                    if !check_cold_load_ok(&w.cold_load) {
                        terrain_loaded = false;
                        issues.push("warmup cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&w.metrics) || w.cold_load.main_opaque_batches == 0 {
                        render_batches_observed = false;
                        issues.push("warmup missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&w.metrics) {
                        counters_consistent = false;
                    }
                    if w.metrics.frames == 0 {
                        push("empty_samples", "warmup recorded 0 frames".to_owned());
                    } else if w.metrics.frames < runner.config.warmup_min_frames
                        || (runner.config.min_warmup_secs_floor > 0.0
                            && w.metrics.wall_ms + 1.0
                                < runner.config.min_warmup_secs_floor * 1000.0)
                    {
                        push(
                            "insufficient_samples",
                            format!(
                                "warmup recorded {} frames / {:.1}ms below single_strict floor ({} frames, {:.1}s)",
                                w.metrics.frames,
                                w.metrics.wall_ms,
                                runner.config.warmup_min_frames,
                                runner.config.min_warmup_secs_floor
                            ),
                        );
                    }
                }
                None => {
                    terrain_loaded = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "warmup stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Steady => match &stages.steady {
                Some(s) => {
                    if let Some(c) = &s.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("steady cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&s.metrics) {
                        render_batches_observed = false;
                        issues.push(format!(
                            "steady missing opaque batches (max={}, latest={:?})",
                            s.metrics.main_opaque_batches_max, s.metrics.main_opaque_batches_latest
                        ));
                    }
                    if !check_phase_clock_ok(&s.metrics) {
                        counters_consistent = false;
                    }
                    if s.metrics.frames == 0 {
                        push("empty_samples", "steady recorded 0 frames".to_owned());
                    } else if s.metrics.frames < runner.config.min_steady_samples
                        || (runner.config.min_steady_secs_floor > 0.0
                            && s.metrics.wall_ms + 1.0
                                < runner.config.min_steady_secs_floor * 1000.0)
                    {
                        push(
                            "insufficient_samples",
                            format!(
                                "steady recorded {} frames / {:.1}ms below single_strict floor ({} frames, {:.1}s)",
                                s.metrics.frames,
                                s.metrics.wall_ms,
                                runner.config.min_steady_samples,
                                runner.config.min_steady_secs_floor
                            ),
                        );
                    }
                }
                None => {
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "steady stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Straight => match &stages.straight {
                Some(st) => {
                    if let Some(c) = &st.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues
                            .push("straight cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&st.moving)
                        || st.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push(format!(
                            "straight missing opaque batches (max={}, latest={:?}, dest_acked={:?})",
                            st.moving.main_opaque_batches_max,
                            st.moving.main_opaque_batches_latest,
                            st.destination_acked_opaque_batches
                        ));
                    }
                    if !check_phase_clock_ok(&st.moving) {
                        counters_consistent = false;
                    }
                    if st.moving.frames == 0 {
                        push("empty_samples", "straight recorded 0 frames".to_owned());
                    }
                    if let Some(r) = &st.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route || !finite {
                            routes_completed = false;
                            issues.push(format!(
                                "straight route incomplete ({:.2}/{:.2} m, laps={})",
                                r.actual_lap_distance_m, r.target_lap_distance_m, r.laps_completed
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "straight moving samples {} < minimum {} after {} lap(s)",
                                    st.moving.frames, meta.min_moving_samples, r.laps_completed
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("straight missing route metrics".to_owned());
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "straight stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Turnaround => match &stages.turnaround {
                Some(ta) => {
                    if let Some(c) = &ta.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push(
                            "turnaround cold load failed to settle visible meshes".to_owned(),
                        );
                    }
                    if !check_phase_batches_ok(&ta.moving)
                        || !check_phase_batches_ok(&ta.outbound)
                        || !check_phase_batches_ok(&ta.return_leg)
                        || ta.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push("turnaround missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&ta.moving)
                        || !check_phase_clock_ok(&ta.outbound)
                        || !check_phase_clock_ok(&ta.return_leg)
                        || !check_phase_clock_ok(&ta.catch_up)
                    {
                        counters_consistent = false;
                    }
                    if ta.moving.frames == 0
                        || ta.outbound.frames == 0
                        || ta.return_leg.frames == 0
                        || ta.catch_up.frames == 0
                    {
                        push(
                            "empty_samples",
                            format!(
                                "turnaround missing phase samples (moving={}, outbound={}, return={}, catch_up={})",
                                ta.moving.frames,
                                ta.outbound.frames,
                                ta.return_leg.frames,
                                ta.catch_up.frames
                            ),
                        );
                    }
                    if let Some(r) = &ta.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route || !finite {
                            routes_completed = false;
                            issues.push(format!(
                                "turnaround route incomplete ({:.2}/{:.2} m)",
                                r.actual_lap_distance_m, r.target_lap_distance_m
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "turnaround moving samples {} < minimum {}",
                                    ta.moving.frames, meta.min_moving_samples
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("turnaround missing route metrics".to_owned());
                    }
                    let dp = &ta.delivery_probe;
                    if (dp.global_settled || termination == TerminationStatus::Completed)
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
                                "turnaround catch-up settled without recovering spatial probes (global_settled={}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                                dp.global_settled
                            ),
                        );
                        issues.push(format!(
                            "turnaround spatial probe coverage never recovered (missing_or_overlapping={bad}, valid_parent_fallback={parent})"
                        ));
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "turnaround stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::RootJitter => match &stages.root_jitter {
                Some(rj) => {
                    if let Some(c) = &rj.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push(
                            "root_jitter cold load failed to settle visible meshes".to_owned(),
                        );
                    }
                    if !check_phase_batches_ok(&rj.moving)
                        || rj.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push("root_jitter missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&rj.moving) || !check_phase_clock_ok(&rj.catch_up) {
                        counters_consistent = false;
                    }
                    if rj.moving.frames == 0 || rj.catch_up.frames == 0 {
                        push(
                            "empty_samples",
                            format!(
                                "root_jitter missing samples (moving={}, catch_up={})",
                                rj.moving.frames, rj.catch_up.frames
                            ),
                        );
                    }
                    if let Some(r) = &rj.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route || !finite {
                            routes_completed = false;
                            issues.push(format!(
                                "root_jitter route incomplete ({:.2}/{:.2} m)",
                                r.actual_lap_distance_m, r.target_lap_distance_m
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "root_jitter moving samples {} < minimum {}",
                                    rj.moving.frames, meta.min_moving_samples
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("root_jitter missing route metrics".to_owned());
                    }
                    let dp = &rj.delivery_probe;
                    if (dp.global_settled || termination == TerminationStatus::Completed)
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
                                "root_jitter catch-up settled without recovering spatial probes (global_settled={}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                                dp.global_settled
                            ),
                        );
                        issues.push(format!(
                            "root_jitter spatial probe coverage never recovered (missing_or_overlapping={bad}, valid_parent_fallback={parent})"
                        ));
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "root_jitter stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Explore => match &stages.explore {
                Some(ex) => {
                    if let Some(c) = &ex.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("explore cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&ex.moving)
                        || ex.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push("explore missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&ex.moving) || !check_phase_clock_ok(&ex.catch_up) {
                        counters_consistent = false;
                    }
                    if ex.moving.frames == 0 || ex.catch_up.frames == 0 {
                        push(
                            "empty_samples",
                            format!(
                                "explore missing samples (moving={}, catch_up={})",
                                ex.moving.frames, ex.catch_up.frames
                            ),
                        );
                    }
                    if let Some(r) = &ex.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route
                            || !finite
                            || r.actual_lap_distance_m < EXPLORE_TARGET_DISTANCE_M
                        {
                            routes_completed = false;
                            issues.push(format!(
                                "explore route incomplete ({:.2}/{:.2} m)",
                                r.actual_lap_distance_m, r.target_lap_distance_m
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "explore moving samples {} < minimum {}",
                                    ex.moving.frames, meta.min_moving_samples
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("explore missing route metrics".to_owned());
                    }
                    let severe_moving = ex.moving.severe_long_frames.len();
                    let severe_catch_up = ex.catch_up.severe_long_frames.len();
                    if severe_moving > 0 || severe_catch_up > 0 {
                        let worst_ms = ex
                            .moving
                            .severe_long_frames
                            .iter()
                            .chain(ex.catch_up.severe_long_frames.iter())
                            .map(|f| f.frame_ms)
                            .fold(0.0_f64, f64::max);
                        push(
                            "severe_frame_drop",
                            format!(
                                "explore observed {} severe frame(s) >= {SEVERE_FRAME_THRESHOLD_MS:.1}ms (moving={severe_moving}, catch_up={severe_catch_up}, max={worst_ms:.2}ms)",
                                severe_moving + severe_catch_up
                            ),
                        );
                    }
                    let dp = &ex.delivery_probe;
                    if termination == TerminationStatus::Completed && !dp.global_settled {
                        push(
                            "unsettled_catch_up",
                            "explore stage completed without catch-up global settle".to_owned(),
                        );
                        issues.push("explore catch-up never reached global settle".to_owned());
                    }
                    let final_probes_ok = dp
                        .catch_up_end
                        .as_ref()
                        .is_some_and(|s| s.spatial_probes.all_target_or_valid_empty());
                    if (dp.global_settled || termination == TerminationStatus::Completed)
                        && (!dp.coverage_recovered || !final_probes_ok)
                    {
                        let missing_snap = dp.catch_up_end.is_none();
                        let total = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.total_points);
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
                                "explore catch-up final spatial probes not recovered (global_settled={}, coverage_recovered={}, catch_up_end_missing={missing_snap}, total_points={total}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                                dp.global_settled, dp.coverage_recovered
                            ),
                        );
                        issues.push(format!(
                            "explore spatial probe coverage not recovered at catch_up_end (catch_up_end_missing={missing_snap}, total_points={total}, missing_or_overlapping={bad}, valid_parent_fallback={parent})"
                        ));
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "explore stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Edit => match &stages.edit {
                Some(ed) => {
                    if let Some(c) = &ed.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("edit cold load failed to settle visible meshes".to_owned());
                    }
                    if ed.main_opaque_batches_max == 0 || ed.block_wall_main_batches == 0 {
                        render_batches_observed = false;
                        issues.push("edit stage missing opaque render batches".to_owned());
                    }
                    if !ed.integrity_passed {
                        let detail = ed
                            .error
                            .clone()
                            .unwrap_or_else(|| "edit stage integrity check failed".to_owned());
                        push("edit_integrity_failed", detail.clone());
                        issues.push(detail);
                    }
                }
                None => {
                    render_batches_observed = false;
                    push(
                        "edit_integrity_failed",
                        "edit stage missing from report".to_owned(),
                    );
                    issues.push("edit stage missing from report".to_owned());
                }
            },
            BenchStage::Persist => match &stages.persist {
                Some(pe) => {
                    if let Some(c) = &pe.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("persist cold load failed to settle visible meshes".to_owned());
                    }
                    if pe.main_opaque_batches_max == 0 {
                        render_batches_observed = false;
                        issues.push("persist stage missing opaque render batches".to_owned());
                    }
                    if !pe.integrity_passed {
                        let detail = pe
                            .error
                            .clone()
                            .unwrap_or_else(|| "persist stage integrity check failed".to_owned());
                        push("persist_integrity_failed", detail.clone());
                        issues.push(detail);
                    }
                }
                None => {
                    render_batches_observed = false;
                    push(
                        "persist_integrity_failed",
                        "persist stage missing from report".to_owned(),
                    );
                    issues.push("persist stage missing from report".to_owned());
                }
            },
        }
    }

    if !counters_consistent {
        issues.push("cross-stage monotonic clock or sample consistency check failed".to_owned());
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

    if !all_stages_completed {
        push(
            "incomplete_stages",
            format!(
                "completed {:?} of requested {:?}",
                runner.stages_completed, runner.config.stages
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
    } else if has_measured_stage && meta.focus_maintained.is_none() {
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
    } else if meta.window_physical == Some([0, 0]) || meta.window_physical.is_none() {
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
                "frame rate cap active ({}); not eligible for standard performance acceptance",
                cap_causes.join("; ")
            ),
        );
    }
    if !meta.vsync_cap_active
        && (meta.vsync_effective != Some(false) || runner.audit.present_mode_unconfirmed_frames > 0)
    {
        push(
            "present_mode_unconfirmed",
            format!(
                "effective swapchain present_mode could not be confirmed uncapped (requested={}, effective={}, unconfirmed_frames={}); fail-closed under single strict quality gate",
                meta.present_mode.as_deref().unwrap_or("absent"),
                meta.present_mode_effective,
                runner.audit.present_mode_unconfirmed_frames,
            ),
        );
    }

    if !correctness_passed {
        push("correctness_failure", issues.join("; "));
        if termination == TerminationStatus::Completed {
            termination = TerminationStatus::CorrectnessFailed;
        }
    }

    let is_valid = codes.is_empty();
    let acceptance_eligible =
        codes.is_empty() && !meta.burst_load_budget && !meta.frame_rate_capped;

    ValidityReport {
        is_valid,
        acceptance_eligible,
        termination,
        correctness_passed,
        all_stages_completed,
        terrain_loaded,
        render_batches_observed,
        routes_completed,
        counters_consistent,
        failure_codes: codes,
        failure_details: details,
    }
}

/// 场景基准产物的默认输出根目录（与 `./saves` 玩家存档目录完全解耦）。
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

/// 生成默认单进程多阶段基准报告路径：`<default_dir>/bench-<suite>-<epoch_ms>.toml`。
fn default_bench_report_path_in(default_dir: &Path, suite_label: &str) -> PathBuf {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    default_dir.join(format!("bench-{suite_label}-{ms}.toml"))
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

    let mut csv = String::with_capacity(samples.len() * 160 + 256);
    csv.push_str("stage,phase,lap,frame_seq,diag_completed_seq,timestamp_ns,dt_ms,diag_first_interval_ms,diag_main_cpu_ms,pos_x,pos_y,pos_z,lap_distance_m,total_distance_m,overshoot_m,focused,installed_total,unloaded_total,visible_meshes,main_batches,shadow_batches\n");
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
        let main_batches_s = s.main_batches.map_or_else(String::new, |v| v.to_string());
        let shadow_batches_s = s.shadow_batches.map_or_else(String::new, |v| v.to_string());
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{:.6},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{}",
            s.stage.as_str(),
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
            main_batches_s,
            shadow_batches_s,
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
    let mut out = String::with_capacity(2048);
    let stages_list: Vec<&str> = report.stages_requested.iter().map(|s| s.as_str()).collect();
    let _ = writeln!(
        out,
        "=== Verdantor Multi-Stage Bench [suite={} | stages={}] valid={} accept={} term={} ===",
        report.suite,
        stages_list.join(","),
        v.is_valid,
        v.acceptance_eligible,
        v.termination.as_str()
    );
    if !v.failure_details.is_empty() {
        let _ = writeln!(out, "failures    : {}", v.failure_details.join(" | "));
    }
    let _ = writeln!(
        out,
        "env         : seed={} | lod={} ({:.0}m, {}) | win={:?} internal={:?} ({}%) aa={} | max_fps={:?} present={:?}->{} capped={} | budget={} | resets={} | adapter={:?} | pbr_ok={} | focus={:?}",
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
        m.world_resets_performed,
        m.gpu_adapter,
        !m.pbr_fallback_1x1 && m.pbr_loaded_maps >= m.pbr_expected_maps,
        m.focus_maintained,
    );

    if let Some(w) = &report.stages.warmup {
        let c = &w.cold_load;
        let _ = writeln!(
            out,
            "warmup_cold : {:.2}ms | chunks={} meshes={} | voxel={:.2}MiB ({:.4} B/vox) | gpu={:.2}MiB",
            c.wall_ms,
            c.loaded_chunks,
            c.non_empty_meshes,
            c.chunk_mib,
            c.bytes_per_voxel,
            c.gpu_geom_mib,
        );
        write_phase_line(&mut out, "warmup", &w.metrics);
    }
    if let Some(s) = &report.stages.steady {
        write_phase_line(&mut out, "steady", &s.metrics);
    }
    if let Some(st) = &report.stages.straight {
        write_phase_line(&mut out, "straight", &st.moving);
        if let Some(r) = &st.moving.route {
            let _ = writeln!(
                out,
                "straight_rt : done={} laps={} dist={:.2}/{:.2}m overshoot={:.2}m gpu_peak={:.2}MiB cpu_peak={:.2}MiB",
                r.completed_route,
                r.laps_completed,
                r.actual_lap_distance_m,
                r.target_lap_distance_m,
                r.last_lap_overshoot_m,
                r.gpu_geom_peak_mib,
                r.cpu_mesh_cache_peak_mib,
            );
        }
    }
    if let Some(ta) = &report.stages.turnaround {
        write_phase_line(&mut out, "ta_moving", &ta.moving);
        write_phase_line(&mut out, "ta_outbound", &ta.outbound);
        write_phase_line(&mut out, "ta_return", &ta.return_leg);
        write_phase_line(&mut out, "ta_catch_up", &ta.catch_up);
        write_delivery_probe_summary(&mut out, "ta", &ta.delivery_probe);
    }
    if let Some(rj) = &report.stages.root_jitter {
        write_phase_line(&mut out, "rj_moving", &rj.moving);
        write_phase_line(&mut out, "rj_catch_up", &rj.catch_up);
        write_delivery_probe_summary(&mut out, "rj", &rj.delivery_probe);
    }
    if let Some(ex) = &report.stages.explore {
        write_phase_line(&mut out, "ex_moving", &ex.moving);
        write_phase_line(&mut out, "ex_catch_up", &ex.catch_up);
        write_delivery_probe_summary(&mut out, "ex", &ex.delivery_probe);
        let d = &ex.decay;
        let fmt_opt = |v: Option<f64>, unit: &str| {
            v.map_or_else(|| "N/A".to_owned(), |x| format!("{x:+.3}{unit}"))
        };
        let _ = writeln!(
            out,
            "ex_decay    : segs={}/{} ({:.0}m) | p99_slope={} | cpu_p99_slope={} | voxel_mib_slope={} (2nd_half={:+}B) | gpu_mib_slope={} (2nd_half={:+}B)",
            d.populated_segments,
            d.target_segments,
            d.segment_distance_m,
            fmt_opt(d.frame_p99_slope_ms_per_km, "ms/km"),
            fmt_opt(d.main_cpu_p99_slope_ms_per_km, "ms/km"),
            fmt_opt(d.voxel_mib_slope_per_km, "MiB/km"),
            d.voxel_bytes_second_half_delta.unwrap_or(0),
            fmt_opt(d.gpu_resident_mib_slope_per_km, "MiB/km"),
            d.gpu_resident_bytes_second_half_delta.unwrap_or(0),
        );
    }
    if let Some(ed) = &report.stages.edit {
        let blk_med = ed
            .block_edits
            .cpu_edit_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let blk_ack = ed
            .block_edits
            .render_schedule_ack_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let sc_med = ed
            .sculpt_edits
            .cpu_edit_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let sc_ack = ed
            .sculpt_edits
            .render_schedule_ack_ms
            .as_ref()
            .map_or(0.0, |s| s.p50_ms);
        let _ = writeln!(
            out,
            "edit        : ok={} wall={:.1}ms block(n={}, cpu_p50={:.3}ms, ack_p50={:.3}ms) sculpt(n={}, cpu_p50={:.3}ms, ack_p50={:.3}ms) batches={}/{}",
            ed.integrity_passed,
            ed.wall_ms,
            ed.block_ops_count,
            blk_med,
            blk_ack,
            ed.sculpt_ops_count,
            sc_med,
            sc_ack,
            ed.main_opaque_batches_max,
            ed.shadow_batches_max,
        );
    }
    if let Some(pe) = &report.stages.persist {
        let _ = writeln!(
            out,
            "persist     : ok={} wall={:.1}ms flush={:.2}ms reopen(warm_cache)={:.2}ms reload={:.2}ms evict_384m={:.2}ms saved_chunks={} db_bytes={} l1={}",
            pe.integrity_passed,
            pe.wall_ms,
            pe.flush_close_ms.unwrap_or(0.0),
            pe.reopen_ms.unwrap_or(0.0),
            pe.reboot_reload_ms.unwrap_or(0.0),
            pe.evict_384m_reload_ms.unwrap_or(0.0),
            pe.saved_chunks,
            pe.db_bytes,
            pe.cold_l1_overlay_verified,
        );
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

fn write_delivery_probe_summary(out: &mut String, prefix: &str, dp: &StreamingDeliveryProbeReport) {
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
        "{prefix}_delivery : cov_recovery={} (ok={}) | global_settle={} (ok={}) | lru_restores={}{}",
        cov,
        dp.coverage_recovered,
        settle,
        dp.global_settled,
        dp.gpu_lru_restores_during_move,
        jitter_info,
    );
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::window::WindowResolution;

    use super::*;
    use crate::world_sync::RenderTelemetry;

    const DT_60: u64 = 16_666_667;

    /// 仅限无头快速单元测试放宽合成时长/样本下限，生产 `BenchConfig` 始终强制 `single_strict` 下限。
    fn relax_test_duration_floors(cfg: &mut BenchConfig) {
        cfg.min_warmup_secs_floor = 0.0;
        cfg.min_steady_secs_floor = 0.0;
        cfg.min_steady_samples = 1;
    }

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
            let mut cfg = BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Straight],
                4,
                Some(48.0),
            );
            cfg.warmup_secs = 0.05;
            cfg.warmup_min_frames = 3;
            cfg.steady_secs = 0.2;
            relax_test_duration_floors(&mut cfg);
            cfg.min_moving_samples = 10;
            cfg.edit_interval_frames = 1;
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
        samples: Vec<(BenchStage, BenchPhase, f32, usize)>,
    }

    fn observe_stream_step(
        runner: Res<BenchRunner>,
        exits: Res<Messages<AppExit>>,
        mut obs: ResMut<StreamObserved>,
    ) {
        if let Some(stage) = runner.current_stage() {
            obs.samples
                .push((stage, runner.phase, runner.mv.lap_distance_m, exits.len()));
        }
    }

    fn build_headless_bench_app(
        opts: BenchHarnessOpts,
        outcome: Arc<Mutex<Option<BenchOutcome>>>,
    ) -> App {
        let mut app = App::new();
        let telemetry = Arc::new(RenderTelemetry::default());
        telemetry.clock_epoch.get_or_init(Instant::now);
        telemetry.update_published_metrics(|m| {
            m.main_opaque_batches = opts.main_batches;
            m.shadow_batches = 4;
            m.gpu_ready_meshes = usize::from(opts.visible_mesh);
            m.gpu_geom_bytes = if opts.visible_mesh { 4096 } else { 0 };
        });

        let mut sync = WorldSyncState::new(opts.config.max_throughput);
        if opts.visible_mesh {
            sync.seed_test_installed_bytes(LodCoord::new(0, ChunkCoord::new(0, 0, 0)), 4096);
        }
        sync.set_active_world(None, opts.config.world_seed_requested);

        let initial_stage = opts
            .config
            .stages
            .first()
            .copied()
            .unwrap_or(BenchStage::Warmup);
        let initial_pos = opts.config.start_pos_for_stage(initial_stage);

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
                initial_pos,
                opts.config.start_yaw,
                opts.config.start_pitch,
            ))
            .insert_resource(PlayerState::default())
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
                .local_from_world(initial_pos);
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
            content: ContentRegistry::builtin_core_arc(),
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

    fn seed_mock_probe_coverage(app: &mut App, anchor_pos_m: [f32; 3], view_config: ViewConfig) {
        let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
        for pt in build_spatial_probe_points(anchor_pos_m, view_config) {
            let coord = ChunkCoord::new(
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
            .update_published_metrics(|m| m.gpu_ready_meshes = visible);
    }

    /// 驱动真实 `WorldStreamer` 在无头单测中同步完成视图更新与真实 ECS 网格实体安装（无 GPU 渲染线程时）。
    #[expect(
        clippy::too_many_arguments,
        reason = "无头单测同步驱动真实 WorldStreamer 与 Bevy ECS 网格实体安装"
    )]
    fn drive_real_streamer_sync_test(
        mut commands: Commands,
        mut meshes: ResMut<Assets<Mesh>>,
        cam_state: Res<CameraState>,
        view_config: Res<ViewConfig>,
        camera: Single<&Transform, With<FlyCamera>>,
        telemetry: Res<SharedRenderTelemetry>,
        mut host: NonSendMut<StreamerHost>,
        mut sync: ResMut<WorldSyncState>,
    ) {
        let Some(streamer) = host.streamer.as_mut() else {
            return;
        };
        let cam_pos = cam_state.world_meters_f32(camera.translation);
        let focus = cam_state.chunk_coord(camera.translation);
        let needs_update = sync.last_focus != Some(focus) || sync.visible_mesh_count() == 0;
        if needs_update {
            let view = world::LodViewParams {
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
            let mut ready = Vec::new();
            for ev in events {
                match ev {
                    WorldEvent::MeshReady { coord, geometry } => ready.push((coord, geometry)),
                    WorldEvent::MeshSwap(batch) => {
                        ready.extend(batch.install);
                    }
                    _ => {}
                }
            }
            let mat = SharedTerrainMaterial(Handle::default());
            if !ready.is_empty() {
                sync.apply_edit_meshes_immediately(
                    streamer,
                    &ready,
                    &mut commands,
                    &mut meshes,
                    &mat,
                    cam_state.anchor,
                );
            }
            sync.last_focus = Some(focus);
        }
        sync.test_sync_from_streamer(streamer);
        telemetry
            .0
            .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
    }

    #[test]
    fn suite_and_stage_list_parsing_and_reset_policy_enforce_strict_rules() {
        assert_eq!(
            BenchSuite::parse_cli("render").unwrap().stages(),
            &[BenchStage::Warmup, BenchStage::Steady]
        );
        assert_eq!(
            BenchSuite::parse_cli("streaming").unwrap().stages(),
            &[
                BenchStage::Warmup,
                BenchStage::Straight,
                BenchStage::Turnaround,
                BenchStage::RootJitter,
                BenchStage::Explore,
            ]
        );
        assert_eq!(
            BenchSuite::parse_cli("edit").unwrap().stages(),
            &[BenchStage::Warmup, BenchStage::Edit]
        );
        assert_eq!(
            BenchSuite::parse_cli("persist").unwrap().stages(),
            &[BenchStage::Warmup, BenchStage::Persist]
        );
        assert_eq!(
            BenchSuite::parse_cli("full").unwrap().stages(),
            &[
                BenchStage::Warmup,
                BenchStage::Steady,
                BenchStage::Straight,
                BenchStage::Turnaround,
                BenchStage::RootJitter,
                BenchStage::Explore,
                BenchStage::Edit,
                BenchStage::Persist,
            ]
        );
        assert!(BenchSuite::parse_cli("quick").is_err());
        assert!(BenchSuite::parse_cli("formal").is_err());
        assert!(BenchSuite::parse_cli("unknown").is_err());

        let parsed = parse_bench_stages_cli(
            "warmup, steady, straight, turnaround, root-jitter, explore, edit, persist",
        )
        .unwrap();
        assert_eq!(parsed, BenchSuite::Full.stages());
        assert_eq!(
            parse_bench_stages_cli("turnaround_384m,root_cell_jitter,explore").unwrap(),
            vec![
                BenchStage::Turnaround,
                BenchStage::RootJitter,
                BenchStage::Explore,
            ]
        );
        assert_eq!(
            parse_bench_stages_cli("explore").unwrap(),
            vec![BenchStage::Explore]
        );

        // 拒绝空串、空项、未知阶段、重复阶段、仅 warmup 无测量阶段及非首位的 warmup。
        for bad in [
            "",
            "   ",
            "warmup",
            "warmup,,steady",
            "warmup,steady,",
            "warmup,unknown",
            "warmup,steady,steady",
            "steady,warmup",
            "straight,turnaround,straight",
            "Steady",
            "Explore",
            "WARMUP,steady",
        ] {
            assert!(
                parse_bench_stages_cli(bad).is_err(),
                "must reject stages '{bad}'"
            );
        }

        // 跨阶段隔离策略：仅 clean warmup -> steady 复用世界；其余全部重置。
        assert!(!stage_requires_world_reset(
            BenchStage::Warmup,
            BenchStage::Steady,
            false
        ));
        assert!(stage_requires_world_reset(
            BenchStage::Warmup,
            BenchStage::Steady,
            true
        ));
        for next in [
            BenchStage::Straight,
            BenchStage::Turnaround,
            BenchStage::RootJitter,
            BenchStage::Explore,
            BenchStage::Edit,
            BenchStage::Persist,
        ] {
            assert!(stage_requires_world_reset(BenchStage::Warmup, next, false));
            assert!(stage_requires_world_reset(BenchStage::Steady, next, false));
        }
        assert!(stage_requires_world_reset(
            BenchStage::Edit,
            BenchStage::Steady,
            true
        ));
        assert!(stage_requires_world_reset(
            BenchStage::Straight,
            BenchStage::Turnaround,
            true
        ));

        // 单一高质量默认参数（无 quick 放宽）。
        let render_cfg = BenchConfig::for_suite(BenchSuite::Render, 4, None);
        assert_eq!(render_cfg.warmup_secs, WARMUP_DEFAULT_SECS);
        assert_eq!(render_cfg.warmup_min_frames, WARMUP_DEFAULT_MIN_FRAMES);
        assert_eq!(render_cfg.steady_secs, STEADY_DEFAULT_SECS);
        assert_eq!(render_cfg.min_moving_samples, MIN_MOVING_SAMPLES);
        assert_eq!(render_cfg.speed_for_stage(BenchStage::Straight), 48.0);
        assert_eq!(render_cfg.speed_for_stage(BenchStage::Explore), 48.0);
        assert_eq!(render_cfg.speed_for_stage(BenchStage::RootJitter), 1.0);
        assert_eq!(default_timeout_for_stages(&[BenchStage::Explore]), 150.0);
        assert_eq!(
            default_timeout_for_stages(BenchSuite::Streaming.stages()),
            405.0
        );
        assert_eq!(default_timeout_for_stages(BenchSuite::Full.stages()), 555.0);
        assert!(
            (BenchStage::RootJitter.default_start_pos()[2] - ROOT_JITTER_HALF_SPAN_M).abs() < 1e-6
        );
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
    fn warmup_is_statistically_isolated_from_steady_and_steady_reuses_warmup_world() {
        let dir = TempBenchDir::new("warmup_isolation");
        let report_path = dir.0.join("render_suite.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_suite(BenchSuite::Render, 4, None),
            ..Default::default()
        };
        opts.config.warmup_secs = 0.25;
        opts.config.warmup_min_frames = 5;
        opts.config.steady_secs = 0.25;
        relax_test_duration_floors(&mut opts.config);
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut injected_warmup_hitch = false;
        let mut warmup_chunk_delta = false;
        let mut steady_chunk_delta = false;
        for _ in 0..1_000 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::WarmupMeasure && !injected_warmup_hitch {
                injected_warmup_hitch = true;
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 7;
                sync.chunks_unloaded_total += 3;
                warmup_chunk_delta = true;
                // 注入 200ms 极端预热卡顿帧，绝不得污染 steady！
                step_dt(&mut app, 200_000_000);
                continue;
            }
            if phase == BenchPhase::StableMeasure && !steady_chunk_delta {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 2;
                sync.chunks_unloaded_total += 1;
                steady_chunk_delta = true;
            }
            step_dt(&mut app, DT_60);
        }
        assert!(injected_warmup_hitch && warmup_chunk_delta && steady_chunk_delta);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["schema_version"].as_integer(), Some(3));
        assert_eq!(parsed["suite"].as_str(), Some("render"));
        assert_eq!(
            parsed["quality_standard"].as_str(),
            Some(QUALITY_STANDARD_SINGLE_STRICT)
        );
        assert_eq!(parsed["meta"]["warmup_included"].as_bool(), Some(true));
        assert_eq!(
            parsed["meta"]["world_resets_performed"].as_integer(),
            Some(0)
        );

        // warmup 自身记录了 200ms 尖刺与 +7/+3 块变化。
        let w = &parsed["stages"]["warmup"];
        assert_eq!(w["isolated_from_measured_stages"].as_bool(), Some(true));
        assert_eq!(w["world_reset_before_stage"].as_bool(), Some(false));
        assert_eq!(
            w["cold_load_kind"].as_str(),
            Some("process_initial_cold_load")
        );
        assert!(
            w["metrics"]["frame_time_ms"]["max_ms"].as_float().unwrap() >= 199.0,
            "warmup must record its own 200ms hitch"
        );
        assert_eq!(w["metrics"]["chunks_installed"].as_integer(), Some(7));

        // steady 直接复用 warmup 就绪世界且帧时与计数完全免疫 warmup 200ms 尖刺。
        let s = &parsed["stages"]["steady"];
        assert_eq!(s["world_reset_before_stage"].as_bool(), Some(false));
        assert_eq!(s["cold_load_kind"].as_str(), Some("reused_from_warmup"));
        assert!(s.get("in_process_cold_load").is_none());
        assert!(
            s["metrics"]["frame_time_ms"]["max_ms"].as_float().unwrap() < 25.0,
            "steady must be strictly isolated from warmup 200ms hitch"
        );
        assert_eq!(s["metrics"]["chunks_installed"].as_integer(), Some(2));
        assert_eq!(s["metrics"]["chunks_unloaded"].as_integer(), Some(1));
        assert!(parsed["stages"].get("straight").is_none());

        // CSV 第一列准确区分 stage=warmup 与 stage=steady。
        let csv = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        let mut warmup_rows = 0_usize;
        let mut steady_rows = 0_usize;
        for line in csv.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let dt: f64 = cols[6].parse().unwrap();
            match cols[0] {
                "warmup" => warmup_rows += 1,
                "steady" => {
                    assert!(dt < 25.0, "steady CSV row must not contain warmup hitch");
                    steady_rows += 1;
                }
                other => panic!("unexpected stage in render suite CSV: {other}"),
            }
        }
        assert!(warmup_rows >= 5 && steady_rows >= 10);
    }

    #[test]
    fn moving_stages_are_decoupled_from_steady_and_reset_world_with_honest_annotations() {
        let dir = TempBenchDir::new("streaming_suite");
        let report_path = dir.0.join("streaming.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_suite(BenchSuite::Streaming, 4, None),
            ..Default::default()
        };
        opts.config.warmup_secs = 0.05;
        opts.config.warmup_min_frames = 3;
        relax_test_duration_floors(&mut opts.config);
        opts.config.min_moving_samples = 20;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        for _ in 0..6_000 {
            let (phase, catch_anchor) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::CatchUpMeasure
                && let Some(anchor) = catch_anchor
            {
                seed_mock_probe_coverage(&mut app, anchor, view_cfg);
            }
            step_dt(&mut app, DT_60);
        }

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);
        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["suite"].as_str(), Some("streaming"));
        // streaming 套件跳过 steady，零 10s 站立浪费。
        assert!(parsed["stages"].get("steady").is_none());
        assert!(parsed["stages"].get("warmup").is_some());
        assert!(parsed["stages"].get("straight").is_some());
        assert!(parsed["stages"].get("turnaround").is_some());
        assert!(parsed["stages"].get("root_jitter").is_some());
        assert!(parsed["stages"].get("explore").is_some());

        // warmup -> straight -> turnaround -> root_jitter -> explore 共发生 4 次进程内重置。
        assert_eq!(
            parsed["meta"]["world_resets_performed"].as_integer(),
            Some(4)
        );
        assert_eq!(
            parsed["meta"]["single_process_multi_stage"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed["meta"]["in_process_cold_load_scope"].as_str(),
            Some(IN_PROCESS_COLD_LOAD_SCOPE)
        );
        assert_eq!(
            parsed["meta"]["in_process_persist_reopen_scope"].as_str(),
            Some(IN_PROCESS_PERSIST_REOPEN_SCOPE)
        );
        for name in ["straight", "turnaround", "root_jitter", "explore"] {
            let st = &parsed["stages"][name];
            assert_eq!(st["world_reset_before_stage"].as_bool(), Some(true));
            assert_eq!(
                st["cold_load_kind"].as_str(),
                Some("in_process_engine_reset_cold_load")
            );
            assert_eq!(
                st["cold_load_scope_note"].as_str(),
                Some(IN_PROCESS_COLD_LOAD_NOTE)
            );
            assert!(st.get("in_process_cold_load").is_some());
        }
    }

    #[test]
    fn inter_stage_reset_wipes_edits_and_caches_and_integrates_real_edit_and_persist_stages() {
        let dir = TempBenchDir::new("real_edit_persist_isolation");
        let report_path = dir.0.join("edit_steady_persist.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![
                    BenchStage::Warmup,
                    BenchStage::Edit,
                    BenchStage::Steady,
                    BenchStage::Persist,
                ],
                1,
                None,
            ),
            visible_mesh: false,
            ..Default::default()
        };
        opts.config.view_config = ViewConfig {
            radius_chunks: 2,
            lod_max: 1,
            lod_quality: world::LodQuality::Low,
        };
        opts.config.warmup_secs = 0.03;
        opts.config.warmup_min_frames = 2;
        opts.config.steady_secs = 0.05;
        relax_test_duration_floors(&mut opts.config);
        opts.config.edit_interval_frames = 1;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let content = ContentRegistry::builtin_core_arc();
        let generator =
            TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
        let streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        )
        .with_content(Arc::clone(&content));
        app.insert_non_send(StreamerHost::from_streamer(streamer))
            .add_systems(
                Update,
                drive_real_streamer_sync_test.in_set(ClientStep::Stream),
            );

        let mut edit_world_epoch = None;
        let mut steady_world_epoch = None;
        let mut verified_edit_did_not_leak_to_steady = false;
        let mut edited_brick_voxel: Option<[i64; 3]> = None;
        let mut observed_persist_temp_dir: Option<PathBuf> = None;

        for _ in 0..2_000 {
            let (stage, phase) = {
                let r = app.world().resource::<BenchRunner>();
                (r.current_stage(), r.phase)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if stage == Some(BenchStage::Persist) && observed_persist_temp_dir.is_none() {
                let r = app.world().resource::<BenchRunner>();
                if let Some(dir) = r.persist_exec.temp_dir.as_ref() {
                    let path = dir.path().to_path_buf();
                    assert!(
                        path.exists(),
                        "persist 阶段运行期间隔离临时存档目录必须真实存在于磁盘"
                    );
                    observed_persist_temp_dir = Some(path);
                }
            }
            if stage == Some(BenchStage::Edit)
                && phase == BenchPhase::EditWaitFinish
                && edited_brick_voxel.is_none()
            {
                let r = app.world().resource::<BenchRunner>();
                edit_world_epoch = Some(app.world().resource::<WorldSyncState>().world_epoch());
                // 记录 edit 阶段第一块放下的砖块体素坐标。
                edited_brick_voxel = r.edit_exec.block_ops.first().map(|(v, _)| *v);
            }
            if stage == Some(BenchStage::Steady)
                && phase == BenchPhase::StableMeasure
                && !verified_edit_did_not_leak_to_steady
            {
                let sync = app.world().resource::<WorldSyncState>();
                steady_world_epoch = Some(sync.world_epoch());
                assert_eq!(
                    sync.gpu_lru_len(),
                    0,
                    "跨阶段重置后 GPU LRU 必须为空，不得携带上一阶段缓存"
                );
                // 核实 edit 阶段放置的硬砖块在 steady 的全新世界里完全不存在（零状态泄漏）。
                let vox = edited_brick_voxel.expect("edit stage recorded brick voxel");
                let cc = ChunkCoord::from_world_voxel(vox[0], vox[1], vox[2]);
                let lp = LocalPos::from_world_voxel(vox[0], vox[1], vox[2]);
                let host = app.world().non_send::<StreamerHost>();
                let chunk = host
                    .streamer
                    .as_ref()
                    .unwrap()
                    .chunk(cc)
                    .expect("steady fresh world chunk loaded");
                assert_eq!(
                    chunk.get(lp.index()).block,
                    BLOCK_AIR,
                    "edit 阶段放置的硬砖块绝不得泄漏到后续 steady 阶段"
                );
                verified_edit_did_not_leak_to_steady = true;
            }
            step_dt(&mut app, DT_60);
        }

        assert!(verified_edit_did_not_leak_to_steady);
        assert!(steady_world_epoch.unwrap() > edit_world_epoch.unwrap());
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            out.is_valid && out.exit_success,
            "real edit+steady+persist failed: {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
        assert_eq!(
            parsed["validity"]["acceptance_eligible"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed["validity"]["all_stages_completed"].as_bool(),
            Some(true)
        );
        assert_eq!(
            parsed["meta"]["world_resets_performed"].as_integer(),
            Some(3)
        );

        // 核实 edit 阶段结构化报告。
        let ed = &parsed["stages"]["edit"];
        assert_eq!(ed["integrity_passed"].as_bool(), Some(true));
        assert_eq!(ed["world_reset_before_stage"].as_bool(), Some(true));
        assert_eq!(
            ed["block_ops_count"].as_integer(),
            Some(EDIT_EXPECTED_BLOCK_OPS as i64)
        );
        assert_eq!(
            ed["sculpt_ops_count"].as_integer(),
            Some(EDIT_EXPECTED_SCULPT_OPS as i64)
        );
        assert!(
            ed["block_edits"]["cpu_edit_ms"]["p50_ms"]
                .as_float()
                .is_some()
        );
        assert!(
            ed["sculpt_edits"]["cpu_edit_ms"]["p50_ms"]
                .as_float()
                .is_some()
        );

        // 核实 steady 在 edit 之后同样执行了强制重置（不能复用被编辑污染的世界）。
        let st = &parsed["stages"]["steady"];
        assert_eq!(st["world_reset_before_stage"].as_bool(), Some(true));
        assert_eq!(
            st["cold_load_kind"].as_str(),
            Some("in_process_engine_reset_cold_load")
        );

        // 核实 persist 阶段结构化报告与诚实页缓存标注。
        let pe = &parsed["stages"]["persist"];
        assert_eq!(pe["integrity_passed"].as_bool(), Some(true));
        assert_eq!(pe["world_reset_before_stage"].as_bool(), Some(true));
        assert_eq!(
            pe["reopen_io_scope"].as_str(),
            Some(IN_PROCESS_PERSIST_REOPEN_SCOPE)
        );
        assert_eq!(
            pe["reopen_io_note"].as_str(),
            Some(IN_PROCESS_PERSIST_REOPEN_NOTE)
        );
        assert!(pe["flush_close_ms"].as_float().unwrap() >= 0.0);
        assert!(pe["reopen_ms"].as_float().unwrap() >= 0.0);
        assert!(pe["reboot_reload_ms"].as_float().unwrap() >= 0.0);
        assert!(pe["evict_384m_reload_ms"].as_float().unwrap() >= 0.0);
        assert!(pe["saved_chunks"].as_integer().unwrap() > 0);
        assert!(pe["db_bytes"].as_integer().unwrap() > 0);
        assert_eq!(pe["cold_l1_overlay_verified"].as_bool(), Some(true));
        assert!(pe["bricks_verified"].as_integer().unwrap() >= 8);
        assert_eq!(pe["brick_rays_verified"].as_integer(), Some(3));
        assert!(pe["sculpt_voxels_verified"].as_integer().unwrap() > 0);
        assert!(
            app.world()
                .resource::<BenchRunner>()
                .persist_exec
                .temp_dir
                .is_none()
        );
        let persist_dir_path =
            observed_persist_temp_dir.expect("must have observed persist temp dir during run");
        assert!(
            !persist_dir_path.exists(),
            "persist 阶段收口后隔离临时存档目录必须已在磁盘彻底删除: {}",
            persist_dir_path.display()
        );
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
            opts.config.min_moving_samples = 100;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());

            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            let (mut inj_w, mut inj_s, mut inj_m) = (false, false, false);
            for _ in 0..4_000 {
                let phase = app.world().resource::<BenchRunner>().phase;
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::WarmupMeasure && !inj_w {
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
            assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);
            let parsed = parse_toml(&report_path);
            assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
            assert_eq!(
                parsed["stages"]["steady"]["metrics"]["chunks_installed"].as_integer(),
                Some(3)
            );
            assert_eq!(
                parsed["stages"]["steady"]["metrics"]["chunks_unloaded"].as_integer(),
                Some(1)
            );
            assert_eq!(
                parsed["stages"]["straight"]["moving"]["chunks_installed"].as_integer(),
                Some(17)
            );
            assert_eq!(
                parsed["stages"]["straight"]["moving"]["chunks_unloaded"].as_integer(),
                Some(9)
            );
            assert_eq!(
                parsed["stages"]["straight"]["moving"]["route"]["laps_completed"].as_integer(),
                Some(1)
            );
            let lap_dist = parsed["stages"]["straight"]["moving"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap();
            assert!((128.0..129.0).contains(&lap_dist));

            let mpose = parsed["stages"]["straight"]["moving_start_pose"]
                .as_array()
                .unwrap();
            assert!(
                (mpose[0].as_float().unwrap() - f64::from(CameraState::DEFAULT_SPAWN_POS[0])).abs()
                    < 1e-4
            );

            let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
            let (mut steady_csv, mut moving_csv) = (Vec::new(), Vec::new());
            for line in csv_text.lines().skip(1) {
                let cols: Vec<&str> = line.split(',').collect();
                let dt: f64 = cols[6].parse().unwrap();
                match (cols[0], cols[1]) {
                    ("warmup", "warmup") => {}
                    ("steady", "steady") => steady_csv.push(dt),
                    ("straight", "moving") => moving_csv.push(dt),
                    (s, p) => panic!("unexpected csv stage/phase: {s}/{p}"),
                }
            }
            let s_sum = summarize(&steady_csv).unwrap();
            let m_sum = summarize(&moving_csv).unwrap();
            assert!(
                (parsed["stages"]["steady"]["metrics"]["wall_ms"]
                    .as_float()
                    .unwrap()
                    - steady_csv.iter().sum::<f64>())
                .abs()
                    < 1e-3
            );
            assert!(
                (parsed["stages"]["straight"]["moving"]["wall_ms"]
                    .as_float()
                    .unwrap()
                    - moving_csv.iter().sum::<f64>())
                .abs()
                    < 1e-3
            );
            assert!(
                (parsed["stages"]["steady"]["metrics"]["frame_time_ms"]["p99_ms"]
                    .as_float()
                    .unwrap()
                    - s_sum.p99_ms)
                    .abs()
                    < 1e-4
            );
            assert!(
                (parsed["stages"]["straight"]["moving"]["frame_time_ms"]["p99_ms"]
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
        opts.config.steady_secs = 0.5;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(stall_report.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut stalled = false;
        for _ in 0..1_200 {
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
            parsed["stages"]["straight"]["moving"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
                >= 147.9
        );
        assert!(
            parsed["stages"]["straight"]["moving"]["route"]["last_lap_overshoot_m"]
                .as_float()
                .unwrap()
                >= 19.9
        );
        assert_eq!(
            parsed["stages"]["straight"]["moving"]["severe_long_frames"]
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
            .find(|(_, p, _, _)| *p == BenchPhase::SettlingDestination)
            .expect("settling stream sample");
        assert!(last_settling.2 >= 147.9 && last_settling.3 == 0);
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
            if !state.inject_warmup_end && runner.warmup_closed_this_frame {
                runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 1_000_000_000);
                state.inject_warmup_end = true;
            }
            if !state.inject_steady_end && runner.steady_closed_this_frame {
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

        for _ in 0..1_200 {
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
                .filter(|s| s.stage == BenchStage::Steady)
                .all(|s| s.dt_ms < 50.0)
        );
        let first_moving = r
            .raw_samples
            .iter()
            .find(|s| s.stage == BenchStage::Straight)
            .unwrap();
        assert!(first_moving.dt_ms < 50.0 && first_moving.lap_distance_m < 2.0);
        let last_moving = r
            .raw_samples
            .iter()
            .rfind(|s| s.stage == BenchStage::Straight)
            .unwrap();
        assert!(last_moving.dt_ms >= 1000.0);
        let parsed = parse_toml(&report_path);
        assert!(
            parsed["stages"]["straight"]["moving"]
                .get("tail_partial_ms")
                .is_none()
        );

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
        run_until_done(&mut app_to, DT_60, 500);
        assert_eq!(
            outcome_to.lock().unwrap().take().unwrap().termination,
            TerminationStatus::ControlledTimeout
        );
        let r_to = app_to.world().resource::<BenchRunner>();
        assert!(
            r_to.raw_samples
                .iter()
                .filter(|s| s.stage == BenchStage::Straight)
                .all(|s| s.dt_ms < 50.0)
        );
        assert!(
            r_to.moving_accum
                .tail_partial_ms
                .is_some_and(|t| t >= 1999.0)
        );
        assert!(
            r_to.raw_samples
                .windows(2)
                .all(|w| w[1].frame_seq > w[0].frame_seq)
        );
        let parsed_to = parse_toml(&to_path);
        assert!(
            !parsed_to["stages"]["straight"]["moving"]["route"]["completed_route"]
                .as_bool()
                .unwrap()
        );
        assert!(
            parsed_to["stages"]["straight"]["moving"]["tail_partial_ms"]
                .as_float()
                .unwrap()
                >= 1999.0
        );
        assert_eq!(
            parsed_to["validity"]["all_stages_completed"].as_bool(),
            Some(false)
        );
    }

    #[test]
    fn diag_spike_seq_aligns_with_frame_diagnostics_and_destination_waits_for_render_ack() {
        let dir = TempBenchDir::new("diag_align");
        let report_path = dir.0.join("diag_align.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.warmup_secs = 0.0;
        opts.config.warmup_min_frames = 65;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.world_mut()
            .resource_mut::<BenchRunner>()
            .test_require_render_ack = true;

        let (mut injected_spike, mut waited_ack) = (false, false);
        for _ in 0..1_200 {
            let (phase, moving_samples) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.moving_accum.sample_count)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !injected_spike && moving_samples >= 65 {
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
                        r.moving_accum.accum_installed,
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
                    (
                        r_wait.raw_samples.len(),
                        r_wait.moving_accum.accum_installed
                    ),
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
        let severe = parsed["stages"]["straight"]["moving"]["severe_long_frames"]
            .as_array()
            .unwrap();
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
                t.update_published_metrics(|m| m.main_opaque_batches = 0);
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
            parsed_zero["validity"]["render_batches_observed"].as_bool(),
            Some(false)
        );
    }

    #[test]
    fn single_strict_gate_repeats_laps_and_rejects_all_failure_modes_without_quick_relaxation() {
        let dir = TempBenchDir::new("strict_failures");

        // 1. 样本不足自动重跑完整圈；耗尽 MAX_MOVING_LAPS 后严格判 insufficient_samples。
        let mut opts = BenchHarnessOpts::default();
        opts.config.speed_override_mps = Some(128.0);
        opts.config.steady_secs = 0.2;
        opts.config.min_moving_samples = 100;
        let (app, out) = run_opts(opts, DT_60, 2_000);
        assert!(out.is_valid, "{:?}", out.failure_codes);
        let st = app
            .world()
            .resource::<BenchRunner>()
            .stages_report
            .straight
            .as_ref()
            .unwrap();
        assert_eq!(st.moving.route.as_ref().unwrap().laps_completed, 2);
        assert!(st.moving.frames >= 100);

        let mut opts2 = BenchHarnessOpts::default();
        opts2.config.speed_override_mps = Some(400.0);
        opts2.config.steady_secs = 0.2;
        opts2.config.min_moving_samples = 100;
        let (app2, out2) = run_opts(opts2, 33_333_333, 2_000);
        assert!(!out2.is_valid && !out2.exit_success);
        assert!(
            out2.failure_codes
                .contains(&"insufficient_samples".to_owned())
        );
        assert_eq!(
            app2.world()
                .resource::<BenchRunner>()
                .stages_report
                .straight
                .as_ref()
                .unwrap()
                .moving
                .route
                .as_ref()
                .unwrap()
                .laps_completed,
            MAX_MOVING_LAPS
        );

        // 2. 早退（WindowCloseRequested）-> early_exit + incomplete_stages。
        let empty_path = dir.0.join("empty_early.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts_e = BenchHarnessOpts::default();
        opts_e.config.warmup_min_frames = 10;
        opts_e.config.write_artifacts = true;
        opts_e.config.output_path = Some(empty_path.clone());
        let mut app_e = build_headless_bench_app(opts_e, Arc::clone(&outcome));
        for _ in 0..5 {
            step_dt(&mut app_e, DT_60);
        }
        let win = app_e
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app_e.world())
            .unwrap();
        app_e
            .world_mut()
            .write_message(WindowCloseRequested { window: win });
        step_dt(&mut app_e, DT_60);
        let out1 = outcome.lock().unwrap().take().unwrap();
        assert!(
            !out1.is_valid
                && !out1.exit_success
                && out1.termination == TerminationStatus::EarlyExit
        );
        assert!(out1.failure_codes.contains(&"early_exit".to_owned()));
        assert!(out1.failure_codes.contains(&"incomplete_stages".to_owned()));
        assert!(empty_path.is_file());

        // 3. 失焦 / PBR 降级 / 分辨率不匹配 / 受控超时 / 零批次正确性失败 —— 对最小套件 render 同样严格拒绝（无 quick 放宽）。
        let render_cfg = || {
            let mut c = BenchConfig::for_suite(BenchSuite::Render, 4, None);
            c.warmup_secs = 0.03;
            c.warmup_min_frames = 2;
            c.steady_secs = 0.1;
            relax_test_duration_floors(&mut c);
            c.expected_resolution = Some((1280, 720));
            c.write_artifacts = false;
            c
        };

        let (_, out_focus) = run_opts(
            BenchHarnessOpts {
                config: render_cfg(),
                focused: false,
                ..Default::default()
            },
            DT_60,
            600,
        );
        assert!(
            !out_focus.is_valid
                && !out_focus.exit_success
                && out_focus.failure_codes.contains(&"lost_focus".to_owned())
        );

        let (_, out_asset) = run_opts(
            BenchHarnessOpts {
                config: render_cfg(),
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
            },
            DT_60,
            600,
        );
        assert!(
            !out_asset.is_valid
                && !out_asset.exit_success
                && out_asset
                    .failure_codes
                    .contains(&"asset_fallback".to_owned())
        );

        let mut res_cfg = render_cfg();
        res_cfg.expected_resolution = Some((2560, 1440));
        let (_, out_res) = run_opts(
            BenchHarnessOpts {
                config: res_cfg,
                ..Default::default()
            },
            DT_60,
            600,
        );
        assert!(
            !out_res.is_valid
                && !out_res.exit_success
                && out_res
                    .failure_codes
                    .contains(&"resolution_mismatch".to_owned())
        );

        let mut to_cfg = render_cfg();
        to_cfg.steady_secs = 5.0;
        to_cfg.timeout_secs = 0.5;
        let (_, out_to) = run_opts(
            BenchHarnessOpts {
                config: to_cfg,
                ..Default::default()
            },
            DT_60,
            500,
        );
        assert!(
            !out_to.is_valid
                && !out_to.exit_success
                && out_to.termination == TerminationStatus::ControlledTimeout
                && out_to
                    .failure_codes
                    .contains(&"controlled_timeout".to_owned())
        );

        let mut corr_cfg = render_cfg();
        corr_cfg.timeout_secs = 0.3;
        let (_, out_corr) = run_opts(
            BenchHarnessOpts {
                config: corr_cfg,
                visible_mesh: false,
                main_batches: 0,
                ..Default::default()
            },
            DT_60,
            100,
        );
        assert!(
            !out_corr.is_valid
                && !out_corr.exit_success
                && out_corr
                    .failure_codes
                    .contains(&"correctness_failure".to_owned())
        );
    }

    #[test]
    fn gpu_pass_metrics_isolate_warmup_steady_and_moving_stages() {
        use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

        let dir = TempBenchDir::new("gpu_pass_stages");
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
        };

        let warmup_tag = encode_bench_gpu_phase_tag(BenchStage::Warmup, SamplePhase::Warmup, 0);
        let steady_tag = encode_bench_gpu_phase_tag(BenchStage::Steady, SamplePhase::Steady, 0);
        let moving_lap1_tag =
            encode_bench_gpu_phase_tag(BenchStage::Straight, SamplePhase::Moving, 1);
        let moving_lap2_tag =
            encode_bench_gpu_phase_tag(BenchStage::Straight, SamplePhase::Moving, 2);

        let t_base = Instant::now();
        let mut warmup_injected = false;
        let mut steady_count = 0_usize;
        let mut moving_count = 0_usize;
        for step_idx in 0..900 {
            let phase = app_on.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            let t = t_base + Duration::from_millis((step_idx as u64 + 1) * 16);
            match phase {
                BenchPhase::WarmupMeasure if !warmup_injected => {
                    assert_eq!(
                        app_on
                            .world()
                            .resource::<BenchRunner>()
                            .active_gpu_phase_tag(),
                        warmup_tag
                    );
                    warmup_injected = true;
                    push_batch(
                        &mut app_on,
                        t,
                        Some(warmup_tag),
                        &[99.0],
                        &[20.0],
                        &[10.0],
                        5.0,
                    );
                }
                BenchPhase::StableMeasure if steady_count < 8 => {
                    assert_eq!(
                        app_on
                            .world()
                            .resource::<BenchRunner>()
                            .active_gpu_phase_tag(),
                        steady_tag
                    );
                    steady_count += 1;
                    if steady_count <= 4 {
                        push_batch(
                            &mut app_on,
                            t,
                            Some(warmup_tag),
                            &[88.0],
                            &[18.0],
                            &[9.0],
                            4.0,
                        );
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
        let wg = &parsed_on["stages"]["warmup"]["metrics"]["gpu_pass_ms"];
        assert!((wg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 99.0).abs() < 1e-6);

        let sg = &parsed_on["stages"]["steady"]["metrics"]["gpu_pass_ms"];
        assert_eq!(sg["available"].as_bool(), Some(true));
        assert_eq!(sg["discarded_transition_batches"].as_integer(), Some(5));
        assert_eq!(sg["main_opaque_pass"]["samples"].as_integer(), Some(3));
        assert!((sg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 2.2).abs() < 1e-6);

        let mg = &parsed_on["stages"]["straight"]["moving"]["gpu_pass_ms"];
        assert_eq!(mg["discarded_transition_batches"].as_integer(), Some(5));
        assert_eq!(mg["main_opaque_pass"]["samples"].as_integer(), Some(3));
        assert!((mg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 3.4).abs() < 1e-6);
    }

    #[test]
    fn turnaround_and_root_jitter_stages_report_delivery_probes_and_csv_roundtrip() {
        let dir = TempBenchDir::new("turnaround_jitter_roundtrip");
        let report_path = dir.0.join("ta_rj.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Turnaround, BenchStage::RootJitter],
                4,
                None,
            ),
            ..Default::default()
        };
        opts.config.min_moving_samples = 100;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut inj_lru = false;
        for _ in 0..3_500 {
            let (stage, phase, catch_anchor) = {
                let r = app.world().resource::<BenchRunner>();
                (r.current_stage(), r.phase, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if stage == Some(BenchStage::RootJitter)
                && phase == BenchPhase::MovingMeasure
                && !inj_lru
            {
                app.world_mut()
                    .resource_mut::<WorldSyncState>()
                    .gpu_lru_restores_total += 7;
                inj_lru = true;
            }
            if phase == BenchPhase::CatchUpMeasure
                && let Some(anchor) = catch_anchor
            {
                seed_mock_probe_coverage(&mut app, anchor, view_cfg);
            }
            step_dt(&mut app, DT_60);
        }
        assert!(inj_lru);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["meta"]["warmup_included"].as_bool(), Some(false));
        assert!(parsed["stages"].get("warmup").is_none());
        assert!(parsed["stages"].get("steady").is_none());

        let ta = &parsed["stages"]["turnaround"];
        assert!(
            (384.0..385.5).contains(
                &ta["outbound"]["route"]["actual_lap_distance_m"]
                    .as_float()
                    .unwrap()
            )
        );
        assert!(
            (384.0..385.5).contains(
                &ta["return_leg"]["route"]["actual_lap_distance_m"]
                    .as_float()
                    .unwrap()
            )
        );
        assert_eq!(ta["delivery_probe"]["global_settled"].as_bool(), Some(true));
        assert_eq!(
            ta["delivery_probe"]["coverage_recovered"].as_bool(),
            Some(true)
        );

        let rj = &parsed["stages"]["root_jitter"];
        assert_eq!(
            rj["delivery_probe"]["boundary_crossings"].as_integer(),
            Some(ROOT_JITTER_CROSSINGS as i64)
        );
        assert_eq!(
            rj["delivery_probe"]["gpu_lru_restores_during_move"].as_integer(),
            Some(7)
        );
        assert_eq!(
            rj["delivery_probe"]["coverage_recovered"].as_bool(),
            Some(true)
        );

        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        assert!(
            csv_text
                .lines()
                .skip(1)
                .any(|l| l.starts_with("turnaround,outbound,"))
        );
        assert!(
            csv_text
                .lines()
                .skip(1)
                .any(|l| l.starts_with("turnaround,return,"))
        );
        assert!(
            csv_text
                .lines()
                .skip(1)
                .any(|l| l.starts_with("root_jitter,moving,"))
        );
        assert!(
            csv_text
                .lines()
                .skip(1)
                .any(|l| l.starts_with("root_jitter,catch_up,"))
        );
    }

    #[test]
    fn spatial_probe_classifies_all_four_states_against_real_streamer() {
        use world::{LodQuality, LodViewParams};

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
            if let WorldEvent::MeshReady { coord, geometry } = &ev
                && coord.level == 0
                && !geometry.is_empty()
                && surface_l0.is_none()
            {
                surface_l0 = Some((coord.coord, Arc::clone(geometry)));
            }
            sync.test_apply_mesh_event(ev, false);
        }
        sync.test_sync_from_streamer(&streamer);
        let (l0_c, geom_arc) = surface_l0.expect("real streamer yields non-empty L0 surface chunk");
        let surface_pt = [
            (l0_c.x as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
            (l0_c.y as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
            (l0_c.z as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        ];

        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::TargetPrecisionReady
        );
        assert_eq!(
            sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
            SpatialProbeStatus::ValidEmptyAir
        );
        let l1_parent = LodCoord::l0(l0_c).parent();
        sync.seed_test_installed_bytes(l1_parent, 4096);
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );
        sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
        sync.test_apply_mesh_event(
            WorldEvent::MeshReady {
                coord: LodCoord::l0(l0_c),
                geometry: geom_arc,
            },
            true,
        );
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::ValidParentFallback
        );
        sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(l1_parent), false);
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );
        assert_eq!(sync.test_drain_pending_installs(1), 1);
        assert_eq!(
            sync.probe_spatial_point(surface_pt, Some(&streamer)),
            SpatialProbeStatus::TargetPrecisionReady
        );
    }

    #[test]
    fn advance_root_jitter_counts_exact_multi_crossings_during_long_frames() {
        let cam_state = CameraState::from_pose(
            false,
            BenchStage::RootJitter.default_start_pos(),
            CameraState::DEFAULT_YAW,
            CameraState::DEFAULT_PITCH,
        );
        let start_tf = || {
            Transform::from_translation(
                cam_state.local_from_world(BenchStage::RootJitter.default_start_pos()),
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
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(20.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 1);
        assert_eq!(p_adj.jitter_last_side, -1);
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(80.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 1);
        advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(20.0), &mut p_adj);
        assert_eq!(p_adj.jitter_crossings, 2);
        assert_eq!(p_adj.jitter_last_side, 1);
    }

    #[test]
    fn default_bench_output_path_uses_local_benchmarks_decoupled_from_saves() {
        let local_rel = PathBuf::from(".local").join("benchmarks");
        let resolved_default_dir = default_bench_output_dir();
        assert!(resolved_default_dir.ends_with(&local_rel));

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

            for suite in [BenchSuite::Render, BenchSuite::Streaming, BenchSuite::Full] {
                let cfg = BenchConfig::for_suite(suite, 4, None);
                let report_path =
                    cfg.resolve_output_path_in(&default_bench_output_dir_from(&nested));
                assert_eq!(report_path.parent(), Some(expected_dir.as_path()));
                let file_name = report_path.file_name().unwrap().to_str().unwrap();
                assert!(file_name.starts_with(&format!("bench-{}-", suite.as_str())));
                assert!(file_name.ends_with(".toml"));
            }
        }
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
        opts.config = BenchConfig::for_suite(BenchSuite::Render, 3, None);
        opts.config.warmup_secs = 0.05;
        opts.config.warmup_min_frames = 2;
        opts.config.steady_secs = 0.1;
        relax_test_duration_floors(&mut opts.config);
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
        assert_eq!(meta["anti_aliasing_requested"].as_str(), Some("MSAA 4x"));
        assert_eq!(meta["anti_aliasing_effective"].as_str(), Some("MSAA 4x"));
        assert_eq!(meta["msaa_effective"].as_str(), Some("4x"));
        assert_eq!(meta["present_mode"].as_str(), Some("AutoNoVsync"));
        assert_eq!(meta["present_mode_effective"].as_str(), Some("Immediate"));
        assert_eq!(meta["vsync_effective"].as_bool(), Some(false));
        assert_eq!(meta["max_fps_requested"].as_str(), Some("unlimited"));
        assert_eq!(meta["max_fps_effective"].as_str(), Some("unlimited"));
        assert_eq!(meta["frame_rate_capped"].as_bool(), Some(false));
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
        assert_eq!(
            parsed["validity"]["acceptance_eligible"].as_bool(),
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
            resolve_present_mode_from_supported(PresentMode::AutoNoVsync, &[]),
            ResolvedPresentMode::Unknown
        );

        let mk_render_opts = |resolved: ResolvedPresentMode, path: PathBuf| {
            let mut opts = BenchHarnessOpts {
                resolved_present_mode: Some(resolved),
                ..Default::default()
            };
            opts.config = BenchConfig::for_suite(BenchSuite::Render, 4, None);
            opts.config.warmup_secs = 0.03;
            opts.config.warmup_min_frames = 2;
            opts.config.steady_secs = 0.1;
            relax_test_duration_floors(&mut opts.config);
            opts.config.expected_resolution = Some((1280, 720));
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(path);
            opts
        };

        // 1a. AutoNoVsync -> Immediate / Mailbox 通过单一严格门槛。
        for (tag, resolved) in [
            ("immediate", ResolvedPresentMode::Immediate),
            ("mailbox", ResolvedPresentMode::Mailbox),
        ] {
            let path = dir.0.join(format!("autonovsync_{tag}.toml"));
            let (_, out) = run_opts(mk_render_opts(resolved, path.clone()), DT_60, 600);
            assert!(
                out.is_valid && out.exit_success,
                "{tag}: {:?}",
                out.failure_codes
            );
            let parsed = parse_toml(&path);
            assert_eq!(
                parsed["meta"]["present_mode_effective"].as_str(),
                Some(resolved.as_str())
            );
            assert_eq!(parsed["meta"]["frame_rate_capped"].as_bool(), Some(false));
        }

        // 1b. AutoNoVsync 回退至 Fifo -> frame_rate_capped 失败。
        let fifo_path = dir.0.join("fifo_fallback.toml");
        let (_, fifo_out) = run_opts(
            mk_render_opts(ResolvedPresentMode::Fifo, fifo_path.clone()),
            DT_60,
            600,
        );
        assert!(!fifo_out.is_valid && !fifo_out.exit_success);
        assert!(
            fifo_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );

        // 1c. AutoNoVsync 无法确认（Unknown）-> fail-closed 判 present_mode_unconfirmed。
        let unknown_path = dir.0.join("unknown.toml");
        let (_, unknown_out) = run_opts(
            mk_render_opts(ResolvedPresentMode::Unknown, unknown_path),
            DT_60,
            600,
        );
        assert!(!unknown_out.is_valid && !unknown_out.exit_success);
        assert!(
            unknown_out
                .failure_codes
                .contains(&"present_mode_unconfirmed".to_owned())
        );

        // 2. 运行态 max_fps 限帧 -> frame_rate_capped 失败。
        let fps_path = dir.0.join("fps_cap.toml");
        let mut fps_opts = mk_render_opts(ResolvedPresentMode::Immediate, fps_path);
        fps_opts.config.max_fps_requested = MaxFps::from_option(Some(90));
        let (_, fps_out) = run_opts(fps_opts, DT_60, 600);
        assert!(!fps_out.is_valid && !fps_out.exit_success);
        assert!(
            fps_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );

        // 3. surface 重配置期间旧 Immediate 缓存必须失效并捕获 Fifo 回退。
        let reconfig_path = dir.0.join("reconfig_fifo.toml");
        let outcome_rc = Arc::new(Mutex::new(None));
        let mut rc_opts = mk_render_opts(ResolvedPresentMode::Immediate, reconfig_path.clone());
        rc_opts.config.expected_resolution = Some((1920, 1080));
        rc_opts.config.warmup_min_frames = 5;
        let mut app_rc = build_headless_bench_app(rc_opts, Arc::clone(&outcome_rc));
        let mut reconfigured = false;
        for _ in 0..800 {
            let phase = app_rc.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::WarmupMeasure && !reconfigured {
                let new_key = {
                    let mut q = app_rc
                        .world_mut()
                        .query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>();
                    let (entity, mut win) = q.single_mut(app_rc.world_mut()).unwrap();
                    win.resolution =
                        WindowResolution::new(1920, 1080).with_scale_factor_override(1.0);
                    SurfacePresentModeKey::from_window(entity, &win)
                };
                let bridge = app_rc.world().resource::<SharedGpuAdapterDetails>().clone();
                assert_eq!(
                    bridge.resolved_present_mode_for(Some(new_key)),
                    ResolvedPresentMode::Unknown
                );
                assert_eq!(
                    bridge.refresh_present_mode(new_key, true, || ResolvedPresentMode::Fifo),
                    ResolvedPresentMode::Fifo
                );
                reconfigured = true;
            }
            step_dt(&mut app_rc, DT_60);
        }
        assert!(reconfigured);
        let rc_out = outcome_rc.lock().unwrap().take().unwrap();
        assert!(!rc_out.is_valid && !rc_out.exit_success);
        assert!(
            rc_out
                .failure_codes
                .contains(&"frame_rate_capped".to_owned())
        );
        assert!(
            !rc_out
                .failure_codes
                .contains(&"resolution_mismatch".to_owned())
        );
    }

    #[test]
    fn runner_identity_embeds_compile_time_git_metadata_independently_of_cwd() {
        let identity = RunnerIdentity::from_process_env();
        let embedded_commit = env!("VERDANTOR_GIT_COMMIT");
        let embedded_dirty_raw = env!("VERDANTOR_GIT_DIRTY");
        assert!(matches!(embedded_dirty_raw, "true" | "false"));
        let embedded_dirty = embedded_dirty_raw == "true";
        assert_eq!(identity.git_commit, embedded_commit);
        assert_eq!(identity.git_dirty, embedded_dirty);
    }

    #[test]
    fn mid_run_resolution_drift_moving_zero_batches_and_u64_max_seed_are_handled_honestly() {
        let dir = TempBenchDir::new("res_seed");

        // 1. 中段改分辨率再恢复 -> resolution_mismatch。
        let outcome = Arc::new(Mutex::new(None));
        let mut app = build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome));
        let (mut drifted, mut restored) = (false, false);
        for _ in 0..1_200 {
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
        for _ in 0..1_200 {
            let phase = app2.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure && !zeroed {
                app2.world()
                    .resource::<SharedRenderTelemetry>()
                    .0
                    .update_published_metrics(|m| m.main_opaque_batches = 0);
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

        // 3. u64::MAX 种子与非默认起始朝向（yaw/pitch）TOML v3 往返解析且 AutoNoVsync 不伪装为 proven。
        let report_path = dir.0.join("u64_max_seed.toml");
        let mut opts3 = BenchHarnessOpts::default();
        opts3.config.world_seed_requested = u64::MAX;
        opts3.config.start_yaw = -2.15;
        opts3.config.start_pitch = -0.37;
        opts3.config.write_artifacts = true;
        opts3.config.output_path = Some(report_path.clone());
        let (_, out3) = run_opts(opts3, DT_60, 1_200);
        assert!(out3.is_valid, "{:?}", out3.failure_codes);
        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["schema_version"].as_integer(), Some(3));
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
                    apply_view(streamer, &mut sync, cam_pos, driver.delayed_mode);
                    driver.stage = 2;
                }
                BenchPhase::ReturnMeasure
                    if driver.stage == 2 && runner.return_mv.lap_distance_m >= 270.0 =>
                {
                    if driver.delayed_mode {
                        sync.test_drain_pending_installs(usize::MAX);
                    }
                    apply_view(streamer, &mut sync, cam_pos, false);
                    driver.stage = 3;
                }
                BenchPhase::ReturnMeasure
                    if driver.stage == 3 && runner.return_mv.lap_distance_m >= 360.0 =>
                {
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
                .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
        }

        let dir = TempBenchDir::new("delayed_vs_normal");
        let run_case = |tag: &str, delayed_mode: bool, move_dt_ns: u64| -> toml::Value {
            let report_path = dir.0.join(format!("{tag}.toml"));
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts {
                config: BenchConfig::for_stages(
                    "custom".to_owned(),
                    vec![BenchStage::Turnaround],
                    1,
                    Some(48.0),
                ),
                ..Default::default()
            };
            opts.config.view_config = ViewConfig {
                radius_chunks: 4,
                lod_max: 1,
                lod_quality: LodQuality::Low,
            };
            relax_test_duration_floors(&mut opts.config);
            opts.config.min_moving_samples = 100;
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
            app.world_mut()
                .resource_mut::<WorldSyncState>()
                .test_apply_mesh_event(
                    world::WorldEvent::MeshUnloaded(LodCoord::new(0, ChunkCoord::new(0, 0, 0))),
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

        let normal = run_case("normal", false, 12_000_000);
        let delayed = run_case("delayed", true, 6_000_000);

        let normal_p50 = normal["stages"]["turnaround"]["moving"]["frame_time_ms"]["p50_ms"]
            .as_float()
            .unwrap();
        let delayed_p50 = delayed["stages"]["turnaround"]["moving"]["frame_time_ms"]["p50_ms"]
            .as_float()
            .unwrap();
        assert!(
            delayed_p50 < normal_p50,
            "delayed must appear faster in frame time ({delayed_p50} vs {normal_p50})"
        );

        let n_dp = &normal["stages"]["turnaround"]["delivery_probe"];
        let d_dp = &delayed["stages"]["turnaround"]["delivery_probe"];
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

        assert_eq!(
            sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
            SpatialProbeStatus::ValidEmptyAir
        );
        assert_eq!(
            sync.probe_spatial_point([8.0, -40.0, 8.0], Some(&streamer)),
            SpatialProbeStatus::TargetPrecisionReady
        );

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
        use voxel::BlockId;
        use world::{
            LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator,
            WorldStorage,
        };

        let dir = TempBenchDir::new("persisted_sky_probe");
        let generator = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let sky_coord = ChunkCoord::new(0, 20, 0);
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

        assert!(streamer.chunk(sky_coord).is_none());
        let edited_pt = [2.25_f32, 322.25_f32, 2.25_f32];
        let (desired, _, _, _, is_point_air) = streamer.probe_point_coverage(edited_pt);
        assert!(desired.is_none());
        assert!(!is_point_air);
        assert_eq!(
            sync.probe_spatial_point(edited_pt, Some(&streamer)),
            SpatialProbeStatus::MissingOrOverlapping
        );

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
                for pt in build_spatial_probe_points(cam_pos, *view_config) {
                    if pt[1] >= 48.0 {
                        continue;
                    }
                    let c = ChunkCoord::new(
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
                .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
        }

        let dir = TempBenchDir::new("settled_unrecovered");
        let report_path = dir.0.join("unrecovered.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Turnaround],
                1,
                Some(48.0),
            ),
            ..Default::default()
        };
        opts.config.view_config = ViewConfig {
            radius_chunks: 4,
            lod_max: 1,
            lod_quality: LodQuality::Low,
        };
        relax_test_duration_floors(&mut opts.config);
        opts.config.min_moving_samples = 100;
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
                world::WorldEvent::MeshUnloaded(LodCoord::new(0, ChunkCoord::new(0, 0, 0))),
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
        let dp = &parsed["stages"]["turnaround"]["delivery_probe"];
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
        run_until_done(&mut app, DT_60, 1_000);
        let parsed = parse_toml(&report_path);
        assert_eq!(
            parsed["stages"]["steady"]["metrics"]["gpu_pass_ms"]["available"].as_bool(),
            Some(false)
        );
        let expected_reason = if cfg!(feature = "gpu-timing") {
            "timestamp_query_unsupported"
        } else {
            "gpu_timing_feature_disabled"
        };
        assert_eq!(
            parsed["stages"]["steady"]["metrics"]["gpu_pass_ms"]["missing_reason"].as_str(),
            Some(expected_reason)
        );

        #[cfg(feature = "gpu-timing")]
        {
            use bevy::app::SubApp;

            let mut render_probe_app = App::new();
            render_probe_app.insert_sub_app(RenderApp, SubApp::new());
            render_probe_app.add_plugins(BenchPlugin {
                config: BenchConfig::for_suite(BenchSuite::Render, 0, None),
                content: ContentRegistry::builtin_core_arc(),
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
    fn single_strict_gate_rejects_shortened_steady_warmup_only_and_marks_max_throughput_non_acceptance()
     {
        let dir = TempBenchDir::new("strict_gate_bypasses");

        // 1. 强行缩短 steady_secs=0.001（绕过 CLI）：single_strict 运行时下限必须判 insufficient_samples。
        let mut short_opts = BenchHarnessOpts {
            config: BenchConfig::for_stages("custom".to_owned(), vec![BenchStage::Steady], 4, None),
            ..Default::default()
        };
        short_opts.config.steady_secs = 0.001;
        short_opts.config.expected_resolution = Some((1280, 720));
        short_opts.config.write_artifacts = false;
        let (_, short_out) = run_opts(short_opts, DT_60, 200);
        assert!(!short_out.is_valid && !short_out.exit_success);
        assert!(
            short_out
                .failure_codes
                .contains(&"insufficient_samples".to_owned()),
            "shortened steady must fail with insufficient_samples: {:?}",
            short_out.failure_codes
        );

        // 2. 强行构造仅含 warmup 的配置（绕过 CLI）：运行时必须判 no_measured_stages 拒绝放行。
        let mut wu_opts = BenchHarnessOpts {
            config: BenchConfig::for_stages("custom".to_owned(), vec![BenchStage::Warmup], 4, None),
            ..Default::default()
        };
        wu_opts.config.warmup_secs = 0.03;
        wu_opts.config.warmup_min_frames = 2;
        relax_test_duration_floors(&mut wu_opts.config);
        wu_opts.config.expected_resolution = Some((1280, 720));
        wu_opts.config.write_artifacts = false;
        let (_, wu_out) = run_opts(wu_opts, DT_60, 200);
        assert!(!wu_out.is_valid && !wu_out.exit_success);
        assert!(
            wu_out
                .failure_codes
                .contains(&"no_measured_stages".to_owned()),
            "warmup-only must fail with no_measured_stages: {:?}",
            wu_out.failure_codes
        );

        // 3. max_throughput=true 时技术指标有效但 acceptance_eligible 必须为 false（供外层 runner 默认拦截）。
        let mt_path = dir.0.join("max_throughput.toml");
        let mut mt_opts = BenchHarnessOpts {
            config: BenchConfig::for_suite(BenchSuite::Render, 4, None),
            ..Default::default()
        };
        mt_opts.config.warmup_secs = 0.03;
        mt_opts.config.warmup_min_frames = 2;
        mt_opts.config.steady_secs = 0.1;
        relax_test_duration_floors(&mut mt_opts.config);
        mt_opts.config.max_throughput = true;
        mt_opts.config.expected_resolution = Some((1280, 720));
        mt_opts.config.write_artifacts = true;
        mt_opts.config.output_path = Some(mt_path.clone());
        let (_, mt_out) = run_opts(mt_opts, DT_60, 400);
        assert!(mt_out.is_valid && mt_out.exit_success);
        let parsed = parse_toml(&mt_path);
        assert_eq!(parsed["meta"]["burst_load_budget"].as_bool(), Some(true));
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
        assert_eq!(
            parsed["validity"]["acceptance_eligible"].as_bool(),
            Some(false)
        );
    }

    #[test]
    fn persist_stage_b_blocking_clock_does_not_leak_into_next_stage_cold_load_and_enforces_timeout()
    {
        let dir = TempBenchDir::new("persist_clock_and_despawn");

        // 1. persist -> steady 跨阶段衔接：
        //    - 无同帧重复 despawn；
        //    - Stage B 阻塞时间准确计入 persist.wall_ms（>= Stage B 各子段之和），不泄漏到 steady.in_process_cold_load.wall_ms。
        let report_path = dir.0.join("persist_then_steady.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Persist, BenchStage::Steady],
                1,
                None,
            ),
            visible_mesh: false,
            ..Default::default()
        };
        opts.config.view_config = ViewConfig {
            radius_chunks: 2,
            lod_max: 1,
            lod_quality: world::LodQuality::Low,
        };
        opts.config.steady_secs = 0.05;
        relax_test_duration_floors(&mut opts.config);
        opts.config.edit_interval_frames = 1;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let content = ContentRegistry::builtin_core_arc();
        let generator =
            TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
        let streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        )
        .with_content(Arc::clone(&content));
        app.insert_non_send(StreamerHost::from_streamer(streamer))
            .add_systems(
                Update,
                drive_real_streamer_sync_test.in_set(ClientStep::Stream),
            );

        run_until_done(&mut app, DT_60, 2_000);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            out.is_valid && out.exit_success,
            "persist -> steady must succeed cleanly: {:?}",
            out.failure_codes
        );
        let parsed = parse_toml(&report_path);
        let pe = &parsed["stages"]["persist"];
        let stage_b_sum = pe["flush_close_ms"].as_float().unwrap()
            + pe["reopen_ms"].as_float().unwrap()
            + pe["reboot_reload_ms"].as_float().unwrap()
            + pe["evict_384m_reload_ms"].as_float().unwrap();
        let persist_wall = pe["wall_ms"].as_float().unwrap();
        assert!(
            persist_wall + 1.0 >= stage_b_sum,
            "persist.wall_ms ({persist_wall:.2}) must include blocking Stage B ({stage_b_sum:.2})"
        );
        let steady_cold_wall = parsed["stages"]["steady"]["in_process_cold_load"]["wall_ms"]
            .as_float()
            .unwrap();
        // steady 在无头 3 帧 settle 下 cold_load 应为 ~50ms（3 * 16.67ms），绝不应吸收 persist Stage B 的阻塞时长。
        assert!(
            steady_cold_wall < 120.0,
            "steady in_process_cold_load.wall_ms ({steady_cold_wall:.2}) leaked persist Stage B blocking time ({stage_b_sum:.2})"
        );

        // 2. persist Stage B 阻塞后超出 timeout_secs 时，必须立即在切换前触发 controlled_timeout（不继续启动 steady）。
        let to_path = dir.0.join("persist_post_stage_b_timeout.toml");
        let outcome_to = Arc::new(Mutex::new(None));
        let mut opts_to = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Persist, BenchStage::Steady],
                1,
                None,
            ),
            visible_mesh: false,
            ..Default::default()
        };
        opts_to.config.view_config = ViewConfig {
            radius_chunks: 2,
            lod_max: 1,
            lod_quality: world::LodQuality::Low,
        };
        opts_to.config.steady_secs = 0.05;
        relax_test_duration_floors(&mut opts_to.config);
        opts_to.config.edit_interval_frames = 1;
        opts_to.config.expected_resolution = Some((1280, 720));
        opts_to.config.write_artifacts = true;
        opts_to.config.output_path = Some(to_path.clone());

        let mut app_to = build_headless_bench_app(opts_to, Arc::clone(&outcome_to));
        let generator2 =
            TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
        let streamer2 = WorldStreamer::new(
            generator2,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        )
        .with_content(Arc::clone(&content));
        app_to
            .insert_non_send(StreamerHost::from_streamer(streamer2))
            .add_systems(
                Update,
                drive_real_streamer_sync_test.in_set(ClientStep::Stream),
            );
        let mut tightened_timeout = false;
        for _ in 0..2_000 {
            let (phase, cooldown, pending_none, clock_ns) = {
                let r = app_to.world().resource::<BenchRunner>();
                (
                    r.phase,
                    r.persist_exec.cooldown_left,
                    r.persist_exec.pending.is_none(),
                    r.test_clock_ns.unwrap_or(0),
                )
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::PersistWaitFinish
                && cooldown <= 1
                && pending_none
                && !tightened_timeout
            {
                // 把总超时收紧到比当前虚拟时钟高 20ms：进入收口帧时尚未超时，但真实 Stage B 阻塞后必然超时。
                let mut r = app_to.world_mut().resource_mut::<BenchRunner>();
                r.config.timeout_secs = (clock_ns as f64 / 1_000_000_000.0) + 0.020;
                tightened_timeout = true;
            }
            step_dt(&mut app_to, DT_60);
        }
        assert!(tightened_timeout);
        let out_to = outcome_to.lock().unwrap().take().unwrap();
        assert_eq!(out_to.termination, TerminationStatus::ControlledTimeout);
        assert!(
            out_to
                .failure_codes
                .contains(&"controlled_timeout".to_owned())
        );
        let parsed_to = parse_toml(&to_path);
        assert!(parsed_to["stages"].get("steady").is_none());
    }

    #[test]
    fn stage_init_failure_aborts_immediately_without_stale_phase_contamination() {
        let dir = TempBenchDir::new("stage_init_fail");
        let report_path = dir.0.join("persist_init_fail.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Persist],
                4,
                None,
            ),
            ..Default::default()
        };
        opts.config.warmup_secs = 0.03;
        opts.config.warmup_min_frames = 2;
        opts.config.steady_secs = 0.05;
        relax_test_duration_floors(&mut opts.config);
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.world_mut()
            .resource_mut::<BenchRunner>()
            .test_fail_persist_dir = true;
        run_until_done(&mut app, DT_60, 400);

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(!out.is_valid && !out.exit_success);
        assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
        assert!(
            out.failure_codes.contains(&"incomplete_stages".to_owned())
                && out
                    .failure_codes
                    .contains(&"persist_integrity_failed".to_owned()),
            "unexpected failure codes: {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        assert_eq!(
            parsed["validity"]["all_stages_completed"].as_bool(),
            Some(false)
        );
        let completed: Vec<&str> = parsed["stages_completed"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(
            completed,
            vec!["warmup", "steady"],
            "failed persist stage must NOT be marked completed"
        );
        assert_eq!(
            parsed["stages"]["steady"]["cold_load_kind"].as_str(),
            Some("reused_from_warmup")
        );
        assert_eq!(
            parsed["stages"]["persist"]["world_reset_before_stage"].as_bool(),
            Some(false)
        );
        assert_eq!(
            parsed["stages"]["persist"]["cold_load_kind"].as_str(),
            Some("init_failed"),
            "failed persist init after warmup->steady must NOT retain stale reused_from_warmup label"
        );
        assert_eq!(
            parsed["stages"]["persist"]["integrity_passed"].as_bool(),
            Some(false)
        );
        assert!(
            parsed["stages"]["persist"]["error"]
                .as_str()
                .unwrap()
                .contains("simulated persist temp dir creation failure")
        );

        // 严禁残留旧状态在下一帧写出 stage=persist 的污染 CSV 行！
        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        assert!(
            !csv_text.lines().skip(1).any(|l| l.starts_with("persist,")),
            "failed persist stage must emit zero contaminated CSV rows:\n{csv_text}"
        );
    }

    #[test]
    fn render_batch_telemetry_epoch_and_frame_seq_gating_prevents_cross_stage_leakage() {
        let dir = TempBenchDir::new("render_batch_epoch_gating");
        let report_path = dir.0.join("epoch_gating.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Straight],
                4,
                Some(48.0),
            ),
            ..Default::default()
        };
        opts.config.warmup_secs = 0.05;
        opts.config.warmup_min_frames = 3;
        opts.config.steady_secs = 0.15;
        opts.config.min_moving_samples = 10;
        relax_test_duration_floors(&mut opts.config);
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        // 模拟真实 RenderApp 激活状态（开启严格的 metrics_frame_seq 与 metrics_world_epoch 门禁）。
        app.world()
            .resource::<SharedGpuAdapterDetails>()
            .0
            .has_render_app
            .store(true, Ordering::Release);

        // 模拟流水线渲染线程 1 帧延迟回写：(last_frame_seq, last_world_epoch, last_batches)。
        let mut pipelined_last: Option<(u64, u64, usize)> = None;
        let mut warmup_spike_injected = false;

        for _ in 0..1_200 {
            let (stage, phase, sync_epoch) = {
                let r = app.world().resource::<BenchRunner>();
                let sync = app.world().resource::<WorldSyncState>();
                (r.current_stage(), r.phase, sync.world_epoch())
            };
            if phase == BenchPhase::Done {
                break;
            }

            // 本帧主世界执行前，RenderApp 刚完成“上一帧”的 collect_render_metrics 与 render_cpu 回签。
            if let Some((prev_seq, prev_epoch, prev_batches)) = pipelined_last {
                let t = &app.world().resource::<SharedRenderTelemetry>().0;
                t.update_published_metrics(|m| {
                    m.main_opaque_batches = prev_batches;
                    m.metrics_world_epoch = prev_epoch;
                    m.metrics_frame_seq = prev_seq;
                });
                if prev_seq > 0 {
                    t.push_render_cpu_sample(prev_seq, 2_000_000);
                }
            }

            // 在 Warmup 的测量帧注入 99 批次极端尖刺；由于 1 帧流水线延迟，该尖刺会在进入 Steady 的第一帧才出现在 telemetry 中。
            let current_batches =
                if stage == Some(BenchStage::Warmup) && phase == BenchPhase::WarmupMeasure {
                    warmup_spike_injected = true;
                    99
                } else {
                    1
                };

            step_dt(&mut app, DT_60);

            let current_seq = app.world().resource::<BenchRunner>().current_frame_seq;
            pipelined_last = Some((current_seq, sync_epoch, current_batches));
        }

        assert!(warmup_spike_injected);
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

        let parsed = parse_toml(&report_path);
        assert_eq!(
            parsed["stages"]["warmup"]["metrics"]["main_opaque_batches_max"].as_integer(),
            Some(99),
            "warmup must observe its own 99-batch spike"
        );
        assert_eq!(
            parsed["stages"]["steady"]["metrics"]["main_opaque_batches_max"].as_integer(),
            Some(1),
            "steady must reject pipelined stale warmup 99-batch spike via metrics_frame_seq"
        );
        assert_eq!(
            parsed["stages"]["straight"]["moving"]["main_opaque_batches_max"].as_integer(),
            Some(1),
            "straight must reject stale previous-epoch batches via metrics_world_epoch"
        );
    }

    #[test]
    fn delayed_render_telemetry_leaves_mismatched_steady_csv_batches_empty_instead_of_copying_warmup()
     {
        let dir = TempBenchDir::new("delayed_render_csv");
        let report_path = dir.0.join("delayed_csv.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_suite(BenchSuite::Render, 4, None),
            ..Default::default()
        };
        opts.config.warmup_secs = 0.05;
        opts.config.warmup_min_frames = 3;
        opts.config.steady_secs = 0.15;
        relax_test_duration_floors(&mut opts.config);
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        app.world()
            .resource::<SharedGpuAdapterDetails>()
            .0
            .has_render_app
            .store(true, Ordering::Release);

        // 构造一个 2 帧深度渲染管线延迟队列：当 Steady 首行（frame_seq = A）落盘时，
        // telemetry 中仍是 Warmup 末帧（frame_seq = A - 1，99/77 批次），随后恢复到严格对齐（frame_seq == A+k）。
        let mut pipelined_last: Option<(u64, u64, usize, usize)> = None;
        let mut delayed_first_steady_row = false;
        let mut held_steady_frame_seq: Option<u64> = None;

        for _ in 0..800 {
            let (stage, phase, sync_epoch) = {
                let r = app.world().resource::<BenchRunner>();
                let sync = app.world().resource::<WorldSyncState>();
                (r.current_stage(), r.phase, sync.world_epoch())
            };
            if phase == BenchPhase::Done {
                break;
            }

            // 在 Steady 首条测量帧（StableMeasure 第一帧）故意滞后 1 帧，不覆盖上一帧 Warmup 的 99/77 批次快照。
            let hold_render_update = stage == Some(BenchStage::Steady)
                && phase == BenchPhase::StableMeasure
                && !delayed_first_steady_row;
            if hold_render_update {
                delayed_first_steady_row = true;
                // 此时 runner.current_frame_seq 正好等于即将写入 Steady 首行的 diag_seq (= A)。
                held_steady_frame_seq =
                    Some(app.world().resource::<BenchRunner>().current_frame_seq);
            } else if let Some((prev_seq, prev_epoch, prev_main, prev_shadow)) = pipelined_last {
                let t = &app.world().resource::<SharedRenderTelemetry>().0;
                t.update_published_metrics(|m| {
                    m.main_opaque_batches = prev_main;
                    m.shadow_batches = prev_shadow;
                    m.metrics_world_epoch = prev_epoch;
                    m.metrics_frame_seq = prev_seq;
                });
                if prev_seq > 0 {
                    t.push_render_cpu_sample(prev_seq, 2_000_000);
                }
            }

            let (cur_main, cur_shadow) =
                if stage == Some(BenchStage::Warmup) && phase == BenchPhase::WarmupMeasure {
                    (99, 77)
                } else {
                    (1, 4)
                };

            step_dt(&mut app, DT_60);

            let current_seq = app.world().resource::<BenchRunner>().current_frame_seq;
            pipelined_last = Some((current_seq, sync_epoch, cur_main, cur_shadow));
        }

        assert!(delayed_first_steady_row);
        let held_seq = held_steady_frame_seq.expect("captured delayed steady frame_seq");
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        let mut saw_empty_delayed_row = false;
        let mut saw_matched_steady_row = false;
        for line in csv_text.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            if cols[0] == "steady" {
                let row_seq: u64 = cols[3].parse().unwrap();
                let main_col = cols[19];
                let shadow_col = cols[20];
                assert_ne!(
                    main_col, "99",
                    "steady CSV row must NEVER inherit warmup 99-batch spike: {line}"
                );
                assert_ne!(
                    shadow_col, "77",
                    "steady CSV row must NEVER inherit warmup 77-shadow-batch spike: {line}"
                );
                if row_seq == held_seq {
                    assert!(
                        main_col.is_empty() && shadow_col.is_empty(),
                        "delayed steady row seq={row_seq} must leave main/shadow batches empty, got ({main_col:?}, {shadow_col:?})"
                    );
                    saw_empty_delayed_row = true;
                } else if main_col == "1" && shadow_col == "4" {
                    saw_matched_steady_row = true;
                }
            }
        }
        assert!(
            saw_empty_delayed_row,
            "must observe empty batch columns on delayed steady row seq={held_seq}"
        );
        assert!(
            saw_matched_steady_row,
            "must observe matched (1, 4) batch columns once render telemetry catches up"
        );
    }

    #[test]
    fn explore_stage_advances_1500m_unidirectionally_with_catch_up_and_strict_toml_csv_alignment() {
        let dir = TempBenchDir::new("explore_stage_full");
        let report_path = dir.0.join("explore_custom.toml");
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Explore],
                4,
                None,
            ),
            ..Default::default()
        };
        opts.config.warmup_secs = 0.05;
        opts.config.warmup_min_frames = 3;
        relax_test_duration_floors(&mut opts.config);
        opts.config.min_moving_samples = 100;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut explore_catch_up_seeded = false;
        let mut prev_pos: Option<[f64; 3]> = None;
        let forward = bench_flight_forward();
        for _ in 0..3_000 {
            let (stage, phase, catch_anchor) = {
                let r = app.world().resource::<BenchRunner>();
                (r.current_stage(), r.phase, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if stage == Some(BenchStage::Explore)
                && phase == BenchPhase::CatchUpMeasure
                && !explore_catch_up_seeded
                && let Some(anchor) = catch_anchor
            {
                seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                explore_catch_up_seeded = true;
            }
            step_dt(&mut app, DT_60);
            let (stage_after, phase_after) = {
                let r = app.world().resource::<BenchRunner>();
                (r.current_stage(), r.phase)
            };
            if stage_after == Some(BenchStage::Explore) && phase_after == BenchPhase::MovingMeasure
            {
                let translation = app
                    .world_mut()
                    .query_filtered::<&Transform, With<FlyCamera>>()
                    .single(app.world())
                    .unwrap()
                    .translation;
                let pos = app
                    .world()
                    .resource::<CameraState>()
                    .world_meters(translation);
                if let Some(p0) = prev_pos {
                    let delta = Vec3::new(
                        (pos[0] - p0[0]) as f32,
                        (pos[1] - p0[1]) as f32,
                        (pos[2] - p0[2]) as f32,
                    );
                    assert!(
                        delta.dot(forward) >= -1e-4,
                        "explore stage must advance strictly unidirectionally along bench_flight_forward"
                    );
                }
                prev_pos = Some(pos);
            }
        }
        assert!(explore_catch_up_seeded, "explore stage must enter catch-up");

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

        let toml_raw = fs::read_to_string(&report_path).unwrap();
        assert!(
            !toml_raw.contains("\"\"\"") && !toml_raw.contains("'''"),
            "TOML v3 output must not emit triple-quoted multi-line strings"
        );
        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["schema_version"].as_integer(), Some(3));
        assert_eq!(
            parsed["quality_standard"].as_str(),
            Some(QUALITY_STANDARD_SINGLE_STRICT)
        );
        assert_eq!(
            parsed["meta"]["world_resets_performed"].as_integer(),
            Some(1),
            "warmup -> explore must reset world cleanly before explore"
        );

        let ex = &parsed["stages"]["explore"];
        assert_eq!(ex["world_reset_before_stage"].as_bool(), Some(true));
        assert_eq!(
            ex["cold_load_kind"].as_str(),
            Some("in_process_engine_reset_cold_load")
        );
        assert!(ex.get("in_process_cold_load").is_some());
        assert!(
            (ex["target_distance_m"].as_float().unwrap() - f64::from(EXPLORE_TARGET_DISTANCE_M))
                .abs()
                < 1e-4
        );
        assert!(
            (ex["segment_distance_m"].as_float().unwrap() - f64::from(EXPLORE_SEGMENT_DISTANCE_M))
                .abs()
                < 1e-4
        );
        assert_eq!(
            ex["segment_count_target"].as_integer(),
            Some(EXPLORE_SEGMENT_COUNT as i64)
        );

        let moving_frames = ex["moving"]["frames"].as_integer().unwrap() as usize;
        let catch_up_frames = ex["catch_up"]["frames"].as_integer().unwrap() as usize;
        assert!(moving_frames >= 100);
        assert!(catch_up_frames >= 1);
        assert!(
            ex["moving"]["frame_time_ms"]["p50_ms"]
                .as_float()
                .unwrap()
                .is_finite()
        );
        assert!(
            ex["moving"]["frame_time_ms"]["p99_ms"]
                .as_float()
                .unwrap()
                .is_finite()
        );
        assert!(
            ex["catch_up"]["frame_time_ms"]["p99_ms"]
                .as_float()
                .unwrap()
                .is_finite()
        );
        assert_eq!(
            ex["moving"]["route"]["completed_route"].as_bool(),
            Some(true)
        );
        assert!(
            ex["moving"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
                >= f64::from(EXPLORE_TARGET_DISTANCE_M)
        );
        assert_eq!(
            ex["delivery_probe"]["coverage_recovered"].as_bool(),
            Some(true)
        );
        assert_eq!(ex["delivery_probe"]["global_settled"].as_bool(), Some(true));
        assert!(ex["delivery_probe"]["move_end"].is_table());
        assert!(ex["delivery_probe"]["catch_up_end"].is_table());

        // 分段数量、距离区间与总帧数守恒（不含冷载与追赶帧）。
        let segs = ex["segments"].as_array().expect("explore segments array");
        assert_eq!(segs.len(), EXPLORE_SEGMENT_COUNT);
        let mut seg_frame_sum = 0_usize;
        for (i, seg) in segs.iter().enumerate() {
            assert_eq!(seg["index"].as_integer(), Some(i as i64));
            let f = seg["frames"].as_integer().unwrap() as usize;
            assert!(f > 0, "segment {i} must contain moving frames");
            seg_frame_sum += f;
            let start_d = seg["start_distance_m"].as_float().unwrap();
            let end_d = seg["end_distance_m"].as_float().unwrap();
            assert!((start_d - (i as f64 * f64::from(EXPLORE_SEGMENT_DISTANCE_M))).abs() < 1e-4);
            assert!(
                (end_d - ((i + 1) as f64 * f64::from(EXPLORE_SEGMENT_DISTANCE_M))).abs() < 1e-4
            );
        }
        assert_eq!(
            seg_frame_sum, moving_frames,
            "sum of segment frames must equal explore.moving.frames (excluding cold load & catch-up)"
        );

        let decay = &ex["decay"];
        assert_eq!(
            decay["target_segments"].as_integer(),
            Some(EXPLORE_SEGMENT_COUNT as i64)
        );
        assert_eq!(
            decay["populated_segments"].as_integer(),
            Some(EXPLORE_SEGMENT_COUNT as i64)
        );
        assert!(
            decay["frame_p99_slope_ms_per_km"].as_float().unwrap().abs() < 1e-6,
            "constant 60Hz frame time must yield ~0 ms/km P99 slope"
        );

        // .frames.csv 对齐 bench_ab.ps1 约定的 stage=explore, phase=moving / catch_up 计数。
        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        let mut csv_moving = 0_usize;
        let mut csv_catch_up = 0_usize;
        for line in csv_text.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            if cols[0] == "explore" {
                match cols[1] {
                    "moving" => csv_moving += 1,
                    "catch_up" => csv_catch_up += 1,
                    other => panic!("unexpected explore CSV phase: {other}"),
                }
            }
        }
        assert_eq!(csv_moving, moving_frames);
        assert_eq!(csv_catch_up, catch_up_frames);
    }

    #[test]
    fn explore_decay_summary_covers_flat_degrading_memory_growth_plateau_and_edge_cases() {
        const MIB: usize = 1024 * 1024;

        // 1. 平稳零斜率 + 内存平台期：P99 恒定 8.0ms，CPU 恒定 2.5ms，体素/显存恒定 64MiB / 32MiB。
        let mut flat = ExploreSegmentTracker::new(1500.0, 300.0);
        for seg in 0..5 {
            for k in 0..20 {
                let dist = seg as f32 * 300.0 + k as f32 * 10.0;
                flat.record_frame(dist, 8.0, Some(2.5), 64 * MIB, 1200, 32 * MIB, 16 * MIB);
            }
        }
        let (flat_segs, flat_decay) = flat.finalize();
        assert_eq!(flat_segs.len(), 5);
        assert_eq!(flat_decay.populated_segments, 5);
        assert!(flat_decay.frame_p99_slope_ms_per_km.unwrap().abs() < 1e-9);
        assert!(flat_decay.frame_p99_slope_ms_per_segment.unwrap().abs() < 1e-9);
        assert!(flat_decay.frame_p99_first_to_last_delta_ms.unwrap().abs() < 1e-9);
        assert!(flat_decay.main_cpu_p99_slope_ms_per_km.unwrap().abs() < 1e-9);
        assert_eq!(flat_decay.voxel_bytes_first_to_last_delta, Some(0));
        assert_eq!(flat_decay.voxel_bytes_second_half_delta, Some(0));
        assert!((flat_decay.voxel_bytes_last_to_first_ratio.unwrap() - 1.0).abs() < 1e-9);
        assert!((flat_decay.voxel_bytes_peak_to_first_ratio.unwrap() - 1.0).abs() < 1e-9);
        assert!(flat_decay.voxel_mib_slope_per_km.unwrap().abs() < 1e-9);
        assert_eq!(flat_decay.gpu_resident_bytes_second_half_delta, Some(0));
        assert!((flat_decay.gpu_resident_bytes_last_to_first_ratio.unwrap() - 1.0).abs() < 1e-9);
        assert!(flat_decay.gpu_resident_mib_slope_per_km.unwrap().abs() < 1e-9);

        // 2. 线性退化正斜率 + 内存/显存持续增长：
        // 每段 300m（0.3km）帧时 +0.6ms（+2.0 ms/km），CPU +0.3ms（+1.0 ms/km），
        // 体素每段 +6 MiB（+20.0 MiB/km），GPU 显存每段 +3 MiB（+10.0 MiB/km）。
        let mut degrading = ExploreSegmentTracker::new(1500.0, 300.0);
        for seg in 0..5 {
            let dt = 8.0 + seg as f64 * 0.6;
            let cpu = 2.0 + seg as f64 * 0.3;
            let voxel = (50 + seg * 6) * MIB;
            let gpu = (20 + seg * 3) * MIB;
            let cache = (10 + seg * 2) * MIB;
            for k in 0..10 {
                let dist = seg as f32 * 300.0 + k as f32 * 20.0;
                degrading.record_frame(dist, dt, Some(cpu), voxel, 1000 + seg * 100, gpu, cache);
            }
        }
        let (_, deg_decay) = degrading.finalize();
        assert!((deg_decay.frame_p99_slope_ms_per_km.unwrap() - 2.0).abs() < 1e-6);
        assert!((deg_decay.frame_p99_slope_ms_per_segment.unwrap() - 0.6).abs() < 1e-6);
        assert!((deg_decay.frame_p99_first_to_last_delta_ms.unwrap() - 2.4).abs() < 1e-6);
        assert!((deg_decay.main_cpu_p99_slope_ms_per_km.unwrap() - 1.0).abs() < 1e-6);
        assert!((deg_decay.main_cpu_p99_slope_ms_per_segment.unwrap() - 0.3).abs() < 1e-6);
        assert!((deg_decay.voxel_mib_slope_per_km.unwrap() - 20.0).abs() < 1e-6);
        assert_eq!(
            deg_decay.voxel_bytes_first_to_last_delta,
            Some((24 * MIB) as i64)
        );
        assert_eq!(
            deg_decay.voxel_bytes_second_half_delta,
            Some((12 * MIB) as i64)
        );
        assert!((deg_decay.voxel_bytes_last_to_first_ratio.unwrap() - (74.0 / 50.0)).abs() < 1e-6);
        assert!((deg_decay.gpu_resident_mib_slope_per_km.unwrap() - 10.0).abs() < 1e-6);
        assert_eq!(
            deg_decay.gpu_resident_bytes_second_half_delta,
            Some((6 * MIB) as i64)
        );
        assert!(
            (deg_decay.gpu_resident_bytes_peak_to_first_ratio.unwrap() - (32.0 / 20.0)).abs()
                < 1e-6
        );
        assert_eq!(
            deg_decay.cpu_mesh_cache_bytes_second_half_delta,
            Some((4 * MIB) as i64)
        );

        // 3. 边界：0 段 / 1 段 / 首段零字节 / 非有限值输入必须安全省略且零 NaN/Inf。
        let empty = ExploreSegmentTracker::default();
        let (empty_segs, empty_decay) = empty.finalize();
        assert!(empty_segs.is_empty());
        assert_eq!(empty_decay.target_segments, EXPLORE_SEGMENT_COUNT);
        assert_eq!(empty_decay.populated_segments, 0);
        assert!(empty_decay.frame_p99_slope_ms_per_km.is_none());
        assert!(empty_decay.main_cpu_p99_slope_ms_per_km.is_none());
        assert!(empty_decay.voxel_bytes_first_end.is_none());
        assert!(empty_decay.gpu_resident_bytes_last_to_first_ratio.is_none());

        let mut single = ExploreSegmentTracker::new(1500.0, 300.0);
        single.record_frame(10.0, 9.0, Some(3.0), 0, 0, 0, 0);
        single.record_frame(20.0, f64::NAN, Some(f64::INFINITY), 0, 0, 0, 0);
        let (single_segs, single_decay) = single.finalize();
        assert_eq!(single_segs[0].frames, 1);
        assert_eq!(single_segs[0].main_cpu_samples, 1);
        assert_eq!(single_decay.populated_segments, 1);
        assert!(single_decay.frame_p99_slope_ms_per_km.is_none());
        assert!(single_decay.frame_p99_first_to_last_delta_ms.is_none());
        assert!(single_decay.main_cpu_p99_slope_ms_per_km.is_none());
        assert!(single_decay.voxel_bytes_first_to_last_delta.is_none());
        assert!(single_decay.voxel_bytes_last_to_first_ratio.is_none());
        assert!(single_decay.voxel_bytes_peak_to_first_ratio.is_none());
        assert!(
            single_decay
                .gpu_resident_bytes_peak_to_first_ratio
                .is_none()
        );

        assert!(ols_slope(&[]).is_none());
        assert!(ols_slope(&[(0.15, 8.0)]).is_none());
        assert!(ols_slope(&[(0.15, 8.0), (0.15, 9.0)]).is_none());
        assert!(ols_slope(&[(0.15, f64::NAN), (0.45, 9.0)]).is_none());
        assert!(ols_slope(&[(0.15, 8.0), (f64::INFINITY, 9.0)]).is_none());
    }

    #[test]
    fn explore_strict_gate_rejects_incomplete_route_unrecovered_coverage_and_gpu_tag_collisions() {
        // 1. 确认所有 8 个阶段（含 Explore/Edit/Persist）与各子阶段编码后的 GPU 标签全互异且非零。
        let all_stages = [
            BenchStage::Warmup,
            BenchStage::Steady,
            BenchStage::Straight,
            BenchStage::Turnaround,
            BenchStage::RootJitter,
            BenchStage::Explore,
            BenchStage::Edit,
            BenchStage::Persist,
        ];
        let all_phases = [
            SamplePhase::Warmup,
            SamplePhase::Steady,
            SamplePhase::Moving,
            SamplePhase::Outbound,
            SamplePhase::Return,
            SamplePhase::CatchUp,
        ];
        let mut seen_tags = HashSet::new();
        for &st in &all_stages {
            for &ph in &all_phases {
                let tag = encode_bench_gpu_phase_tag(st, ph, 1);
                assert_ne!(tag, 0);
                assert!(
                    seen_tags.insert(tag),
                    "GPU phase tag collision for stage={st:?} phase={ph:?}: tag={tag}"
                );
            }
        }

        // 2. 有效距离未达标（受控超时截断在 < 1500m）：必须拒绝通过并保留已跑分段供排障。
        let dir = TempBenchDir::new("explore_incomplete_timeout");
        let report_path = dir.0.join("explore_timeout.toml");
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Explore],
                4,
                Some(48.0),
            ),
            ..Default::default()
        };
        relax_test_duration_floors(&mut opts.config);
        opts.config.timeout_secs = 10.0;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
        let (_, out) = run_opts(opts, DT_60, 2_000);
        assert!(!out.is_valid && !out.exit_success);
        assert_eq!(out.termination, TerminationStatus::ControlledTimeout);
        assert!(out.failure_codes.iter().any(|c| c == "controlled_timeout"));
        assert!(out.failure_codes.iter().any(|c| c == "incomplete_stages"));
        assert!(out.failure_codes.iter().any(|c| c == "correctness_failure"));
        let parsed = parse_toml(&report_path);
        assert_eq!(
            parsed["validity"]["routes_completed"].as_bool(),
            Some(false)
        );
        assert!(
            parsed["stages"]["explore"]["moving"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
                < f64::from(EXPLORE_TARGET_DISTANCE_M)
        );

        // 3. 终点追赶未恢复空间探针覆盖率（不调用 seed_mock_probe_coverage）：
        // 必须触发 unrecovered_coverage 与 correctness_failure 并拒绝验收。
        let mut uncov_opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Explore],
                4,
                Some(48.0),
            ),
            ..Default::default()
        };
        relax_test_duration_floors(&mut uncov_opts.config);
        uncov_opts.config.min_moving_samples = 100;
        let (_, uncov_out) = run_opts(uncov_opts, DT_60, 2_500);
        assert!(!uncov_out.is_valid && !uncov_out.exit_success);
        assert_eq!(uncov_out.termination, TerminationStatus::CorrectnessFailed);
        assert!(
            uncov_out
                .failure_codes
                .iter()
                .any(|c| c == "unrecovered_coverage"),
            "missing unrecovered_coverage in {:?}",
            uncov_out.failure_codes
        );
        assert!(
            uncov_out
                .failure_codes
                .iter()
                .any(|c| c == "correctness_failure")
        );

        // 4. 分辨率漂移同样在 explore 阶段触发严格门禁拒绝。
        let mut drift_opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Explore],
                4,
                Some(48.0),
            ),
            window_res: Some((1280, 720)),
            ..Default::default()
        };
        relax_test_duration_floors(&mut drift_opts.config);
        drift_opts.config.expected_resolution = Some((1920, 1080));
        let view_cfg = drift_opts.config.view_config;
        let drift_outcome = Arc::new(Mutex::new(None));
        let mut drift_app = build_headless_bench_app(drift_opts, Arc::clone(&drift_outcome));
        for _ in 0..2_500 {
            let (phase, catch_anchor) = {
                let r = drift_app.world().resource::<BenchRunner>();
                (r.phase, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::CatchUpMeasure
                && let Some(anchor) = catch_anchor
            {
                seed_mock_probe_coverage(&mut drift_app, anchor, view_cfg);
            }
            step_dt(&mut drift_app, DT_60);
        }
        let drift_out = drift_outcome.lock().unwrap().take().unwrap();
        assert!(!drift_out.is_valid && !drift_out.exit_success);
        assert!(
            drift_out
                .failure_codes
                .iter()
                .any(|c| c == "resolution_mismatch"),
            "missing resolution_mismatch in {:?}",
            drift_out.failure_codes
        );
    }

    #[test]
    fn explore_strict_gate_rejects_severe_frame_drop_in_moving_and_catch_up() {
        for inject_in_catch_up in [false, true] {
            let tag = if inject_in_catch_up {
                "explore_severe_catch_up"
            } else {
                "explore_severe_moving"
            };
            let dir = TempBenchDir::new(tag);
            let report_path = dir.0.join(format!("{tag}.toml"));
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts {
                config: BenchConfig::for_stages(
                    "custom".to_owned(),
                    vec![BenchStage::Explore],
                    4,
                    Some(48.0),
                ),
                ..Default::default()
            };
            relax_test_duration_floors(&mut opts.config);
            opts.config.min_moving_samples = 100;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let view_cfg = opts.config.view_config;

            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            let mut injected = false;
            let mut seeded_catch_up = false;
            for _ in 0..2_500 {
                let (phase, lap_dist, catch_anchor) = {
                    let r = app.world().resource::<BenchRunner>();
                    (r.phase, r.mv.lap_distance_m, r.probe.catch_up_anchor_pos_m)
                };
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::CatchUpMeasure
                    && !seeded_catch_up
                    && let Some(anchor) = catch_anchor
                {
                    seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                    seeded_catch_up = true;
                }
                let should_inject = if inject_in_catch_up {
                    phase == BenchPhase::CatchUpMeasure && !injected
                } else {
                    phase == BenchPhase::MovingMeasure && !injected && lap_dist >= 600.0
                };
                if should_inject {
                    injected = true;
                    // 注入单帧 65ms 严重掉帧（>= 50ms），必须使 explore 门禁失败且不可验收。
                    step_dt(&mut app, 65_000_000);
                } else {
                    step_dt(&mut app, DT_60);
                }
            }
            assert!(injected && seeded_catch_up, "case={tag}");

            let out = outcome.lock().unwrap().take().unwrap();
            assert!(
                !out.is_valid && !out.exit_success,
                "case={tag} must fail strict gate on 65ms severe frame"
            );
            assert!(
                out.failure_codes.iter().any(|c| c == "severe_frame_drop"),
                "case={tag} missing severe_frame_drop in {:?}",
                out.failure_codes
            );

            let parsed = parse_toml(&report_path);
            assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(false));
            assert_eq!(
                parsed["validity"]["acceptance_eligible"].as_bool(),
                Some(false)
            );
            let mv_severe = parsed["stages"]["explore"]["moving"]["severe_long_frames"]
                .as_array()
                .map_or(0, Vec::len);
            let cu_severe = parsed["stages"]["explore"]["catch_up"]["severe_long_frames"]
                .as_array()
                .map_or(0, Vec::len);
            if inject_in_catch_up {
                assert_eq!(mv_severe, 0);
                assert_eq!(cu_severe, 1);
            } else {
                assert_eq!(mv_severe, 1);
                assert_eq!(cu_severe, 0);
            }
        }
    }

    #[test]
    fn explore_strict_gate_rejects_transient_recovery_degraded_at_catch_up_end() {
        for degrade_to_parent_fallback in [false, true] {
            let tag = if degrade_to_parent_fallback {
                "explore_transient_parent_fallback"
            } else {
                "explore_transient_missing_probe"
            };
            let dir = TempBenchDir::new(tag);
            let report_path = dir.0.join(format!("{tag}.toml"));
            let outcome = Arc::new(Mutex::new(None));
            let mut opts = BenchHarnessOpts {
                config: BenchConfig::for_stages(
                    "custom".to_owned(),
                    vec![BenchStage::Explore],
                    4,
                    Some(48.0),
                ),
                ..Default::default()
            };
            relax_test_duration_floors(&mut opts.config);
            opts.config.min_moving_samples = 100;
            opts.config.write_artifacts = true;
            opts.config.output_path = Some(report_path.clone());
            let view_cfg = opts.config.view_config;

            let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
            let mut paused_for_transient = false;
            let mut seeded_first_recovery = false;
            let mut degraded_after_recovery = false;

            for _ in 0..2_500 {
                let (phase, lap_dist, catch_anchor, cov_ms) = {
                    let r = app.world().resource::<BenchRunner>();
                    (
                        r.phase,
                        r.mv.lap_distance_m,
                        r.probe.catch_up_anchor_pos_m,
                        r.probe.coverage_recovery_ms,
                    )
                };
                if phase == BenchPhase::Done {
                    break;
                }
                if phase == BenchPhase::MovingMeasure
                    && !paused_for_transient
                    && lap_dist >= EXPLORE_TARGET_DISTANCE_M - 2.0
                {
                    // 临近终点暂缓 global settle，使 CatchUpMeasure 先锁存一次瞬态全覆盖。
                    app.world_mut()
                        .resource_mut::<BenchRunner>()
                        .test_assume_settled = false;
                    paused_for_transient = true;
                }
                if phase == BenchPhase::CatchUpMeasure
                    && !seeded_first_recovery
                    && let Some(anchor) = catch_anchor
                {
                    seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                    seeded_first_recovery = true;
                } else if phase == BenchPhase::CatchUpMeasure
                    && seeded_first_recovery
                    && !degraded_after_recovery
                    && cov_ms.is_some()
                    && let Some(anchor) = catch_anchor
                {
                    let first_pt = build_spatial_probe_points(anchor, view_cfg)[0];
                    let first_l0 = LodCoord::l0(ChunkCoord::new(
                        (first_pt[0] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                        (first_pt[1] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                        (first_pt[2] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    ));
                    if degrade_to_parent_fallback {
                        let non_empty_geom = Arc::new(mesher::SurfaceGeometry {
                            vertices: vec![mesher::SurfaceVertex {
                                position: [0.0, 0.0, 0.0],
                                normal: [0.0, 1.0, 0.0],
                                materials: [NaturalId(1); 4],
                                weights: [1.0, 0.0, 0.0, 0.0],
                            }],
                            indices: vec![0, 0, 0],
                            enclosed_underground: false,
                        });
                        app.world_mut()
                            .resource_mut::<WorldSyncState>()
                            .test_apply_mesh_event(
                                WorldEvent::MeshReady {
                                    coord: first_l0,
                                    geometry: non_empty_geom,
                                },
                                true,
                            );
                    } else {
                        app.world_mut()
                            .resource_mut::<WorldSyncState>()
                            .test_apply_mesh_event(WorldEvent::MeshUnloaded(first_l0), false);
                    }
                    app.world_mut()
                        .resource_mut::<BenchRunner>()
                        .test_assume_settled = true;
                    degraded_after_recovery = true;
                }
                step_dt(&mut app, DT_60);
            }
            assert!(
                paused_for_transient && seeded_first_recovery && degraded_after_recovery,
                "case={tag} must execute transient recovery followed by degradation before settle"
            );

            let out = outcome.lock().unwrap().take().unwrap();
            assert!(
                !out.is_valid && !out.exit_success,
                "case={tag} must fail when catch_up_end spatial probes degrade after earlier recovery"
            );
            assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
            assert!(
                out.failure_codes
                    .iter()
                    .any(|c| c == "unrecovered_coverage"),
                "case={tag} missing unrecovered_coverage in {:?}",
                out.failure_codes
            );
            assert!(out.failure_codes.iter().any(|c| c == "correctness_failure"));

            let parsed = parse_toml(&report_path);
            assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(false));
            assert_eq!(
                parsed["validity"]["acceptance_eligible"].as_bool(),
                Some(false)
            );
            let dp = &parsed["stages"]["explore"]["delivery_probe"];
            assert_eq!(dp["coverage_recovered"].as_bool(), Some(false));
            assert!(
                dp.get("coverage_recovery_ms").is_none(),
                "case={tag} must not keep stale transient coverage_recovery_ms when catch_up_end degraded"
            );
            let end_probes = &dp["catch_up_end"]["spatial_probes"];
            if degrade_to_parent_fallback {
                assert!(
                    end_probes["valid_parent_fallback"].as_integer().unwrap() > 0,
                    "case={tag} expected valid_parent_fallback > 0"
                );
                assert_eq!(end_probes["missing_or_overlapping"].as_integer(), Some(0));
            } else {
                assert!(
                    end_probes["missing_or_overlapping"].as_integer().unwrap() > 0,
                    "case={tag} expected missing_or_overlapping > 0"
                );
            }
        }
    }
}
