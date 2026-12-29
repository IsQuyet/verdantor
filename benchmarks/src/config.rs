use std::collections::HashSet;
use std::path::{Path, PathBuf};

use bevy_framepace::Limiter;
use serde::Serialize;

use renderer::camera::{CameraState, ViewConfig};
use renderer::config::{
    AntiAliasing, MaxFps, RenderScale, parse_anti_aliasing_str, parse_max_fps_str,
    parse_render_scale_str, validate_window_height, validate_window_width,
};

use super::export::{default_bench_output_dir, default_bench_report_path_in};

/// 解析 CLI `--render-scale <50|75|85|100>` 参数（复用 `renderer::config` 校验口径）。
pub(crate) fn parse_render_scale_arg(raw: &str) -> Result<RenderScale, String> {
    parse_render_scale_str(raw).map_err(|err| format!("--render-scale: {err}"))
}

/// 解析 CLI `--aa <off|smaa|taa|2x|4x>` 参数（复用 `renderer::config` 校验口径）。
pub(crate) fn parse_anti_aliasing_arg(raw: &str) -> Result<AntiAliasing, String> {
    parse_anti_aliasing_str(raw).map_err(|err| format!("--aa: {err}"))
}

/// 解析 CLI `--max-fps <off|60|90|120|165|N>` 参数（复用 `renderer::config` 校验口径）。
pub(crate) fn parse_max_fps_arg(raw: &str) -> Result<MaxFps, String> {
    parse_max_fps_str(raw).map_err(|err| format!("--max-fps: {err}"))
}

/// 解析 CLI `--resolution <WxH>` 参数（支持大小写 `x`/`X` 并复用 `renderer::config` 范围校验）。
pub(crate) fn parse_resolution_arg(raw: &str) -> Result<(u32, u32), String> {
    let trimmed = raw.trim();
    let Some((w_str, h_str)) = trimmed.split_once(['x', 'X']) else {
        return Err(format!(
            "--resolution 参数 '{raw}' 无效（应为 <W>x<H>，例如 1920x1080）"
        ));
    };
    if w_str.is_empty()
        || h_str.is_empty()
        || !w_str.bytes().all(|b| b.is_ascii_digit())
        || !h_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "--resolution 参数 '{raw}' 无效（宽高必须为正整数）"
        ));
    }
    let width: u32 = w_str
        .parse()
        .map_err(|e| format!("--resolution 宽度 '{w_str}' 无效: {e}"))?;
    let height: u32 = h_str
        .parse()
        .map_err(|e| format!("--resolution 高度 '{h_str}' 无效: {e}"))?;
    validate_window_width(width).map_err(|err| format!("--resolution '{raw}': {err}"))?;
    validate_window_height(height).map_err(|err| format!("--resolution '{raw}': {err}"))?;
    Ok((width, height))
}

/// CLI `--repro-pose <x,y,z,yaw,pitch>` 解析后的可复现相机位姿。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReproPose {
    pub(crate) pos: [f32; 3],
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
}

/// 解析 `--repro-pose <x,y,z,yaw,pitch>`（5 个有限浮点数，俯仰角自动夹紧至安全视角范围）。
pub(crate) fn parse_repro_pose_arg(raw: &str) -> Result<ReproPose, String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 5 {
        return Err(format!(
            "--repro-pose 参数 '{raw}' 无效（应为 x,y,z,yaw,pitch，共 5 个逗号分隔数字）"
        ));
    }
    let mut vals = [0.0_f32; 5];
    for (i, part) in parts.iter().enumerate() {
        let v: f32 = part
            .parse()
            .map_err(|e| format!("--repro-pose 第 {} 项 '{}' 解析失败: {e}", i + 1, part))?;
        if !v.is_finite() {
            return Err(format!("--repro-pose 第 {} 项必须为有限数字", i + 1));
        }
        vals[i] = v;
    }
    Ok(ReproPose {
        pos: [vals[0], vals[1], vals[2]],
        yaw: vals[3],
        pitch: vals[4].clamp(-1.55, 1.55),
    })
}

pub(crate) const BENCH_SCHEMA_VERSION: u32 = 3;
pub(crate) const QUALITY_STANDARD_SINGLE_STRICT: &str = "single_strict";
pub(crate) const IN_PROCESS_COLD_LOAD_SCOPE: &str =
    "engine_meshing_only_not_cold_driver_shader_compile";
pub(crate) const IN_PROCESS_COLD_LOAD_NOTE: &str = "In-process stage resets measure engine terrain generation, meshing, and GPU upload cold-load while reusing the active Vulkan context and compiled shader pipelines; not cold Vulkan driver shader compilation.";
pub(crate) const IN_PROCESS_PERSIST_REOPEN_SCOPE: &str =
    "os_page_cache_warm_reopen_not_cold_boot_disk_io";
pub(crate) const IN_PROCESS_PERSIST_REOPEN_NOTE: &str = "In-process persist reopen hits OS page cache; measures persistence integrity, flush/close, and warm-cache read latency, not cold-boot disk IO.";
pub(super) const ACK_ENDPOINT_DESCRIPTION: &str = "RenderSystems::PostCleanup (global extract seq; uncoupled from mesh version / swapchain present)";

pub(crate) const WARMUP_DEFAULT_SECS: f64 = 3.0;
pub(super) const WARMUP_DEFAULT_MIN_FRAMES: usize = 30;
pub(crate) const STEADY_DEFAULT_SECS: f64 = 10.0;
pub(super) const MIN_STEADY_SAMPLES: usize = 60;
pub(super) const MIN_MOVING_SAMPLES: usize = 100;
pub(super) const MAX_MOVING_LAPS: usize = 4;
pub(super) const MOVING_TARGET_DISTANCE_L0_M: f32 = 64.0;
pub(super) const MOVING_TARGET_DISTANCE_LOD_M: f32 = 128.0;
pub(crate) const TURNAROUND_LEG_DISTANCE_M: f32 = 384.0;
pub(crate) const EXPLORE_TARGET_DISTANCE_M: f32 = 1500.0;
pub(crate) const EXPLORE_SEGMENT_DISTANCE_M: f32 = 300.0;
pub(crate) const EXPLORE_SEGMENT_COUNT: usize = 5;
pub(crate) const ROOT_JITTER_SPAN_M: f32 = 0.20;
pub(crate) const ROOT_JITTER_HALF_SPAN_M: f32 = 0.10;
pub(crate) const ROOT_JITTER_CROSSINGS: usize = 16;
pub(crate) const ROOT_JITTER_TARGET_DISTANCE_M: f32 =
    ROOT_JITTER_SPAN_M * ROOT_JITTER_CROSSINGS as f32;
pub(super) const OVER_BUDGET_THRESHOLD_MS: f64 = 16.666_7;
pub(super) const SEVERE_FRAME_THRESHOLD_MS: f64 = 50.0;
pub(super) const DEST_RENDER_ACK_TIMEOUT_SECS: f64 = 5.0;
const EDIT_BENCH_INTERVAL_FRAMES: usize = 10;
pub(super) const EDIT_BENCH_SCULPT_RADIUS_M: f32 = 1.5;
pub(super) const EDIT_BENCH_SETTLE_FRAMES: usize = 6;
pub(super) const PERSIST_EDIT_INTERVAL_FRAMES: usize = 6;
pub(super) const PERSIST_SCULPT_RADIUS_M: f32 = 1.5;
pub(super) const PERSIST_SETTLE_FRAMES: usize = 6;
pub(super) const EDIT_EXPECTED_BLOCK_OPS: usize = 12;
pub(super) const EDIT_EXPECTED_SCULPT_OPS: usize = 6;

/// 基准单进程管线中的标准执行阶段。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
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
    pub(super) const fn is_measured(self) -> bool {
        !matches!(self, Self::Warmup)
    }

    #[cfg(any(feature = "gpu-timing", test))]
    #[inline]
    pub(super) const fn gpu_tag_id(self) -> u32 {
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
#[serde(rename_all = "snake_case")]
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
pub(super) const fn stage_requires_world_reset(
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
            .unwrap_or_else(|_| "verdantor-bench".to_owned());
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
    pub world_preset_requested: worldgen::TerrainPreset,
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
            world_seed_requested: worldgen::TerrainConfig::default().seed,
            world_preset_requested: worldgen::TerrainPreset::ClassicHills,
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
    pub(super) fn resolve_output_path_in(&self, default_dir: &Path) -> PathBuf {
        self.output_path
            .clone()
            .unwrap_or_else(|| default_bench_report_path_in(default_dir, &self.suite_label))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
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

#[inline]
#[must_use]
pub fn max_fps_to_framepace_limiter(max_fps: MaxFps) -> Limiter {
    match max_fps.value() {
        None => Limiter::Off,
        Some(fps) => Limiter::from_framerate(f64::from(fps)),
    }
}
