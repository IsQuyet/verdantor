#![allow(
    clippy::self_named_module_files,
    reason = "保留 diagnostics.rs 入口并以同名目录承载职责子模块"
)]

mod auto_freeze;
mod hud;
mod telemetry;

use auto_freeze::{
    compute_post_covered_ms, enforce_freeze_disk_budget, finalize_auto_freeze_on_exit,
    step_auto_freeze_capture,
};
#[cfg(test)]
use auto_freeze::{
    enforce_freeze_disk_budget_from_entries, enforce_freeze_disk_budget_with,
    enforce_freeze_disk_budget_with_reader,
};
use hud::{draw_chunk_bounds_gizmos, sync_debug_view_shader};
#[cfg(feature = "gpu-timing")]
pub(crate) use telemetry::BENCH_GPU_PHASE_TAG_NAME;
#[cfg(any(feature = "gpu-timing", test))]
use telemetry::collect_fresh_gpu_pass_samples;
use telemetry::sample_frame_diagnostics;
#[cfg(any(feature = "gpu-timing", test))]
pub(crate) use telemetry::{
    BENCH_GPU_PHASE_TAG_PATH, GpuPassBatch, collect_fresh_gpu_pass_batch, latest_gpu_batch_time,
};
#[cfg(any(feature = "gpu-timing", test))]
use telemetry::{DIAG_GPU_FRAME_SEQ_HI_PATH, DIAG_GPU_FRAME_SEQ_LO_PATH};
#[cfg(feature = "gpu-timing")]
use telemetry::{ExtractedDiagGpuFrameSeq, extract_diag_gpu_frame_seq, record_diag_gpu_frame_seq};

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bevy::app::{AppExit, OnAppExitSystems};
#[cfg(any(feature = "gpu-timing", test))]
use bevy::diagnostic::DiagnosticsStore;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use voxel::ChunkCoord;
use world::serde::Serialize;
use world::toml;
use world::{LOD_LEVEL_COUNT, TerrainConfig};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::day_night::TimeOfDay;
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::material::TerrainGlobals;
use crate::menu::{GameMode, PauseMenuState};
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::pbr_atlas::PbrAtlasStats;
use crate::player::{MoveMode, PlayerState};
use crate::settings::SettingsState;
use crate::title::SavesRoot;
use crate::world_sync::{RENDER_CPU_RING_CAP, SharedRenderTelemetry, WorldSyncState};

pub(crate) const FRAME_HISTORY_LEN: usize = 240;
/// 常驻定容事前历史环容量（3,600 帧：300 FPS 下覆盖 12 s，360 FPS 下覆盖 10 s，固定 ~0.8 MiB 零热路径堆分配）。
pub(crate) const RING_HISTORY_LEN: usize = 3_600;
pub(crate) const SPARKLINE_BARS: usize = 24;
pub(crate) const DIAGNOSTIC_SCHEMA_VERSION: u32 = 2;
pub(crate) const AUTO_PRESERVE_THRESHOLD_MS: f32 = 100.0;
pub(crate) const PRIORITY_FREEZE_THRESHOLD_MS: f32 = 250.0;
const AUTO_PRE_TARGET_SECS: f64 = 10.0;
const AUTO_POST_TARGET_SECS: f64 = 3.0;
const AUTO_POST_MAX_ROWS: usize = 1_500;
const AUTO_RENDER_ACK_WAIT_FRAMES: u32 = 12;
const AUTO_RENDER_ACK_WAIT_MS: f64 = 250.0;
const AUTO_COALESCED_MAX_EVENTS: usize = 16;
const AUTO_WRITE_QUEUE_CAP: usize = 2;
const AUTO_DISK_BUDGET_BYTES: u64 = 16 * 1024 * 1024;
const AUTO_DISK_MAX_FILES: usize = 32;
const AUTO_FREEZE_SUBDIR: &str = "auto-freeze";
const AUTO_BURST_WINDOW_MS: f64 = 60_000.0;
const AUTO_BURST_MAX_AUTO_PRESERVE: usize = 4;
const AUTO_BURST_MAX_PRIORITY: usize = 8;
const AUTO_SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_millis(2_000);
const BENCH_FREEZE_WARMUP_FRAMES: u64 = 2;
const SPIKE_HISTORY_LEN: usize = 16;
const SPIKE_THRESHOLD_MS: f32 = 20.0;
const SPIKE_WARMUP_FRAMES: u64 = 60;
const TRACE_MAX_SAMPLES: usize = 3_600;
const TOAST_DURATION: Duration = Duration::from_millis(3500);
const CRASH_CTX_SYNC_INTERVAL: Duration = Duration::from_secs(1);

static CRASH_CONTEXT: OnceLock<Arc<Mutex<CrashContext>>> = OnceLock::new();
static NEXT_EXPORT_SEQ: AtomicU64 = AtomicU64::new(1);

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

/// 进程级运行诊断、3D 调试视图与一键快照导出插件。
///
/// # Why / Purpose
/// 在 Release 构建下提供零外部依赖的运行时可观测性（三层观测体系 Tier 1 + Tier 2 桥接）：
/// 1. 维护预分配定容零堆分配的 600 帧三段耗时环形缓冲（`main_cpu_ms` / `render_cpu_ms` / `gpu_pass_ms`）与 16 条卡顿尖刺黑匣子；
/// 2. 提供 `F4` 3D 调试覆盖层（地表 LOD 染色+区块网格、光照分布视图）并配套顶部图例；
/// 3. 提供 `F10` 一键导出纯文本 `diag-<ts>.toml` 诊断包与 `ring-<ts>.csv` 事后回溯波形，以及 Panic Hook 崩溃留档。
///
/// # Requires / Pitfalls
/// - 依赖 `WorldSyncState`、`SharedRenderTelemetry`、`CameraState` 与 `ViewConfig`；手动 `F9`/`F10` 未挂 `SavesRoot` 时退回 `./saves`，无人值守自动冻结仅在已挂载 `SavesRoot` 时写入 `<diagnostics_dir>/auto-freeze/`。
/// - `LodMap` / `Lighting` 复用 `TerrainUniform.world_offset.w` 空闲通道，仅在模式切换瞬间写入材质，正常游玩零脏标。
/// - HUD 尖刺黑匣子录制仅在 `Playing` 态且通过 60 帧冷启动预热后生效，避免标题页/暂停态 33ms 响应式休眠污染卡顿日志；自动冻结与之解耦，仅跳过状态切换的 1 帧边界帧。
///
/// # Performance Overhead / Tradeoffs
/// - 热路径每帧仅向预分配定容环形数组写入 1 条 `TraceRow` 并通过一次短暂 `Mutex` 排空定容 16 槽位 `RenderCpuRing`（零运行期堆分配、零磁盘 I/O）；
///   分位数与 24 柱波形仅在 HUD 刷新或导出时按需计算（进程级崩溃上下文快照以 1 Hz 低频更新字符串）。
/// - `DebugViewMode::Off` 时 0 Gizmo 调用、0 材质写入。
///
/// # High-level Mechanism
/// - `mark_main_cpu_start`（`First`）递增单调 `frame_seq` 并以 `First[N] -> First[N+1]` 墙钟量度主循环真实帧间隔，`record_main_cpu_end`（`Last`）收口主世界单帧 CPU 耗时；
/// - `RenderApp` 在 `First -> RenderSystems::PostCleanup` 量度渲染线程调度墙钟耗时（含交换链/呈现等待），并按 `frame_seq` 写入定容环形槽位；
/// - `sample_frame_diagnostics` 在 `ClientStep::Edit` 后、`ClientStep::Hud` 前读取 `last_completed_seq` 对应的 `First->First` 间隔与 `main_cpu_ms`（规避 `TimeSender` 2 槽 FIFO 滞后错位与 `Time<Virtual>` 250ms 截断），
///   并排空 `RenderCpuRing` 按 `frame_seq` 异步回填 `TraceRow` / `SpikeEvent` / `F9` 缓冲（先回填再检查 `F9` 满容自动落盘）；
/// - `gpu_pass_ms` 仅在开启 `gpu-timing`（含 `profile-tracy`）时通过 `RenderApp` 同批回读的 `frame_seq`（lo/hi `u32`，严格守卫于 `TIMESTAMP_QUERY` 能力）按帧号精确回填至 `TraceRow` / `SpikeEvent` / `F9` / 冻结事件行，绝不将无标签或错帧批次误归属至到达帧；默认构建完全跳过。
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticStep {
    Sample,
    RecordFrameEnd,
}

pub struct DiagnosticsPlugin;

impl Plugin for DiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        // 仅在开启 `gpu-timing`（含 `profile-tracy`）时挂载 `RenderDiagnosticsPlugin` 并随同帧回读 `frame_seq`；
        // `profile-tracy` 经由 `RenderPlugin` 自动挂载时跳过防重，默认构建零开销。
        #[cfg(feature = "gpu-timing")]
        if app.get_sub_app(bevy::render::RenderApp).is_some() {
            if !app.is_plugin_added::<bevy::render::diagnostic::RenderDiagnosticsPlugin>() {
                app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
            }
            if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
                render_app
                    .init_resource::<ExtractedDiagGpuFrameSeq>()
                    .add_systems(bevy::render::ExtractSchedule, extract_diag_gpu_frame_seq)
                    .add_systems(
                        bevy::render::renderer::RenderGraph,
                        record_diag_gpu_frame_seq
                            .after(bevy::render::renderer::RenderGraphSystems::Render)
                            .before(bevy::render::diagnostic::resolve_encoder),
                    );
            }
        }

        if !app.world().contains_resource::<Messages<AppExit>>() {
            app.add_message::<AppExit>();
        }
        app.init_resource::<FrameDiagnostics>()
            .init_resource::<MainCpuFrameTimer>()
            .init_resource::<DebugViewMode>()
            .add_systems(First, mark_main_cpu_start)
            .add_systems(
                Last,
                (
                    record_main_cpu_end.in_set(DiagnosticStep::RecordFrameEnd),
                    finalize_auto_freeze_on_exit.in_set(OnAppExitSystems),
                ),
            )
            .add_systems(
                Update,
                (
                    sample_frame_diagnostics.in_set(DiagnosticStep::Sample),
                    handle_debug_hotkeys,
                    sync_debug_view_shader,
                    draw_chunk_bounds_gizmos
                        .run_if(resource_exists::<bevy::gizmos::config::GizmoConfigStore>),
                )
                    .chain()
                    .after(ClientStep::Edit)
                    .before(ClientStep::Hud),
            );
    }
}

#[derive(Resource)]
pub(crate) struct MainCpuFrameTimer {
    clock_epoch: Instant,
    frame_start: Option<Instant>,
    prev_first_ns: Option<u64>,
    last_interval_ms: Option<f32>,
    last_completed_mono_ms: f64,
    current_seq: u64,
    last_completed_seq: Option<u64>,
    last_completed_ms: f32,
    #[cfg(test)]
    test_clock_offset_ns: u64,
}

impl Default for MainCpuFrameTimer {
    fn default() -> Self {
        Self {
            clock_epoch: Instant::now(),
            frame_start: None,
            prev_first_ns: None,
            last_interval_ms: None,
            last_completed_mono_ms: 0.0,
            current_seq: 0,
            last_completed_seq: None,
            last_completed_ms: 0.0,
            #[cfg(test)]
            test_clock_offset_ns: 0,
        }
    }
}

impl MainCpuFrameTimer {
    #[inline]
    fn monotonic_ns_from(&self, now: Instant) -> u64 {
        let base = now.duration_since(self.clock_epoch).as_nanos() as u64;
        #[cfg(test)]
        {
            base.saturating_add(self.test_clock_offset_ns)
        }
        #[cfg(not(test))]
        {
            base
        }
    }

    #[inline]
    pub(crate) fn current_seq(&self) -> u64 {
        self.current_seq
    }

    #[inline]
    pub(crate) const fn last_interval_ms(&self) -> Option<f32> {
        self.last_interval_ms
    }

    #[inline]
    pub(crate) const fn last_completed_seq(&self) -> Option<u64> {
        self.last_completed_seq
    }

    #[inline]
    pub(crate) const fn last_completed_ms(&self) -> f32 {
        self.last_completed_ms
    }

    #[inline]
    pub(crate) const fn last_completed_mono_ms(&self) -> f64 {
        self.last_completed_mono_ms
    }

    #[cfg(test)]
    pub(crate) fn rewind_prev_first(&mut self, delta: Duration) {
        if self.prev_first_ns.is_some() {
            self.test_clock_offset_ns = self
                .test_clock_offset_ns
                .saturating_add(delta.as_nanos() as u64);
        }
    }
}

fn mark_main_cpu_start(mut timer: ResMut<MainCpuFrameTimer>) {
    let now = Instant::now();
    let now_ns = timer.monotonic_ns_from(now);
    timer.last_interval_ms = timer
        .prev_first_ns
        .map(|prev| (now_ns.saturating_sub(prev) as f64 / 1_000_000.0) as f32);
    timer.prev_first_ns = Some(now_ns);
    timer.last_completed_mono_ms = now_ns as f64 / 1_000_000.0;
    timer.frame_start = Some(now);
    timer.current_seq = timer.current_seq.wrapping_add(1).max(1);
}

fn record_main_cpu_end(mut timer: ResMut<MainCpuFrameTimer>) {
    if let Some(start) = timer.frame_start.take() {
        timer.last_completed_ms = (start.elapsed().as_secs_f64() * 1000.0) as f32;
        timer.last_completed_seq = Some(timer.current_seq);
    }
}

/// Release 可用的 3D 运行时调试覆盖层（按 `F4` 在 `Off -> LodMap -> Lighting` 之间循环）。
///
/// # Why / Purpose
/// 避免在空中绘制大量杂乱悬空线框，直接通过着色器零开销输出两种最核心的体素引擎排障视图：
/// - `LodMap`：按实例缩放对地表着 L0-L4 五色并叠加贴地区块网格线，外加当前所在 L0 区块白色参考线框；
/// - `Lighting`：剥离贴图保留柔和地形起伏，白->灰表示天光衰减，彩色表示 RGB 方块光，纯黑表示无光洞穴。
///
/// # Requires / Pitfalls
/// - `LodMap` (`1.0`) 与 `Lighting` (`2.0`) 通过 `TerrainUniform.world_offset.w` 传递，
///   世界锚点 rebase 与材质刷新必须保留 `.w` 分量。
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DebugViewMode {
    #[default]
    Off,
    LodMap,
    Lighting,
}

impl DebugViewMode {
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::LodMap,
            Self::LodMap => Self::Lighting,
            Self::Lighting => Self::Off,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::LodMap => "LOD Map",
            Self::Lighting => "Lighting",
        }
    }

    #[inline]
    #[must_use]
    pub const fn shader_mode_f32(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::LodMap => 1.0,
            Self::Lighting => 2.0,
        }
    }
}

/// 单次高耗时尖刺（`>= 20ms`）的瞬时黑匣子快照。
#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub struct SpikeEvent {
    pub frame_index: u64,
    pub frame_ms: f32,
    pub main_cpu_ms: f32,
    pub render_cpu_ms: Option<f32>,
    pub gpu_pass_ms: Option<f32>,
    pub stream_view_ms: f32,
    pub stream_poll_ms: f32,
    pub pack_install_ms: f32,
    pub last_edit_ms: f32,
    pub pos: [f64; 3],
    pub yaw_pitch: [f32; 2],
    pub main_batches: usize,
    pub main_bins: usize,
    pub shadow_batches: usize,
    pub loaded_chunks: usize,
    pub visible_meshes: usize,
    pub pending_gen: usize,
    pub in_flight_gen: usize,
    pub pending_mesh: usize,
    pub in_flight_mesh: usize,
    pub pending_pack: usize,
    pub pending_install: usize,
    pub superseded: usize,
}

/// 240 帧滑动窗口的帧耗时分位数与 24 柱波形摘要。
#[derive(Debug, Clone, Copy, Default)]
pub struct FramePerfSummary {
    pub sample_count: usize,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
    pub spikes_over_16ms: usize,
    pub sparkline: [f32; SPARKLINE_BARS],
}

/// 基准插件同步给诊断层的运行阶段标记（区分冷载与活跃基准阶段）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BenchActivity {
    #[default]
    None,
    ColdLoad,
    Active,
}

/// 单帧真实间隔所属的运行上下文标签（显式区分活跃游玩/基准与预期暂停/失焦/切世界/冷载）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum FrameContextTag {
    #[default]
    Active,
    Bench,
    Paused,
    Title,
    Unfocused,
    WorldSwitch,
    ColdLoad,
    Warmup,
    DiagnosticExport,
}

impl FrameContextTag {
    #[inline]
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Bench => "bench",
            Self::Paused => "paused",
            Self::Title => "title",
            Self::Unfocused => "unfocused",
            Self::WorldSwitch => "world_switch",
            Self::ColdLoad => "cold_load",
            Self::Warmup => "warmup",
            Self::DiagnosticExport => "diagnostic_export",
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_active_play_or_bench(self) -> bool {
        matches!(self, Self::Active | Self::Bench)
    }
}

/// 已被识别并排除在自动冻结告警之外的预期长间隔计数（按来源分类留痕）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct ExpectedPauseCounts {
    pub(crate) paused: u64,
    pub(crate) title: u64,
    pub(crate) unfocused: u64,
    pub(crate) world_switch: u64,
    pub(crate) cold_load: u64,
    pub(crate) warmup: u64,
    pub(crate) diagnostic_export: u64,
}

impl ExpectedPauseCounts {
    fn record(&mut self, tag: FrameContextTag) {
        match tag {
            FrameContextTag::Paused => self.paused += 1,
            FrameContextTag::Title => self.title += 1,
            FrameContextTag::Unfocused => self.unfocused += 1,
            FrameContextTag::WorldSwitch => self.world_switch += 1,
            FrameContextTag::ColdLoad => self.cold_load += 1,
            FrameContextTag::Warmup => self.warmup += 1,
            FrameContextTag::DiagnosticExport => self.diagnostic_export += 1,
            FrameContextTag::Active | FrameContextTag::Bench => {}
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct FrameRuntimeState {
    world_epoch: u64,
    bench_activity: BenchActivity,
    game_mode: Option<GameMode>,
    window_unfocused: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct PrevFrameTelemetry {
    runtime: FrameRuntimeState,
    stream_view_ms: f32,
    stream_poll_ms: f32,
    pack_install_ms: f32,
    last_edit_ms: f32,
    pos: [f64; 3],
    yaw_pitch: [f32; 2],
    main_batches: usize,
    main_bins: usize,
    shadow_batches: usize,
    loaded_chunks: usize,
    visible_meshes: usize,
    lod_meshes: [usize; LOD_LEVEL_COUNT],
    gpu_geom_mib: f32,
    pending_gen: usize,
    in_flight_gen: usize,
    pending_mesh: usize,
    in_flight_mesh: usize,
    pending_pack: usize,
    pending_install: usize,
    superseded: usize,
}

#[derive(Debug, Clone, Copy)]
struct FrameTimingSample {
    frame: u64,
    mono_ms: f64,
    frame_ms: f32,
    main_cpu_ms: f32,
    render_cpu_ms: Option<f32>,
    gpu_pass_ms: Option<f32>,
    context: FrameContextTag,
}

impl PrevFrameTelemetry {
    fn to_spike_event(self, frame_index: u64, timing: FrameTimingSample) -> SpikeEvent {
        SpikeEvent {
            frame_index,
            frame_ms: timing.frame_ms,
            main_cpu_ms: timing.main_cpu_ms,
            render_cpu_ms: timing.render_cpu_ms,
            gpu_pass_ms: timing.gpu_pass_ms,
            stream_view_ms: self.stream_view_ms,
            stream_poll_ms: self.stream_poll_ms,
            pack_install_ms: self.pack_install_ms,
            last_edit_ms: self.last_edit_ms,
            pos: self.pos,
            yaw_pitch: self.yaw_pitch,
            main_batches: self.main_batches,
            main_bins: self.main_bins,
            shadow_batches: self.shadow_batches,
            loaded_chunks: self.loaded_chunks,
            visible_meshes: self.visible_meshes,
            pending_gen: self.pending_gen,
            in_flight_gen: self.in_flight_gen,
            pending_mesh: self.pending_mesh,
            in_flight_mesh: self.in_flight_mesh,
            pending_pack: self.pending_pack,
            pending_install: self.pending_install,
            superseded: self.superseded,
        }
    }

    fn to_trace_row(self, timing: FrameTimingSample) -> TraceRow {
        TraceRow {
            frame: timing.frame,
            mono_ms: timing.mono_ms,
            frame_ms: timing.frame_ms,
            main_cpu_ms: timing.main_cpu_ms,
            render_cpu_ms: timing.render_cpu_ms,
            gpu_pass_ms: timing.gpu_pass_ms,
            view_ms: self.stream_view_ms,
            poll_ms: self.stream_poll_ms,
            pack_ms: self.pack_install_ms,
            edit_ms: self.last_edit_ms,
            bins: self.main_bins,
            lod_meshes: self.lod_meshes,
            loaded_l0: self.loaded_chunks,
            pending_gen: self.pending_gen,
            in_flight_gen: self.in_flight_gen,
            pending_mesh: self.pending_mesh,
            in_flight_mesh: self.in_flight_mesh,
            pending_pack: self.pending_pack,
            pending_install: self.pending_install,
            superseded: self.superseded,
            gpu_geom_mib: self.gpu_geom_mib,
            pos: self.pos,
            world_epoch: self.runtime.world_epoch,
            context: timing.context,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TraceRow {
    frame: u64,
    /// 单调时钟锚点（毫秒，与 `frame_ms` 同源）。
    mono_ms: f64,
    frame_ms: f32,
    main_cpu_ms: f32,
    /// `RenderApp` `First -> PostCleanup` 调度墙钟耗时（按 `frame_seq` 异步回填，`None` 表示尚未完成）。
    render_cpu_ms: Option<f32>,
    /// 异步独立到达的硬件 GPU Pass 时间戳批次汇总（与 `frame` 非 1:1 锁步，未启用或未到达时为 `None`）。
    gpu_pass_ms: Option<f32>,
    view_ms: f32,
    poll_ms: f32,
    pack_ms: f32,
    edit_ms: f32,
    bins: usize,
    lod_meshes: [usize; LOD_LEVEL_COUNT],
    loaded_l0: usize,
    pending_gen: usize,
    in_flight_gen: usize,
    pending_mesh: usize,
    in_flight_mesh: usize,
    pending_pack: usize,
    pending_install: usize,
    superseded: usize,
    gpu_geom_mib: f32,
    pos: [f64; 3],
    world_epoch: u64,
    context: FrameContextTag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FreezeSeverity {
    AutoPreserve,
    PriorityFreeze,
}

impl FreezeSeverity {
    #[inline]
    const fn from_frame_ms(frame_ms: f32) -> Option<Self> {
        if frame_ms >= PRIORITY_FREEZE_THRESHOLD_MS {
            Some(Self::PriorityFreeze)
        } else if frame_ms >= AUTO_PRESERVE_THRESHOLD_MS {
            Some(Self::AutoPreserve)
        } else {
            None
        }
    }

    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::AutoPreserve => "auto_preserve",
            Self::PriorityFreeze => "priority_freeze",
        }
    }

    #[inline]
    const fn file_code(self) -> &'static str {
        match self {
            Self::AutoPreserve => "a",
            Self::PriorityFreeze => "p",
        }
    }
}

/// 无人值守自动冻结捕获的安全硬上限配置（受保护内存、待写队列深度、爆发窗口与本地磁盘占用）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct AutoFreezeLimits {
    pub(crate) pre_target_secs: f64,
    pub(crate) post_target_secs: f64,
    pub(crate) post_max_rows: usize,
    pub(crate) write_queue_cap: usize,
    pub(crate) disk_budget_bytes: u64,
    pub(crate) disk_max_files: usize,
    pub(crate) burst_window_ms: f64,
    pub(crate) burst_max_auto_preserve: usize,
    pub(crate) burst_max_priority: usize,
}

impl Default for AutoFreezeLimits {
    fn default() -> Self {
        Self {
            pre_target_secs: AUTO_PRE_TARGET_SECS,
            post_target_secs: AUTO_POST_TARGET_SECS,
            post_max_rows: AUTO_POST_MAX_ROWS,
            write_queue_cap: AUTO_WRITE_QUEUE_CAP,
            disk_budget_bytes: AUTO_DISK_BUDGET_BYTES,
            disk_max_files: AUTO_DISK_MAX_FILES,
            burst_window_ms: AUTO_BURST_WINDOW_MS,
            burst_max_auto_preserve: AUTO_BURST_MAX_AUTO_PRESERVE,
            burst_max_priority: AUTO_BURST_MAX_PRIORITY,
        }
    }
}

struct ActiveFreezeCapture {
    stamp: ExportStamp,
    severity: FreezeSeverity,
    world_epoch: u64,
    saves_root: PathBuf,
    pre_rows: Vec<TraceRow>,
    event_row: TraceRow,
    post_rows: Vec<TraceRow>,
    snapshot: DiagnosticSnapshot,
    coalesced_stalls: usize,
    max_stall_ms: f32,
    coalesced_events: Vec<CoalescedStallSummary>,
    ack_wait_frames: u32,
    ack_wait_started_mono_ms: Option<f64>,
}

struct FreezeWriteJob {
    saves_root: PathBuf,
    toml_name: String,
    csv_name: String,
    severity: FreezeSeverity,
    snapshot: DiagnosticSnapshot,
    pre_rows: Vec<TraceRow>,
    event_row: TraceRow,
    post_rows: Vec<TraceRow>,
    limits: AutoFreezeLimits,
}

#[derive(Debug, Clone, Default)]
struct AsyncWriterStats {
    completed_writes: u64,
    failed_writes: u64,
    dropped_queue_full: u64,
    dropped_disk_cap: u64,
}

#[derive(Default)]
struct WriteQueueState {
    queue: VecDeque<FreezeWriteJob>,
    closed: bool,
    in_flight: bool,
    stats: AsyncWriterStats,
    #[cfg(test)]
    pause_worker: bool,
}

/// 懒启动的有界异步后台诊断落盘器：常态零线程零开销，首次冻结落盘才拉起唯一后台线程。
struct AsyncFreezeWriter {
    shared: Arc<(Mutex<WriteQueueState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Default for AsyncFreezeWriter {
    fn default() -> Self {
        Self {
            shared: Arc::new((Mutex::new(WriteQueueState::default()), Condvar::new())),
            worker: None,
        }
    }
}

impl AsyncFreezeWriter {
    fn ensure_worker_started(&mut self) {
        if self.worker.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        if let Ok(handle) = thread::Builder::new()
            .name("verdantor-diag-writer".to_owned())
            .spawn(move || run_freeze_writer_loop(shared))
        {
            self.worker = Some(handle);
        }
    }

    fn try_submit(&mut self, job: FreezeWriteJob) {
        let cap = job.limits.write_queue_cap.max(1);
        let enqueued = {
            let (lock, _) = &*self.shared;
            let Ok(mut state) = lock.lock() else {
                return;
            };
            if state.closed {
                return;
            }
            if state.queue.len() >= cap {
                if job.severity == FreezeSeverity::PriorityFreeze
                    && let Some(pos) = state
                        .queue
                        .iter()
                        .position(|q| q.severity == FreezeSeverity::AutoPreserve)
                {
                    state.queue.remove(pos);
                    state.stats.dropped_queue_full += 1;
                    state.queue.push_back(job);
                    true
                } else {
                    state.stats.dropped_queue_full += 1;
                    false
                }
            } else {
                state.queue.push_back(job);
                true
            }
        };
        if enqueued {
            self.ensure_worker_started();
            self.shared.1.notify_one();
        }
    }

    fn stats(&self) -> AsyncWriterStats {
        let (lock, _) = &*self.shared;
        lock.lock()
            .map_or_else(|_| AsyncWriterStats::default(), |s| s.stats.clone())
    }

    #[cfg(test)]
    fn set_worker_paused(&self, paused: bool) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.pause_worker = paused;
            cv.notify_all();
        }
    }

    #[cfg(test)]
    fn wait_until_idle(&self, timeout: Duration) -> bool {
        let (lock, cv) = &*self.shared;
        let deadline = Instant::now() + timeout;
        let Ok(mut state) = lock.lock() else {
            return false;
        };
        while !state.queue.is_empty() || state.in_flight {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            if rem.is_zero() {
                return false;
            }
            let Ok((guard, _)) = cv.wait_timeout(state, rem) else {
                return false;
            };
            state = guard;
        }
        true
    }

    fn drain_and_shutdown(&mut self, timeout: Duration) {
        let (lock, cv) = &*self.shared;
        let deadline = Instant::now() + timeout;
        if let Ok(mut state) = lock.lock() {
            #[cfg(test)]
            {
                state.pause_worker = false;
            }
            state.closed = true;
            cv.notify_all();
            while !state.queue.is_empty() || state.in_flight {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                let Ok((guard, _)) = cv.wait_timeout(state, rem) else {
                    break;
                };
                state = guard;
            }
        }
        if let Some(handle) = self.worker.take() {
            let idle = lock
                .lock()
                .is_ok_and(|s| s.queue.is_empty() && !s.in_flight);
            if idle {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for AsyncFreezeWriter {
    fn drop(&mut self) {
        if self.worker.is_some() {
            self.drain_and_shutdown(Duration::from_millis(500));
        }
    }
}

fn run_freeze_writer_loop(shared: Arc<(Mutex<WriteQueueState>, Condvar)>) {
    let (lock, cv) = &*shared;
    loop {
        let job = {
            let Ok(mut state) = lock.lock() else {
                return;
            };
            loop {
                #[cfg(test)]
                if state.pause_worker && !state.closed {
                    let Ok(guard) = cv.wait(state) else {
                        return;
                    };
                    state = guard;
                    continue;
                }
                if let Some(job) = state.queue.pop_front() {
                    state.in_flight = true;
                    break Some(job);
                }
                if state.closed {
                    break None;
                }
                let Ok(guard) = cv.wait(state) else {
                    return;
                };
                state = guard;
            }
        };

        let Some(job) = job else {
            return;
        };

        let outcome = execute_freeze_write_job(job);
        if let Ok(mut state) = lock.lock() {
            state.in_flight = false;
            match outcome {
                FreezeWriteOutcome::Written => {
                    state.stats.completed_writes += 1;
                }
                FreezeWriteOutcome::DroppedDiskCap => {
                    state.stats.dropped_disk_cap += 1;
                }
                FreezeWriteOutcome::Failed(err) => {
                    state.stats.failed_writes += 1;
                    eprintln!(
                        "[Verdantor] Auto-freeze diagnostic write failed (world saves unaffected): {err}"
                    );
                }
            }
            cv.notify_all();
        }
    }
}

enum FreezeWriteOutcome {
    Written,
    DroppedDiskCap,
    Failed(String),
}

#[inline]
fn diagnostics_dir(saves_root: &Path) -> PathBuf {
    saves_root.join("diagnostics")
}

#[inline]
fn auto_freeze_dir(saves_root: &Path) -> PathBuf {
    diagnostics_dir(saves_root).join(AUTO_FREEZE_SUBDIR)
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn validate_existing_auto_freeze_dir(dir: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(dir)
        .map_err(|err| format!("auto-freeze symlink_metadata failed: {err}"))?;
    if is_symlink_or_reparse(&meta) {
        return Err(format!(
            "auto-freeze directory {} is a symlink or reparse point",
            dir.display()
        ));
    }
    if !meta.is_dir() {
        return Err(format!(
            "auto-freeze path {} is not a directory",
            dir.display()
        ));
    }
    Ok(())
}

fn ensure_safe_auto_freeze_dir(dir: &Path) -> Result<(), String> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if is_symlink_or_reparse(&meta) {
                return Err(format!(
                    "auto-freeze directory {} is a symlink or reparse point",
                    dir.display()
                ));
            }
            if !meta.is_dir() {
                return Err(format!(
                    "auto-freeze path {} is not a directory",
                    dir.display()
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
            validate_existing_auto_freeze_dir(dir)
        }
        Err(err) => Err(format!("auto-freeze symlink_metadata failed: {err}")),
    }
}

fn execute_freeze_write_job(job: FreezeWriteJob) -> FreezeWriteOutcome {
    let dir = auto_freeze_dir(&job.saves_root);
    if let Err(err) = ensure_safe_auto_freeze_dir(&dir) {
        return FreezeWriteOutcome::Failed(err);
    }
    let toml_body = match toml::to_string_pretty(&job.snapshot) {
        Ok(body) => body,
        Err(err) => return FreezeWriteOutcome::Failed(format!("toml serialize failed: {err}")),
    };
    let total_rows = job.pre_rows.len() + 1 + job.post_rows.len();
    let csv_body = format_csv_rows(
        total_rows,
        job.pre_rows
            .iter()
            .map(|r| (r, "pre"))
            .chain(std::iter::once((&job.event_row, "event")))
            .chain(job.post_rows.iter().map(|r| (r, "post"))),
    );
    let needed_bytes = (toml_body.len() + csv_body.len()) as u64;
    match enforce_freeze_disk_budget(&dir, job.severity, needed_bytes, job.limits) {
        FreezeBudgetOutcome::Admitted => {}
        FreezeBudgetOutcome::QuotaExceeded => return FreezeWriteOutcome::DroppedDiskCap,
        FreezeBudgetOutcome::RejectedUnsafeOrIncomplete(err) => {
            return FreezeWriteOutcome::Failed(err);
        }
    }

    let csv_path = dir.join(&job.csv_name);
    if let Err(err) = fs::write(&csv_path, csv_body) {
        return FreezeWriteOutcome::Failed(format!("write freeze csv failed: {err}"));
    }
    let toml_path = dir.join(&job.toml_name);
    if let Err(err) = fs::write(&toml_path, toml_body) {
        let _ = fs::remove_file(&csv_path);
        return FreezeWriteOutcome::Failed(format!("write freeze toml failed: {err}"));
    }
    eprintln!(
        "[Verdantor] Auto-freeze capture saved ({}, {} pre + {} post): {}",
        job.severity.as_str(),
        job.pre_rows.len(),
        job.post_rows.len(),
        toml_path.display()
    );
    FreezeWriteOutcome::Written
}

struct FreezeBundleEntry {
    is_priority: bool,
    files: Vec<(PathBuf, u64)>,
}

struct ScannedEntryMeta {
    is_file: bool,
    len: u64,
}

struct ScannedFreezeEntry {
    path: PathBuf,
    file_name: String,
    metadata: std::io::Result<ScannedEntryMeta>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FreezeBudgetOutcome {
    Admitted,
    QuotaExceeded,
    RejectedUnsafeOrIncomplete(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FreezeBudgetReport {
    outcome: FreezeBudgetOutcome,
    #[cfg(test)]
    remaining_bytes: u64,
    #[cfg(test)]
    remaining_files: usize,
    #[cfg(test)]
    evicted_files: usize,
    #[cfg(test)]
    failed_removals: usize,
}

impl FreezeBudgetReport {
    fn new(
        outcome: FreezeBudgetOutcome,
        #[cfg(test)] remaining_bytes: u64,
        #[cfg(test)] remaining_files: usize,
        #[cfg(test)] evicted_files: usize,
        #[cfg(test)] failed_removals: usize,
    ) -> Self {
        Self {
            outcome,
            #[cfg(test)]
            remaining_bytes,
            #[cfg(test)]
            remaining_files,
            #[cfg(test)]
            evicted_files,
            #[cfg(test)]
            failed_removals,
        }
    }
}

/// 仅管理 `diagnostics/auto-freeze/` 专属子目录中 `freeze-*` 自动留证文件的磁盘与数量硬上限，
/// 绝不扫描、迁移或删除父目录中的手动 `diag-*`/`ring-*`/`trace-*`/`crash-*`、历史旧文件或世界存档；
/// 对符号链接/重解析点目录与不完整目录扫描均采用 fail-closed 拒绝，单文件 `metadata()` 失败保守计为 1 个文件；
/// 淘汰时仅在 `fs::remove_file` 实际返回 `Ok(())` 后扣减字节与文件计数，删除失败的文件不重复重试以免死循环。
/// 零堆分配热路径的帧耗环形缓冲、平滑 EMA、尖刺黑匣子、`F9` 连续录制与 `F10` 保存提示状态。
///
/// # Why / Purpose
/// 作为全客户端唯一的真实帧间隔（`Time<Real>`）与三段耗时（`main_cpu_ms` / `render_cpu_ms` / `gpu_pass_ms`）口径，
/// 统一承接结构化 HUD 的平滑帧率/分位数/波形展示、`F10` 诊断包 + 600 帧环形回溯导出与 `F9` 连续时序录制，
/// 避免各模块重复读表或被 `Time<Virtual>` 250 ms 封顶截断。
///
/// # Performance Overhead / Tradeoffs
/// - 启动期一次性预分配定容 `600` 帧 `Box<[TraceRow]>` 与 `[Option<SpikeEvent>; 16]`，常态零运行期堆分配、零磁盘 I/O；
///   分位数与 24 柱波形仅在 HUD 刷新周期内按最近 `240` 帧切片计算。
/// - `F9` 录制仅在手动开启时预分配定容内存缓冲（`3,600` 帧），录制期间零磁盘 I/O，停止时一次性写入 `.csv`。
#[derive(Resource)]
pub struct FrameDiagnostics {
    ring: Box<[TraceRow]>,
    ring_cursor: usize,
    ring_len: usize,
    #[cfg(any(feature = "gpu-timing", test))]
    last_gpu_batch_time: Option<Instant>,
    ema_ms: f64,
    total_frames: u64,
    playing_frames: u64,
    bench_active_frames: u64,
    bench_activity: BenchActivity,
    expected_pauses: ExpectedPauseCounts,
    suppress_export_frame_seq: Option<u64>,
    auto_limits: AutoFreezeLimits,
    active_capture: Option<ActiveFreezeCapture>,
    burst_history: VecDeque<(f64, FreezeSeverity)>,
    burst_window_dropped: u64,
    auto_writer: AsyncFreezeWriter,
    exit_finalized: bool,
    prev_frame: Option<PrevFrameTelemetry>,
    spikes: [Option<SpikeEvent>; SPIKE_HISTORY_LEN],
    spike_cursor: usize,
    total_spikes: u64,
    max_render_acked_seq: u64,
    trace_recording: bool,
    trace_rows: Vec<TraceRow>,
    toast_message: Option<String>,
    toast_expires_at: Option<Duration>,
    last_crash_sync: Option<Duration>,
}

impl Default for FrameDiagnostics {
    fn default() -> Self {
        Self {
            ring: vec![TraceRow::default(); RING_HISTORY_LEN].into_boxed_slice(),
            ring_cursor: 0,
            ring_len: 0,
            #[cfg(any(feature = "gpu-timing", test))]
            last_gpu_batch_time: None,
            ema_ms: 8.0,
            total_frames: 0,
            playing_frames: 0,
            bench_active_frames: 0,
            bench_activity: BenchActivity::None,
            expected_pauses: ExpectedPauseCounts::default(),
            suppress_export_frame_seq: None,
            auto_limits: AutoFreezeLimits::default(),
            active_capture: None,
            burst_history: VecDeque::new(),
            burst_window_dropped: 0,
            auto_writer: AsyncFreezeWriter::default(),
            exit_finalized: false,
            prev_frame: None,
            spikes: std::array::from_fn(|_| None),
            spike_cursor: 0,
            total_spikes: 0,
            max_render_acked_seq: 0,
            trace_recording: false,
            trace_rows: Vec::new(),
            toast_message: None,
            toast_expires_at: None,
            last_crash_sync: None,
        }
    }
}

impl FrameDiagnostics {
    #[cfg(test)]
    pub fn record_sample(
        &mut self,
        dt_ms: f32,
        is_playing: bool,
        spike_builder: impl FnOnce(u64) -> SpikeEvent,
    ) {
        self.record_frame(
            TraceRow {
                frame_ms: dt_ms,
                ..Default::default()
            },
            is_playing,
            spike_builder,
        );
    }

    fn record_frame(
        &mut self,
        mut row: TraceRow,
        is_playing: bool,
        spike_builder: impl FnOnce(u64) -> SpikeEvent,
    ) -> Option<TraceRow> {
        let dt_ms = row.frame_ms;
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return None;
        }
        self.ema_ms = self.ema_ms * 0.9 + f64::from(dt_ms) * 0.1;
        self.total_frames += 1;
        if row.frame == 0 {
            row.frame = self.total_frames;
        }
        if is_playing {
            self.playing_frames += 1;
        } else {
            self.playing_frames = 0;
        }
        self.ring[self.ring_cursor] = row;
        self.ring_cursor = (self.ring_cursor + 1) % RING_HISTORY_LEN;
        if self.ring_len < RING_HISTORY_LEN {
            self.ring_len += 1;
        }
        if is_playing
            && row.context != FrameContextTag::DiagnosticExport
            && self.playing_frames > SPIKE_WARMUP_FRAMES
            && dt_ms >= SPIKE_THRESHOLD_MS
        {
            let ev = spike_builder(row.frame);
            self.spikes[self.spike_cursor] = Some(ev);
            self.spike_cursor = (self.spike_cursor + 1) % SPIKE_HISTORY_LEN;
            self.total_spikes += 1;
        }
        Some(row)
    }

    fn latest_ring_row(&self) -> Option<&TraceRow> {
        if self.ring_len == 0 {
            return None;
        }
        let idx = (self.ring_cursor + RING_HISTORY_LEN - 1) % RING_HISTORY_LEN;
        Some(&self.ring[idx])
    }

    /// 按提取帧序号 `frame_seq` 异步回填已完成的 `RenderApp` 耗时，避免流水线并发帧错位覆盖。
    fn backfill_render_cpu_ms(&mut self, frame_seq: u64, render_cpu_ms: f32) {
        if frame_seq == 0 || !render_cpu_ms.is_finite() || render_cpu_ms < 0.0 {
            return;
        }
        self.max_render_acked_seq = self.max_render_acked_seq.max(frame_seq);

        for offset in 0..self.ring_len {
            let idx = (self.ring_cursor + RING_HISTORY_LEN - 1 - offset) % RING_HISTORY_LEN;
            let row_frame = self.ring[idx].frame;
            if row_frame == frame_seq {
                self.ring[idx].render_cpu_ms = Some(render_cpu_ms);
                break;
            }
            if row_frame != 0 && row_frame < frame_seq {
                break;
            }
        }
        for slot in &mut self.spikes {
            if let Some(ev) = slot
                && ev.frame_index == frame_seq
            {
                ev.render_cpu_ms = Some(render_cpu_ms);
            }
        }
        if self.trace_recording
            && let Some(row) = find_row_by_frame_mut(&mut self.trace_rows, frame_seq)
        {
            row.render_cpu_ms = Some(render_cpu_ms);
        }
        if let Some(cap) = self.active_capture.as_mut() {
            if cap.event_row.frame == frame_seq {
                cap.event_row.render_cpu_ms = Some(render_cpu_ms);
            } else if frame_seq < cap.event_row.frame {
                if let Some(row) = find_row_by_frame_mut(&mut cap.pre_rows, frame_seq) {
                    row.render_cpu_ms = Some(render_cpu_ms);
                }
            } else if let Some(row) = find_row_by_frame_mut(&mut cap.post_rows, frame_seq) {
                row.render_cpu_ms = Some(render_cpu_ms);
            }
            for ev in &mut cap.snapshot.perf.recent_spikes {
                if ev.frame_index == frame_seq {
                    ev.render_cpu_ms = Some(render_cpu_ms);
                }
            }
        }
    }

    /// 按提取帧序号 `frame_seq` 异步回填已完成的硬件 GPU Pass 耗时，避免滞后批次错归属到到达帧。
    #[cfg(any(feature = "gpu-timing", test))]
    fn backfill_gpu_pass_ms(&mut self, frame_seq: u64, gpu_pass_ms: f32) {
        if frame_seq == 0 || !gpu_pass_ms.is_finite() || gpu_pass_ms < 0.0 {
            return;
        }

        for offset in 0..self.ring_len {
            let idx = (self.ring_cursor + RING_HISTORY_LEN - 1 - offset) % RING_HISTORY_LEN;
            let row_frame = self.ring[idx].frame;
            if row_frame == frame_seq {
                self.ring[idx].gpu_pass_ms = Some(gpu_pass_ms);
                break;
            }
            if row_frame != 0 && row_frame < frame_seq {
                break;
            }
        }
        for slot in &mut self.spikes {
            if let Some(ev) = slot
                && ev.frame_index == frame_seq
            {
                ev.gpu_pass_ms = Some(gpu_pass_ms);
            }
        }
        if self.trace_recording
            && let Some(row) = find_row_by_frame_mut(&mut self.trace_rows, frame_seq)
        {
            row.gpu_pass_ms = Some(gpu_pass_ms);
        }
        if let Some(cap) = self.active_capture.as_mut() {
            if cap.event_row.frame == frame_seq {
                cap.event_row.gpu_pass_ms = Some(gpu_pass_ms);
            } else if frame_seq < cap.event_row.frame {
                if let Some(row) = find_row_by_frame_mut(&mut cap.pre_rows, frame_seq) {
                    row.gpu_pass_ms = Some(gpu_pass_ms);
                }
            } else if let Some(row) = find_row_by_frame_mut(&mut cap.post_rows, frame_seq) {
                row.gpu_pass_ms = Some(gpu_pass_ms);
            }
            for ev in &mut cap.snapshot.perf.recent_spikes {
                if ev.frame_index == frame_seq {
                    ev.gpu_pass_ms = Some(gpu_pass_ms);
                }
            }
        }
    }

    #[cfg(any(feature = "gpu-timing", test))]
    fn drain_and_backfill_gpu_pass_samples(&mut self, store: &DiagnosticsStore) {
        let samples = collect_fresh_gpu_pass_samples(store, &mut self.last_gpu_batch_time);
        for sample in samples {
            if let Some(seq) = sample.frame_seq {
                self.backfill_gpu_pass_ms(seq, sample.gpu_pass_ms);
            }
        }
    }

    fn total_dropped_captures(&self) -> u64 {
        let stats = self.auto_writer.stats();
        self.burst_window_dropped + stats.dropped_queue_full + stats.dropped_disk_cap
    }

    /// 在冻结恢复当下立刻冻结/复制事前环窗口（按 `pre_target_secs` 与同 `world_epoch` 边界截断）。
    fn snapshot_pre_history_for_event(
        &self,
        event_row: TraceRow,
    ) -> (Vec<TraceRow>, f64, Option<String>) {
        if self.ring_len <= 1 {
            return (
                Vec::new(),
                0.0,
                Some("session_shorter_than_window".to_owned()),
            );
        }
        let target_ms = self.auto_limits.pre_target_secs * 1000.0;
        let event_start_mono_ms = event_row.mono_ms - f64::from(event_row.frame_ms);
        let mut selected_count = 0_usize;
        let mut covered_ms = 0.0_f64;
        let mut hit_world_boundary = false;

        // 环形缓冲最新槽位（offset = 0）即为刚写入的 event_row，向前追溯 offset = 1..ring_len。
        for offset in 1..self.ring_len {
            let idx = (self.ring_cursor + RING_HISTORY_LEN - 1 - offset) % RING_HISTORY_LEN;
            let r = &self.ring[idx];
            if r.world_epoch != event_row.world_epoch {
                hit_world_boundary = true;
                break;
            }
            selected_count = offset;
            let row_start_mono_ms = r.mono_ms - f64::from(r.frame_ms);
            let mono_span = event_start_mono_ms - row_start_mono_ms;
            covered_ms = if mono_span.is_finite() && mono_span > 0.0 {
                mono_span
            } else {
                covered_ms + f64::from(r.frame_ms)
            };
            if covered_ms >= target_ms {
                break;
            }
        }

        let mut pre_rows = Vec::with_capacity(selected_count);
        for offset in (1..=selected_count).rev() {
            let idx = (self.ring_cursor + RING_HISTORY_LEN - 1 - offset) % RING_HISTORY_LEN;
            pre_rows.push(self.ring[idx]);
        }

        let pre_gap_reason = if covered_ms + 1e-3 >= target_ms {
            None
        } else if hit_world_boundary {
            Some("world_switch_boundary".to_owned())
        } else if self.ring_len >= RING_HISTORY_LEN {
            Some("ring_capacity_capped".to_owned())
        } else {
            Some("session_shorter_than_window".to_owned())
        };
        (pre_rows, covered_ms, pre_gap_reason)
    }

    fn admit_burst_window(&mut self, mono_ms: f64, severity: FreezeSeverity) -> bool {
        let window_ms = self.auto_limits.burst_window_ms;
        while let Some(&(ts, _)) = self.burst_history.front() {
            if mono_ms - ts > window_ms {
                self.burst_history.pop_front();
            } else {
                break;
            }
        }
        let limit = match severity {
            FreezeSeverity::AutoPreserve => self.auto_limits.burst_max_auto_preserve,
            FreezeSeverity::PriorityFreeze => self.auto_limits.burst_max_priority,
        };
        if self.burst_history.len() >= limit {
            self.burst_window_dropped += 1;
            return false;
        }
        self.burst_history.push_back((mono_ms, severity));
        true
    }

    fn finalize_active_capture(&mut self, post_gap_reason: Option<String>) {
        let Some(mut cap) = self.active_capture.take() else {
            return;
        };
        let post_covered_ms = compute_post_covered_ms(&cap.event_row, &cap.post_rows);
        let render_ack_status = if cap.event_row.render_cpu_ms.is_some() {
            "acked"
        } else if self.max_render_acked_seq > 0 {
            "missing_timeout"
        } else {
            "unavailable"
        };
        let stem = format!("freeze-{}-{}", cap.stamp.tag(), cap.severity.file_code());
        let toml_name = format!("{stem}.toml");
        let csv_name = format!("{stem}.csv");

        cap.snapshot.capture.trigger = cap.severity.as_str().to_owned();
        cap.snapshot.capture.severity = cap.severity.as_str().to_owned();
        cap.snapshot.capture.post_frames = cap.post_rows.len();
        cap.snapshot.capture.post_covered_ms = post_covered_ms;
        cap.snapshot.capture.post_gap_reason = post_gap_reason;
        cap.snapshot.capture.render_ack_status = render_ack_status.to_owned();
        cap.snapshot.capture.timeline_csv = csv_name.clone();
        cap.snapshot.capture.coalesced_stalls = cap.coalesced_stalls;
        cap.snapshot.capture.max_stall_ms = cap.max_stall_ms;
        cap.snapshot.capture.dropped_burst_captures = self.total_dropped_captures();
        cap.snapshot.capture.expected_pauses = self.expected_pauses;
        cap.snapshot.capture.coalesced_events = cap.coalesced_events;
        cap.snapshot.perf.render_cpu_ms = cap.event_row.render_cpu_ms;
        cap.snapshot.perf.gpu_pass_ms = cap.event_row.gpu_pass_ms;

        let job = FreezeWriteJob {
            saves_root: cap.saves_root,
            toml_name,
            csv_name,
            severity: cap.severity,
            snapshot: cap.snapshot,
            pre_rows: cap.pre_rows,
            event_row: cap.event_row,
            post_rows: cap.post_rows,
            limits: self.auto_limits,
        };
        self.auto_writer.try_submit(job);
    }

    fn finalize_and_shutdown(&mut self, timeout: Duration) {
        if self.active_capture.is_some() {
            self.finalize_active_capture(Some("app_exit".to_owned()));
        }
        self.auto_writer.drain_and_shutdown(timeout);
    }

    #[cfg(test)]
    pub(crate) fn set_auto_freeze_limits(&mut self, limits: AutoFreezeLimits) {
        self.auto_limits = limits;
    }

    #[cfg(test)]
    pub(crate) fn has_active_freeze_capture(&self) -> bool {
        self.active_capture.is_some()
    }

    #[cfg(test)]
    pub(crate) fn wait_auto_freeze_writes(&self, timeout: Duration) -> bool {
        self.auto_writer.wait_until_idle(timeout)
    }

    #[cfg(test)]
    fn auto_writer_stats(&self) -> AsyncWriterStats {
        self.auto_writer.stats()
    }

    #[must_use]
    pub fn ema_ms(&self) -> f64 {
        self.ema_ms
    }

    #[inline]
    pub(crate) fn set_bench_activity(&mut self, activity: BenchActivity) {
        if activity != BenchActivity::Active {
            self.bench_active_frames = 0;
        }
        self.bench_activity = activity;
    }

    #[inline]
    #[must_use]
    pub(crate) const fn expected_pauses(&self) -> ExpectedPauseCounts {
        self.expected_pauses
    }

    /// 返回通过 `RenderTelemetry` 回签环形队列已确认完成的最大提取帧序号（`RenderSystems::PostCleanup`）。
    #[must_use]
    pub(crate) const fn max_render_acked_seq(&self) -> u64 {
        self.max_render_acked_seq
    }

    pub fn start_trace(&mut self, now: Duration) {
        self.trace_rows.clear();
        if self.trace_rows.capacity() < TRACE_MAX_SAMPLES {
            self.trace_rows
                .reserve_exact(TRACE_MAX_SAMPLES - self.trace_rows.capacity());
        }
        self.trace_recording = true;
        self.set_toast("Recording trace... (F9 to stop)".to_owned(), now);
    }

    #[cfg(test)]
    #[must_use]
    pub fn is_recording_trace(&self) -> bool {
        self.trace_recording
    }

    #[must_use]
    pub fn summary(&self) -> FramePerfSummary {
        let count = self.ring_len.min(FRAME_HISTORY_LEN);
        if count == 0 {
            return FramePerfSummary::default();
        }
        let mut sorted = [0.0_f32; FRAME_HISTORY_LEN];
        let mut spikes_over_16ms = 0_usize;
        let mut max_ms = 0.0_f32;

        // 按时间顺序（旧 -> 新）取最近至多 240 帧窗口，同步聚合 24 根波形柱（每柱取桶内最大帧耗以凸显尖刺）。
        let start = (self.ring_cursor + RING_HISTORY_LEN - count) % RING_HISTORY_LEN;
        let mut sparkline = [0.0_f32; SPARKLINE_BARS];
        for (i, slot) in sorted.iter_mut().enumerate().take(count) {
            let v = self.ring[(start + i) % RING_HISTORY_LEN].frame_ms;
            *slot = v;
            if v > max_ms {
                max_ms = v;
            }
            if v >= 16.7 {
                spikes_over_16ms += 1;
            }
            let bucket = (i * SPARKLINE_BARS) / count;
            if v > sparkline[bucket] {
                sparkline[bucket] = v;
            }
        }
        let slice = &mut sorted[..count];
        slice.sort_unstable_by(f32::total_cmp);

        FramePerfSummary {
            sample_count: count,
            p50_ms: percentile(slice, 0.50),
            p95_ms: percentile(slice, 0.95),
            p99_ms: percentile(slice, 0.99),
            max_ms,
            spikes_over_16ms,
            sparkline,
        }
    }

    fn iter_ring_chronological(&self) -> impl Iterator<Item = &TraceRow> {
        let start = if self.ring_len == RING_HISTORY_LEN {
            self.ring_cursor
        } else {
            0
        };
        (0..self.ring_len).map(move |offset| &self.ring[(start + offset) % RING_HISTORY_LEN])
    }

    fn ring_covered_ms(&self) -> f64 {
        if self.ring_len == 0 {
            return 0.0;
        }
        let oldest_idx = if self.ring_len == RING_HISTORY_LEN {
            self.ring_cursor
        } else {
            0
        };
        let newest_idx = (self.ring_cursor + RING_HISTORY_LEN - 1) % RING_HISTORY_LEN;
        let oldest = &self.ring[oldest_idx];
        let newest = &self.ring[newest_idx];
        let span = newest.mono_ms - (oldest.mono_ms - f64::from(oldest.frame_ms));
        if span.is_finite() && span > 0.0 {
            span
        } else {
            self.iter_ring_chronological()
                .map(|r| f64::from(r.frame_ms))
                .sum()
        }
    }

    #[must_use]
    pub fn total_spikes(&self) -> u64 {
        self.total_spikes
    }

    #[must_use]
    pub fn recent_spikes(&self) -> Vec<SpikeEvent> {
        let mut out = Vec::with_capacity(SPIKE_HISTORY_LEN);
        for offset in 0..SPIKE_HISTORY_LEN {
            let idx = (self.spike_cursor + offset) % SPIKE_HISTORY_LEN;
            if let Some(ev) = &self.spikes[idx] {
                out.push(ev.clone());
            }
        }
        out
    }

    /// 返回 `[start_seq..=end_seq]` 区间内已记录的高耗时尖刺事件只读切片。
    #[must_use]
    pub(crate) fn spikes_in_seq_range(
        &self,
        start_seq: Option<u64>,
        end_seq: Option<u64>,
    ) -> Vec<SpikeEvent> {
        self.recent_spikes()
            .into_iter()
            .filter(|ev| {
                start_seq.is_none_or(|s| ev.frame_index >= s)
                    && end_seq.is_none_or(|e| ev.frame_index <= e)
            })
            .collect()
    }

    pub fn set_toast(&mut self, msg: String, now: Duration) {
        self.toast_message = Some(msg);
        self.toast_expires_at = Some(now + TOAST_DURATION);
    }

    #[must_use]
    pub fn active_toast(&self, now: Duration) -> Option<&str> {
        let expires = self.toast_expires_at?;
        if now <= expires {
            self.toast_message.as_deref()
        } else {
            None
        }
    }
}

#[inline]
fn find_row_by_frame_mut(rows: &mut [TraceRow], frame_seq: u64) -> Option<&mut TraceRow> {
    for row in rows.iter_mut().rev() {
        if row.frame == frame_seq {
            return Some(row);
        }
        if row.frame != 0 && row.frame < frame_seq {
            break;
        }
    }
    None
}

#[inline]
fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(crate = "world::serde")]
struct CrashContext {
    diagnostics_dir: String,
    gpu_adapter: String,
    gpu_backend: String,
    world_name: String,
    seed_hex: String,
    pos: [f64; 3],
    yaw_pitch: [f32; 2],
    lod_max: u8,
    lod_quality: String,
    loaded_chunks: usize,
    visible_meshes: usize,
    p50_ms: f32,
    p99_ms: f32,
    repro_command: String,
}

#[derive(Debug, Clone, Copy)]
struct ExportStamp {
    unix_secs: u64,
    unix_millis: u64,
    seq: u64,
}

impl ExportStamp {
    fn next() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO);
        let seq = NEXT_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
        Self {
            unix_secs: now.as_secs(),
            unix_millis: now.as_millis().min(u128::from(u64::MAX)) as u64,
            seq,
        }
    }

    fn tag(self) -> String {
        format!("{}-s{:04}", self.unix_millis, self.seq)
    }

    fn manual_event_id(self) -> String {
        format!("manual-{}", self.tag())
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct CoalescedStallSummary {
    frame_seq: u64,
    mono_ms: f64,
    frame_ms: f32,
    severity: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct CaptureSection {
    event_id: String,
    trigger: String,
    severity: String,
    event_frame_seq: u64,
    event_mono_ms: f64,
    event_frame_ms: f32,
    event_context: String,
    pre_target_secs: f64,
    post_target_secs: f64,
    pre_frames: usize,
    post_frames: usize,
    pre_covered_ms: f64,
    post_covered_ms: f64,
    pre_gap_reason: Option<String>,
    post_gap_reason: Option<String>,
    render_ack_status: String,
    timeline_csv: String,
    coalesced_stalls: usize,
    max_stall_ms: f32,
    dropped_burst_captures: u64,
    expected_pauses: ExpectedPauseCounts,
    coalesced_events: Vec<CoalescedStallSummary>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(crate = "world::serde")]
struct FrameQueueSnapshot {
    frame_seq: u64,
    mono_ms: f64,
    loaded_chunks: usize,
    lod_meshes: [usize; LOD_LEVEL_COUNT],
    main_opaque_bins: usize,
    gpu_geom_mib: f32,
    pending_gen: usize,
    in_flight_gen: usize,
    pending_mesh: usize,
    in_flight_mesh: usize,
    pending_pack: usize,
    pending_install: usize,
    superseded: usize,
}

impl FrameQueueSnapshot {
    fn from_row(row: &TraceRow) -> Self {
        Self {
            frame_seq: row.frame,
            mono_ms: row.mono_ms,
            loaded_chunks: row.loaded_l0,
            lod_meshes: row.lod_meshes,
            main_opaque_bins: row.bins,
            gpu_geom_mib: row.gpu_geom_mib,
            pending_gen: row.pending_gen,
            in_flight_gen: row.in_flight_gen,
            pending_mesh: row.pending_mesh,
            in_flight_mesh: row.in_flight_mesh,
            pending_pack: row.pending_pack,
            pending_install: row.pending_install,
            superseded: row.superseded,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct DiagnosticSnapshot {
    schema_version: u32,
    timestamp_unix_secs: u64,
    timestamp_unix_millis: u64,
    capture: CaptureSection,
    build: BuildSection,
    hardware: HardwareSection,
    settings: SettingsSection,
    world: WorldSection,
    perf: PerfSection,
    memory: MemorySection,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct BuildSection {
    version: String,
    os: String,
    arch: String,
    profile: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct HardwareSection {
    gpu_adapter: String,
    backend: String,
    gpu_preprocessing: String,
    multi_draw_indirect_count: bool,
    timestamp_query_supported: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct SettingsSection {
    display_mode: String,
    window_physical: [u32; 2],
    render_scale_percent: u32,
    anti_aliasing: String,
    vsync: bool,
    lod_max: u8,
    lod_quality: String,
    radius_chunks: i64,
    time_mode: String,
    debug_view: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct WorldSection {
    world_name: String,
    seed_hex: String,
    day_phase: f32,
    play_mode: String,
    move_mode: String,
    pos: [f64; 3],
    yaw_pitch: [f32; 2],
    chunk: [i64; 3],
    repro_command: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct PerfSection {
    frame_seq: u64,
    mono_ms: f64,
    frame_ms: f32,
    context: String,
    sample_frames: usize,
    ring_buffer_frames: usize,
    p50_ms: f32,
    p95_ms: f32,
    p99_ms: f32,
    max_ms: f32,
    spikes_over_16ms_window: usize,
    total_spikes_over_20ms: u64,
    main_cpu_ms: f32,
    render_cpu_ms: Option<f32>,
    gpu_pass_ms: Option<f32>,
    cpu_stream_view_ms: f32,
    cpu_stream_poll_ms: f32,
    cpu_pack_install_ms: f32,
    last_edit_ms: f32,
    event_queues: FrameQueueSnapshot,
    recent_spikes: Vec<SpikeEvent>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
struct MemorySection {
    snapshot_frame_seq: u64,
    snapshot_scope: String,
    loaded_chunks: usize,
    uniform_chunks: usize,
    mixed_chunks: usize,
    visible_meshes: usize,
    lod_meshes: [usize; LOD_LEVEL_COUNT],
    total_triangles: usize,
    main_opaque_batches: usize,
    main_opaque_bins: usize,
    shadow_batches: usize,
    voxel_mib: f64,
    bytes_per_voxel: f64,
    gpu_geom_mib: f64,
    pbr_vram_mib: f64,
    pending_gen: usize,
    in_flight_gen: usize,
    pending_mesh: usize,
    in_flight_mesh: usize,
    pending_pack: usize,
    in_flight_pack: usize,
    pending_install: usize,
    superseded: usize,
    storage_saved_chunks: usize,
    storage_pending_dirty: usize,
}

/// 生成可直接复制粘贴复现现场的 CLI 命令（不含个人本机路径）。
#[must_use]
pub(crate) fn format_repro_command(
    seed: u64,
    pos: [f64; 3],
    yaw_pitch: [f32; 2],
    view_config: ViewConfig,
    render_scale_pct: u32,
    aa_cli: &str,
) -> String {
    let quality = match view_config.lod_quality {
        world::LodQuality::Low => "low",
        world::LodQuality::Medium => "med",
        world::LodQuality::High => "high",
    };
    format!(
        "verdantor --seed 0x{seed:016x} --repro-pose {:.4},{:.4},{:.4},{:.3},{:.3} --lod-max {} --lod-quality {quality} --radius {} --render-scale {render_scale_pct} --aa {aa_cli}",
        pos[0],
        pos[1],
        pos[2],
        yaw_pitch[0],
        yaw_pitch[1],
        view_config.lod_max,
        view_config.radius_chunks,
    )
}

/// 安装进程级 Panic 诊断钩子：发生崩溃时自动在 `<saves_root>/diagnostics/crash-<ts>.toml` 留档。
pub(crate) fn install_panic_diagnostic_hook(saves_root: &Path) {
    let diag_dir = diagnostics_dir(saves_root);
    let ctx = CRASH_CONTEXT.get_or_init(|| Arc::new(Mutex::new(CrashContext::default())));
    if let Ok(mut guard) = ctx.lock() {
        guard.diagnostics_dir = diag_dir.to_string_lossy().into_owned();
    }

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(shared) = CRASH_CONTEXT.get()
                && let Ok(ctx) = shared.lock()
                && !ctx.diagnostics_dir.is_empty()
            {
                let dir = PathBuf::from(&ctx.diagnostics_dir);
                if fs::create_dir_all(&dir).is_ok() {
                    let stamp = ExportStamp::next();
                    let path = dir.join(format!("crash-{}.toml", stamp.tag()));
                    let location = info.location().map_or_else(
                        || "unknown".to_owned(),
                        |l| format!("{}:{}:{}", l.file(), l.line(), l.column()),
                    );
                    let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
                        (*s).to_owned()
                    } else if let Some(s) = info.payload().downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "non-string panic payload".to_owned()
                    };
                    #[derive(Serialize)]
                    #[serde(crate = "world::serde")]
                    struct CrashReport<'a> {
                        schema_version: u32,
                        timestamp_unix_secs: u64,
                        version: &'static str,
                        os: &'static str,
                        arch: &'static str,
                        panic_message: String,
                        panic_location: String,
                        context: &'a CrashContext,
                    }
                    let report = CrashReport {
                        schema_version: 1,
                        timestamp_unix_secs: stamp.unix_secs,
                        version: env!("CARGO_PKG_VERSION"),
                        os: std::env::consts::OS,
                        arch: std::env::consts::ARCH,
                        panic_message: payload,
                        panic_location: location,
                        context: &ctx,
                    };
                    if let Ok(body) = toml::to_string_pretty(&report)
                        && fs::write(&path, body).is_ok()
                    {
                        eprintln!("[Verdantor] Crash diagnostic saved: {}", path.display());
                    }
                }
            }
        }));
        prev_hook(info);
    }));
}

#[derive(SystemParam)]
struct DiagnosticSources<'w, 's> {
    real_time: Option<Res<'w, Time<Real>>>,
    time: Res<'w, Time>,
    main_cpu_timer: Option<Res<'w, MainCpuFrameTimer>>,
    #[cfg(feature = "gpu-timing")]
    diagnostics_store: Option<Res<'w, DiagnosticsStore>>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    view_config: Res<'w, ViewConfig>,
    cam_state: Res<'w, CameraState>,
    camera: Query<'w, 's, &'static Transform, With<FlyCamera>>,
    window: Query<'w, 's, &'static Window, With<bevy::window::PrimaryWindow>>,
    sync: Res<'w, WorldSyncState>,
    telemetry: Res<'w, SharedRenderTelemetry>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    settings: Option<Res<'w, SettingsState>>,
    menu: Option<Res<'w, PauseMenuState>>,
    player: Option<Res<'w, PlayerState>>,
    inventory: Option<Res<'w, PlayerInventory>>,
    edit: Option<Res<'w, EditState>>,
    time_of_day: Option<Res<'w, TimeOfDay>>,
    saves_root: Option<Res<'w, SavesRoot>>,
}

fn handle_debug_hotkeys(
    sources: DiagnosticSources,
    mut debug_view: ResMut<DebugViewMode>,
    mut diag: ResMut<FrameDiagnostics>,
) {
    let in_title = sources
        .menu
        .as_deref()
        .is_some_and(|m| m.mode == GameMode::Title);
    if !in_title && sources.keys.just_pressed(KeyCode::F4) {
        *debug_view = debug_view.next();
    }

    if !in_title && sources.keys.just_pressed(KeyCode::F9) {
        let now = sources
            .real_time
            .as_deref()
            .map_or(Duration::ZERO, Time::elapsed);
        if diag.trace_recording {
            let saves_root = sources
                .saves_root
                .as_deref()
                .map_or_else(|| PathBuf::from("saves"), |r| r.0.clone());
            let cur_seq = sources
                .main_cpu_timer
                .as_deref()
                .map_or(0, MainCpuFrameTimer::current_seq);
            diag.suppress_export_frame_seq = Some(cur_seq);
            flush_trace_to_disk(&mut diag, &saves_root, now);
        } else {
            diag.start_trace(now);
        }
        sources
            .telemetry
            .0
            .set_diag_inventory_active(diag.trace_recording);
    }

    if sources.keys.just_pressed(KeyCode::F10) {
        let saves_root = sources
            .saves_root
            .as_deref()
            .map_or_else(|| PathBuf::from("saves"), |r| r.0.clone());
        let cur_seq = sources
            .main_cpu_timer
            .as_deref()
            .map_or(0, MainCpuFrameTimer::current_seq);
        diag.suppress_export_frame_seq = Some(cur_seq);
        let diag_dir = diagnostics_dir(&saves_root);
        let stamp = allocate_unique_export_stamp(&diag_dir, "diag", ".toml");
        let stamp_tag = stamp.tag();
        let toml_name = format!("diag-{stamp_tag}.toml");
        let ring_name = format!("ring-{stamp_tag}.csv");
        let latest_row = diag.latest_ring_row().copied().unwrap_or_default();
        let pre_covered_ms = diag.ring_covered_ms();
        let render_ack_status = if latest_row.render_cpu_ms.is_some() {
            "acked"
        } else if diag.max_render_acked_seq > 0 {
            "pending"
        } else {
            "unavailable"
        };
        let capture = CaptureSection {
            event_id: stamp.manual_event_id(),
            trigger: "manual_f10".to_owned(),
            severity: "manual".to_owned(),
            event_frame_seq: latest_row.frame,
            event_mono_ms: latest_row.mono_ms,
            event_frame_ms: latest_row.frame_ms,
            event_context: latest_row.context.as_str().to_owned(),
            pre_target_secs: 0.0,
            post_target_secs: 0.0,
            pre_frames: diag.ring_len,
            post_frames: 0,
            pre_covered_ms,
            post_covered_ms: 0.0,
            pre_gap_reason: None,
            post_gap_reason: Some("manual_snapshot_no_tail".to_owned()),
            render_ack_status: render_ack_status.to_owned(),
            timeline_csv: ring_name.clone(),
            coalesced_stalls: 0,
            max_stall_ms: latest_row.frame_ms,
            dropped_burst_captures: diag.total_dropped_captures(),
            expected_pauses: diag.expected_pauses(),
            coalesced_events: Vec::new(),
        };
        let snapshot = build_diagnostic_snapshot(
            &sources,
            &diag,
            *debug_view,
            stamp,
            latest_row,
            capture,
            "export_time_live",
        );
        let now = sources
            .real_time
            .as_deref()
            .map_or(Duration::ZERO, Time::elapsed);
        match write_diagnostic_snapshot(&saves_root, &toml_name, &snapshot) {
            Ok(toml_path) => {
                eprintln!(
                    "[Verdantor] Diagnostic snapshot saved: {}",
                    toml_path.display()
                );
                let ring_status = match write_ring_trace_csv(&saves_root, &ring_name, &diag) {
                    Ok(ring_path) => {
                        eprintln!(
                            "[Verdantor] Ring buffer trace saved ({} frames): {}",
                            diag.ring_len,
                            ring_path.display()
                        );
                        " (+ring)"
                    }
                    Err(err) => {
                        eprintln!("[Verdantor] Failed to save ring buffer trace: {err}");
                        " (ring save failed)"
                    }
                };
                let file_name = toml_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("diag.toml");
                diag.set_toast(
                    format!("Saved diagnostic: diagnostics/{file_name}{ring_status}"),
                    now,
                );
            }
            Err(err) => {
                eprintln!("[Verdantor] Failed to save diagnostic snapshot: {err}");
                diag.set_toast(format!("Diagnostic save failed: {err}"), now);
            }
        }
    }
}

fn allocate_unique_export_stamp(dir: &Path, prefix: &str, ext: &str) -> ExportStamp {
    for _ in 0..64 {
        let stamp = ExportStamp::next();
        let candidate = dir.join(format!("{prefix}-{}{ext}", stamp.tag()));
        if !candidate.exists() {
            return stamp;
        }
    }
    ExportStamp::next()
}

fn build_diagnostic_snapshot(
    sources: &DiagnosticSources,
    diag: &FrameDiagnostics,
    debug_view: DebugViewMode,
    stamp: ExportStamp,
    anchor_row: TraceRow,
    capture: CaptureSection,
    snapshot_scope: &str,
) -> DiagnosticSnapshot {
    let render = sources.telemetry.0.snapshot();
    let stats = sources.sync.stats();
    let queues = sources.sync.queue_snapshot();
    let perf = diag.summary();
    let snapshot_frame_seq = sources
        .main_cpu_timer
        .as_deref()
        .map_or(diag.total_frames, MainCpuFrameTimer::current_seq);
    let (gpu_adapter, backend) = render
        .adapter
        .unwrap_or_else(|| ("unknown".to_owned(), "unknown".to_owned()));
    let preprocessing = match render.preprocessing_mode {
        2 => "Culling",
        1 => "PreprocessingOnly",
        _ => "None",
    };

    let (win_w, win_h) = sources
        .window
        .single()
        .map_or((0, 0), |w| (w.physical_width(), w.physical_height()));
    let display_mode = sources
        .settings
        .as_deref()
        .map_or("Borderless", |s| s.settings.display_mode.label())
        .to_owned();
    let vsync = sources.settings.as_deref().is_none_or(|s| s.settings.vsync);
    let (render_scale_percent, anti_aliasing_label, aa_cli) = sources
        .render_scale
        .as_deref()
        .map_or((100, "SMAA High", "smaa"), |p| {
            (
                p.scale.percent(),
                p.anti_aliasing.label(),
                p.anti_aliasing.cli_tag(),
            )
        });
    let (time_mode, day_phase) = sources
        .time_of_day
        .as_deref()
        .map_or(("Day", 0.50), |t| (t.mode.label(), t.phase));

    let cam_tf = sources.camera.single().ok();
    let pos = cam_tf.map_or([0.0; 3], |tf| {
        sources.cam_state.world_meters(tf.translation)
    });
    let chunk = cam_tf.map_or(ChunkCoord::default(), |tf| {
        sources.cam_state.chunk_coord(tf.translation)
    });
    let yaw_pitch = [sources.cam_state.yaw, sources.cam_state.pitch];
    let seed = sources.sync.active_seed();
    let play_mode = if sources
        .inventory
        .as_deref()
        .is_some_and(PlayerInventory::is_creative)
    {
        "Creative"
    } else {
        "Survival"
    };
    let move_mode = match sources.player.as_deref().map(|p| p.mode) {
        Some(MoveMode::Fly) => "Fly",
        Some(MoveMode::Walk) => "Walk",
        None => "Unknown",
    };
    let (storage_saved_chunks, storage_pending_dirty) = sources
        .sync
        .storage_stats()
        .map_or((0, 0), |s| (s.saved_chunks, s.pending_dirty));
    let pbr_vram_mib = sources
        .pbr_stats
        .as_deref()
        .map_or(0.0, |p| p.vram_bytes as f64 / (1024.0 * 1024.0));

    DiagnosticSnapshot {
        schema_version: DIAGNOSTIC_SCHEMA_VERSION,
        timestamp_unix_secs: stamp.unix_secs,
        timestamp_unix_millis: stamp.unix_millis,
        capture,
        build: BuildSection {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            profile: if cfg!(debug_assertions) {
                "debug".to_owned()
            } else {
                "release".to_owned()
            },
        },
        hardware: HardwareSection {
            gpu_adapter,
            backend,
            gpu_preprocessing: preprocessing.to_owned(),
            multi_draw_indirect_count: render.multi_draw_indirect_count,
            timestamp_query_supported: render.timestamp_query_supported,
        },
        settings: SettingsSection {
            display_mode,
            window_physical: [win_w, win_h],
            render_scale_percent: u32::from(render_scale_percent),
            anti_aliasing: anti_aliasing_label.to_owned(),
            vsync,
            lod_max: sources.view_config.lod_max,
            lod_quality: sources.view_config.lod_quality.label().to_owned(),
            radius_chunks: sources.view_config.radius_chunks,
            time_mode: time_mode.to_owned(),
            debug_view: debug_view.label().to_owned(),
        },
        world: WorldSection {
            world_name: sources
                .sync
                .active_world_name()
                .unwrap_or("memory")
                .to_owned(),
            seed_hex: format!("0x{seed:016x}"),
            day_phase,
            play_mode: play_mode.to_owned(),
            move_mode: move_mode.to_owned(),
            pos,
            yaw_pitch,
            chunk: [chunk.x, chunk.y, chunk.z],
            repro_command: format_repro_command(
                seed,
                pos,
                yaw_pitch,
                *sources.view_config,
                u32::from(render_scale_percent),
                aa_cli,
            ),
        },
        perf: PerfSection {
            frame_seq: anchor_row.frame,
            mono_ms: anchor_row.mono_ms,
            frame_ms: anchor_row.frame_ms,
            context: anchor_row.context.as_str().to_owned(),
            sample_frames: perf.sample_count,
            ring_buffer_frames: diag.ring_len,
            p50_ms: perf.p50_ms,
            p95_ms: perf.p95_ms,
            p99_ms: perf.p99_ms,
            max_ms: perf.max_ms,
            spikes_over_16ms_window: perf.spikes_over_16ms,
            total_spikes_over_20ms: diag.total_spikes(),
            main_cpu_ms: anchor_row.main_cpu_ms,
            render_cpu_ms: anchor_row.render_cpu_ms,
            gpu_pass_ms: anchor_row.gpu_pass_ms,
            cpu_stream_view_ms: anchor_row.view_ms,
            cpu_stream_poll_ms: anchor_row.poll_ms,
            cpu_pack_install_ms: anchor_row.pack_ms,
            last_edit_ms: anchor_row.edit_ms,
            event_queues: FrameQueueSnapshot::from_row(&anchor_row),
            recent_spikes: diag.recent_spikes(),
        },
        memory: MemorySection {
            snapshot_frame_seq,
            snapshot_scope: snapshot_scope.to_owned(),
            loaded_chunks: stats.loaded_chunks,
            uniform_chunks: stats.uniform_chunks,
            mixed_chunks: stats.mixed_chunks,
            visible_meshes: sources.sync.visible_mesh_count(),
            lod_meshes: sources.sync.lod_mesh_counts(),
            total_triangles: queues.total_triangles,
            main_opaque_batches: render.main_opaque_batches,
            main_opaque_bins: render.main_opaque_bins,
            shadow_batches: render.shadow_batches,
            voxel_mib: stats.total_chunk_bytes as f64 / (1024.0 * 1024.0),
            bytes_per_voxel: stats.bytes_per_voxel,
            gpu_geom_mib: sources.telemetry.0.effective_gpu_geom_bytes(&sources.sync) as f64
                / (1024.0 * 1024.0),
            pbr_vram_mib,
            pending_gen: stats.pending_gen,
            in_flight_gen: stats.in_flight_gen,
            pending_mesh: stats.pending_mesh,
            in_flight_mesh: stats.in_flight_mesh,
            pending_pack: queues.pending_pack,
            in_flight_pack: queues.in_flight_pack,
            pending_install: queues.pending_install,
            superseded: queues.superseded,
            storage_saved_chunks,
            storage_pending_dirty,
        },
    }
}

fn flush_trace_to_disk(diag: &mut FrameDiagnostics, saves_root: &Path, now: Duration) {
    diag.trace_recording = false;
    let count = diag.trace_rows.len();
    if count == 0 {
        diag.set_toast("Trace stopped (0 frames)".to_owned(), now);
        return;
    }
    match write_frame_trace_csv(saves_root, &diag.trace_rows) {
        Ok(path) => {
            eprintln!(
                "[Verdantor] Frame trace saved ({count} frames): {}",
                path.display()
            );
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("trace.csv");
            diag.set_toast(
                format!("Saved trace ({count}f): diagnostics/{file_name}"),
                now,
            );
        }
        Err(err) => {
            eprintln!("[Verdantor] Failed to save frame trace: {err}");
            diag.set_toast(format!("Trace save failed: {err}"), now);
        }
    }
    diag.trace_rows.clear();
}

fn write_frame_trace_csv(saves_root: &Path, rows: &[TraceRow]) -> Result<PathBuf, String> {
    let diag_dir = diagnostics_dir(saves_root);
    let stamp = allocate_unique_export_stamp(&diag_dir, "trace", ".csv");
    write_csv_rows(
        saves_root,
        &format!("trace-{}.csv", stamp.tag()),
        rows.len(),
        rows.iter().map(|r| (r, "trace")),
    )
}

fn write_ring_trace_csv(
    saves_root: &Path,
    file_name: &str,
    diag: &FrameDiagnostics,
) -> Result<PathBuf, String> {
    write_csv_rows(
        saves_root,
        file_name,
        diag.ring_len,
        diag.iter_ring_chronological().map(|r| (r, "ring")),
    )
}

struct OptMs(Option<f32>);

impl std::fmt::Display for OptMs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(v) => write!(f, "{v:.3}"),
            None => Ok(()),
        }
    }
}

fn format_csv_rows<'a>(
    row_count_hint: usize,
    rows: impl Iterator<Item = (&'a TraceRow, &'static str)>,
) -> String {
    let mut csv = String::with_capacity(row_count_hint * 176 + 256);
    csv.push_str("frame,frame_ms,view_ms,poll_ms,pack_ms,edit_ms,main_cpu_ms,render_cpu_ms,gpu_pass_ms,bins,l0,l1,l2,l3,l4,loaded_l0,pending_gen,in_flight_gen,pending_mesh,in_flight_mesh,pending_pack,pending_install,superseded,gpu_geom_mib,pos_x,pos_y,pos_z,mono_ms,context,segment\n");
    for (r, segment) in rows {
        let _ = writeln!(
            csv,
            "{},{:.3},{:.4},{:.4},{:.4},{:.4},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.3},{:.3},{:.3},{:.3},{},{}",
            r.frame,
            r.frame_ms,
            r.view_ms,
            r.poll_ms,
            r.pack_ms,
            r.edit_ms,
            r.main_cpu_ms,
            OptMs(r.render_cpu_ms),
            OptMs(r.gpu_pass_ms),
            r.bins,
            r.lod_meshes[0],
            r.lod_meshes[1],
            r.lod_meshes[2],
            r.lod_meshes[3],
            r.lod_meshes[4],
            r.loaded_l0,
            r.pending_gen,
            r.in_flight_gen,
            r.pending_mesh,
            r.in_flight_mesh,
            r.pending_pack,
            r.pending_install,
            r.superseded,
            r.gpu_geom_mib,
            r.pos[0],
            r.pos[1],
            r.pos[2],
            r.mono_ms,
            r.context.as_str(),
            segment,
        );
    }
    csv
}

fn write_csv_rows<'a>(
    saves_root: &Path,
    file_name: &str,
    row_count_hint: usize,
    rows: impl Iterator<Item = (&'a TraceRow, &'static str)>,
) -> Result<PathBuf, String> {
    let dir = diagnostics_dir(saves_root);
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let path = dir.join(file_name);
    let csv = format_csv_rows(row_count_hint, rows);
    fs::write(&path, csv).map_err(|e| format!("write trace failed: {e}"))?;
    Ok(path)
}

fn write_diagnostic_snapshot(
    saves_root: &Path,
    file_name: &str,
    snapshot: &DiagnosticSnapshot,
) -> Result<PathBuf, String> {
    let dir = diagnostics_dir(saves_root);
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let body =
        toml::to_string_pretty(snapshot).map_err(|e| format!("toml serialize failed: {e}"))?;
    let path = dir.join(file_name);
    fs::write(&path, body).map_err(|e| format!("write failed: {e}"))?;
    Ok(path)
}

#[inline]
#[must_use]
pub(crate) fn default_world_seed() -> u64 {
    TerrainConfig::default().seed
}

#[cfg(test)]
#[path = "diagnostics/tests.rs"]
mod tests;
