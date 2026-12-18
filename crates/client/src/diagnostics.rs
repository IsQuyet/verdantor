use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(any(feature = "profile-tracy", test))]
use bevy::diagnostic::{Diagnostic, DiagnosticsStore};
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
/// - 依赖 `WorldSyncState`、`SharedRenderTelemetry`、`CameraState` 与 `ViewConfig`；未挂 `SavesRoot` 时退回 `./saves`。
/// - `LodMap` / `Lighting` 复用 `TerrainUniform.world_offset.w` 空闲通道，仅在模式切换瞬间写入材质，正常游玩零脏标。
/// - 尖刺录制仅在 `Playing` 态且通过 60 帧冷启动预热后生效，避免标题页/暂停态 33ms 响应式休眠污染卡顿日志。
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
/// - `gpu_pass_ms` 仅在开启 `profile-tracy` 时采集自异步独立到达的硬件 GPU Pass 时间戳批次（不强绑定 1:1 帧序号），默认构建完全跳过扫描。
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticStep {
    Sample,
    RecordFrameEnd,
}

pub struct DiagnosticsPlugin;

impl Plugin for DiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        // `bevy/trace_tracy` 会通过 `RenderPlugin` 自动挂载 `RenderDiagnosticsPlugin`；此处仅作防重补齐，默认构建零开销。
        #[cfg(feature = "profile-tracy")]
        if app.get_sub_app(bevy::render::RenderApp).is_some()
            && !app.is_plugin_added::<bevy::render::diagnostic::RenderDiagnosticsPlugin>()
        {
            app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
        }

        app.init_resource::<FrameDiagnostics>()
            .init_resource::<MainCpuFrameTimer>()
            .init_resource::<DebugViewMode>()
            .add_systems(First, mark_main_cpu_start)
            .add_systems(
                Last,
                record_main_cpu_end.in_set(DiagnosticStep::RecordFrameEnd),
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
    context: FrameContextTag,
}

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
    #[cfg(feature = "profile-tracy")]
    last_gpu_batch_time: Option<Instant>,
    ema_ms: f64,
    total_frames: u64,
    playing_frames: u64,
    bench_activity: BenchActivity,
    expected_pauses: ExpectedPauseCounts,
    suppress_export_frame_seq: Option<u64>,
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
            #[cfg(feature = "profile-tracy")]
            last_gpu_batch_time: None,
            ema_ms: 8.0,
            total_frames: 0,
            playing_frames: 0,
            bench_activity: BenchActivity::None,
            expected_pauses: ExpectedPauseCounts::default(),
            suppress_export_frame_seq: None,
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
        if is_playing && self.playing_frames > SPIKE_WARMUP_FRAMES && dt_ms >= SPIKE_THRESHOLD_MS {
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
        if self.trace_recording {
            for row in self
                .trace_rows
                .iter_mut()
                .rev()
                .take(RENDER_CPU_RING_CAP * 2)
            {
                if row.frame == frame_seq {
                    row.render_cpu_ms = Some(render_cpu_ms);
                    break;
                }
            }
        }
    }

    #[must_use]
    pub fn ema_ms(&self) -> f64 {
        self.ema_ms
    }

    #[inline]
    pub(crate) fn set_bench_activity(&mut self, activity: BenchActivity) {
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
    let diag_dir = saves_root.join("diagnostics");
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
    #[cfg(feature = "profile-tracy")]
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

#[cfg(any(feature = "profile-tracy", test))]
#[inline]
fn is_top_level_gpu_pass_diag(diag: &Diagnostic) -> bool {
    let path = diag.path().as_str();
    diag.is_enabled
        && path.starts_with("render/")
        && path.ends_with("/elapsed_gpu")
        && diag.path().components().count() == 3
}

#[cfg(any(feature = "profile-tracy", test))]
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
#[cfg(feature = "profile-tracy")]
pub(crate) const BENCH_GPU_PHASE_TAG_NAME: &str = "verdantor_bench_phase_tag";
#[cfg(any(feature = "profile-tracy", test))]
pub(crate) const BENCH_GPU_PHASE_TAG_PATH: &str = "render/verdantor_bench_phase_tag";

/// 单批异步硬件 GPU Pass 耗时拆解（严格分离主 3D 视图、深度预通道、阴影、显式后处理/UI 与未分类通道，不累加嵌套子区间）。
#[cfg(any(feature = "profile-tracy", test))]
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

#[cfg(any(feature = "profile-tracy", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuPassBucket {
    MainOpaque3d,
    DepthPrepass,
    Shadow,
    PostProcessUi,
    Other,
}

#[cfg(any(feature = "profile-tracy", test))]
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

#[cfg(any(feature = "profile-tracy", test))]
#[inline]
fn add_opt_ms(acc: &mut Option<f64>, val: f64) {
    *acc = Some(acc.unwrap_or(0.0) + val);
}

#[cfg(any(feature = "profile-tracy", test))]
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

/// 仅在新一批硬件 GPU Pass 时间戳到达时汇总顶层 `render/<pass>/elapsed_gpu`（毫秒）：
/// - 同一批时间戳若包含双相机同名 Pass 的多条记录，均会完整累加而不被 `back()` 丢弃；
/// - 停用 3D（如 `EcoOff`）或尚无新批次到达时自动排除陈旧时间片并返回 `None`。
#[cfg(any(feature = "profile-tracy", test))]
fn collect_fresh_gpu_pass_ms(
    store: &DiagnosticsStore,
    last_batch_time: &mut Option<Instant>,
) -> Option<f32> {
    let batch_time = latest_gpu_batch_time(store)?;
    if last_batch_time.is_some_and(|prev| batch_time <= prev) {
        return None;
    }
    *last_batch_time = Some(batch_time);

    let mut sum = 0.0_f64;
    let mut any = false;
    for diag in store.iter() {
        if !is_top_level_gpu_pass_diag(diag) {
            continue;
        }
        for m in diag.measurements() {
            if m.time == batch_time && m.value.is_finite() && m.value >= 0.0 {
                sum += m.value;
                any = true;
            }
        }
    }
    any.then_some(sum as f32)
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
    PrevFrameTelemetry {
        runtime,
        stream_view_ms: queues.stream_view_ms,
        stream_poll_ms: queues.stream_poll_ms,
        pack_install_ms: queues.pack_install_ms,
        last_edit_ms,
        pos,
        yaw_pitch,
        main_batches: raw.main_opaque_batches.load(Ordering::Relaxed),
        main_bins: raw.main_opaque_bins.load(Ordering::Relaxed),
        shadow_batches: raw.shadow_batches.load(Ordering::Relaxed),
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
    playing_frames_after_step: u64,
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
        return if playing_frames_after_step > BENCH_FREEZE_WARMUP_FRAMES {
            FrameContextTag::Bench
        } else {
            FrameContextTag::Warmup
        };
    }
    if playing_frames_after_step > SPIKE_WARMUP_FRAMES {
        FrameContextTag::Active
    } else {
        FrameContextTag::Warmup
    }
}

fn sample_frame_diagnostics(sources: DiagnosticSources, mut diag: ResMut<FrameDiagnostics>) {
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
    #[cfg(feature = "profile-tracy")]
    let gpu_pass_ms = sources
        .diagnostics_store
        .as_deref()
        .and_then(|store| collect_fresh_gpu_pass_ms(store, &mut diag.last_gpu_batch_time));
    #[cfg(not(feature = "profile-tracy"))]
    let gpu_pass_ms: Option<f32> = None;

    // First[N] -> First[N+1] 间隔与 First->Last 耗时量度的都是已完成帧 N，将其与上一帧捕获的 CPU 阶段/队列快照同帧对齐；
    // render_cpu_ms 初值为 None，待 RenderApp 完成后按 frame_seq 异步精确回填。
    let aligned = diag.prev_frame.replace(cur).unwrap_or(cur);
    let is_export_frame = diag
        .suppress_export_frame_seq
        .take()
        .is_some_and(|seq| seq == 0 || completed_seq == 0 || seq == completed_seq);
    let is_raw_active = !is_export_frame
        && !aligned.runtime.window_unfocused
        && !cur.runtime.window_unfocused
        && aligned.runtime.world_epoch == cur.runtime.world_epoch
        && aligned
            .runtime
            .game_mode
            .is_none_or(|m| m == GameMode::Playing)
        && cur.runtime.game_mode.is_none_or(|m| m == GameMode::Playing)
        && aligned.runtime.bench_activity != BenchActivity::ColdLoad
        && cur.runtime.bench_activity != BenchActivity::ColdLoad;
    let next_playing_frames = if is_raw_active {
        diag.playing_frames + 1
    } else {
        0
    };
    let context = resolve_interval_context(
        aligned.runtime,
        cur.runtime,
        is_export_frame,
        next_playing_frames,
    );
    let timing = FrameTimingSample {
        frame: completed_seq,
        mono_ms,
        frame_ms: dt_ms,
        main_cpu_ms,
        render_cpu_ms: None,
        gpu_pass_ms,
        context,
    };
    let row = aligned.to_trace_row(timing);

    let recorded = diag.record_frame(row, is_raw_active, |frame_index| {
        aligned.to_spike_event(frame_index, timing)
    });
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

    let mut drained_render = [(0_u64, 0_u64); RENDER_CPU_RING_CAP];
    let drained_count = sources
        .telemetry
        .0
        .drain_render_cpu_samples(&mut drained_render);
    for &(seq, ns) in &drained_render[..drained_count] {
        diag.backfill_render_cpu_ms(seq, ns as f32 / 1_000_000.0);
    }

    if diag.trace_recording && diag.trace_rows.len() >= TRACE_MAX_SAMPLES {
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
            && let Ok(mut ctx) = shared.try_lock()
        {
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
        let stamp = allocate_unique_export_stamp(&saves_root, "diag", ".toml");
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
            dropped_burst_captures: 0,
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

fn allocate_unique_export_stamp(saves_root: &Path, prefix: &str, ext: &str) -> ExportStamp {
    let dir = saves_root.join("diagnostics");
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
    let stamp = allocate_unique_export_stamp(saves_root, "trace", ".csv");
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
    let dir = saves_root.join("diagnostics");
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
    let dir = saves_root.join("diagnostics");
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let body =
        toml::to_string_pretty(snapshot).map_err(|e| format!("toml serialize failed: {e}"))?;
    let path = dir.join(file_name);
    fs::write(&path, body).map_err(|e| format!("write failed: {e}"))?;
    Ok(path)
}

fn sync_debug_view_shader(
    debug_view: Res<DebugViewMode>,
    mut last_applied: Local<Option<f32>>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    let mode_f32 = debug_view.shader_mode_f32();
    if *last_applied == Some(mode_f32) {
        return;
    }
    let Some(globals) = terrain_globals.as_deref_mut() else {
        return;
    };
    globals.set_debug_mode(mode_f32);
    *last_applied = Some(mode_f32);
}

fn draw_chunk_bounds_gizmos(
    debug_view: Res<DebugViewMode>,
    menu: Option<Res<PauseMenuState>>,
    cam_state: Res<CameraState>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut gizmos: Gizmos,
) {
    if *debug_view != DebugViewMode::LodMap {
        return;
    }
    if menu.as_deref().is_some_and(|m| m.mode == GameMode::Title) {
        return;
    }
    let Ok(cam_tf) = camera.single() else {
        return;
    };

    // 仅绘制玩家当前所在的 1 个 L0 区块白色参考线框，避免满屏杂乱悬空框。
    let cur_chunk = cam_state.chunk_coord(cam_tf.translation);
    let cur_origin_m = [
        cur_chunk.x as f32 * CHUNK_SIZE_METERS,
        cur_chunk.y as f32 * CHUNK_SIZE_METERS,
        cur_chunk.z as f32 * CHUNK_SIZE_METERS,
    ];
    let cur_center =
        cam_state.local_from_world(cur_origin_m) + Vec3::splat(CHUNK_SIZE_METERS * 0.5);
    gizmos.cube(
        Transform::from_translation(cur_center).with_scale(Vec3::splat(CHUNK_SIZE_METERS)),
        Color::srgba(0.96, 0.96, 0.98, 0.88),
    );
}

#[inline]
#[must_use]
pub(crate) fn default_world_seed() -> u64 {
    TerrainConfig::default().seed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_spike(frame_index: u64, frame_ms: f32) -> SpikeEvent {
        SpikeEvent {
            frame_index,
            frame_ms,
            main_cpu_ms: 2.1,
            render_cpu_ms: Some(1.4),
            gpu_pass_ms: Some(3.8),
            stream_view_ms: 0.2,
            stream_poll_ms: 0.4,
            pack_install_ms: 0.9,
            last_edit_ms: 0.0,
            pos: [10.0, 20.0, 30.0],
            yaw_pitch: [0.1, -0.2],
            main_batches: 1,
            main_bins: 650,
            shadow_batches: 4,
            loaded_chunks: 3000,
            visible_meshes: 2800,
            pending_gen: 0,
            in_flight_gen: 0,
            pending_mesh: 0,
            in_flight_mesh: 0,
            pending_pack: 0,
            pending_install: 0,
            superseded: 0,
        }
    }

    #[test]
    fn frame_diagnostics_percentiles_sparkline_and_spike_blackbox_work() {
        let mut diag = FrameDiagnostics::default();

        // 预热 60 帧内的高帧耗不得污染尖刺黑匣子。
        for i in 0..SPIKE_WARMUP_FRAMES {
            let ms = if i == 10 { 35.0 } else { 5.0 };
            diag.record_sample(ms, true, |idx| dummy_spike(idx, ms));
        }
        assert_eq!(diag.total_spikes(), 0);
        assert!(diag.recent_spikes().is_empty());

        // 暂停态 33ms 响应式休眠同样不得污染尖刺黑匣子，且重新进 Playing 需重新过预热。
        diag.record_sample(33.0, false, |idx| dummy_spike(idx, 33.0));
        assert_eq!(diag.total_spikes(), 0);

        for _ in 0..SPIKE_WARMUP_FRAMES {
            diag.record_sample(5.0, true, |idx| dummy_spike(idx, 5.0));
        }
        // 正式游玩期注入 2 次尖刺。
        diag.record_sample(24.5, true, |idx| dummy_spike(idx, 24.5));
        diag.record_sample(6.0, true, |idx| dummy_spike(idx, 6.0));
        diag.record_sample(31.2, true, |idx| dummy_spike(idx, 31.2));

        assert_eq!(diag.total_spikes(), 2);
        let spikes = diag.recent_spikes();
        assert_eq!(spikes.len(), 2);
        assert!((spikes[0].frame_ms - 24.5).abs() < 1e-4);
        assert!((spikes[1].frame_ms - 31.2).abs() < 1e-4);

        let summary = diag.summary();
        assert!(summary.sample_count > 100);
        assert!((summary.p50_ms - 5.0).abs() < 1e-4);
        assert!(summary.max_ms >= 33.0);
        assert!(summary.spikes_over_16ms >= 4);
        assert!(summary.sparkline.iter().any(|&b| b >= 31.0));
    }

    #[test]
    fn parse_repro_pose_and_format_repro_command_roundtrip() {
        let pose = parse_repro_pose_arg("-155.25, 7.5, 34.0, 0.42, -0.18").unwrap();
        assert_eq!(pose.pos, [-155.25, 7.5, 34.0]);
        assert!((pose.yaw - 0.42).abs() < 1e-6);
        assert!((pose.pitch + 0.18).abs() < 1e-6);

        // 超限俯仰角安全夹紧。
        let clamped = parse_repro_pose_arg("0,10,0,0,5.0").unwrap();
        assert!((clamped.pitch - 1.55).abs() < 1e-6);

        // 非法格式均被拒绝。
        for bad in [
            "",
            "1,2,3,4",
            "1,2,3,4,5,6",
            "1,2,NaN,0,0",
            "1,2,inf,0,0",
            "a,b,c,d,e",
        ] {
            assert!(parse_repro_pose_arg(bad).is_err(), "must reject '{bad}'");
        }

        let cmd = format_repro_command(
            0x0123_4567_89ab_cdef,
            [-155.25, 7.5, 34.0],
            [0.42, -0.18],
            ViewConfig::default(),
            100,
            "4x",
        );
        assert!(cmd.contains("--seed 0x0123456789abcdef"));
        assert!(cmd.contains("--repro-pose -155.2500,7.5000,34.0000,0.420,-0.180"));
        assert!(cmd.contains("--aa 4x"));
    }

    #[test]
    fn sample_frame_diagnostics_uses_unclamped_real_time_aligns_prev_frame_and_writes_f9_csv() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_trace_test_{}_{nanos}",
            std::process::id()
        ));

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<Virtual>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(WorldSyncState::new(false))
            .insert_resource(SharedRenderTelemetry(Arc::new(
                crate::world_sync::RenderTelemetry::default(),
            )))
            .insert_resource(SavesRoot(dir.clone()))
            .init_resource::<FrameDiagnostics>()
            .init_resource::<DebugViewMode>()
            .add_systems(
                Update,
                (sample_frame_diagnostics, handle_debug_hotkeys).chain(),
            );

        // 模拟 61 帧正常 5ms 预热。
        for _ in 0..=SPIKE_WARMUP_FRAMES {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .advance_by(Duration::from_millis(5));
            app.world_mut()
                .resource_mut::<Time<()>>()
                .advance_by(Duration::from_millis(5));
            app.update();
        }

        // 启动 F9 录制，并故意把 Time<Real> 推进 400ms、而虚拟时钟 Time 截断在 250ms。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F9);
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(5));
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_millis(5));
        app.update();
        assert!(
            app.world()
                .resource::<FrameDiagnostics>()
                .is_recording_trace()
        );

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(400));
        // 模拟 Time<Virtual> 默认 250ms 封顶截断：诊断必须按 Time<Real> 完整记录 400ms！
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_millis(250));
        app.update();

        let diag = app.world().resource::<FrameDiagnostics>();
        assert_eq!(diag.total_spikes(), 1);
        let spike = &diag.recent_spikes()[0];
        assert!(
            (spike.frame_ms - 400.0).abs() < 1e-2,
            "真实 400ms 卡顿绝不能被 Time<Virtual> 截断为 250ms: got {}",
            spike.frame_ms
        );
        assert!(diag.ema_ms() > 40.0);

        // 再次按 F9 停止录制并落盘 CSV。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F9);
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(6));
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_millis(6));
        app.update();
        assert!(
            !app.world()
                .resource::<FrameDiagnostics>()
                .is_recording_trace()
        );

        let diag_dir = dir.join("diagnostics");
        let csv_file = fs::read_dir(&diag_dir)
            .expect("diagnostics dir created")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e == "csv"))
            .expect("trace csv written");
        let csv_text = fs::read_to_string(&csv_file).expect("read csv");
        let lines: Vec<&str> = csv_text.lines().collect();
        assert!(
            lines.len() >= 3,
            "header + >=2 samples expected: {csv_text}"
        );
        assert!(lines[0].starts_with("frame,frame_ms,view_ms,poll_ms,pack_ms"));
        assert!(
            csv_text.contains(",400.000,"),
            "CSV 必须包含未截断的 400.000ms 行: {csv_text}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn debug_view_cycles_and_syncs_terrain_uniform_w_channel() {
        use bevy::render::storage::ShaderBuffer;

        use crate::material::{
            SharedTerrainUniformBuffer, TerrainGlobals, TerrainUniform,
            flush_terrain_globals_system, new_terrain_uniform_buffer,
        };

        let mut app = App::new();
        app.init_resource::<DebugViewMode>()
            .init_resource::<TerrainGlobals>()
            .init_resource::<Assets<ShaderBuffer>>()
            .add_systems(Update, sync_debug_view_shader)
            .add_systems(PostUpdate, flush_terrain_globals_system);

        let buf_handle = app
            .world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .add(new_terrain_uniform_buffer(&TerrainUniform::default()));
        app.insert_resource(SharedTerrainUniformBuffer(buf_handle.clone()));

        for (expected_mode, expected_w) in [
            (DebugViewMode::Off, 0.0_f32),
            (DebugViewMode::LodMap, 1.0_f32),
            (DebugViewMode::Lighting, 2.0_f32),
            (DebugViewMode::Off, 0.0_f32),
        ] {
            assert_eq!(*app.world().resource::<DebugViewMode>(), expected_mode);
            app.update();
            let w = app
                .world()
                .resource::<TerrainGlobals>()
                .uniform
                .world_offset
                .w;
            assert!((w - expected_w).abs() < 1e-6);
            let buf = app
                .world()
                .resource::<Assets<ShaderBuffer>>()
                .get(&buf_handle)
                .unwrap();
            assert_eq!(buf.buffer_size(), 96);
            let bytes = buf.cast_slice::<u8>().unwrap();
            let buf_w = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
            assert!((buf_w - expected_w).abs() < 1e-6);
            let next = app.world().resource::<DebugViewMode>().next();
            *app.world_mut().resource_mut::<DebugViewMode>() = next;
        }
    }

    #[test]
    fn diagnostic_snapshot_serializes_clean_toml_and_writes_to_disk() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_diag_test_{}_{nanos}",
            std::process::id()
        ));
        let snap = DiagnosticSnapshot {
            schema_version: DIAGNOSTIC_SCHEMA_VERSION,
            timestamp_unix_secs: 1_700_000_000,
            timestamp_unix_millis: 1_700_000_000_000,
            capture: CaptureSection {
                event_id: "manual-1700000000000-s0001".to_owned(),
                trigger: "manual_f10".to_owned(),
                severity: "manual".to_owned(),
                event_frame_seq: 88,
                event_mono_ms: 1234.5,
                event_frame_ms: 24.5,
                event_context: "active".to_owned(),
                pre_target_secs: 0.0,
                post_target_secs: 0.0,
                pre_frames: 240,
                post_frames: 0,
                pre_covered_ms: 1200.0,
                post_covered_ms: 0.0,
                pre_gap_reason: None,
                post_gap_reason: Some("manual_snapshot_no_tail".to_owned()),
                render_ack_status: "acked".to_owned(),
                timeline_csv: "ring-1700000000000-s0001.csv".to_owned(),
                coalesced_stalls: 0,
                max_stall_ms: 24.5,
                dropped_burst_captures: 0,
                expected_pauses: ExpectedPauseCounts::default(),
                coalesced_events: Vec::new(),
            },
            build: BuildSection {
                version: "0.1.0".to_owned(),
                os: "windows".to_owned(),
                arch: "x86_64".to_owned(),
                profile: "release".to_owned(),
            },
            hardware: HardwareSection {
                gpu_adapter: "Test GPU".to_owned(),
                backend: "Vulkan".to_owned(),
                gpu_preprocessing: "Culling".to_owned(),
                multi_draw_indirect_count: true,
                timestamp_query_supported: true,
            },
            settings: SettingsSection {
                display_mode: "Borderless".to_owned(),
                window_physical: [2560, 1440],
                render_scale_percent: 100,
                anti_aliasing: "MSAA 4x".to_owned(),
                vsync: true,
                lod_max: 4,
                lod_quality: "Medium".to_owned(),
                radius_chunks: 8,
                time_mode: "Auto".to_owned(),
                debug_view: "Off".to_owned(),
            },
            world: WorldSection {
                world_name: "world-1".to_owned(),
                seed_hex: "0x000000000000002a".to_owned(),
                day_phase: 0.5,
                play_mode: "Creative".to_owned(),
                move_mode: "Fly".to_owned(),
                pos: [8.0, 15.5, 8.0],
                yaw_pitch: [-0.25, -0.22],
                chunk: [0, 0, 0],
                repro_command: "verdantor --seed 0x2a".to_owned(),
            },
            perf: PerfSection {
                frame_seq: 88,
                mono_ms: 1234.5,
                frame_ms: 24.5,
                context: "active".to_owned(),
                sample_frames: 120,
                ring_buffer_frames: 240,
                p50_ms: 5.5,
                p95_ms: 7.8,
                p99_ms: 9.2,
                max_ms: 24.5,
                spikes_over_16ms_window: 1,
                total_spikes_over_20ms: 1,
                main_cpu_ms: 2.1,
                render_cpu_ms: Some(1.4),
                gpu_pass_ms: Some(3.8),
                cpu_stream_view_ms: 0.12,
                cpu_stream_poll_ms: 0.34,
                cpu_pack_install_ms: 0.56,
                last_edit_ms: 1.2,
                event_queues: FrameQueueSnapshot {
                    frame_seq: 88,
                    mono_ms: 1234.5,
                    loaded_chunks: 3328,
                    lod_meshes: [1207, 552, 339, 360, 458],
                    main_opaque_bins: 657,
                    gpu_geom_mib: 216.01,
                    pending_gen: 0,
                    in_flight_gen: 0,
                    pending_mesh: 0,
                    in_flight_mesh: 0,
                    pending_pack: 0,
                    pending_install: 0,
                    superseded: 0,
                },
                recent_spikes: vec![dummy_spike(88, 24.5)],
            },
            memory: MemorySection {
                snapshot_frame_seq: 89,
                snapshot_scope: "export_time_live".to_owned(),
                loaded_chunks: 3328,
                uniform_chunks: 2114,
                mixed_chunks: 1214,
                visible_meshes: 2916,
                lod_meshes: [1207, 552, 339, 360, 458],
                total_triangles: 11_614_990,
                main_opaque_batches: 1,
                main_opaque_bins: 657,
                shadow_batches: 4,
                voxel_mib: 27.86,
                bytes_per_voxel: 0.268,
                gpu_geom_mib: 216.01,
                pbr_vram_mib: 256.0,
                pending_gen: 0,
                in_flight_gen: 0,
                pending_mesh: 0,
                in_flight_mesh: 0,
                pending_pack: 0,
                in_flight_pack: 0,
                pending_install: 0,
                superseded: 0,
                storage_saved_chunks: 12,
                storage_pending_dirty: 0,
            },
        };
        let path = write_diagnostic_snapshot(&dir, "diag-1700000000000-s0001.toml", &snap)
            .expect("write snapshot");
        let text = fs::read_to_string(&path).expect("read snapshot");
        assert!(text.contains("[hardware]"));
        assert!(text.contains("[world]"));
        assert!(text.contains("[perf]"));
        assert!(text.contains("main_cpu_ms"));
        assert!(text.contains("render_cpu_ms"));
        assert!(text.contains("gpu_pass_ms"));
        assert!(text.contains("[[perf.recent_spikes]]"));
        assert!(text.contains("repro_command"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn f10_exports_toml_and_ring_csv_with_three_tier_timings_and_400ms_spike() {
        use std::collections::HashSet;
        use std::sync::atomic::AtomicBool;

        use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_ring_f10_test_{}_{nanos}",
            std::process::id()
        ));
        let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
        let busy_work = Arc::new(AtomicBool::new(false));
        let busy_flag = Arc::clone(&busy_work);

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<Virtual>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(WorldSyncState::new(false))
            .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .insert_resource(SavesRoot(dir.clone()))
            .add_plugins(DiagnosticsPlugin)
            .add_systems(
                Update,
                (move || {
                    if busy_flag.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                })
                .before(sample_frame_diagnostics),
            );

        let advance_and_update = |app: &mut App, real_ms: u64, virtual_ms: u64| {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .advance_by(Duration::from_millis(real_ms));
            app.world_mut()
                .resource_mut::<Time<()>>()
                .advance_by(Duration::from_millis(virtual_ms));
            app.update();
        };

        // 1. 预热阶段（Frame 1 先建立基线跳过，随后 61 帧入环）：未收到 RenderApp 与 GPU 批次时，
        //    render_cpu_ms 与 gpu_pass_ms 均应保留 None（CSV 为空单元格）。
        for _ in 0..=(SPIKE_WARMUP_FRAMES + 1) {
            advance_and_update(&mut app, 6, 6);
        }

        // 在尖刺帧打开真实工作负载以验证 First -> Last 实际测得正值 main_cpu_ms。
        busy_work.store(true, Ordering::Relaxed);
        advance_and_update(&mut app, 6, 6);
        let seq_spike = app.world().resource::<MainCpuFrameTimer>().current_seq();
        busy_work.store(false, Ordering::Relaxed);

        // 模拟主线程 400ms 真实主循环间隔卡顿（同时故意让 Time<Real> 仅推进 6ms 以模拟 Bevy TimeSender 2-slot FIFO 滞后），
        // 验证 400ms 尖刺仍严格绑定在 seq_spike 上而不是错位到 seq_spike + 1！
        app.world_mut()
            .resource_mut::<MainCpuFrameTimer>()
            .rewind_prev_first(Duration::from_millis(400));

        // 在尖刺汇报帧到达一批硬件 GPU Pass 时间戳（profile-tracy 下会被采集，默认构建保持零开销跳过）。
        let mut store = DiagnosticsStore::default();
        let now = Instant::now();
        for (path, val) in [
            ("render/prepass/elapsed_gpu", 1.25_f64),
            ("render/main_opaque_pass_3d/elapsed_gpu", 2.50_f64),
            // 4 段嵌套路径不得重复累加到顶层汇总中。
            ("render/cas/cas_pass/elapsed_gpu", 9.99_f64),
        ] {
            let mut d = Diagnostic::new(DiagnosticPath::new(path));
            d.add_measurement(DiagnosticMeasurement {
                time: now,
                value: val,
            });
            store.add(d);
        }
        app.insert_resource(store);

        advance_and_update(&mut app, 6, 6);
        let seq_post = app
            .world()
            .resource::<MainCpuFrameTimer>()
            .last_completed_seq
            .expect("post frame completed_seq");
        assert_eq!(seq_post, seq_spike + 1);

        // 模拟流水线异步到达：慢帧 seq_spike (35ms) 与随后快帧 seq_post (3ms) 先后入队，
        // 快帧绝不能覆盖慢帧，且必须按各自 frame_seq 精确回填到对应 TraceRow 与 SpikeEvent。
        telemetry.push_render_cpu_sample(seq_spike, 35_000_000);
        telemetry.push_render_cpu_sample(seq_post, 3_000_000);

        // 尖刺后恢复帧 + 按下 F10 触发事后回溯导出（无需事先按 F9）。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F10);
        advance_and_update(&mut app, 7, 7);

        let diag = app.world().resource::<FrameDiagnostics>();
        assert_eq!(diag.total_spikes(), 1);
        let spike = &diag.recent_spikes()[0];
        assert_eq!(spike.frame_index, seq_spike);
        assert!(
            spike.frame_ms >= 400.0 && spike.frame_ms < 450.0,
            "400ms 主循环间隔必须严格落在 seq_spike 上，不受 TimeSender FIFO 滞后错位: got {}",
            spike.frame_ms
        );
        assert!(
            spike.main_cpu_ms > 0.5,
            "First -> Last 必须实测出正值主线程耗时: got {}",
            spike.main_cpu_ms
        );
        assert!((spike.render_cpu_ms.expect("spike render_cpu_ms backfilled") - 35.0).abs() < 1e-3);
        if cfg!(feature = "profile-tracy") {
            assert!((spike.gpu_pass_ms.expect("gpu_pass_ms available") - 3.75).abs() < 1e-3);
        } else {
            assert_eq!(spike.gpu_pass_ms, None);
        }

        let diag_dir = dir.join("diagnostics");
        let mut toml_file = None;
        let mut ring_file = None;
        for entry in fs::read_dir(&diag_dir).expect("diagnostics dir exists") {
            let p = entry.unwrap().path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with("diag-") && name.ends_with(".toml") {
                toml_file = Some(p);
            } else if name.starts_with("ring-") && name.ends_with(".csv") {
                ring_file = Some(p);
            }
        }
        let toml_text = fs::read_to_string(toml_file.expect("diag-<ts>.toml written")).unwrap();
        let ring_text = fs::read_to_string(ring_file.expect("ring-<ts>.csv written")).unwrap();

        // TOML [perf] 必须与最新环形尾帧 seq_post 一致：render_cpu_ms = 3.0，且因 seq_post 无新 GPU 批次而省略 gpu_pass_ms
        // （同时 [[perf.recent_spikes]] 仍完整保留 seq_spike 上的 gpu_pass_ms = 3.75）。
        let perf_header = toml_text
            .split("[perf]")
            .nth(1)
            .and_then(|s| s.split("[[perf.recent_spikes]]").next())
            .expect("[perf] section before recent_spikes");
        assert!(perf_header.contains("main_cpu_ms ="));
        assert!(perf_header.contains("render_cpu_ms = 3.0"));
        assert!(
            !perf_header.contains("gpu_pass_ms ="),
            "[perf] 不得把上一帧陈旧 gpu_pass_ms 顺延到无新 GPU 批次的尾帧: {perf_header}"
        );
        assert!(toml_text.contains("ring_buffer_frames ="));
        if cfg!(feature = "profile-tracy") {
            assert!(toml_text.contains("gpu_pass_ms = 3.75"));
        } else {
            assert!(!toml_text.contains("gpu_pass_ms ="));
        }

        let ring_lines: Vec<&str> = ring_text.lines().collect();
        assert_eq!(
            ring_lines.len(),
            1 + (SPIKE_WARMUP_FRAMES as usize + 4),
            "ring-<ts>.csv 必须包含全部前后帧与尖刺波形"
        );
        assert!(ring_lines[0].contains("main_cpu_ms,render_cpu_ms,gpu_pass_ms"));

        // 验证环形帧号严格递增且无重复 `1`。
        let mut seen_frames = HashSet::new();
        let mut prev_frame = 0_u64;
        for line in &ring_lines[1..] {
            let f: u64 = line.split(',').next().unwrap().parse().unwrap();
            assert!(
                f > prev_frame,
                "ring frame must strictly increase: {f} after {prev_frame}"
            );
            assert!(seen_frames.insert(f), "duplicate frame id {f}");
            prev_frame = f;
        }

        let spike_line_idx = ring_lines
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(idx, l)| {
                let mut cols = l.split(',');
                let frame_id: u64 = cols.next()?.parse().ok()?;
                let frame_ms: f32 = cols.next()?.parse().ok()?;
                (frame_id == seq_spike && frame_ms >= 400.0).then_some(idx)
            })
            .expect("ring csv must record >=400ms spike on exact seq_spike row");
        assert!(spike_line_idx > 1, "must contain pre-spike frames");
        assert!(
            spike_line_idx + 1 < ring_lines.len(),
            "must contain post-spike frame"
        );
        // 慢帧 seq_spike 必须保留 35.000ms，不能被快帧 3.000ms 覆盖，且未到达 GPU 数据时不得写 0.000。
        let cols_spike: Vec<&str> = ring_lines[spike_line_idx].split(',').collect();
        assert_eq!(cols_spike[7], "35.000");
        if cfg!(feature = "profile-tracy") {
            assert_eq!(cols_spike[8], "3.750");
        } else {
            assert_eq!(cols_spike[8], "");
        }
        let cols_post: Vec<&str> = ring_lines[spike_line_idx + 1].split(',').collect();
        assert_eq!(cols_post[7], "3.000");
        // 尖刺后帧未到达新 GPU 批次，不得重复上一批次值或写 0.000。
        assert_eq!(cols_post[8], "");
        // 预热早期（render_cpu_ms=None, gpu_pass_ms=None）必须输出空单元格 `,,` 而非 `0.000`。
        let cols_warmup: Vec<&str> = ring_lines[1].split(',').collect();
        assert_eq!(cols_warmup[7], "");
        assert_eq!(cols_warmup[8], "");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn f9_auto_flush_at_capacity_includes_backfilled_render_cpu_ms_on_final_row() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_f9_autoflush_test_{}_{nanos}",
            std::process::id()
        ));
        let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<Virtual>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(WorldSyncState::new(false))
            .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .insert_resource(SavesRoot(dir.clone()))
            .add_plugins(DiagnosticsPlugin);

        // 先走过 Frame 1 建立基线，再按 F9 启动录制。
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F9);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        assert!(
            app.world()
                .resource::<FrameDiagnostics>()
                .is_recording_trace()
        );

        // 推进至还差 1 帧达到 TRACE_MAX_SAMPLES（F9 开启当帧在 sample_frame_diagnostics 之后生效，尚无样本入队）。
        for _ in 0..(TRACE_MAX_SAMPLES - 1) {
            app.update();
        }
        assert!(
            app.world()
                .resource::<FrameDiagnostics>()
                .is_recording_trace()
        );

        // 在第 3,600 帧即将录制的 completed_seq 上预置异步到达的 render_cpu_ms (12.345ms)。
        let final_seq = app.world().resource::<MainCpuFrameTimer>().current_seq();
        telemetry.push_render_cpu_sample(final_seq, 12_345_000);

        // 第 3,600 帧触发自动落盘：必须先回填 final_seq 的 12.345ms 再写盘清空！
        app.update();
        assert!(
            !app.world()
                .resource::<FrameDiagnostics>()
                .is_recording_trace()
        );

        let diag_dir = dir.join("diagnostics");
        let trace_file = fs::read_dir(&diag_dir)
            .expect("diagnostics dir created")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("trace-") && n.ends_with(".csv"))
            })
            .expect("auto-flushed trace csv written");
        let csv_text = fs::read_to_string(&trace_file).expect("read trace csv");
        let lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(lines.len(), 1 + TRACE_MAX_SAMPLES);
        let last_cols: Vec<&str> = lines.last().unwrap().split(',').collect();
        assert_eq!(last_cols[0], final_seq.to_string());
        assert_eq!(last_cols[7], "12.345");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_fresh_gpu_pass_ms_handles_dual_cameras_excludes_stale_and_dedups_repeats() {
        use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

        let mut store = DiagnosticsStore::default();
        let mut last_batch_time = None;
        assert_eq!(
            collect_fresh_gpu_pass_ms(&store, &mut last_batch_time),
            None
        );

        let t1 = Instant::now();
        let mut pass_3d = Diagnostic::new(DiagnosticPath::new(
            "render/main_opaque_pass_3d/elapsed_gpu",
        ));
        pass_3d.add_measurement(DiagnosticMeasurement {
            time: t1,
            value: 2.50,
        });
        store.add(pass_3d);

        // 模拟双相机同帧写出两条同名 Pass 记录（均带批次时间 t1）：两条必须都被累加，不能被 back() 丢弃。
        let mut upscaling = Diagnostic::new(DiagnosticPath::new("render/upscaling/elapsed_gpu"));
        upscaling.add_measurement(DiagnosticMeasurement {
            time: t1,
            value: 0.40,
        });
        upscaling.add_measurement(DiagnosticMeasurement {
            time: t1,
            value: 0.60,
        });
        store.add(upscaling);

        // 4 段嵌套路径不得重复累加。
        let mut nested = Diagnostic::new(DiagnosticPath::new("render/cas/cas_pass/elapsed_gpu"));
        nested.add_measurement(DiagnosticMeasurement {
            time: t1,
            value: 9.99,
        });
        store.add(nested);

        let batch1 = collect_fresh_gpu_pass_ms(&store, &mut last_batch_time)
            .expect("first GPU batch must be collected");
        assert!((batch1 - 3.50).abs() < 1e-4, "got {batch1}");

        // 同一批次无新数据到达时不得重复回报旧值。
        assert_eq!(
            collect_fresh_gpu_pass_ms(&store, &mut last_batch_time),
            None
        );

        // 模拟 EcoOff 关闭 3D 后仅 2D Pass 产生新批次 t2：陈旧停留在 t1 的 3D Pass 必须被排除。
        let t2 = t1 + Duration::from_millis(16);
        store
            .get_mut(&DiagnosticPath::new("render/upscaling/elapsed_gpu"))
            .unwrap()
            .add_measurement(DiagnosticMeasurement {
                time: t2,
                value: 0.25,
            });
        let batch2 = collect_fresh_gpu_pass_ms(&store, &mut last_batch_time)
            .expect("second GPU batch must exclude stale 3D pass");
        assert!((batch2 - 0.25).abs() < 1e-4, "got {batch2}");
    }

    #[test]
    fn collect_fresh_gpu_pass_batch_separates_passes_and_rejects_ambiguous_multi_view() {
        use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

        let add_diag =
            |store: &mut DiagnosticsStore, t: Instant, path: &'static str, vals: &[f64]| {
                let dp = DiagnosticPath::new(path);
                if store.get(&dp).is_none() {
                    store.add(Diagnostic::new(dp.clone()));
                }
                let d = store.get_mut(&dp).unwrap();
                for &v in vals {
                    d.add_measurement(DiagnosticMeasurement { time: t, value: v });
                }
            };

        // 1. 单主 3D 视图（含 Bevy 0.20.1 EARLY+LATE 两条同名 per_view_shadow_pass）+ 2D/UI + 未分类通道必须精确分桶。
        let mut store = DiagnosticsStore::default();
        let mut last_batch_time = None;
        let t1 = Instant::now();
        add_diag(
            &mut store,
            t1,
            "render/main_opaque_pass_3d/elapsed_gpu",
            &[2.40],
        );
        add_diag(&mut store, t1, "render/early prepass/elapsed_gpu", &[0.55]);
        add_diag(
            &mut store,
            t1,
            "render/per_view_shadow_pass/elapsed_gpu",
            &[0.55, 0.20],
        );
        add_diag(&mut store, t1, BENCH_GPU_PHASE_TAG_PATH, &[5.0]);
        add_diag(&mut store, t1, "render/ui/elapsed_gpu", &[0.20]);
        add_diag(
            &mut store,
            t1,
            "render/main_opaque_pass_2d/elapsed_gpu",
            &[0.15],
        );
        add_diag(
            &mut store,
            t1,
            "render/main_transparent_pass_3d/elapsed_gpu",
            &[0.30],
        );
        add_diag(
            &mut store,
            t1,
            "render/auxiliary_views/elapsed_gpu",
            &[0.10],
        );
        // 4 段嵌套子区间（cas_pass 与 shadow indirect）严禁与父区间重复累加。
        add_diag(&mut store, t1, "render/cas/cas_pass/elapsed_gpu", &[9.99]);
        add_diag(
            &mut store,
            t1,
            "render/per_view_shadow_pass/early_view_shadow_indirect_parameters_building/elapsed_gpu",
            &[8.88],
        );

        let batch = collect_fresh_gpu_pass_batch(&store, &mut last_batch_time)
            .expect("fresh GPU batch must be collected");
        assert!(!batch.ambiguous_multi_view);
        assert_eq!(batch.multi_view_main_opaque_count, 1);
        assert_eq!(batch.source_phase_tag, Some(5));
        assert!((batch.main_opaque_pass_ms.unwrap() - 2.40).abs() < 1e-6);
        assert!((batch.depth_prepass_ms.unwrap() - 0.55).abs() < 1e-6);
        // 早晚两条同名 per_view_shadow_pass 须合计为 0.75ms，且 auxiliary_views 绝不能混入 shadow_pass。
        assert!((batch.shadow_pass_ms.unwrap() - 0.75).abs() < 1e-6);
        assert_eq!(
            batch.shadow_pass_paths,
            vec!["render/per_view_shadow_pass/elapsed_gpu"]
        );
        // main_transparent_pass_3d 与 auxiliary_views 绝不能混入 post_process_ui，必须进 other_passes。
        assert!((batch.post_process_ui_ms.unwrap() - 0.35).abs() < 1e-6);
        assert!((batch.other_passes_ms.unwrap() - 0.40).abs() < 1e-6);
        assert_eq!(
            batch.other_passes_paths,
            vec![
                "render/auxiliary_views/elapsed_gpu",
                "render/main_transparent_pass_3d/elapsed_gpu",
            ]
        );
        assert!((batch.gpu_total_ms.unwrap() - (2.40 + 0.55 + 0.75 + 0.35 + 0.40)).abs() < 1e-6);
        // 同一批时间戳禁止重复采样。
        assert!(collect_fresh_gpu_pass_batch(&store, &mut last_batch_time).is_none());

        // 2. 逆序双 3D 相机（副 3D 相机 1.10ms 先于主相机 2.40ms 写入）：必须标为 ambiguous_multi_view 并拒绝错归属！
        let t2 = t1 + Duration::from_millis(16);
        add_diag(
            &mut store,
            t2,
            "render/main_opaque_pass_3d/elapsed_gpu",
            &[1.10, 2.40],
        );
        add_diag(
            &mut store,
            t2,
            "render/early prepass/elapsed_gpu",
            &[0.30, 0.55],
        );
        add_diag(
            &mut store,
            t2,
            "render/per_view_shadow_pass/elapsed_gpu",
            &[0.45, 0.75],
        );
        add_diag(&mut store, t2, "render/ui/elapsed_gpu", &[0.20]);

        let amb = collect_fresh_gpu_pass_batch(&store, &mut last_batch_time)
            .expect("ambiguous batch must still be reported");
        assert!(amb.ambiguous_multi_view);
        assert_eq!(amb.multi_view_main_opaque_count, 2);
        assert!(amb.main_opaque_pass_ms.is_none());
        assert!(amb.depth_prepass_ms.is_none());
        assert!(amb.shadow_pass_ms.is_none());
        assert!(amb.gpu_total_ms.is_none());
    }

    #[test]
    fn render_schedule_first_to_post_cleanup_pushes_indexed_render_cpu_sample() {
        use crate::world_sync::{
            ExtractedTerrainMeshes, RENDER_CPU_RING_CAP, RenderCpuFrameTimer, RenderTelemetry,
            mark_render_cpu_start, record_render_cpu_end,
        };
        use bevy::render::{Render, RenderSystems};

        let telemetry = Arc::new(RenderTelemetry::default());
        let mut world = World::new();
        world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
        let mut extracted = ExtractedTerrainMeshes::default();
        extracted.frame_seq = 42;
        world.insert_resource(extracted);
        world.init_resource::<RenderCpuFrameTimer>();

        let mut first_sched = Schedule::new(First);
        first_sched.add_systems(mark_render_cpu_start);

        let mut render_sched = Render::base_schedule();
        render_sched.add_systems((
            || std::thread::sleep(Duration::from_millis(1)),
            record_render_cpu_end.in_set(RenderSystems::PostCleanup),
        ));

        first_sched.run(&mut world);
        render_sched.run(&mut world);

        let mut out = [(0_u64, 0_u64); RENDER_CPU_RING_CAP];
        let count = telemetry.drain_render_cpu_samples(&mut out);
        assert_eq!(count, 1);
        assert_eq!(out[0].0, 42);
        assert!(out[0].1 > 0, "render_cpu_ns must be positive: {}", out[0].1);
    }

    #[test]
    fn ring_buffer_wraps_cleanly_at_capacity_and_retains_latest_frames() {
        let mut diag = FrameDiagnostics::default();
        let total = RING_HISTORY_LEN + 50;
        for i in 1..=total {
            let ms = 4.0 + (i % 5) as f32;
            diag.record_frame(
                TraceRow {
                    frame_ms: ms,
                    main_cpu_ms: 1.0,
                    render_cpu_ms: Some(0.5),
                    gpu_pass_ms: None,
                    ..Default::default()
                },
                true,
                |idx| dummy_spike(idx, ms),
            );
        }
        assert_eq!(diag.ring_len, RING_HISTORY_LEN);
        let summary = diag.summary();
        assert_eq!(summary.sample_count, FRAME_HISTORY_LEN);

        let frames: Vec<u64> = diag.iter_ring_chronological().map(|r| r.frame).collect();
        assert_eq!(frames.len(), RING_HISTORY_LEN);
        assert_eq!(frames.first().copied(), Some(51));
        assert_eq!(frames.last().copied(), Some(total as u64));
    }

    #[test]
    fn no_hud_ring_buffer_and_f10_track_live_resident_bytes_and_ignore_f9_same_frame_freshness() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_nohud_diag_{}_{nanos}",
            std::process::id()
        ));
        let telemetry = Arc::new(crate::world_sync::RenderTelemetry::default());
        // 预设过期旧值（未置位 gpu_geom_bytes_fresh），验证不会泄漏进环形缓冲或 F10 快照。
        telemetry.gpu_geom_bytes.store(123_456, Ordering::Relaxed);

        let mut sync = WorldSyncState::new(false);
        let bytes_4mib = 4 * 1024 * 1024;
        sync.seed_test_installed_bytes(world::LodCoord::l0(ChunkCoord::new(0, 0, 0)), bytes_4mib);

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<Virtual>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(sync)
            .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .insert_resource(SavesRoot(dir.clone()))
            .init_resource::<FrameDiagnostics>()
            .init_resource::<DebugViewMode>()
            .add_systems(
                Update,
                (sample_frame_diagnostics, handle_debug_hotkeys).chain(),
            );

        // 第 1 帧基线，第 2 帧写入 4 MiB 驻留值至环形缓冲。
        for _ in 0..2 {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .advance_by(Duration::from_millis(8));
            app.update();
        }
        assert_eq!(telemetry.mesh_inventory_passes(), 0);
        assert!(!telemetry.gpu_geom_bytes_is_fresh());

        // --no-hud 期间场景网格增长至 10 MiB，下一帧环形缓冲必须实时反映 10 MiB（而非 0 或旧值）。
        let bytes_6mib = 6 * 1024 * 1024;
        app.world_mut()
            .resource_mut::<WorldSyncState>()
            .seed_test_installed_bytes(world::LodCoord::l0(ChunkCoord::new(1, 0, 0)), bytes_6mib);
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(8));
        app.update();
        // 再推进 1 帧让 prev_frame 对齐写入 ring。
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(8));
        app.update();

        let latest_mib = app
            .world()
            .resource::<FrameDiagnostics>()
            .latest_ring_row()
            .expect("ring row present")
            .gpu_geom_mib;
        assert!((latest_mib - 10.0).abs() < 1e-3, "got {latest_mib}");

        // F9 与 F10 同帧按下：F9 置位需求但渲染线程尚未重采（fresh=false），F10 必须仍取 10 MiB 驻留值。
        {
            let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::F9);
            keys.press(KeyCode::F10);
        }
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(8));
        app.update();
        assert!(telemetry.needs_mesh_inventory());
        assert!(!telemetry.gpu_geom_bytes_is_fresh());

        let diag_dir = dir.join("diagnostics");
        let toml_path = fs::read_dir(&diag_dir)
            .expect("diagnostics dir exists")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("diag-") && n.ends_with(".toml"))
            })
            .expect("diag toml written");
        let raw_toml = fs::read_to_string(&toml_path).unwrap();
        assert!(
            raw_toml.contains("gpu_geom_mib = 10.0"),
            "F9+F10 同帧快照必须回退至真实 10 MiB 驻留值:\n{raw_toml}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
