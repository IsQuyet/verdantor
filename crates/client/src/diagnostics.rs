use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use voxel::ChunkCoord;
use world::serde::Serialize;
use world::toml;
use world::{LOD_LEVEL_COUNT, LodCoord, TerrainConfig};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::day_night::TimeOfDay;
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::material::{SharedTerrainMaterial, TerrainMaterial};
use crate::menu::{GameMode, PauseMenuState};
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::pbr_atlas::PbrAtlasStats;
use crate::player::{MoveMode, PlayerState};
use crate::settings::SettingsState;
use crate::title::SavesRoot;
use crate::world_sync::{SharedRenderTelemetry, WorldSyncState};

pub(crate) const FRAME_HISTORY_LEN: usize = 240;
pub(crate) const SPARKLINE_BARS: usize = 24;
const SPIKE_HISTORY_LEN: usize = 16;
const SPIKE_THRESHOLD_MS: f32 = 20.0;
const SPIKE_WARMUP_FRAMES: u64 = 60;
const TOAST_DURATION: Duration = Duration::from_millis(3500);
const CRASH_CTX_SYNC_INTERVAL: Duration = Duration::from_secs(1);
const CHUNK_BOUNDS_DRAW_RADIUS_M: f32 = 96.0;
const CHUNK_BOUNDS_MAX_BOXES: usize = 96;

static CRASH_CONTEXT: OnceLock<Arc<Mutex<CrashContext>>> = OnceLock::new();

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
/// 在 Release 构建下提供零外部依赖的运行时可观测性：
/// 1. 维护固定长度零堆分配的 240 帧耗时环形缓冲与 16 条卡顿尖刺黑匣子，用于精准定位偶发低帧；
/// 2. 提供 `F4` 3D 调试视图（区块/LOD 边界线框、光照热力、世界法线）辅助排查构网与光照；
/// 3. 提供 `F10` 一键导出纯文本 `.toml` 诊断包与 Panic Hook 崩溃留档，配合 `--repro-pose` 直达复现现场。
///
/// # Requires / Pitfalls
/// - 依赖 `WorldSyncState`、`SharedRenderTelemetry`、`CameraState` 与 `ViewConfig`；未挂 `SavesRoot` 时退回 `./saves`。
/// - `LightView` / `NormalView` 复用 `TerrainUniform.world_offset.w` 空闲通道，仅在模式切换瞬间写入材质，正常游玩零脏标。
/// - 尖刺录制仅在 `Playing` 态且通过 60 帧冷启动预热后生效，避免标题页/暂停态 33ms 响应式休眠污染卡顿日志。
///
/// # Performance Overhead / Tradeoffs
/// - 每帧仅向栈数组 `[f32; 240]` 写入 1 个 `f32`（`< 1 µs`，零堆分配）；分位数与 24 柱波形仅在 HUD 刷新或导出时按需计算。
/// - `DebugViewMode::Off` 时 0 Gizmo 调用、0 材质写入；崩溃上下文快照按 `1 Hz` 低频更新，无锁竞争。
///
/// # High-level Mechanism
/// `sample_frame_diagnostics` 在 `ClientStep::Hud` 前采集真实帧耗并捕获 `>= 20ms` 尖刺快照；
/// `handle_debug_hotkeys` 处理 `F4` 视图切换与 `F10` 异步无关的瞬时 `.toml` 落盘；
/// `draw_chunk_bounds_gizmos` 与 `sync_debug_view_shader` 按需驱动 3D 调试表现。
pub struct DiagnosticsPlugin;

impl Plugin for DiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FrameDiagnostics>()
            .init_resource::<DebugViewMode>()
            .add_systems(
                Update,
                (
                    sample_frame_diagnostics,
                    handle_debug_hotkeys,
                    sync_debug_view_shader,
                    draw_chunk_bounds_gizmos,
                )
                    .chain()
                    .before(ClientStep::Hud)
                    .after(ClientStep::Stream),
            );
    }
}

/// Release 可用的 3D 运行时调试视图模式（按 `F4` 循环切换）。
///
/// # Why / Purpose
/// 在不开启硬件多边形线框管线（规避跨显卡兼容与额外管线编译）的前提下，提供跨平台零开销的
/// 区块/LOD 边界线框、顶点光照覆盖检查与着色法线检查视图。
///
/// # Requires / Pitfalls
/// - `LightView` 与 `NormalView` 通过 `TerrainUniform.world_offset.w` 传递整数模式（`1.0` / `2.0`），
///   世界锚点 rebase 与材质刷新必须保留 `.w` 分量。
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DebugViewMode {
    #[default]
    Off,
    ChunkBounds,
    LightView,
    NormalView,
}

impl DebugViewMode {
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::ChunkBounds,
            Self::ChunkBounds => Self::LightView,
            Self::LightView => Self::NormalView,
            Self::NormalView => Self::Off,
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::ChunkBounds => "ChunkBounds",
            Self::LightView => "LightView",
            Self::NormalView => "NormalView",
        }
    }

    #[inline]
    #[must_use]
    pub const fn shader_mode_f32(self) -> f32 {
        match self {
            Self::Off | Self::ChunkBounds => 0.0,
            Self::LightView => 1.0,
            Self::NormalView => 2.0,
        }
    }
}

/// 单次高耗时尖刺（`>= 20ms`）的瞬时黑匣子快照。
#[derive(Debug, Clone, Serialize)]
#[serde(crate = "world::serde")]
pub struct SpikeEvent {
    pub frame_index: u64,
    pub frame_ms: f32,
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

/// 零堆分配热路径的帧耗环形缓冲、尖刺黑匣子与 `F10` 保存提示状态。
///
/// # Why / Purpose
/// 统一承接结构化 HUD 的分位数/波形展示与 `F10` 诊断包导出，避免 HUD 与诊断器重复采样。
///
/// # Performance Overhead / Tradeoffs
/// - 固定 `[f32; 240]`（960 B）与 `[Option<SpikeEvent>; 16]`，常态零分配；排序分位数仅在 HUD 刷新周期内触发。
#[derive(Resource)]
pub struct FrameDiagnostics {
    frame_ms: [f32; FRAME_HISTORY_LEN],
    cursor: usize,
    len: usize,
    total_frames: u64,
    playing_frames: u64,
    spikes: [Option<SpikeEvent>; SPIKE_HISTORY_LEN],
    spike_cursor: usize,
    total_spikes: u64,
    toast_message: Option<String>,
    toast_expires_at: Option<Duration>,
    last_crash_sync: Option<Duration>,
}

impl Default for FrameDiagnostics {
    fn default() -> Self {
        Self {
            frame_ms: [0.0; FRAME_HISTORY_LEN],
            cursor: 0,
            len: 0,
            total_frames: 0,
            playing_frames: 0,
            spikes: std::array::from_fn(|_| None),
            spike_cursor: 0,
            total_spikes: 0,
            toast_message: None,
            toast_expires_at: None,
            last_crash_sync: None,
        }
    }
}

impl FrameDiagnostics {
    pub fn record_sample(
        &mut self,
        dt_ms: f32,
        is_playing: bool,
        spike_builder: impl FnOnce(u64) -> SpikeEvent,
    ) {
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return;
        }
        self.total_frames += 1;
        if is_playing {
            self.playing_frames += 1;
        } else {
            self.playing_frames = 0;
        }
        self.frame_ms[self.cursor] = dt_ms;
        self.cursor = (self.cursor + 1) % FRAME_HISTORY_LEN;
        if self.len < FRAME_HISTORY_LEN {
            self.len += 1;
        }
        if is_playing && self.playing_frames > SPIKE_WARMUP_FRAMES && dt_ms >= SPIKE_THRESHOLD_MS {
            let ev = spike_builder(self.total_frames);
            self.spikes[self.spike_cursor] = Some(ev);
            self.spike_cursor = (self.spike_cursor + 1) % SPIKE_HISTORY_LEN;
            self.total_spikes += 1;
        }
    }

    #[must_use]
    pub fn summary(&self) -> FramePerfSummary {
        if self.len == 0 {
            return FramePerfSummary::default();
        }
        let mut sorted = [0.0_f32; FRAME_HISTORY_LEN];
        let mut spikes_over_16ms = 0_usize;
        let mut max_ms = 0.0_f32;

        // 按时间顺序（旧 -> 新）展开窗口，同步聚合 24 根波形柱（每柱取桶内最大帧耗以凸显尖刺）。
        let start = if self.len == FRAME_HISTORY_LEN {
            self.cursor
        } else {
            0
        };
        let mut sparkline = [0.0_f32; SPARKLINE_BARS];
        for (i, slot) in sorted.iter_mut().enumerate().take(self.len) {
            let v = self.frame_ms[(start + i) % FRAME_HISTORY_LEN];
            *slot = v;
            if v > max_ms {
                max_ms = v;
            }
            if v >= 16.7 {
                spikes_over_16ms += 1;
            }
            let bucket = (i * SPARKLINE_BARS) / self.len;
            if v > sparkline[bucket] {
                sparkline[bucket] = v;
            }
        }
        let slice = &mut sorted[..self.len];
        slice.sort_unstable_by(f32::total_cmp);

        FramePerfSummary {
            sample_count: self.len,
            p50_ms: percentile(slice, 0.50),
            p95_ms: percentile(slice, 0.95),
            p99_ms: percentile(slice, 0.99),
            max_ms,
            spikes_over_16ms,
            sparkline,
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

#[derive(Debug, Serialize)]
#[serde(crate = "world::serde")]
struct DiagnosticSnapshot {
    schema_version: u32,
    timestamp_unix_secs: u64,
    build: BuildSection,
    hardware: HardwareSection,
    settings: SettingsSection,
    world: WorldSection,
    perf: PerfSection,
    memory: MemorySection,
}

#[derive(Debug, Serialize)]
#[serde(crate = "world::serde")]
struct BuildSection {
    version: String,
    os: String,
    arch: String,
    profile: String,
}

#[derive(Debug, Serialize)]
#[serde(crate = "world::serde")]
struct HardwareSection {
    gpu_adapter: String,
    backend: String,
    gpu_preprocessing: String,
    multi_draw_indirect_count: bool,
}

#[derive(Debug, Serialize)]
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

#[derive(Debug, Serialize)]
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

#[derive(Debug, Serialize)]
#[serde(crate = "world::serde")]
struct PerfSection {
    sample_frames: usize,
    p50_ms: f32,
    p95_ms: f32,
    p99_ms: f32,
    max_ms: f32,
    spikes_over_16ms_window: usize,
    total_spikes_over_20ms: u64,
    cpu_stream_view_ms: f32,
    cpu_stream_poll_ms: f32,
    cpu_pack_install_ms: f32,
    last_edit_ms: f32,
    recent_spikes: Vec<SpikeEvent>,
}

#[derive(Debug, Serialize)]
#[serde(crate = "world::serde")]
struct MemorySection {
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
        "verdantor --seed 0x{seed:016x} --repro-pose {:.2},{:.2},{:.2},{:.3},{:.3} --lod-max {} --lod-quality {quality} --radius {} --render-scale {render_scale_pct} --aa {aa_cli}",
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
                    let ts = unix_secs_now();
                    let path = dir.join(format!("crash-{ts}.toml"));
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
                        timestamp_unix_secs: ts,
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

#[inline]
fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(SystemParam)]
struct DiagnosticSources<'w, 's> {
    real_time: Option<Res<'w, Time<Real>>>,
    time: Res<'w, Time>,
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

fn sample_frame_diagnostics(sources: DiagnosticSources, mut diag: ResMut<FrameDiagnostics>) {
    let dt_ms = sources.time.delta_secs() * 1000.0;
    let is_playing = sources
        .menu
        .as_deref()
        .is_none_or(PauseMenuState::is_playing);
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

    diag.record_sample(dt_ms, is_playing, |frame_index| {
        let render = sources.telemetry.0.snapshot();
        SpikeEvent {
            frame_index,
            frame_ms: dt_ms,
            stream_view_ms: queues.stream_view_ms,
            stream_poll_ms: queues.stream_poll_ms,
            pack_install_ms: queues.pack_install_ms,
            last_edit_ms,
            pos,
            yaw_pitch,
            main_batches: render.main_opaque_batches,
            main_bins: render.main_opaque_bins,
            shadow_batches: render.shadow_batches,
            loaded_chunks: stats.loaded_chunks,
            visible_meshes: sources.sync.visible_mesh_count(),
            pending_gen: stats.pending_gen,
            in_flight_gen: stats.in_flight_gen,
            pending_mesh: stats.pending_mesh,
            in_flight_mesh: stats.in_flight_mesh,
            pending_pack: queues.pending_pack,
            pending_install: queues.pending_install,
            superseded: queues.superseded,
        }
    });

    // 以 1 Hz 低频刷新进程级崩溃上下文，热路径零锁竞争。
    let now = sources
        .real_time
        .as_deref()
        .map_or(Duration::ZERO, Time::elapsed);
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
                .map_or("4x", |p| aa_cli_tag(p.anti_aliasing));
            ctx.gpu_adapter = gpu;
            ctx.gpu_backend = backend;
            ctx.world_name = sources
                .sync
                .active_world_name()
                .unwrap_or("memory")
                .to_owned();
            ctx.seed_hex = format!("0x{seed:016x}");
            ctx.pos = pos;
            ctx.yaw_pitch = yaw_pitch;
            ctx.lod_max = sources.view_config.lod_max;
            ctx.lod_quality = sources.view_config.lod_quality.label().to_owned();
            ctx.loaded_chunks = stats.loaded_chunks;
            ctx.visible_meshes = sources.sync.visible_mesh_count();
            ctx.p50_ms = perf.p50_ms;
            ctx.p99_ms = perf.p99_ms;
            ctx.repro_command = format_repro_command(
                seed,
                pos,
                yaw_pitch,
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

    if sources.keys.just_pressed(KeyCode::F10) {
        let saves_root = sources
            .saves_root
            .as_deref()
            .map_or_else(|| PathBuf::from("saves"), |r| r.0.clone());
        let snapshot = build_diagnostic_snapshot(&sources, &diag, *debug_view);
        let now = sources
            .real_time
            .as_deref()
            .map_or(Duration::ZERO, Time::elapsed);
        match write_diagnostic_snapshot(&saves_root, &snapshot) {
            Ok(rel_or_path) => {
                eprintln!(
                    "[Verdantor] Diagnostic snapshot saved: {}",
                    rel_or_path.display()
                );
                let file_name = rel_or_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("diag.toml");
                diag.set_toast(format!("Saved diagnostic: diagnostics/{file_name}"), now);
            }
            Err(err) => {
                eprintln!("[Verdantor] Failed to save diagnostic snapshot: {err}");
                diag.set_toast(format!("Diagnostic save failed: {err}"), now);
            }
        }
    }
}

fn aa_cli_tag(aa: crate::settings::AntiAliasing) -> &'static str {
    match aa {
        crate::settings::AntiAliasing::Off => "off",
        crate::settings::AntiAliasing::Msaa2x => "2x",
        crate::settings::AntiAliasing::Msaa4x => "4x",
    }
}

fn build_diagnostic_snapshot(
    sources: &DiagnosticSources,
    diag: &FrameDiagnostics,
    debug_view: DebugViewMode,
) -> DiagnosticSnapshot {
    let render = sources.telemetry.0.snapshot();
    let stats = sources.sync.stats();
    let queues = sources.sync.queue_snapshot();
    let perf = diag.summary();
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
        .map_or((100, "MSAA 4x", "4x"), |p| {
            (
                p.scale.percent(),
                p.anti_aliasing.label(),
                aa_cli_tag(p.anti_aliasing),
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
        schema_version: 1,
        timestamp_unix_secs: unix_secs_now(),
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
            sample_frames: perf.sample_count,
            p50_ms: perf.p50_ms,
            p95_ms: perf.p95_ms,
            p99_ms: perf.p99_ms,
            max_ms: perf.max_ms,
            spikes_over_16ms_window: perf.spikes_over_16ms,
            total_spikes_over_20ms: diag.total_spikes(),
            cpu_stream_view_ms: queues.stream_view_ms,
            cpu_stream_poll_ms: queues.stream_poll_ms,
            cpu_pack_install_ms: queues.pack_install_ms,
            last_edit_ms: sources
                .edit
                .as_deref()
                .and_then(|e| e.last_edit_ms)
                .unwrap_or(0.0) as f32,
            recent_spikes: diag.recent_spikes(),
        },
        memory: MemorySection {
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
            gpu_geom_mib: render.gpu_geom_bytes as f64 / (1024.0 * 1024.0),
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

fn write_diagnostic_snapshot(
    saves_root: &Path,
    snapshot: &DiagnosticSnapshot,
) -> Result<PathBuf, String> {
    let dir = saves_root.join("diagnostics");
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let body =
        toml::to_string_pretty(snapshot).map_err(|e| format!("toml serialize failed: {e}"))?;
    let path = dir.join(format!("diag-{}.toml", snapshot.timestamp_unix_secs));
    fs::write(&path, body).map_err(|e| format!("write failed: {e}"))?;
    Ok(path)
}

fn sync_debug_view_shader(
    debug_view: Res<DebugViewMode>,
    mut last_applied: Local<Option<f32>>,
    shared_mat: Option<Res<SharedTerrainMaterial>>,
    mut materials: Option<ResMut<Assets<TerrainMaterial>>>,
) {
    let mode_f32 = debug_view.shader_mode_f32();
    if *last_applied == Some(mode_f32) {
        return;
    }
    let (Some(shared), Some(mats)) = (shared_mat.as_deref(), materials.as_deref_mut()) else {
        return;
    };
    if let Some(mut mat) = mats.get_mut(&shared.0) {
        mat.extension.uniform.world_offset.w = mode_f32;
        *last_applied = Some(mode_f32);
    }
}

fn lod_debug_color(level: u8) -> Color {
    match level {
        0 => Color::srgba(0.25, 0.95, 0.45, 0.72),
        1 => Color::srgba(0.20, 0.85, 0.95, 0.72),
        2 => Color::srgba(0.98, 0.88, 0.25, 0.72),
        3 => Color::srgba(1.00, 0.55, 0.18, 0.72),
        _ => Color::srgba(0.86, 0.35, 1.00, 0.72),
    }
}

fn draw_chunk_bounds_gizmos(
    debug_view: Res<DebugViewMode>,
    menu: Option<Res<PauseMenuState>>,
    cam_state: Res<CameraState>,
    camera: Query<&Transform, With<FlyCamera>>,
    sync: Res<WorldSyncState>,
    mut gizmos: Gizmos,
) {
    if *debug_view != DebugViewMode::ChunkBounds {
        return;
    }
    if menu.as_deref().is_some_and(|m| m.mode == GameMode::Title) {
        return;
    }
    let Ok(cam_tf) = camera.single() else {
        return;
    };

    // 1. 当前相机所在 L0 区块高亮线框。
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
        Color::srgba(0.95, 1.0, 0.95, 0.95),
    );

    // 2. 绘制相机周边活跃已安装区块边框（按 LOD 层级着色，数量封顶保证帧率零抖动）。
    let radius_sq = CHUNK_BOUNDS_DRAW_RADIUS_M * CHUNK_BOUNDS_DRAW_RADIUS_M;
    let mut drawn = 0_usize;
    for coord in sync.installed_coords() {
        if drawn >= CHUNK_BOUNDS_MAX_BOXES {
            break;
        }
        let scale = coord.size_meters();
        let origin_m = [
            coord.coord.x as f32 * scale,
            coord.coord.y as f32 * scale,
            coord.coord.z as f32 * scale,
        ];
        let center = cam_state.local_from_world(origin_m) + Vec3::splat(scale * 0.5);
        if center.distance_squared(cam_tf.translation) > radius_sq + scale * scale {
            continue;
        }
        if coord == LodCoord::l0(cur_chunk) {
            continue;
        }
        gizmos.cube(
            Transform::from_translation(center).with_scale(Vec3::splat(scale)),
            lod_debug_color(coord.level),
        );
        drawn += 1;
    }
}

#[inline]
#[must_use]
pub(crate) fn default_world_seed() -> u64 {
    TerrainConfig::default().seed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{TerrainExtension, TerrainMaterial};

    fn dummy_spike(frame_index: u64, frame_ms: f32) -> SpikeEvent {
        SpikeEvent {
            frame_index,
            frame_ms,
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
        assert!(cmd.contains("--repro-pose -155.25,7.50,34.00,0.420,-0.180"));
        assert!(cmd.contains("--aa 4x"));
    }

    #[test]
    fn debug_view_cycles_and_syncs_terrain_uniform_w_channel() {
        let mut app = App::new();
        app.init_resource::<DebugViewMode>()
            .init_resource::<Assets<TerrainMaterial>>()
            .add_systems(Update, sync_debug_view_shader);

        let mat_handle = app
            .world_mut()
            .resource_mut::<Assets<TerrainMaterial>>()
            .add(TerrainMaterial {
                base: StandardMaterial::default(),
                extension: TerrainExtension::default(),
            });
        app.insert_resource(SharedTerrainMaterial(mat_handle.clone()));

        for (expected_mode, expected_w) in [
            (DebugViewMode::Off, 0.0_f32),
            (DebugViewMode::ChunkBounds, 0.0_f32),
            (DebugViewMode::LightView, 1.0_f32),
            (DebugViewMode::NormalView, 2.0_f32),
            (DebugViewMode::Off, 0.0_f32),
        ] {
            assert_eq!(*app.world().resource::<DebugViewMode>(), expected_mode);
            app.update();
            let w = app
                .world()
                .resource::<Assets<TerrainMaterial>>()
                .get(&mat_handle)
                .unwrap()
                .extension
                .uniform
                .world_offset
                .w;
            assert!((w - expected_w).abs() < 1e-6);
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
            schema_version: 1,
            timestamp_unix_secs: 1_700_000_000,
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
                sample_frames: 120,
                p50_ms: 5.5,
                p95_ms: 7.8,
                p99_ms: 9.2,
                max_ms: 24.5,
                spikes_over_16ms_window: 1,
                total_spikes_over_20ms: 1,
                cpu_stream_view_ms: 0.12,
                cpu_stream_poll_ms: 0.34,
                cpu_pack_install_ms: 0.56,
                last_edit_ms: 1.2,
                recent_spikes: vec![dummy_spike(88, 24.5)],
            },
            memory: MemorySection {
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
        let path = write_diagnostic_snapshot(&dir, &snap).expect("write snapshot");
        let text = fs::read_to_string(&path).expect("read snapshot");
        assert!(text.contains("[hardware]"));
        assert!(text.contains("[world]"));
        assert!(text.contains("[perf]"));
        assert!(text.contains("[[perf.recent_spikes]]"));
        assert!(text.contains("repro_command"));
        let _ = fs::remove_dir_all(&dir);
    }
}
