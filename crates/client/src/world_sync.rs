use std::any::TypeId;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use bevy::core_pipeline::core_3d::Opaque3d;
use bevy::ecs::system::SystemParam;
use bevy::light::NotShadowCaster;
use bevy::pbr::Shadow;
use bevy::prelude::*;
use bevy::render::batching::gpu_preprocessing::{
    GpuPreprocessingMode, GpuPreprocessingSupport, IndirectParametersBuffers,
};
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::ViewBinnedRenderPhases;
use bevy::render::render_resource::{IndexFormat, WgpuFeatures};
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use bevy::tasks::AsyncComputeTaskPool;
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{
    ContentRegistry, LOD_LEVEL_COUNT, LightChunkUpdate, LodCoord, LodQuality, LodViewParams,
    MAX_LOD_LEVEL, MeshSwapBatch, StorageStats, StreamerConfig, TerrainConfig, TerrainGenerator,
    WorldEvent, WorldStats, WorldStorage, WorldStreamer, world_worker_threads,
};

use crate::camera::{CameraState, ClientStep, FlyCamera, ViewConfig, should_rebase};
use crate::diagnostics::MainCpuFrameTimer;
use crate::light_volume::{LightVolumeState, LightVolumeUniformParams};
use crate::material::{SharedTerrainMaterial, TerrainGlobals};
use crate::mesh_pack::{CHUNK_SIZE_METERS, MeshPackScratch, PackedTerrainMesh, pack_terrain_mesh};

const INTERACTIVE_INSTALL_COUNT_BUDGET: usize = 3;
const INTERACTIVE_INSTALL_BYTES_BUDGET: usize = 480 * 1024;
const INTERACTIVE_DESPAWN_CAP: usize = 12;
const INTERACTIVE_DESPAWN_PRESSURE_CAP: usize = 24;
const INTERACTIVE_FRAME_BUDGET_MS: f64 = 1.2;
const INTERACTIVE_HARD_BUDGET_MS: f64 = 1.5;
const INTERACTIVE_LIGHT_BUDGET: Duration = Duration::from_micros(1_500);
const INTERACTIVE_LIGHT_MIN_BUDGET: Duration = Duration::from_micros(400);
const VIEW_SYNC_MIN_MOVE_DIST_M: f32 = 1.5;
const VIEW_SYNC_MIN_MOVE_DIST_SQ: f32 = VIEW_SYNC_MIN_MOVE_DIST_M * VIEW_SYNC_MIN_MOVE_DIST_M;
const VIEW_SYNC_TELEPORT_DIST_SQ: f32 = CHUNK_SIZE_METERS * CHUNK_SIZE_METERS;
const VIEW_SYNC_MIN_INTERVAL: Duration = Duration::from_millis(33);
const INTERACTIVE_MAX_IN_FLIGHT_PACK: usize = 6;
const INTERACTIVE_MAX_PENDING_INSTALL: usize = 24;
const COLD_LOAD_INSTALL_BATCH: usize = 128;
const COLD_LOAD_MAX_IN_FLIGHT_PACK: usize = 64;
const GPU_LRU_MAX_ENTRIES: usize = 256;
const GPU_LRU_MAX_BYTES: usize = 24 * 1024 * 1024;

#[inline]
fn streaming_in_flight_limits(
    worker_threads: usize,
    burst: bool,
    pack_backlog: usize,
) -> (usize, usize) {
    if burst {
        let limit = worker_threads.saturating_mul(16).clamp(64, 256);
        (limit, limit)
    } else {
        let interactive = worker_threads.max(2);
        if pack_backlog >= INTERACTIVE_MAX_PENDING_INSTALL {
            (interactive, 0)
        } else {
            (interactive, interactive)
        }
    }
}

/// 归一化 SSE 参考视口高度（像素）。
/// 客户端固定使用 `720.0` 作为 LOD SSE 参考高度（仅 `fov_y_rad` 从相机透视投影实时读取），
/// 使世界空间 LOD 切分半径、活跃区块数与 GPU 几何显存在 720p / 1080p / 2K / 4K 及窗口缩放、无边框全屏切换下完全不变。
pub(crate) const SSE_REFERENCE_HEIGHT_PX: f32 = world::DEFAULT_SSE_VIEWPORT_HEIGHT_PX;

thread_local! {
    static PACK_SCRATCH: RefCell<MeshPackScratch> = RefCell::new(MeshPackScratch::default());
}

#[derive(Component)]
pub struct TerrainChunk;

pub(crate) const RENDER_CPU_RING_CAP: usize = 16;

/// 预分配定容的渲染线程帧耗环形槽位，按 `(frame_seq, render_cpu_ns)` 跨线程回填主世界 `TraceRow`。
/// 全程零堆分配，容量满时覆盖最旧条目。
pub(crate) struct RenderCpuRing {
    entries: [(u64, u64); RENDER_CPU_RING_CAP],
    head: usize,
    len: usize,
}

impl Default for RenderCpuRing {
    fn default() -> Self {
        Self {
            entries: [(0, 0); RENDER_CPU_RING_CAP],
            head: 0,
            len: 0,
        }
    }
}

impl RenderCpuRing {
    pub(crate) fn push(&mut self, frame_seq: u64, render_cpu_ns: u64) {
        if self.len == RENDER_CPU_RING_CAP {
            self.entries[self.head] = (frame_seq, render_cpu_ns);
            self.head = (self.head + 1) % RENDER_CPU_RING_CAP;
        } else {
            let tail = (self.head + self.len) % RENDER_CPU_RING_CAP;
            self.entries[tail] = (frame_seq, render_cpu_ns);
            self.len += 1;
        }
    }

    pub(crate) fn drain_into(&mut self, out: &mut [(u64, u64); RENDER_CPU_RING_CAP]) -> usize {
        let count = self.len;
        for (i, slot) in out.iter_mut().enumerate().take(count) {
            *slot = self.entries[(self.head + i) % RENDER_CPU_RING_CAP];
        }
        self.head = 0;
        self.len = 0;
        count
    }
}

/// 渲染线程与主线程共享的真实 GPU 批次、几何缓冲字节、`RenderApp` 耗时与就绪统计。
/// 渲染线程单帧发布的批次与几何统计快照（由同一把互斥锁保护，防止跨字段撕裂读取）。
#[derive(Debug, Clone, Copy, Default)]
pub struct PublishedRenderMetrics {
    pub gpu_ready_meshes: usize,
    pub gpu_geom_bytes: usize,
    pub main_opaque_batches: usize,
    pub main_opaque_bins: usize,
    pub shadow_batches: usize,
    pub shadow_views: usize,
    pub metrics_frame_seq: u64,
    pub metrics_world_epoch: u64,
}

#[derive(Default)]
pub struct RenderTelemetry {
    published_metrics: Mutex<PublishedRenderMetrics>,
    pub preprocessing_mode: AtomicU8,
    pub multi_draw_indirect_count: AtomicBool,
    pub adapter_info: OnceLock<(String, String)>,
    pub clock_epoch: OnceLock<Instant>,
    pub(crate) render_cpu_ring: Mutex<RenderCpuRing>,
    pub timestamp_query_supported: AtomicBool,
    pub inventory_hud_visible: AtomicBool,
    pub inventory_bench_active: AtomicBool,
    pub inventory_diag_active: AtomicBool,
    pub gpu_geom_bytes_fresh: AtomicBool,
    pub mesh_inventory_passes: AtomicUsize,
    /// 最近一次提交给渲染提取的全局编辑序号（与具体区块网格版本解耦）。
    pub submitted_edit_seq: AtomicU64,
    /// 渲染线程 `RenderSystems::PostCleanup` 最近回签的全局编辑序号（非目标网格上传或像素上屏证明）。
    pub render_ack_edit_seq: AtomicU64,
    /// 对应 `render_ack_edit_seq` 在 `PostCleanup` 阶段记录的时钟纳秒戳。
    pub render_ack_edit_ns: AtomicU64,
}

impl RenderTelemetry {
    #[inline]
    pub fn published_metrics_snapshot(&self) -> PublishedRenderMetrics {
        self.published_metrics
            .lock()
            .map_or_else(|e| *e.into_inner(), |g| *g)
    }

    #[inline]
    pub fn update_published_metrics(&self, f: impl FnOnce(&mut PublishedRenderMetrics)) {
        match self.published_metrics.lock() {
            Ok(mut guard) => f(&mut guard),
            Err(poisoned) => f(&mut poisoned.into_inner()),
        }
    }

    #[inline]
    pub fn reset_gpu_mesh_counters(&self) {
        self.update_published_metrics(|m| {
            m.gpu_ready_meshes = 0;
            m.gpu_geom_bytes = 0;
        });
    }

    pub fn elapsed_ns(&self) -> u64 {
        self.clock_epoch
            .get()
            .map_or(0, |t| t.elapsed().as_nanos() as u64)
    }

    #[inline]
    pub fn needs_mesh_inventory(&self) -> bool {
        self.inventory_hud_visible.load(Ordering::Relaxed)
            || self.inventory_bench_active.load(Ordering::Relaxed)
            || self.inventory_diag_active.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_hud_inventory_active(&self, active: bool) {
        let prev = self.inventory_hud_visible.swap(active, Ordering::Relaxed);
        if prev && !active && !self.needs_mesh_inventory() {
            self.gpu_geom_bytes_fresh.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_bench_inventory_active(&self, active: bool) {
        let prev = self.inventory_bench_active.swap(active, Ordering::Relaxed);
        if prev && !active && !self.needs_mesh_inventory() {
            self.gpu_geom_bytes_fresh.store(false, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_diag_inventory_active(&self, active: bool) {
        let prev = self.inventory_diag_active.swap(active, Ordering::Relaxed);
        if prev && !active && !self.needs_mesh_inventory() {
            self.gpu_geom_bytes_fresh.store(false, Ordering::Release);
        }
    }

    #[inline]
    #[must_use]
    pub fn gpu_geom_bytes_is_fresh(&self) -> bool {
        self.gpu_geom_bytes_fresh.load(Ordering::Acquire)
    }

    /// 统一读取当前地形 GPU 几何字节数：仅当渲染线程已完成有效盘点时使用 `gpu_geom_bytes`，
    /// 否则回退至 O(1) 的 `WorldSyncState::resident_gpu_bytes()`（含 `installed + gpu_lru`）。
    #[inline]
    #[must_use]
    pub fn effective_gpu_geom_bytes(&self, sync: &WorldSyncState) -> usize {
        if self.gpu_geom_bytes_is_fresh() {
            self.published_metrics_snapshot().gpu_geom_bytes
        } else {
            sync.resident_gpu_bytes()
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn mesh_inventory_passes(&self) -> usize {
        self.mesh_inventory_passes.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn push_render_cpu_sample(&self, frame_seq: u64, render_cpu_ns: u64) {
        if frame_seq == 0 {
            return;
        }
        if let Ok(mut ring) = self.render_cpu_ring.lock() {
            ring.push(frame_seq, render_cpu_ns);
        }
    }

    #[inline]
    pub(crate) fn drain_render_cpu_samples(
        &self,
        out: &mut [(u64, u64); RENDER_CPU_RING_CAP],
    ) -> usize {
        self.render_cpu_ring
            .lock()
            .map_or(0, |mut ring| ring.drain_into(out))
    }

    pub fn snapshot(&self) -> RenderSnapshot {
        let m = self.published_metrics_snapshot();
        RenderSnapshot {
            gpu_ready_meshes: m.gpu_ready_meshes,
            gpu_geom_bytes: m.gpu_geom_bytes,
            main_opaque_batches: m.main_opaque_batches,
            main_opaque_bins: m.main_opaque_bins,
            shadow_batches: m.shadow_batches,
            shadow_views: m.shadow_views,
            preprocessing_mode: self.preprocessing_mode.load(Ordering::Relaxed),
            multi_draw_indirect_count: self.multi_draw_indirect_count.load(Ordering::Relaxed),
            timestamp_query_supported: self.timestamp_query_supported.load(Ordering::Relaxed),
            adapter: self.adapter_info.get().cloned(),
            metrics_frame_seq: m.metrics_frame_seq,
            metrics_world_epoch: m.metrics_world_epoch,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderSnapshot {
    pub gpu_ready_meshes: usize,
    pub gpu_geom_bytes: usize,
    pub main_opaque_batches: usize,
    pub main_opaque_bins: usize,
    pub shadow_batches: usize,
    pub shadow_views: usize,
    pub preprocessing_mode: u8,
    pub multi_draw_indirect_count: bool,
    pub timestamp_query_supported: bool,
    pub adapter: Option<(String, String)>,
    pub metrics_frame_seq: u64,
    pub metrics_world_epoch: u64,
}

#[derive(Resource, Clone)]
pub struct SharedRenderTelemetry(pub Arc<RenderTelemetry>);

#[derive(Resource, Default)]
pub(crate) struct ExtractedTerrainMeshes {
    meshes: Vec<AssetId<Mesh>>,
    collect_inventory: bool,
    edit_seq: u64,
    pub(crate) frame_seq: u64,
    pub(crate) world_epoch: u64,
}

#[derive(Resource, Default)]
pub(crate) struct RenderCpuFrameTimer(Option<Instant>);

struct InstalledChunk {
    entity: Entity,
    mesh: Handle<Mesh>,
    source_geom: Weak<SurfaceGeometry>,
    input_vertices: usize,
    output_vertices: usize,
    triangles: usize,
    gpu_bytes: usize,
    casts_shadow: bool,
}

enum PendingInstallItem {
    Fresh {
        packed: Box<PackedTerrainMesh>,
        source_geom: Weak<SurfaceGeometry>,
    },
    Restored(InstalledChunk),
}

impl PendingInstallItem {
    #[inline]
    fn upload_bytes(&self) -> usize {
        match self {
            Self::Fresh { packed, .. } => packed.stats.gpu_bytes,
            Self::Restored(_) => 0,
        }
    }
}

struct GpuLruEntry {
    chunk: InstalledChunk,
    stamp: u64,
}

/// 固定条目与显存预算的 GPU 实体/网格 LRU 驻留缓存（通过 `Weak<SurfaceGeometry>` 零 ABA 校验）。
///
/// # Why / Purpose
/// 与 `world::MeshLruCache` 配套承接 LOD 边界踱步防抖：离开规范 Render Cut 的网格隐藏（`Visibility::Hidden`）
/// 泊入本缓存；若折返时上游返回同一 `Arc<SurfaceGeometry>`，直接 `O(1)` 切回 `Visibility::Inherited` 并刷新
/// `Transform`，零重新打包、零 GPU 上传。若上游已淘汰或编辑失效（`strong_count() == 0`），自动回落正常销毁路径。
#[derive(Default)]
struct GpuMeshLru {
    entries: HashMap<LodCoord, GpuLruEntry>,
    order: VecDeque<(LodCoord, u64)>,
    total_bytes: usize,
    clock: u64,
}

impl GpuMeshLru {
    #[inline]
    fn can_park(chunk: &InstalledChunk) -> bool {
        chunk.source_geom.strong_count() > 0 && chunk.gpu_bytes <= GPU_LRU_MAX_BYTES / 4
    }

    #[inline]
    fn contains_entity(&self, coord: LodCoord, entity: Entity) -> bool {
        self.entries
            .get(&coord)
            .is_some_and(|e| e.chunk.entity == entity)
    }

    fn park(
        &mut self,
        coord: LodCoord,
        chunk: InstalledChunk,
        evicted: &mut Vec<(LodCoord, InstalledChunk)>,
    ) {
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        let bytes = chunk.gpu_bytes;
        if let Some(prev) = self.entries.insert(coord, GpuLruEntry { chunk, stamp }) {
            self.total_bytes -= prev.chunk.gpu_bytes;
            evicted.push((coord, prev.chunk));
        }
        self.total_bytes += bytes;
        self.order.push_back((coord, stamp));
        self.evict_over_budget(evicted);
    }

    fn try_take_matching(
        &mut self,
        coord: LodCoord,
        incoming: &Arc<SurfaceGeometry>,
        evicted: &mut Vec<(LodCoord, InstalledChunk)>,
    ) -> Option<InstalledChunk> {
        let entry = self.entries.remove(&coord)?;
        self.total_bytes -= entry.chunk.gpu_bytes;
        if entry
            .chunk
            .source_geom
            .upgrade()
            .is_some_and(|cached| Arc::ptr_eq(&cached, incoming))
        {
            Some(entry.chunk)
        } else {
            evicted.push((coord, entry.chunk));
            None
        }
    }

    fn remove(&mut self, coord: LodCoord) -> Option<InstalledChunk> {
        let entry = self.entries.remove(&coord)?;
        self.total_bytes -= entry.chunk.gpu_bytes;
        Some(entry.chunk)
    }

    fn sweep_dead_front(
        &mut self,
        max_steps: usize,
        evicted: &mut Vec<(LodCoord, InstalledChunk)>,
    ) {
        let mut steps = 0_usize;
        while steps < max_steps {
            let Some(&(coord, stamp)) = self.order.front() else {
                break;
            };
            let Some(live) = self.entries.get(&coord) else {
                self.order.pop_front();
                steps += 1;
                continue;
            };
            if live.stamp != stamp {
                self.order.pop_front();
                steps += 1;
                continue;
            }
            if live.chunk.source_geom.strong_count() == 0 {
                self.order.pop_front();
                if let Some(removed) = self.entries.remove(&coord) {
                    self.total_bytes -= removed.chunk.gpu_bytes;
                    evicted.push((coord, removed.chunk));
                }
                steps += 1;
                continue;
            }
            break;
        }
        if self.order.len() > self.entries.len().saturating_mul(4).max(64) {
            let entries = &self.entries;
            self.order
                .retain(|&(coord, stamp)| entries.get(&coord).is_some_and(|e| e.stamp == stamp));
        }
    }

    fn evict_over_budget(&mut self, evicted: &mut Vec<(LodCoord, InstalledChunk)>) {
        while self.entries.len() > GPU_LRU_MAX_ENTRIES || self.total_bytes > GPU_LRU_MAX_BYTES {
            let Some((coord, stamp)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&coord).is_some_and(|e| e.stamp == stamp)
                && let Some(removed) = self.entries.remove(&coord)
            {
                self.total_bytes -= removed.chunk.gpu_bytes;
                evicted.push((coord, removed.chunk));
            }
        }
    }

    fn clear_with_meshes(&mut self, meshes: &mut Assets<Mesh>) {
        for (_, entry) in self.entries.drain() {
            meshes.remove(&entry.chunk.mesh);
        }
        self.order.clear();
        self.total_bytes = 0;
    }
}

/// 区块是否应参与定向太阳阴影投射（仅依据物理天光与封闭地下状态，与几何 LOD 层级无关）。
#[inline]
#[must_use]
const fn chunk_casts_shadow(has_skylight: bool) -> bool {
    has_skylight
}

struct PendingDespawn {
    coord: LodCoord,
    entity: Entity,
    mesh: Handle<Mesh>,
    gpu_bytes: usize,
}

#[inline]
fn lod_overlaps(a: LodCoord, b: LodCoord) -> bool {
    a == b || (a.level < b.level && a.has_ancestor(b)) || (b.level < a.level && b.has_ancestor(a))
}

struct PackDone {
    coord: LodCoord,
    ticket: u64,
    packed: Option<PackedTerrainMesh>,
    source_geom: Weak<SurfaceGeometry>,
}

/// 单帧主线程流式子系统耗时与打包/安装队列只读快照（供 HUD 与诊断包读取）。
#[derive(Debug, Clone, Copy, Default)]
pub struct SyncQueueSnapshot {
    pub pending_pack: usize,
    pub in_flight_pack: usize,
    pub pending_install: usize,
    pub superseded: usize,
    pub total_triangles: usize,
    pub stream_view_ms: f32,
    pub stream_poll_ms: f32,
    pub pack_install_ms: f32,
}

/// 基准阶段边界对固定空间参考点的覆盖分类结果（绝不进入生产热路径）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpatialProbeStatus {
    TargetPrecisionReady,
    ValidParentFallback,
    ValidEmptyAir,
    MissingOrOverlapping,
}

/// 基准阶段边界的唯一空间需求与目标交付对账快照（绝不进入生产热路径）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, world::serde::Serialize)]
#[serde(crate = "world::serde")]
pub(crate) struct SpatialDemandSnapshot {
    pub(crate) desired_chunks: usize,
    pub(crate) streamer_delivered_target_chunks: usize,
    pub(crate) delivered_target_chunks: usize,
    pub(crate) undelivered_target_chunks: usize,
}

/// 可选的初始内存世界种子覆写（供 `--seed` / `--repro-pose` 直达复现使用）。
#[derive(Resource, Debug, Clone, Copy)]
pub(crate) struct InitialWorldSeed(pub(crate) u64);

#[derive(Clone, Copy, PartialEq, Eq)]
enum SwapInstallSlot {
    /// 等待异步打包或即时编辑同步打包。
    Packing,
    /// 已在 `pending_install` 就绪（异步/同步打包完成或 GPU LRU 零打包恢复）。
    Ready,
    /// 空几何（提交换挡时仅清理该坐标可能存在的旧实体）。
    Empty,
}

#[derive(Default)]
struct PendingSwapBatch {
    installs: HashMap<LodCoord, SwapInstallSlot>,
    unloads: HashSet<LodCoord>,
    remaining_packs: usize,
}

#[derive(Resource)]
pub struct WorldSyncState {
    events: Vec<WorldEvent>,
    pending_pack: HashMap<LodCoord, Arc<SurfaceGeometry>>,
    in_flight_pack: HashMap<LodCoord, u64>,
    next_pack_ticket: u64,
    pending_install: HashMap<LodCoord, PendingInstallItem>,
    next_swap_id: u64,
    pending_swaps: HashMap<u64, PendingSwapBatch>,
    coord_to_swap: HashMap<LodCoord, u64>,
    pending_swap_unloads: usize,
    gpu_lru: GpuMeshLru,
    pending_hide: Vec<(LodCoord, Entity)>,
    pending_despawn: VecDeque<PendingDespawn>,
    installed: HashMap<LodCoord, InstalledChunk>,
    installed_by_level: [usize; LOD_LEVEL_COUNT],
    l0_skylight: HashMap<ChunkCoord, bool>,
    last_light_vol_params: Option<LightVolumeUniformParams>,
    candidates: Vec<(i128, LodCoord)>,
    pub last_focus: Option<ChunkCoord>,
    pub last_lod_max: Option<u8>,
    pub last_lod_quality: Option<LodQuality>,
    last_view: Option<LodViewParams>,
    last_view_sync_at: Option<Instant>,
    last_stats: WorldStats,
    last_storage_stats: Option<StorageStats>,
    streamer_idle: bool,
    pub total_input_vertices: usize,
    pub total_output_vertices: usize,
    pub total_triangles: usize,
    resident_gpu_bytes: usize,
    pub chunks_installed_total: u64,
    pub chunks_unloaded_total: u64,
    pub gpu_lru_restores_total: u64,
    pub burst_load_budget: bool,
    last_stream_view_ms: f32,
    last_stream_poll_ms: f32,
    last_pack_install_ms: f32,
    active_seed: u64,
    active_world_name: Option<String>,
    world_epoch: u64,
}

pub(crate) struct StreamerHost {
    pub(crate) streamer: Option<WorldStreamer>,
    pack_tx: Sender<PackDone>,
    pack_rx: Receiver<PackDone>,
}

fn build_world_streamer(
    lod_max: u8,
    storage: Option<Arc<WorldStorage>>,
    seed_override: Option<u64>,
    content: &ContentRegistry,
) -> WorldStreamer {
    let seed = storage.as_ref().map_or_else(
        || seed_override.unwrap_or_else(|| TerrainConfig::default().seed),
        |s| s.meta().seed,
    );
    let generator = TerrainGenerator::from_registry(
        TerrainConfig {
            seed,
            ..TerrainConfig::default()
        },
        content,
    )
    .expect("内容包必须包含基础地形自然材质");
    let config = StreamerConfig {
        max_lod: lod_max.min(MAX_LOD_LEVEL),
        ..StreamerConfig::default()
    };
    match storage {
        Some(storage) => WorldStreamer::with_storage(generator, config, storage),
        None => WorldStreamer::new(generator, config),
    }
    .with_content(Arc::new(content.clone()))
}

impl StreamerHost {
    #[cfg(test)]
    pub(crate) fn from_streamer(streamer: WorldStreamer) -> Self {
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: Some(streamer),
            pack_tx,
            pack_rx,
        }
    }

    pub(crate) fn empty() -> Self {
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: None,
            pack_tx,
            pack_rx,
        }
    }

    pub(crate) fn install_new(
        &mut self,
        lod_max: u8,
        storage: Option<Arc<WorldStorage>>,
        content: &ContentRegistry,
    ) {
        self.install_new_with_seed(lod_max, storage, None, content);
    }

    pub(crate) fn install_new_with_seed(
        &mut self,
        lod_max: u8,
        storage: Option<Arc<WorldStorage>>,
        seed_override: Option<u64>,
        content: &ContentRegistry,
    ) {
        let (pack_tx, pack_rx) = mpsc::channel();
        let old_rx = std::mem::replace(&mut self.pack_rx, pack_rx);
        self.pack_tx = pack_tx;
        while old_rx.try_recv().is_ok() {}
        self.streamer = Some(build_world_streamer(
            lod_max,
            storage,
            seed_override,
            content,
        ));
    }

    pub(crate) fn take_and_reset_channel(&mut self) -> Option<WorldStreamer> {
        let (pack_tx, pack_rx) = mpsc::channel();
        let old_rx = std::mem::replace(&mut self.pack_rx, pack_rx);
        self.pack_tx = pack_tx;
        while old_rx.try_recv().is_ok() {}
        self.streamer.take()
    }

    fn new(
        lod_max: u8,
        storage: Option<Arc<WorldStorage>>,
        seed_override: Option<u64>,
        content: &ContentRegistry,
    ) -> Self {
        let (pack_tx, pack_rx) = mpsc::channel();
        Self {
            streamer: Some(build_world_streamer(
                lod_max,
                storage,
                seed_override,
                content,
            )),
            pack_tx,
            pack_rx,
        }
    }
}

impl WorldSyncState {
    pub fn new(burst_load_budget: bool) -> Self {
        Self {
            events: Vec::with_capacity(512),
            pending_pack: HashMap::new(),
            in_flight_pack: HashMap::new(),
            next_pack_ticket: 0,
            pending_install: HashMap::new(),
            next_swap_id: 0,
            pending_swaps: HashMap::new(),
            coord_to_swap: HashMap::new(),
            pending_swap_unloads: 0,
            gpu_lru: GpuMeshLru::default(),
            pending_hide: Vec::new(),
            pending_despawn: VecDeque::new(),
            installed: HashMap::new(),
            installed_by_level: [0; LOD_LEVEL_COUNT],
            l0_skylight: HashMap::new(),
            last_light_vol_params: None,
            candidates: Vec::with_capacity(512),
            last_focus: None,
            last_lod_max: None,
            last_lod_quality: None,
            last_view: None,
            last_view_sync_at: None,
            last_stats: WorldStats::default(),
            last_storage_stats: None,
            streamer_idle: false,
            total_input_vertices: 0,
            total_output_vertices: 0,
            total_triangles: 0,
            resident_gpu_bytes: 0,
            chunks_installed_total: 0,
            chunks_unloaded_total: 0,
            gpu_lru_restores_total: 0,
            burst_load_budget,
            last_stream_view_ms: 0.0,
            last_stream_poll_ms: 0.0,
            last_pack_install_ms: 0.0,
            active_seed: TerrainConfig::default().seed,
            active_world_name: None,
            world_epoch: 0,
        }
    }

    pub fn queue_snapshot(&self) -> SyncQueueSnapshot {
        SyncQueueSnapshot {
            pending_pack: self.pending_pack.len(),
            in_flight_pack: self.in_flight_pack.len(),
            pending_install: self.pending_install.len(),
            superseded: self.pending_swap_unloads,
            total_triangles: self.total_triangles,
            stream_view_ms: self.last_stream_view_ms,
            stream_poll_ms: self.last_stream_poll_ms,
            pack_install_ms: self.last_pack_install_ms,
        }
    }

    pub fn active_seed(&self) -> u64 {
        self.active_seed
    }

    pub fn active_world_name(&self) -> Option<&str> {
        self.active_world_name.as_deref()
    }

    #[inline]
    #[must_use]
    pub const fn world_epoch(&self) -> u64 {
        self.world_epoch
    }

    pub(crate) fn set_active_world(&mut self, world_name: Option<String>, seed: u64) {
        self.active_world_name = world_name;
        self.active_seed = seed;
        self.world_epoch = self.world_epoch.wrapping_add(1);
    }

    pub fn stats(&self) -> WorldStats {
        self.last_stats
    }

    pub fn storage_stats(&self) -> Option<StorageStats> {
        self.last_storage_stats
    }

    pub fn visible_mesh_count(&self) -> usize {
        self.installed.len()
    }

    pub fn lod_mesh_counts(&self) -> [usize; LOD_LEVEL_COUNT] {
        self.installed_by_level
    }

    pub fn pending_despawn_count(&self) -> usize {
        self.pending_despawn.len()
    }

    /// 当前因等待权威换挡批次打包就绪而暂留屏幕的旧网格数量（O(1)）。
    pub fn superseded_count(&self) -> usize {
        self.pending_swap_unloads
    }

    /// 返回权威流式器真实的 CPU 网格缓存（`MeshLruCache`）驻留字节数。
    pub fn cpu_mesh_cache_bytes(&self) -> usize {
        self.last_stats.mesh_cache_bytes
    }

    /// O(1) 返回全部存活 `TerrainChunk` 实体的 GPU 几何字节数（随 ECS spawn / 热替换 / despawn 严格守恒）。
    #[inline]
    #[must_use]
    pub fn resident_gpu_bytes(&self) -> usize {
        self.resident_gpu_bytes
    }

    #[cfg(test)]
    pub(crate) fn gpu_lru_len(&self) -> usize {
        self.gpu_lru.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn seed_test_installed_bytes(&mut self, coord: LodCoord, gpu_bytes: usize) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.subtract_installed_stats(coord, &prev);
            self.resident_gpu_bytes -= prev.gpu_bytes;
        }
        self.installed.insert(
            coord,
            InstalledChunk {
                entity: Entity::PLACEHOLDER,
                mesh: Handle::default(),
                source_geom: Weak::new(),
                input_vertices: 0,
                output_vertices: 0,
                triangles: 0,
                gpu_bytes,
                casts_shadow: true,
            },
        );
        self.resident_gpu_bytes += gpu_bytes;
        self.installed_by_level[coord.level as usize] += 1;
    }

    #[cfg(test)]
    pub(crate) fn test_sync_from_streamer(&mut self, streamer: &WorldStreamer) {
        self.last_stats = streamer.stats();
        self.streamer_idle = streamer.is_idle();
    }

    #[cfg(test)]
    pub(crate) fn test_apply_mesh_event(&mut self, ev: WorldEvent, defer_install: bool) {
        let make_dummy = |geometry: &Arc<SurfaceGeometry>| InstalledChunk {
            entity: Entity::PLACEHOLDER,
            mesh: Handle::default(),
            source_geom: Arc::downgrade(geometry),
            input_vertices: geometry.vertices.len(),
            output_vertices: geometry.vertices.len(),
            triangles: geometry.indices.len() / 3,
            gpu_bytes: 4096,
            casts_shadow: true,
        };
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                if self.has_overlapping_pending_swap(coord) {
                    self.test_apply_mesh_event(
                        WorldEvent::MeshSwap(MeshSwapBatch {
                            install: vec![(coord, geometry)],
                            unload: Vec::new(),
                        }),
                        defer_install,
                    );
                    return;
                }
                self.cancel_pending_pack(coord);
                if geometry.is_empty() {
                    if let Some(prev) = self.installed.remove(&coord) {
                        self.subtract_installed_stats(coord, &prev);
                        self.resident_gpu_bytes -= prev.gpu_bytes;
                    }
                } else if defer_install {
                    self.insert_pending_install(
                        coord,
                        PendingInstallItem::Restored(make_dummy(&geometry)),
                    );
                } else {
                    self.seed_test_installed_bytes(coord, 4096);
                    self.chunks_installed_total += 1;
                }
            }
            WorldEvent::MeshUnloaded(coord) => {
                if self.has_overlapping_pending_swap(coord) {
                    self.test_apply_mesh_event(
                        WorldEvent::MeshSwap(MeshSwapBatch {
                            install: Vec::new(),
                            unload: vec![coord],
                        }),
                        defer_install,
                    );
                    return;
                }
                self.cancel_pending_pack(coord);
                self.chunks_unloaded_total += 1;
                if let Some(prev) = self.installed.remove(&coord) {
                    self.subtract_installed_stats(coord, &prev);
                    self.resident_gpu_bytes -= prev.gpu_bytes;
                }
            }
            WorldEvent::MeshSwap(batch) => {
                if !defer_install {
                    for (coord, geometry) in batch.install {
                        self.cancel_pending_pack(coord);
                        if geometry.is_empty() {
                            if let Some(prev) = self.installed.remove(&coord) {
                                self.subtract_installed_stats(coord, &prev);
                                self.resident_gpu_bytes -= prev.gpu_bytes;
                            }
                        } else {
                            self.seed_test_installed_bytes(coord, 4096);
                            self.chunks_installed_total += 1;
                        }
                    }
                    for coord in batch.unload {
                        self.cancel_pending_pack(coord);
                        self.chunks_unloaded_total += 1;
                        if let Some(prev) = self.installed.remove(&coord) {
                            self.subtract_installed_stats(coord, &prev);
                            self.resident_gpu_bytes -= prev.gpu_bytes;
                        }
                    }
                    return;
                }
                let mut merged = self.take_overlapping_swaps(&batch.install, &batch.unload);
                for (coord, geometry) in batch.install {
                    merged.unloads.remove(&coord);
                    if let Some(SwapInstallSlot::Packing) = merged.installs.remove(&coord) {
                        merged.remaining_packs -= 1;
                    }
                    self.cancel_pending_pack(coord);
                    if geometry.is_empty() {
                        merged.installs.insert(coord, SwapInstallSlot::Empty);
                    } else {
                        self.insert_pending_install(
                            coord,
                            PendingInstallItem::Restored(make_dummy(&geometry)),
                        );
                        merged.installs.insert(coord, SwapInstallSlot::Ready);
                    }
                }
                for coord in batch.unload {
                    self.chunks_unloaded_total += 1;
                    if let Some(prev_slot) = merged.installs.remove(&coord)
                        && matches!(prev_slot, SwapInstallSlot::Packing)
                    {
                        merged.remaining_packs -= 1;
                    }
                    self.cancel_pending_pack(coord);
                    if self.installed.contains_key(&coord) {
                        merged.unloads.insert(coord);
                    }
                }
                if merged.installs.is_empty() {
                    for u in merged.unloads {
                        if let Some(prev) = self.installed.remove(&u) {
                            self.subtract_installed_stats(u, &prev);
                            self.resident_gpu_bytes -= prev.gpu_bytes;
                        }
                    }
                } else {
                    self.store_swap_batch(merged);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn test_drain_pending_installs(&mut self, max_count: usize) -> usize {
        let mut drained = 0_usize;
        let mut ready_swaps: Vec<u64> = self
            .pending_swaps
            .iter()
            .filter_map(|(&id, batch)| (batch.remaining_packs == 0).then_some(id))
            .collect();
        ready_swaps.sort_unstable();
        for swap_id in ready_swaps {
            if drained >= max_count && max_count > 0 {
                break;
            }
            let Some(batch) = self.take_swap_batch(swap_id) else {
                continue;
            };
            for (coord, slot) in batch.installs {
                match slot {
                    SwapInstallSlot::Ready => {
                        if let Some(PendingInstallItem::Restored(chunk)) =
                            self.remove_pending_install(coord)
                        {
                            self.seed_test_installed_bytes(coord, chunk.gpu_bytes);
                            self.chunks_installed_total += 1;
                            drained += 1;
                        }
                    }
                    SwapInstallSlot::Empty => {
                        if let Some(prev) = self.installed.remove(&coord) {
                            self.subtract_installed_stats(coord, &prev);
                            self.resident_gpu_bytes -= prev.gpu_bytes;
                        }
                    }
                    SwapInstallSlot::Packing => {}
                }
            }
            for u in batch.unloads {
                if let Some(old) = self.installed.remove(&u) {
                    self.subtract_installed_stats(u, &old);
                    self.resident_gpu_bytes -= old.gpu_bytes;
                }
            }
        }
        let mut keys: Vec<LodCoord> = self
            .pending_install
            .keys()
            .copied()
            .filter(|c| !self.coord_to_swap.contains_key(c))
            .collect();
        keys.sort_unstable();
        for coord in keys {
            if drained >= max_count {
                break;
            }
            if let Some(PendingInstallItem::Restored(chunk)) = self.remove_pending_install(coord) {
                let bytes = chunk.gpu_bytes;
                self.seed_test_installed_bytes(coord, bytes);
                self.chunks_installed_total += 1;
                drained += 1;
            }
        }
        drained
    }

    /// 只读汇总当前唯一空间需求数与客户端已完成目标交付的块数（仅基准阶段边界调用）。
    #[must_use]
    pub(crate) fn spatial_demand_snapshot(
        &self,
        streamer: Option<&WorldStreamer>,
    ) -> SpatialDemandSnapshot {
        let Some(streamer) = streamer else {
            let queued_empty_swaps = self
                .pending_swaps
                .values()
                .flat_map(|b| b.installs.values())
                .filter(|slot| matches!(slot, SwapInstallSlot::Empty))
                .count();
            let queued = self.pending_pack.len()
                + self.in_flight_pack.len()
                + self.pending_install.len()
                + queued_empty_swaps;
            let installed = self.installed.len();
            let desired = installed + queued;
            return SpatialDemandSnapshot {
                desired_chunks: desired,
                streamer_delivered_target_chunks: desired,
                delivered_target_chunks: installed,
                undelivered_target_chunks: queued,
            };
        };

        let (desired_chunks, streamer_delivered_target_chunks) = streamer.spatial_demand_counts();
        let client_queued_target = self
            .pending_pack
            .keys()
            .chain(self.in_flight_pack.keys())
            .chain(self.pending_install.keys())
            .chain(self.pending_swaps.values().flat_map(|b| {
                b.installs
                    .iter()
                    .filter_map(|(c, slot)| matches!(slot, SwapInstallSlot::Empty).then_some(c))
            }))
            .filter(|&&coord| streamer.is_target_delivered_desired(coord))
            .count();
        let delivered_target_chunks =
            streamer_delivered_target_chunks.saturating_sub(client_queued_target);
        let undelivered_target_chunks = desired_chunks.saturating_sub(delivered_target_chunks);
        SpatialDemandSnapshot {
            desired_chunks,
            streamer_delivered_target_chunks,
            delivered_target_chunks,
            undelivered_target_chunks,
        }
    }

    /// 只读抽查单个世界坐标参考点的流式交付覆盖状态（仅基准阶段边界调用，零堆分配）。
    #[must_use]
    pub(crate) fn probe_spatial_point(
        &self,
        world_pos_m: [f32; 3],
        streamer: Option<&WorldStreamer>,
    ) -> SpatialProbeStatus {
        let l0_coord = ChunkCoord::new(
            (world_pos_m[0] / CHUNK_SIZE_METERS).floor() as i64,
            (world_pos_m[1] / CHUNK_SIZE_METERS).floor() as i64,
            (world_pos_m[2] / CHUNK_SIZE_METERS).floor() as i64,
        );
        let l0 = LodCoord::l0(l0_coord);

        let mut visible_count = 0_usize;
        let mut visible_node = None;
        let mut cur = l0;
        loop {
            if self.installed.contains_key(&cur) {
                visible_count += 1;
                visible_node = Some(cur);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        if visible_count > 1 {
            return SpatialProbeStatus::MissingOrOverlapping;
        }

        let is_client_queued = |node: LodCoord| -> bool {
            self.pending_pack.contains_key(&node)
                || self.in_flight_pack.contains_key(&node)
                || self.pending_install.contains_key(&node)
                || self
                    .coord_to_swap
                    .get(&node)
                    .and_then(|id| self.pending_swaps.get(id))
                    .is_some_and(|batch| batch.installs.contains_key(&node))
        };

        let Some(streamer) = streamer else {
            let mut any_queued = false;
            let mut q = l0;
            loop {
                if is_client_queued(q) {
                    any_queued = true;
                    break;
                }
                if q.level >= MAX_LOD_LEVEL {
                    break;
                }
                q = q.parent();
            }
            if any_queued {
                return if visible_count == 1 {
                    SpatialProbeStatus::ValidParentFallback
                } else {
                    SpatialProbeStatus::MissingOrOverlapping
                };
            }
            if let Some(vis) = visible_node {
                return if !self.is_pending_swap_unload(vis) {
                    SpatialProbeStatus::TargetPrecisionReady
                } else {
                    SpatialProbeStatus::ValidParentFallback
                };
            }
            // 无权威流式器时无法证明空白点为合法空气，一律保守归类为 MissingOrOverlapping。
            return SpatialProbeStatus::MissingOrOverlapping;
        };

        let (
            desired,
            target_streamer_ready,
            target_has_geometry,
            streamer_cover_count,
            is_point_air,
        ) = streamer.probe_point_coverage(world_pos_m);
        if streamer_cover_count > 1 {
            return SpatialProbeStatus::MissingOrOverlapping;
        }
        let Some(target) = desired else {
            return if is_point_air && visible_count == 0 {
                SpatialProbeStatus::ValidEmptyAir
            } else {
                SpatialProbeStatus::MissingOrOverlapping
            };
        };

        let target_queued = is_client_queued(target);
        if target_streamer_ready && !target_queued {
            if target_has_geometry {
                // 权威流式器确认该块含非空表面几何：客户端缺失可见网格绝不得盲标为 ValidEmptyAir。
                match visible_node {
                    Some(vis)
                        if vis == target
                            && self.installed.contains_key(&target)
                            && !self.is_pending_swap_unload(target) =>
                    {
                        SpatialProbeStatus::TargetPrecisionReady
                    }
                    Some(vis) if vis.level > target.level => {
                        SpatialProbeStatus::ValidParentFallback
                    }
                    None | Some(_) => SpatialProbeStatus::MissingOrOverlapping,
                }
            } else {
                // 权威流式器确证该块为空几何（0 三角形）：按真实体素区分合法空域与内部纯实体。
                match visible_node {
                    None => {
                        if is_point_air {
                            SpatialProbeStatus::ValidEmptyAir
                        } else {
                            SpatialProbeStatus::TargetPrecisionReady
                        }
                    }
                    Some(vis) if vis.level > target.level => {
                        SpatialProbeStatus::ValidParentFallback
                    }
                    Some(_) => SpatialProbeStatus::MissingOrOverlapping,
                }
            }
        } else {
            match visible_node {
                Some(vis) if vis.level > target.level => SpatialProbeStatus::ValidParentFallback,
                Some(vis) if vis == target && self.installed.contains_key(&target) => {
                    SpatialProbeStatus::ValidParentFallback
                }
                Some(vis) if vis.level < target.level => SpatialProbeStatus::ValidParentFallback,
                Some(_) => SpatialProbeStatus::MissingOrOverlapping,
                None => {
                    if !target_has_geometry && is_point_air && streamer_cover_count == 1 {
                        SpatialProbeStatus::ValidEmptyAir
                    } else {
                        SpatialProbeStatus::MissingOrOverlapping
                    }
                }
            }
        }
    }

    pub fn is_settled(&self) -> bool {
        self.streamer_idle
            && self.pending_pack.is_empty()
            && self.in_flight_pack.is_empty()
            && self.pending_install.is_empty()
            && self.pending_swaps.is_empty()
            && self.pending_hide.is_empty()
            && self.pending_despawn.is_empty()
    }

    /// 切世界/退回标题页时彻底清空全部已生成实体、网格句柄与同步状态（保留单调 `next_pack_ticket` 防旧任务串台）。
    pub(crate) fn clear_all(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        terrain_entities: &Query<Entity, With<TerrainChunk>>,
    ) {
        self.events.clear();
        self.pending_pack.clear();
        self.in_flight_pack.clear();
        for (_, item) in self.pending_install.drain() {
            if let PendingInstallItem::Restored(chunk) = item {
                meshes.remove(&chunk.mesh);
            }
        }
        self.pending_swaps.clear();
        self.coord_to_swap.clear();
        self.pending_swap_unloads = 0;
        self.pending_hide.clear();
        self.gpu_lru.clear_with_meshes(meshes);

        for (_, chunk) in self.installed.drain() {
            meshes.remove(&chunk.mesh);
        }
        for old in self.pending_despawn.drain(..) {
            meshes.remove(&old.mesh);
        }
        for entity in terrain_entities {
            commands.entity(entity).despawn();
        }

        self.installed_by_level = [0; LOD_LEVEL_COUNT];
        self.l0_skylight.clear();
        self.last_light_vol_params = None;
        self.candidates.clear();
        self.last_focus = None;
        self.last_lod_max = None;
        self.last_lod_quality = None;
        self.last_view = None;
        self.last_view_sync_at = None;
        self.last_stats = WorldStats::default();
        self.last_storage_stats = None;
        self.streamer_idle = false;
        self.total_input_vertices = 0;
        self.total_output_vertices = 0;
        self.total_triangles = 0;
        self.resident_gpu_bytes = 0;
        self.chunks_installed_total = 0;
        self.chunks_unloaded_total = 0;
        self.gpu_lru_restores_total = 0;
        self.last_stream_view_ms = 0.0;
        self.last_stream_poll_ms = 0.0;
        self.last_pack_install_ms = 0.0;
        self.active_world_name = None;
        self.world_epoch = self.world_epoch.wrapping_add(1);
    }
}

pub struct WorldSyncPlugin {
    pub burst_load_budget: bool,
    pub lod_max: u8,
    pub load_initial_world: bool,
    pub storage: Option<Arc<WorldStorage>>,
    pub content: Arc<ContentRegistry>,
}

impl Plugin for WorldSyncPlugin {
    fn build(&self, app: &mut App) {
        let telemetry = Arc::new(RenderTelemetry::default());
        telemetry.clock_epoch.get_or_init(Instant::now);
        let seed_override = app.world().get_resource::<InitialWorldSeed>().map(|s| s.0);
        let initial_seed = self.storage.as_ref().map_or_else(
            || seed_override.unwrap_or_else(|| TerrainConfig::default().seed),
            |s| s.meta().seed,
        );
        let host = if self.load_initial_world {
            StreamerHost::new(
                self.lod_max,
                self.storage.clone(),
                seed_override,
                &self.content,
            )
        } else {
            StreamerHost::empty()
        };
        let mut sync_state = WorldSyncState::new(self.burst_load_budget);
        sync_state.set_active_world(None, initial_seed);
        app.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .insert_resource(sync_state)
            .insert_non_send(host)
            .add_systems(
                Update,
                (
                    rebase_world_origin.in_set(ClientStep::Rebase),
                    drive_world_streaming.in_set(ClientStep::Stream),
                ),
            );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(SharedRenderTelemetry(telemetry))
                .init_resource::<ExtractedTerrainMeshes>()
                .init_resource::<RenderCpuFrameTimer>()
                .add_systems(First, mark_render_cpu_start)
                .add_systems(ExtractSchedule, extract_terrain_meshes)
                .add_systems(
                    Render,
                    (
                        collect_render_metrics.in_set(RenderSystems::PrepareBindGroups),
                        (record_render_done, record_render_cpu_end)
                            .in_set(RenderSystems::PostCleanup),
                    ),
                );
        }
    }
}

fn rebase_world_origin(
    streamer_host: NonSend<StreamerHost>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    mut chunks: Query<&mut Transform, (With<TerrainChunk>, Without<FlyCamera>)>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
    light_volume: Option<Res<LightVolumeState>>,
    mut sync: ResMut<WorldSyncState>,
) {
    if streamer_host.streamer.is_none() {
        return;
    }
    let Some([dx, dy, dz]) = should_rebase(camera.translation) else {
        return;
    };
    let Some(next_anchor) = state.anchor.offset(dx, dy, dz) else {
        return;
    };
    let shift = Vec3::new(
        dx as f32 * CHUNK_SIZE_METERS,
        dy as f32 * CHUNK_SIZE_METERS,
        dz as f32 * CHUNK_SIZE_METERS,
    );
    state.anchor = next_anchor;
    camera.translation -= shift;
    for mut transform in &mut chunks {
        transform.translation -= shift;
    }
    if let Some(globals) = terrain_globals.as_deref_mut() {
        globals.set_world_offset(next_anchor);
        if let Some(lv) = light_volume.as_deref() {
            let params = lv.uniform_params(next_anchor);
            globals.set_light_volume(params);
            sync.last_light_vol_params = Some(params);
        }
    }
}

#[derive(SystemParam)]
struct StreamingEnv<'w, 's> {
    camera_state: Res<'w, CameraState>,
    view_config: Res<'w, ViewConfig>,
    camera: Single<'w, 's, (&'static Transform, &'static Projection), With<FlyCamera>>,
    shared_mat: Res<'w, SharedTerrainMaterial>,
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    light_volume: Option<ResMut<'w, LightVolumeState>>,
}

fn drive_world_streaming(
    mut commands: Commands,
    mut env: StreamingEnv,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
) {
    let StreamerHost {
        streamer,
        pack_tx,
        pack_rx,
    } = &mut *streamer_host;
    let Some(streamer) = streamer.as_mut() else {
        while pack_rx.try_recv().is_ok() {}
        return;
    };

    let frame_start = Instant::now();
    let pack_backlog =
        sync.pending_pack.len() + sync.in_flight_pack.len() + sync.pending_install.len();
    let (gen_limit, mesh_limit) =
        streaming_in_flight_limits(world_worker_threads(), sync.burst_load_budget, pack_backlog);
    streamer.set_in_flight_limits(gen_limit, mesh_limit);

    let (cam_tf, cam_proj) = *env.camera;
    let focus = env.camera_state.chunk_coord(cam_tf.translation);
    let camera_pos = env.camera_state.world_meters_f32(cam_tf.translation);
    let camera_forward = cam_tf.forward().as_vec3().to_array();
    let fov_y_rad = match *cam_proj {
        Projection::Perspective(ref p) => p.fov,
        _ => std::f32::consts::FRAC_PI_4,
    };
    sync.sync_streamer_view(
        streamer,
        *env.view_config,
        focus,
        camera_pos,
        camera_forward,
        fov_y_rad,
        SSE_REFERENCE_HEIGHT_PX,
    );
    let after_view = Instant::now();
    sync.last_stream_view_ms = after_view.duration_since(frame_start).as_secs_f32() * 1000.0;

    let mut events = std::mem::take(&mut sync.events);
    events.clear();
    let light_budget = if sync.burst_load_budget {
        None
    } else {
        let spent = after_view.duration_since(frame_start);
        Some(
            INTERACTIVE_LIGHT_BUDGET
                .saturating_sub(spent)
                .max(INTERACTIVE_LIGHT_MIN_BUDGET),
        )
    };
    streamer.poll_with_budget(&mut events, light_budget);
    sync.last_stats = streamer.stats();
    sync.last_storage_stats = streamer.storage_stats();
    sync.streamer_idle = streamer.is_idle();

    if let Some(lv) = env.light_volume.as_deref_mut() {
        lv.sync_window(focus, streamer);
        let params = lv.uniform_params(env.camera_state.anchor);
        if sync.last_light_vol_params != Some(params) {
            if let Some(globals) = env.terrain_globals.as_deref_mut() {
                globals.set_light_volume(params);
            }
            sync.last_light_vol_params = Some(params);
        }
    }

    for ev in events.drain(..) {
        match ev {
            WorldEvent::LightUpdated(tile) => {
                sync.apply_light_tile_state(&tile, &mut commands, env.light_volume.as_deref_mut());
            }
            WorldEvent::LightUnloaded(coord) => {
                sync.l0_skylight.remove(&coord);
                if let Some(lv) = env.light_volume.as_deref_mut() {
                    lv.apply_light_unload(coord);
                }
            }
            other => sync.apply_world_event(other),
        }
    }
    if let Some(lv) = env.light_volume.as_deref_mut() {
        lv.flush_to_render_queue();
    }
    sync.events = events;
    let after_poll = Instant::now();
    sync.last_stream_poll_ms = after_poll.duration_since(after_view).as_secs_f32() * 1000.0;

    while let Ok(done) = pack_rx.try_recv() {
        sync.apply_pack_done(done);
    }

    let (max_in_flight_pack, max_pending_install) = if sync.burst_load_budget {
        (COLD_LOAD_MAX_IN_FLIGHT_PACK, usize::MAX)
    } else {
        (
            INTERACTIVE_MAX_IN_FLIGHT_PACK,
            INTERACTIVE_MAX_PENDING_INSTALL,
        )
    };
    let raw_pack_slots = max_in_flight_pack.saturating_sub(sync.in_flight_pack.len());
    let normal_pack_slots = raw_pack_slots.min(
        max_pending_install.saturating_sub(sync.pending_install.len() + sync.in_flight_pack.len()),
    );
    if raw_pack_slots > 0 && !sync.pending_pack.is_empty() {
        let mut pack_queue: Vec<(bool, i128, LodCoord)> = sync
            .pending_pack
            .keys()
            .copied()
            .map(|coord| {
                (
                    !sync.coord_to_swap.contains_key(&coord),
                    lod_dist_sq(focus, coord),
                    coord,
                )
            })
            .collect();
        pack_queue.sort_unstable_by_key(|&(not_unblock, dist, _)| (not_unblock, dist));

        let mut dispatched = 0_usize;
        let mut normal_used = 0_usize;
        for (not_unblock, _, coord) in pack_queue {
            if dispatched >= raw_pack_slots {
                break;
            }
            if not_unblock {
                if normal_used >= normal_pack_slots {
                    continue;
                }
                normal_used += 1;
            }
            let Some(geometry) = sync.remove_pending_pack(coord) else {
                continue;
            };
            sync.next_pack_ticket += 1;
            let ticket = sync.next_pack_ticket;
            sync.insert_in_flight_pack(coord, ticket);
            dispatched += 1;
            let tx = pack_tx.clone();
            let source_geom = Arc::downgrade(&geometry);
            AsyncComputeTaskPool::get()
                .spawn(async move {
                    let packed = pack_with_tls(&geometry);
                    let _ = tx.send(PackDone {
                        coord,
                        ticket,
                        packed,
                        source_geom,
                    });
                })
                .detach();
        }
    }

    sync.flush_pending_despawns(&mut commands, &mut meshes, frame_start);
    sync.install_ready_meshes(
        &mut commands,
        &mut meshes,
        &env.shared_mat,
        env.camera_state.anchor,
        focus,
        frame_start,
    );
    sync.last_pack_install_ms = after_poll.elapsed().as_secs_f32() * 1000.0;
}

impl WorldSyncState {
    #[expect(
        clippy::too_many_arguments,
        reason = "单帧内统一对齐八叉树视图参数并驱动增量刷新"
    )]
    pub(crate) fn sync_streamer_view(
        &mut self,
        streamer: &mut WorldStreamer,
        view_config: ViewConfig,
        focus: ChunkCoord,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
        fov_y_rad: f32,
        viewport_height_px: f32,
    ) {
        self.sync_streamer_view_at(
            streamer,
            view_config,
            focus,
            camera_pos,
            camera_forward,
            fov_y_rad,
            viewport_height_px,
            Instant::now(),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "单帧内统一对齐八叉树视图参数并驱动增量刷新，显式传入时间供确定性单测复用"
    )]
    pub(crate) fn sync_streamer_view_at(
        &mut self,
        streamer: &mut WorldStreamer,
        view_config: ViewConfig,
        focus: ChunkCoord,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
        fov_y_rad: f32,
        viewport_height_px: f32,
        now: Instant,
    ) {
        let lod_max = view_config.lod_max.min(MAX_LOD_LEVEL);
        let quality = view_config.lod_quality;
        let radius_chunks = view_config.radius_chunks.max(0);
        let config_changed = self.last_lod_max != Some(lod_max)
            || self.last_lod_quality != Some(quality)
            || self.last_focus.is_none();

        // 解耦 LOD 视图刷新门控（替代旧 N4 的 8m 滞回）：
        // - 配置 / 投影 / 瞬移（>= 16m）立即生效；
        // - 原地 360° 转向与微抖动（< 1.5m）零开销跳过；
        // - 常规连续移动按位移 >= 1.5m 且最小间隔 >= 33ms（~30Hz）合并节流，
        //   避免 170+ FPS 高速飞行时每帧重复重算八叉树。
        let should_update = if let Some(prev) = self.last_view {
            let move_dist_sq = pos_dist_sq(prev.camera_pos, camera_pos);
            let immediate = config_changed
                || (lod_max == 0 && self.last_focus != Some(focus))
                || prev.root_radius != radius_chunks
                || (prev.fov_y_rad - fov_y_rad).abs() > 1e-3
                || (prev.viewport_height_px - viewport_height_px).abs() > 4.0
                || move_dist_sq >= VIEW_SYNC_TELEPORT_DIST_SQ;
            let interval_elapsed = self
                .last_view_sync_at
                .is_none_or(|t| now.saturating_duration_since(t) >= VIEW_SYNC_MIN_INTERVAL);
            immediate || (move_dist_sq >= VIEW_SYNC_MIN_MOVE_DIST_SQ && interval_elapsed)
        } else {
            true
        };

        if !should_update {
            return;
        }

        self.last_lod_max = Some(lod_max);
        self.last_lod_quality = Some(quality);
        self.last_focus = Some(focus);

        let view = LodViewParams {
            camera_pos,
            camera_forward,
            fov_y_rad,
            viewport_height_px,
            max_lod: lod_max,
            quality,
            root_radius: radius_chunks,
        };
        self.last_view = Some(view);
        self.last_view_sync_at = Some(now);
        streamer.update_view(view);
    }

    fn apply_world_event(&mut self, ev: WorldEvent) {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                if self.has_overlapping_pending_swap(coord) {
                    self.apply_swap_batch(MeshSwapBatch {
                        install: vec![(coord, geometry)],
                        unload: Vec::new(),
                    });
                    return;
                }
                self.cancel_pending_pack(coord);
                if geometry.is_empty() {
                    self.evict_gpu_lru_to_despawn(coord);
                    self.retire_live_chunk(coord);
                } else {
                    let mut evicted = Vec::new();
                    let hit = self
                        .gpu_lru
                        .try_take_matching(coord, &geometry, &mut evicted);
                    for (ev_coord, old) in evicted {
                        self.push_raw_pending_despawn(ev_coord, old);
                    }
                    if let Some(chunk) = hit {
                        self.insert_pending_install(coord, PendingInstallItem::Restored(chunk));
                    } else {
                        self.insert_pending_pack(coord, geometry);
                    }
                }
            }
            WorldEvent::MeshUnloaded(coord) => {
                if self.has_overlapping_pending_swap(coord) {
                    self.apply_swap_batch(MeshSwapBatch {
                        install: Vec::new(),
                        unload: vec![coord],
                    });
                    return;
                }
                self.cancel_pending_pack(coord);
                self.chunks_unloaded_total += 1;
                if let Some(chunk) = self.installed.remove(&coord) {
                    self.retire_to_cache_or_despawn(coord, chunk);
                }
            }
            WorldEvent::MeshSwap(batch) => {
                self.apply_swap_batch(batch);
            }
            WorldEvent::LightUpdated(tile) => {
                self.l0_skylight.insert(tile.coord, tile.has_skylight);
            }
            WorldEvent::LightUnloaded(coord) => {
                self.l0_skylight.remove(&coord);
            }
        }
    }

    fn apply_swap_batch(&mut self, batch: MeshSwapBatch) {
        let mut merged = self.take_overlapping_swaps(&batch.install, &batch.unload);

        for (coord, geometry) in batch.install {
            let was_unloading = merged.unloads.remove(&coord);
            if was_unloading
                && !geometry.is_empty()
                && self.installed.get(&coord).is_some_and(|inst| {
                    inst.source_geom
                        .upgrade()
                        .is_some_and(|arc| Arc::ptr_eq(&arc, &geometry))
                })
            {
                // 目标坐标仍是屏幕上同一份 Arc<SurfaceGeometry>（如快速折返），直接保留在屏零重打包。
                continue;
            }
            if let Some(SwapInstallSlot::Packing) = merged.installs.remove(&coord) {
                merged.remaining_packs -= 1;
            }
            self.cancel_pending_pack(coord);

            if geometry.is_empty() {
                self.evict_gpu_lru_to_despawn(coord);
                merged.installs.insert(coord, SwapInstallSlot::Empty);
            } else {
                let mut evicted = Vec::new();
                let hit = self
                    .gpu_lru
                    .try_take_matching(coord, &geometry, &mut evicted);
                for (ev_coord, old) in evicted {
                    self.push_raw_pending_despawn(ev_coord, old);
                }
                if let Some(chunk) = hit {
                    self.insert_pending_install(coord, PendingInstallItem::Restored(chunk));
                    merged.installs.insert(coord, SwapInstallSlot::Ready);
                } else {
                    self.insert_pending_pack(coord, geometry);
                    merged.installs.insert(coord, SwapInstallSlot::Packing);
                    merged.remaining_packs += 1;
                }
            }
        }

        for coord in batch.unload {
            self.chunks_unloaded_total += 1;
            if let Some(prev_slot) = merged.installs.remove(&coord)
                && matches!(prev_slot, SwapInstallSlot::Packing)
            {
                merged.remaining_packs -= 1;
            }
            self.cancel_pending_pack(coord);
            if self.installed.contains_key(&coord) {
                merged.unloads.insert(coord);
            }
        }

        if merged.installs.is_empty() {
            for u in merged.unloads {
                if let Some(chunk) = self.installed.remove(&u) {
                    self.retire_to_cache_or_despawn(u, chunk);
                }
            }
        } else {
            self.store_swap_batch(merged);
        }
    }

    fn collect_overlapping_swap_ids(&self, coord: LodCoord, out: &mut Vec<u64>) {
        if self.pending_swaps.is_empty() {
            return;
        }
        let mut cur = coord;
        loop {
            if let Some(&id) = self.coord_to_swap.get(&cur)
                && !out.contains(&id)
            {
                out.push(id);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        if coord.level > 0 {
            for (&other, &id) in &self.coord_to_swap {
                if other.level < coord.level && other.has_ancestor(coord) && !out.contains(&id) {
                    out.push(id);
                }
            }
        }
    }

    fn has_overlapping_pending_swap(&self, coord: LodCoord) -> bool {
        if self.pending_swaps.is_empty() {
            return false;
        }
        let mut cur = coord;
        loop {
            if self.coord_to_swap.contains_key(&cur) {
                return true;
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        if coord.level > 0 {
            for &other in self.coord_to_swap.keys() {
                if other.level < coord.level && other.has_ancestor(coord) {
                    return true;
                }
            }
        }
        false
    }

    fn find_overlapping_ancestor_swap(&self, coord: LodCoord) -> Option<u64> {
        if self.pending_swaps.is_empty() {
            return None;
        }
        let mut cur = coord;
        loop {
            if let Some(&id) = self.coord_to_swap.get(&cur) {
                return Some(id);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        None
    }

    fn take_overlapping_swaps(
        &mut self,
        install: &[(LodCoord, Arc<SurfaceGeometry>)],
        unload: &[LodCoord],
    ) -> PendingSwapBatch {
        let mut touched_ids = Vec::new();
        for &(coord, _) in install {
            self.collect_overlapping_swap_ids(coord, &mut touched_ids);
        }
        for &coord in unload {
            self.collect_overlapping_swap_ids(coord, &mut touched_ids);
        }
        let mut merged = PendingSwapBatch::default();
        for id in touched_ids {
            if let Some(old) = self.take_swap_batch(id) {
                merged.installs.extend(old.installs);
                merged.unloads.extend(old.unloads);
                merged.remaining_packs += old.remaining_packs;
            }
        }
        merged
    }

    fn take_swap_batch(&mut self, swap_id: u64) -> Option<PendingSwapBatch> {
        let batch = self.pending_swaps.remove(&swap_id)?;
        self.pending_swap_unloads -= batch.unloads.len();
        for &c in batch.installs.keys() {
            self.coord_to_swap.remove(&c);
        }
        for &u in &batch.unloads {
            self.coord_to_swap.remove(&u);
        }
        Some(batch)
    }

    fn store_swap_batch(&mut self, batch: PendingSwapBatch) -> u64 {
        self.next_swap_id += 1;
        let id = self.next_swap_id;
        for &c in batch.installs.keys() {
            self.coord_to_swap.insert(c, id);
        }
        for &u in &batch.unloads {
            self.coord_to_swap.insert(u, id);
        }
        self.pending_swap_unloads += batch.unloads.len();
        self.pending_swaps.insert(id, batch);
        id
    }

    #[inline]
    fn is_pending_swap_unload(&self, coord: LodCoord) -> bool {
        self.coord_to_swap
            .get(&coord)
            .and_then(|id| self.pending_swaps.get(id))
            .is_some_and(|batch| batch.unloads.contains(&coord))
    }

    /// 接收单块光照更新：同步至 GPU 3D 环形光照体，并按物理天光有无原位切换已安装 L0 实体的 `NotShadowCaster`。
    pub(crate) fn apply_light_tile_state(
        &mut self,
        tile: &LightChunkUpdate,
        commands: &mut Commands,
        light_volume: Option<&mut LightVolumeState>,
    ) {
        self.l0_skylight.insert(tile.coord, tile.has_skylight);
        if let Some(lv) = light_volume {
            lv.apply_light_update(tile);
        }
        let lod = LodCoord::l0(tile.coord);
        let casts_shadow = chunk_casts_shadow(tile.has_skylight);
        if let Some(chunk) = self.installed.get_mut(&lod)
            && chunk.casts_shadow != casts_shadow
        {
            let mut ent = commands.entity(chunk.entity);
            if casts_shadow {
                ent.remove::<NotShadowCaster>();
            } else {
                ent.insert(NotShadowCaster);
            }
            chunk.casts_shadow = casts_shadow;
        }
    }

    /// 当帧同步提交本地编辑产生的全部光照切片更新并立刻推入渲染线程队列（1 帧内生效）。
    pub(crate) fn apply_edit_lights_immediately(
        &mut self,
        lights: &[LightChunkUpdate],
        commands: &mut Commands,
        mut light_volume: Option<&mut LightVolumeState>,
    ) {
        for tile in lights {
            self.apply_light_tile_state(tile, commands, light_volume.as_deref_mut());
        }
        if let Some(lv) = light_volume {
            lv.flush_to_render_queue();
        }
    }

    #[inline]
    fn resolve_chunk_casts_shadow(&self, coord: LodCoord, enclosed_underground: bool) -> bool {
        let has_skylight = if coord.level == 0 {
            self.l0_skylight.get(&coord.coord).copied().unwrap_or(true)
        } else {
            !enclosed_underground
        };
        chunk_casts_shadow(has_skylight)
    }

    fn apply_pack_done(&mut self, done: PackDone) {
        if self.in_flight_pack.get(&done.coord) != Some(&done.ticket) {
            return;
        }
        self.remove_in_flight_pack(done.coord);
        if let Some(&swap_id) = self.coord_to_swap.get(&done.coord)
            && let Some(batch) = self.pending_swaps.get_mut(&swap_id)
            && let Some(slot) = batch.installs.get_mut(&done.coord)
        {
            if matches!(*slot, SwapInstallSlot::Packing) {
                batch.remaining_packs -= 1;
            }
            if let Some(packed) = done.packed {
                *slot = SwapInstallSlot::Ready;
                self.insert_pending_install(
                    done.coord,
                    PendingInstallItem::Fresh {
                        packed: Box::new(packed),
                        source_geom: done.source_geom,
                    },
                );
            } else {
                *slot = SwapInstallSlot::Empty;
            }
            return;
        }
        if let Some(packed) = done.packed {
            self.insert_pending_install(
                done.coord,
                PendingInstallItem::Fresh {
                    packed: Box::new(packed),
                    source_geom: done.source_geom,
                },
            );
        } else {
            self.retire_live_chunk(done.coord);
        }
    }

    fn cancel_pending_pack(&mut self, coord: LodCoord) {
        self.remove_pending_pack(coord);
        self.remove_in_flight_pack(coord);
        if let Some(PendingInstallItem::Restored(chunk)) = self.remove_pending_install(coord) {
            self.push_raw_pending_despawn(coord, chunk);
        }
    }

    fn retire_live_chunk(&mut self, coord: LodCoord) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.push_pending_despawn(coord, prev);
        }
    }

    fn retire_to_cache_or_despawn(&mut self, coord: LodCoord, chunk: InstalledChunk) {
        self.subtract_installed_stats(coord, &chunk);
        if GpuMeshLru::can_park(&chunk) {
            let entity = chunk.entity;
            let mut evicted = Vec::new();
            self.gpu_lru.park(coord, chunk, &mut evicted);
            self.pending_hide.push((coord, entity));
            for (ev_coord, old) in evicted {
                self.push_raw_pending_despawn(ev_coord, old);
            }
        } else {
            self.push_raw_pending_despawn(coord, chunk);
        }
    }

    fn evict_gpu_lru_to_despawn(&mut self, coord: LodCoord) {
        if let Some(old) = self.gpu_lru.remove(coord) {
            self.push_raw_pending_despawn(coord, old);
        }
    }

    fn despawn_gpu_lru_immediately(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        coord: LodCoord,
    ) {
        self.pending_hide.retain(|&(c, _)| c != coord);
        if let Some(old) = self.gpu_lru.remove(coord) {
            commands.entity(old.entity).despawn();
            self.resident_gpu_bytes -= old.gpu_bytes;
            meshes.remove(&old.mesh);
        }
    }

    fn flush_overlapping_pending_retirements(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        coord: LodCoord,
    ) {
        if !self.pending_hide.is_empty() {
            let mut idx = 0;
            while idx < self.pending_hide.len() {
                if lod_overlaps(self.pending_hide[idx].0, coord) {
                    let (hidden_coord, entity) = self.pending_hide.swap_remove(idx);
                    if self.gpu_lru.contains_entity(hidden_coord, entity) {
                        commands.entity(entity).insert(Visibility::Hidden);
                    }
                } else {
                    idx += 1;
                }
            }
        }
        if !self.pending_despawn.is_empty() {
            let len = self.pending_despawn.len();
            for _ in 0..len {
                let Some(old) = self.pending_despawn.pop_front() else {
                    break;
                };
                if lod_overlaps(old.coord, coord) {
                    commands.entity(old.entity).despawn();
                    self.resident_gpu_bytes -= old.gpu_bytes;
                    meshes.remove(&old.mesh);
                } else {
                    self.pending_despawn.push_back(old);
                }
            }
        }
    }

    fn flush_pending_despawns(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        frame_start: Instant,
    ) {
        for (coord, entity) in self.pending_hide.drain(..) {
            if self.gpu_lru.contains_entity(coord, entity) {
                commands.entity(entity).insert(Visibility::Hidden);
            }
        }
        let mut dead = Vec::new();
        self.gpu_lru.sweep_dead_front(4, &mut dead);
        for (dead_coord, old) in dead {
            self.push_raw_pending_despawn(dead_coord, old);
        }

        // 先分帧释放离开视距的旧网格，让 GPU SlabAllocator 优先复用空闲槽位，同时严控主线程帧时间。
        let despawn_cap = if self.burst_load_budget {
            usize::MAX
        } else if self.pending_despawn.len() > 96 {
            INTERACTIVE_DESPAWN_PRESSURE_CAP
        } else {
            INTERACTIVE_DESPAWN_CAP
        };
        let mut despawned = 0_usize;
        while despawned < despawn_cap {
            if !self.burst_load_budget
                && despawned >= 2
                && frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_FRAME_BUDGET_MS
            {
                break;
            }
            let Some(old) = self.pending_despawn.pop_front() else {
                break;
            };
            commands.entity(old.entity).despawn();
            self.resident_gpu_bytes -= old.gpu_bytes;
            meshes.remove(&old.mesh);
            despawned += 1;
        }
    }

    fn install_ready_meshes(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
        focus: ChunkCoord,
        frame_start: Instant,
    ) {
        if self.pending_install.is_empty() && self.pending_swaps.is_empty() {
            return;
        }
        if !self.burst_load_budget
            && frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_HARD_BUDGET_MS
        {
            return;
        }

        let max_count = if self.burst_load_budget {
            COLD_LOAD_INSTALL_BATCH
        } else {
            INTERACTIVE_INSTALL_COUNT_BUDGET
        };

        let mut installed_this_frame = 0_usize;
        let mut installed_bytes = 0_usize;

        // 1. 优先按距焦点由近到远提交打包全部就绪的权威原子换挡批次（单帧整批安装并退役旧网格）。
        if !self.pending_swaps.is_empty() {
            let mut ready_swaps: Vec<(bool, i128, u64)> = self
                .pending_swaps
                .iter()
                .filter_map(|(&id, batch)| {
                    if batch.remaining_packs != 0 {
                        return None;
                    }
                    let min_dist = batch
                        .installs
                        .keys()
                        .map(|&c| lod_dist_sq(focus, c))
                        .min()
                        .unwrap_or(0);
                    let is_coarsen = batch.installs.keys().any(|c| c.level > 0)
                        && batch.unloads.iter().any(|u| u.level == 0);
                    Some((!is_coarsen, min_dist, id))
                })
                .collect();
            ready_swaps.sort_unstable();

            for (_, _, swap_id) in ready_swaps {
                if installed_this_frame >= 1 {
                    if installed_this_frame >= max_count {
                        break;
                    }
                    if !self.burst_load_budget
                        && (installed_bytes >= INTERACTIVE_INSTALL_BYTES_BUDGET
                            || frame_start.elapsed().as_secs_f64() * 1000.0
                                >= INTERACTIVE_FRAME_BUDGET_MS)
                    {
                        break;
                    }
                }
                let (count, bytes) =
                    self.commit_swap_batch(swap_id, commands, meshes, shared_mat, anchor);
                installed_this_frame += count;
                installed_bytes += bytes;
            }
        }

        // 2. 安装不隶属于换挡批次的独立新网格（如冷加载与远景新增块）。
        if !self.pending_install.is_empty() {
            let mut candidates = std::mem::take(&mut self.candidates);
            candidates.clear();
            for &coord in self.pending_install.keys() {
                if !self.coord_to_swap.contains_key(&coord) {
                    candidates.push((lod_dist_sq(focus, coord), coord));
                }
            }
            candidates.sort_unstable();

            for &(_, coord) in &candidates {
                if !self.pending_install.contains_key(&coord) {
                    continue;
                }
                if installed_this_frame >= 1 {
                    if installed_this_frame >= max_count {
                        break;
                    }
                    if !self.burst_load_budget
                        && (installed_bytes >= INTERACTIVE_INSTALL_BYTES_BUDGET
                            || frame_start.elapsed().as_secs_f64() * 1000.0
                                >= INTERACTIVE_FRAME_BUDGET_MS)
                    {
                        break;
                    }
                }
                let Some(pending) = self.remove_pending_install(coord) else {
                    continue;
                };
                installed_bytes += pending.upload_bytes();
                self.install_pending_item(commands, meshes, shared_mat, anchor, coord, pending);
                installed_this_frame += 1;
            }

            candidates.clear();
            self.candidates = candidates;
        }
    }

    fn commit_swap_batch(
        &mut self,
        swap_id: u64,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
    ) -> (usize, usize) {
        let Some(batch) = self.take_swap_batch(swap_id) else {
            return (0, 0);
        };
        let mut installed_count = 0_usize;
        let mut installed_bytes = 0_usize;
        for (coord, slot) in batch.installs {
            match slot {
                SwapInstallSlot::Ready => {
                    if let Some(pending) = self.remove_pending_install(coord) {
                        installed_bytes += pending.upload_bytes();
                        self.install_pending_item(
                            commands, meshes, shared_mat, anchor, coord, pending,
                        );
                        installed_count += 1;
                    }
                }
                SwapInstallSlot::Empty => {
                    self.despawn_live_immediately(commands, meshes, coord);
                }
                SwapInstallSlot::Packing => {}
            }
        }
        for u in batch.unloads {
            if let Some(old) = self.installed.remove(&u) {
                if GpuMeshLru::can_park(&old) {
                    self.subtract_installed_stats(u, &old);
                    commands.entity(old.entity).insert(Visibility::Hidden);
                    let mut evicted = Vec::new();
                    self.gpu_lru.park(u, old, &mut evicted);
                    for (ev_coord, ev) in evicted {
                        self.push_raw_pending_despawn(ev_coord, ev);
                    }
                } else {
                    self.despawn_chunk_immediately(commands, meshes, u, old);
                }
            }
        }
        (installed_count, installed_bytes)
    }

    fn install_pending_item(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
        coord: LodCoord,
        pending: PendingInstallItem,
    ) {
        match pending {
            PendingInstallItem::Fresh {
                packed,
                source_geom,
            } => {
                self.install_single_mesh(
                    commands,
                    meshes,
                    shared_mat,
                    anchor,
                    coord,
                    *packed,
                    source_geom,
                );
            }
            PendingInstallItem::Restored(chunk) => {
                if let Some(prev) = self.installed.remove(&coord) {
                    self.despawn_chunk_immediately(commands, meshes, coord, prev);
                }
                self.flush_overlapping_pending_retirements(commands, meshes, coord);
                let level = coord.level;
                let translation = Vec3::new(
                    ((coord.coord.x << level) - anchor.x) as f32 * CHUNK_SIZE_METERS,
                    ((coord.coord.y << level) - anchor.y) as f32 * CHUNK_SIZE_METERS,
                    ((coord.coord.z << level) - anchor.z) as f32 * CHUNK_SIZE_METERS,
                );
                let scale = (1_u32 << level) as f32;
                commands.entity(chunk.entity).insert((
                    Visibility::Inherited,
                    Transform::from_translation(translation).with_scale(Vec3::splat(scale)),
                ));
                self.add_installed_chunk_stats(level, &chunk);
                self.chunks_installed_total += 1;
                self.gpu_lru_restores_total += 1;
                self.installed.insert(coord, chunk);
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "单块网格安装需要对齐 ECS 命令、共享材质、锚点与零 ABA 源几何弱引用"
    )]
    fn install_single_mesh(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
        coord: LodCoord,
        packed: PackedTerrainMesh,
        source_geom: Weak<SurfaceGeometry>,
    ) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.despawn_chunk_immediately(commands, meshes, coord, prev);
        }
        self.flush_overlapping_pending_retirements(commands, meshes, coord);

        let level = coord.level;
        let translation = Vec3::new(
            ((coord.coord.x << level) - anchor.x) as f32 * CHUNK_SIZE_METERS,
            ((coord.coord.y << level) - anchor.y) as f32 * CHUNK_SIZE_METERS,
            ((coord.coord.z << level) - anchor.z) as f32 * CHUNK_SIZE_METERS,
        );
        let scale = (1_u32 << level) as f32;
        let handle = meshes.add(packed.mesh);
        let mut entity_cmds = commands.spawn((
            TerrainChunk,
            Mesh3d(handle.clone()),
            MeshMaterial3d(shared_mat.0.clone()),
            packed.aabb,
            Transform::from_translation(translation).with_scale(Vec3::splat(scale)),
        ));
        let casts_shadow = self.resolve_chunk_casts_shadow(coord, packed.enclosed_underground);
        if !casts_shadow {
            entity_cmds.insert(NotShadowCaster);
        }
        let entity = entity_cmds.id();

        self.add_installed_stats(level, &packed.stats);
        self.resident_gpu_bytes += packed.stats.gpu_bytes;
        self.chunks_installed_total += 1;

        self.installed.insert(
            coord,
            InstalledChunk {
                entity,
                mesh: handle,
                source_geom,
                input_vertices: packed.stats.input_vertices,
                output_vertices: packed.stats.output_vertices,
                triangles: packed.stats.triangle_count,
                gpu_bytes: packed.stats.gpu_bytes,
                casts_shadow,
            },
        );
    }

    fn add_installed_stats(&mut self, level: u8, stats: &crate::mesh_pack::VertexPackStats) {
        self.total_input_vertices += stats.input_vertices;
        self.total_output_vertices += stats.output_vertices;
        self.total_triangles += stats.triangle_count;
        self.installed_by_level[level as usize] += 1;
    }

    fn add_installed_chunk_stats(&mut self, level: u8, chunk: &InstalledChunk) {
        self.total_input_vertices += chunk.input_vertices;
        self.total_output_vertices += chunk.output_vertices;
        self.total_triangles += chunk.triangles;
        self.installed_by_level[level as usize] += 1;
    }

    /// 当帧同步打包并立即替换编辑产生的脏 L0 网格，同时取消并使在途旧异步打包任务失效。
    pub(crate) fn apply_edit_meshes_immediately(
        &mut self,
        streamer: &mut WorldStreamer,
        updated_meshes: &[(LodCoord, Arc<SurfaceGeometry>)],
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
    ) {
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        streamer.poll(&mut events);
        self.last_stats = streamer.stats();
        self.last_storage_stats = streamer.storage_stats();
        self.streamer_idle = streamer.is_idle();
        for ev in events.drain(..) {
            self.apply_world_event(ev);
        }
        self.events = events;

        let mut pack_targets = Vec::with_capacity(updated_meshes.len());
        let mut touched_swaps = Vec::new();
        for (coord, geometry) in updated_meshes {
            self.cancel_pending_pack(*coord);
            self.despawn_gpu_lru_immediately(commands, meshes, *coord);
            if let Some(swap_id) = self.find_overlapping_ancestor_swap(*coord) {
                if !touched_swaps.contains(&swap_id) {
                    touched_swaps.push(swap_id);
                }
                self.coord_to_swap.insert(*coord, swap_id);
                if let Some(batch) = self.pending_swaps.get_mut(&swap_id) {
                    if let Some(SwapInstallSlot::Packing) = batch.installs.get(coord) {
                        batch.remaining_packs -= 1;
                    }
                    if batch.unloads.remove(coord) {
                        self.pending_swap_unloads -= 1;
                    }
                    if geometry.is_empty() {
                        batch.installs.insert(*coord, SwapInstallSlot::Empty);
                    } else {
                        pack_targets.push((*coord, geometry));
                    }
                }
                continue;
            }
            if self.has_installed_ancestor(*coord) {
                continue;
            }
            if geometry.is_empty() {
                self.despawn_live_immediately(commands, meshes, *coord);
            } else {
                pack_targets.push((*coord, geometry));
            }
        }
        let packed_results: Vec<(LodCoord, Option<PackedTerrainMesh>, Weak<SurfaceGeometry>)> =
            if pack_targets.len() <= 1 {
                pack_targets
                    .into_iter()
                    .map(|(coord, geom)| (coord, pack_with_tls(geom), Arc::downgrade(geom)))
                    .collect()
            } else {
                AsyncComputeTaskPool::get().scope(|s| {
                    for (coord, geom) in pack_targets {
                        let weak = Arc::downgrade(geom);
                        s.spawn(async move { (coord, pack_with_tls(geom), weak) });
                    }
                })
            };
        for (coord, packed, source_geom) in packed_results {
            if let Some(&swap_id) = self.coord_to_swap.get(&coord) {
                if let Some(batch) = self.pending_swaps.get_mut(&swap_id) {
                    if let Some(packed_mesh) = packed {
                        batch.installs.insert(coord, SwapInstallSlot::Ready);
                        self.insert_pending_install(
                            coord,
                            PendingInstallItem::Fresh {
                                packed: Box::new(packed_mesh),
                                source_geom,
                            },
                        );
                    } else {
                        batch.installs.insert(coord, SwapInstallSlot::Empty);
                    }
                }
                continue;
            }
            if let Some(packed_mesh) = packed {
                self.replace_or_install_immediate(
                    commands,
                    meshes,
                    shared_mat,
                    anchor,
                    coord,
                    packed_mesh,
                    source_geom,
                );
            } else {
                self.despawn_live_immediately(commands, meshes, coord);
            }
        }
        // 若即时编辑令所属权威换挡批次全部打包就绪，当帧整批原子提交并退役旧网格（零重叠、零空洞）。
        for swap_id in touched_swaps {
            if self
                .pending_swaps
                .get(&swap_id)
                .is_some_and(|b| b.remaining_packs == 0)
            {
                let _ = self.commit_swap_batch(swap_id, commands, meshes, shared_mat, anchor);
            }
        }
    }

    fn despawn_live_immediately(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        coord: LodCoord,
    ) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.despawn_chunk_immediately(commands, meshes, coord, prev);
        }
        self.flush_overlapping_pending_retirements(commands, meshes, coord);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "编辑原位热替需要对齐 ECS 命令、共享材质、锚点与源几何弱引用"
    )]
    fn replace_or_install_immediate(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
        coord: LodCoord,
        packed: PackedTerrainMesh,
        source_geom: Weak<SurfaceGeometry>,
    ) {
        if let Some(mut prev) = self.installed.remove(&coord) {
            self.flush_overlapping_pending_retirements(commands, meshes, coord);
            self.subtract_installed_stats(coord, &prev);
            meshes.remove(&prev.mesh);
            let handle = meshes.add(packed.mesh);
            let casts_shadow = self.resolve_chunk_casts_shadow(coord, packed.enclosed_underground);
            let mut ent = commands.entity(prev.entity);
            ent.insert((Mesh3d(handle.clone()), packed.aabb));
            if casts_shadow != prev.casts_shadow {
                if casts_shadow {
                    ent.remove::<NotShadowCaster>();
                } else {
                    ent.insert(NotShadowCaster);
                }
                prev.casts_shadow = casts_shadow;
            }
            self.add_installed_stats(coord.level, &packed.stats);
            self.resident_gpu_bytes =
                self.resident_gpu_bytes - prev.gpu_bytes + packed.stats.gpu_bytes;
            prev.mesh = handle;
            prev.source_geom = source_geom;
            prev.input_vertices = packed.stats.input_vertices;
            prev.output_vertices = packed.stats.output_vertices;
            prev.triangles = packed.stats.triangle_count;
            prev.gpu_bytes = packed.stats.gpu_bytes;
            self.installed.insert(coord, prev);
            return;
        }
        self.install_single_mesh(
            commands,
            meshes,
            shared_mat,
            anchor,
            coord,
            packed,
            source_geom,
        );
    }

    fn has_installed_ancestor(&self, lod: LodCoord) -> bool {
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            if self.installed.contains_key(&cur) {
                return true;
            }
        }
        false
    }

    fn subtract_installed_stats(&mut self, coord: LodCoord, prev: &InstalledChunk) {
        self.total_input_vertices -= prev.input_vertices;
        self.total_output_vertices -= prev.output_vertices;
        self.total_triangles -= prev.triangles;
        self.installed_by_level[coord.level as usize] -= 1;
    }

    fn push_pending_despawn(&mut self, coord: LodCoord, prev: InstalledChunk) {
        self.subtract_installed_stats(coord, &prev);
        self.push_raw_pending_despawn(coord, prev);
    }

    fn push_raw_pending_despawn(&mut self, coord: LodCoord, prev: InstalledChunk) {
        self.pending_despawn.push_back(PendingDespawn {
            coord,
            entity: prev.entity,
            mesh: prev.mesh,
            gpu_bytes: prev.gpu_bytes,
        });
    }

    fn despawn_chunk_immediately(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        coord: LodCoord,
        prev: InstalledChunk,
    ) {
        self.subtract_installed_stats(coord, &prev);
        commands.entity(prev.entity).despawn();
        self.resident_gpu_bytes -= prev.gpu_bytes;
        meshes.remove(&prev.mesh);
    }

    fn insert_pending_pack(&mut self, coord: LodCoord, geometry: Arc<SurfaceGeometry>) {
        self.pending_pack.insert(coord, geometry);
    }

    fn remove_pending_pack(&mut self, coord: LodCoord) -> Option<Arc<SurfaceGeometry>> {
        self.pending_pack.remove(&coord)
    }

    fn insert_in_flight_pack(&mut self, coord: LodCoord, ticket: u64) {
        self.in_flight_pack.insert(coord, ticket);
    }

    fn remove_in_flight_pack(&mut self, coord: LodCoord) -> Option<u64> {
        self.in_flight_pack.remove(&coord)
    }

    fn insert_pending_install(&mut self, coord: LodCoord, item: PendingInstallItem) {
        if let Some(PendingInstallItem::Restored(chunk)) = self.pending_install.insert(coord, item)
        {
            self.push_raw_pending_despawn(coord, chunk);
        }
    }

    fn remove_pending_install(&mut self, coord: LodCoord) -> Option<PendingInstallItem> {
        self.pending_install.remove(&coord)
    }
}

#[inline]
fn pos_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn pack_with_tls(geometry: &SurfaceGeometry) -> Option<PackedTerrainMesh> {
    PACK_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            pack_terrain_mesh(geometry, &mut scratch)
        } else {
            let mut fallback = MeshPackScratch::default();
            pack_terrain_mesh(geometry, &mut fallback)
        }
    })
}

#[inline]
fn lod_dist_sq(focus_l0: ChunkCoord, lod: LodCoord) -> i128 {
    let cx = i128::from(focus_l0.x) * 2 + 1;
    let cy = i128::from(focus_l0.y) * 2 + 1;
    let cz = i128::from(focus_l0.z) * 2 + 1;

    let lx = (i128::from(lod.coord.x) * 2 + 1) << lod.level;
    let ly = (i128::from(lod.coord.y) * 2 + 1) << lod.level;
    let lz = (i128::from(lod.coord.z) * 2 + 1) << lod.level;

    let dx = lx - cx;
    let dy = ly - cy;
    let dz = lz - cz;
    dx * dx + dy * dy + dz * dz
}

pub(crate) fn mark_render_cpu_start(mut timer: ResMut<RenderCpuFrameTimer>) {
    timer.0 = Some(Instant::now());
}

/// 量度 `RenderApp` 从 `First` 到 `RenderSystems::PostCleanup` 的调度墙钟耗时（含交换链/呈现等待），
/// 并按提取帧序号 `frame_seq` 写入定容环形槽位等待主世界按序号回填。
pub(crate) fn record_render_cpu_end(
    mut timer: ResMut<RenderCpuFrameTimer>,
    extracted: Res<ExtractedTerrainMeshes>,
    telemetry: Res<SharedRenderTelemetry>,
) {
    if let Some(start) = timer.0.take() {
        telemetry
            .0
            .push_render_cpu_sample(extracted.frame_seq, start.elapsed().as_nanos() as u64);
    }
}

fn extract_terrain_meshes(
    query: Extract<Query<&Mesh3d, With<TerrainChunk>>>,
    main_timer: Extract<Option<Res<MainCpuFrameTimer>>>,
    sync: Extract<Option<Res<WorldSyncState>>>,
    telemetry: Res<SharedRenderTelemetry>,
    mut extracted: ResMut<ExtractedTerrainMeshes>,
) {
    let collect_inventory = telemetry.0.needs_mesh_inventory();
    extracted.collect_inventory = collect_inventory;
    extracted.meshes.clear();
    if collect_inventory {
        extracted.meshes.extend(query.iter().map(|m| m.0.id()));
    } else {
        telemetry
            .0
            .gpu_geom_bytes_fresh
            .store(false, Ordering::Release);
    }
    extracted.edit_seq = telemetry.0.submitted_edit_seq.load(Ordering::Acquire);
    extracted.frame_seq = main_timer
        .as_deref()
        .map_or(0, MainCpuFrameTimer::current_seq);
    extracted.world_epoch = sync.as_deref().map_or(0, WorldSyncState::world_epoch);
}

fn record_render_done(
    telemetry: Res<SharedRenderTelemetry>,
    extracted: Res<ExtractedTerrainMeshes>,
) {
    let seq = extracted.edit_seq;
    // 仅在渲染调度完成 PostCleanup 时回签全局帧序号，不代表目标网格已完成 GPU 呈现或像素上屏。
    if seq > telemetry.0.render_ack_edit_seq.load(Ordering::Relaxed) {
        telemetry
            .0
            .render_ack_edit_ns
            .store(telemetry.0.elapsed_ns(), Ordering::Relaxed);
        telemetry
            .0
            .render_ack_edit_seq
            .store(seq, Ordering::Release);
    }
}

#[derive(SystemParam)]
struct RenderPhaseMetrics<'w> {
    opaque_phases: Option<Res<'w, ViewBinnedRenderPhases<Opaque3d>>>,
    shadow_phases: Option<Res<'w, ViewBinnedRenderPhases<Shadow>>>,
    indirect_buffers: Option<Res<'w, IndirectParametersBuffers>>,
    preprocessing: Option<Res<'w, GpuPreprocessingSupport>>,
    adapter_info: Option<Res<'w, RenderAdapterInfo>>,
    render_device: Option<Res<'w, RenderDevice>>,
}

fn collect_render_metrics(
    telemetry: Res<SharedRenderTelemetry>,
    extracted: Res<ExtractedTerrainMeshes>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    phases: RenderPhaseMetrics,
) {
    if let Some(info) = phases.adapter_info {
        telemetry
            .0
            .adapter_info
            .get_or_init(|| (info.name.clone(), format!("{:?}", info.backend)));
    }
    if let Some(support) = phases.preprocessing {
        let code = match support.max_supported_mode {
            GpuPreprocessingMode::None => 0,
            GpuPreprocessingMode::PreprocessingOnly => 1,
            GpuPreprocessingMode::Culling => 2,
        };
        telemetry
            .0
            .preprocessing_mode
            .store(code, Ordering::Relaxed);
    }
    if let Some(device) = phases.render_device {
        let features = device.features();
        telemetry.0.multi_draw_indirect_count.store(
            features.contains(WgpuFeatures::MULTI_DRAW_INDIRECT_COUNT),
            Ordering::Relaxed,
        );
        telemetry.0.timestamp_query_supported.store(
            features.contains(WgpuFeatures::TIMESTAMP_QUERY),
            Ordering::Relaxed,
        );
    }

    let inventory_sample = if extracted.collect_inventory {
        let mut ready = 0_usize;
        let mut geom_bytes = 0_usize;
        for id in &extracted.meshes {
            if let Some(mesh) = render_meshes.get(*id) {
                ready += 1;
                let vertex_bytes =
                    mesh.vertex_count as usize * mesh.layout.0.layout().array_stride as usize;
                let index_bytes = match mesh.buffer_info {
                    RenderMeshBufferInfo::Indexed {
                        count,
                        index_format,
                    } => {
                        count as usize
                            * match index_format {
                                IndexFormat::Uint16 => 2,
                                IndexFormat::Uint32 => 4,
                            }
                    }
                    RenderMeshBufferInfo::NonIndexed => 0,
                };
                geom_bytes += vertex_bytes + index_bytes;
            }
        }
        telemetry
            .0
            .mesh_inventory_passes
            .fetch_add(1, Ordering::Relaxed);
        Some((ready, geom_bytes))
    } else {
        telemetry
            .0
            .gpu_geom_bytes_fresh
            .store(false, Ordering::Release);
        None
    };

    let main_opaque_batches = phases.opaque_phases.map(|opaque_phases| {
        let mut batches = 0_usize;
        for phase in opaque_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>();
        }
        batches
    });

    let main_opaque_bins = phases.indirect_buffers.and_then(|indirect| {
        indirect
            .get(&TypeId::of::<Opaque3d>())
            .map(|opaque| opaque.indexed.batch_count())
    });

    let shadow_sample = phases.shadow_phases.map(|shadow_phases| {
        let mut batches = 0_usize;
        for phase in shadow_phases.values() {
            batches += phase.multidrawable_meshes.len()
                + phase.batchable_meshes.len()
                + phase
                    .unbatchable_meshes
                    .values()
                    .map(|u| u.entities.len())
                    .sum::<usize>();
        }
        (shadow_phases.len(), batches)
    });

    // 单锁整体发布同一提取帧的全部批次、网格与纪元/帧序号字段，消除跨线程撕裂快照。
    telemetry.0.update_published_metrics(|m| {
        if let Some((ready, geom_bytes)) = inventory_sample {
            m.gpu_ready_meshes = ready;
            m.gpu_geom_bytes = geom_bytes;
        }
        if let Some(batches) = main_opaque_batches {
            m.main_opaque_batches = batches;
        }
        if let Some(bins) = main_opaque_bins {
            m.main_opaque_bins = bins;
        }
        if let Some((views, batches)) = shadow_sample {
            m.shadow_views = views;
            m.shadow_batches = batches;
        }
        m.metrics_world_epoch = extracted.world_epoch;
        m.metrics_frame_seq = extracted.frame_seq;
    });
    if inventory_sample.is_some() {
        telemetry
            .0
            .gpu_geom_bytes_fresh
            .store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use bevy::ecs::system::SystemState;
    use mesher::SurfaceVertex;
    use voxel::NaturalId;

    use super::*;

    fn sample_geometry() -> Arc<SurfaceGeometry> {
        let v = |pos: [f32; 3]| SurfaceVertex {
            position: pos,
            normal: [0.0, 1.0, 0.0],
            materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        Arc::new(SurfaceGeometry {
            vertices: vec![v([0.0, 0.0, 0.0]), v([1.0, 0.0, 0.0]), v([0.0, 0.0, 1.0])],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        })
    }

    fn sample_packed() -> PackedTerrainMesh {
        let geom = sample_geometry();
        let mut scratch = MeshPackScratch::default();
        pack_terrain_mesh(&geom, &mut scratch).expect("测试三角形必能成功打包")
    }

    fn step_ecs(world: &mut World, sync: &mut WorldSyncState, mat: &SharedTerrainMaterial) {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(world);
        let (mut commands, mut meshes) = state.get_mut(world).unwrap();
        let now = Instant::now() + std::time::Duration::from_secs(60);
        sync.flush_pending_despawns(&mut commands, &mut meshes, now);
        sync.install_ready_meshes(
            &mut commands,
            &mut meshes,
            mat,
            ChunkCoord::default(),
            ChunkCoord::default(),
            now,
        );
        state.apply(world);
    }

    #[test]
    fn refinement_holds_parent_until_all_children_pack_then_swaps_atomically() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        let anc = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
        sync.apply_world_event(WorldEvent::MeshReady {
            coord: anc,
            geometry: sample_geometry(),
        });
        sync.remove_pending_pack(anc);
        sync.insert_in_flight_pack(anc, 1);
        sync.apply_pack_done(PackDone {
            coord: anc,
            ticket: 1,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);

        assert_eq!(sync.visible_mesh_count(), 1);
        assert_eq!(sync.lod_mesh_counts(), [0, 0, 1, 0, 0]);
        let anc_entity = sync.installed[&anc].entity;
        assert_eq!(
            world.entity(anc_entity).get::<Transform>().unwrap().scale,
            Vec3::splat(4.0)
        );
        assert!(!world.entity(anc_entity).contains::<NotShadowCaster>());

        // 细化为 3 个 L1 子块：通过权威 MeshSwapBatch 交接，在最后一个子块完成打包前，粗祖先保持可见且先打包好的子块不提前安装。
        let children = [
            LodCoord::new(1, ChunkCoord::new(0, 0, 0)),
            LodCoord::new(1, ChunkCoord::new(1, 0, 0)),
            LodCoord::new(1, ChunkCoord::new(0, 0, 1)),
        ];
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: children
                .into_iter()
                .map(|c| (c, sample_geometry()))
                .collect(),
            unload: vec![anc],
        }));
        assert_eq!(sync.superseded_count(), 1);
        assert_eq!(sync.installed.len(), 1);

        for (idx, c) in children[..2].iter().copied().enumerate() {
            sync.remove_pending_pack(c);
            let ticket = (idx + 2) as u64;
            sync.insert_in_flight_pack(c, ticket);
            sync.apply_pack_done(PackDone {
                coord: c,
                ticket,
                packed: Some(sample_packed()),
                source_geom: Weak::new(),
            });
        }
        // children[2] 仍在 pending_pack 中。
        step_ecs(&mut world, &mut sync, &mat);
        assert!(world.get_entity(anc_entity).is_ok());
        assert_eq!(sync.installed.len(), 1);
        assert!(sync.installed.contains_key(&anc));
        assert_eq!(sync.superseded_count(), 1);

        // 最后一个子块完成打包：同一帧原子安装全部子块并即时销毁粗祖先（零白洞、零 Z-fighting）。
        sync.remove_pending_pack(children[2]);
        sync.insert_in_flight_pack(children[2], 4);
        sync.apply_pack_done(PackDone {
            coord: children[2],
            ticket: 4,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);

        assert!(world.get_entity(anc_entity).is_err());
        assert_eq!(sync.superseded_count(), 0);
        assert_eq!(sync.lod_mesh_counts(), [0, 3, 0, 0, 0]);
        assert_eq!(world.resource::<Assets<Mesh>>().len(), 3);
    }

    #[test]
    fn coarsening_and_out_of_range_unloads_never_leak_entities_or_holes() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        let c0 = LodCoord::new(0, ChunkCoord::new(0, 0, 0));
        let c1 = LodCoord::new(0, ChunkCoord::new(1, 0, 0));
        let far = LodCoord::new(3, ChunkCoord::new(5, 0, 0));
        for (idx, coord) in [c0, c1, far].into_iter().enumerate() {
            let ticket = (idx + 1) as u64;
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed: Some(sample_packed()),
                source_geom: Weak::new(),
            });
        }
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.lod_mesh_counts(), [2, 0, 0, 1, 0]);

        // 粗化替换 c0/c1 -> anc (L1) 通过 MeshSwapBatch 交接，同时远景 far 离开视距立即进入常规卸载队列。
        let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(anc, sample_geometry())],
            unload: vec![c0, c1],
        }));
        sync.apply_world_event(WorldEvent::MeshUnloaded(far));
        assert_eq!(sync.superseded_count(), 2);
        assert_eq!(sync.pending_despawn_count(), 1);

        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.pending_despawn_count(), 0);
        assert_eq!(sync.superseded_count(), 2);

        sync.remove_pending_pack(anc);
        sync.insert_in_flight_pack(anc, 10);
        sync.apply_pack_done(PackDone {
            coord: anc,
            ticket: 10,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);

        assert_eq!(sync.superseded_count(), 0);
        assert_eq!(sync.pending_despawn_count(), 0);
        assert_eq!(sync.lod_mesh_counts(), [0, 1, 0, 0, 0]);
        assert_eq!(world.resource::<Assets<Mesh>>().len(), 1);
    }

    #[test]
    fn immediate_edit_replaces_mesh_and_invalidates_stale_async_pack() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
        );

        let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        sync.insert_in_flight_pack(coord, 1);
        sync.apply_pack_done(PackDone {
            coord,
            ticket: 1,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.total_triangles, 1);

        // 模拟存在在途旧异步打包票据 99。
        sync.insert_in_flight_pack(coord, 99);
        let v = |pos: [f32; 3]| SurfaceVertex {
            position: pos,
            normal: [0.0, 1.0, 0.0],
            materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let edited_geom = Arc::new(SurfaceGeometry {
            vertices: vec![
                v([0.0, 0.0, 0.0]),
                v([1.0, 0.0, 0.0]),
                v([1.0, 0.0, 1.0]),
                v([0.0, 0.0, 1.0]),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            enclosed_underground: false,
        });

        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(&mut world);
        let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
        sync.apply_edit_meshes_immediately(
            &mut streamer,
            &[(coord, edited_geom)],
            &mut commands,
            &mut meshes,
            &mat,
            ChunkCoord::default(),
        );
        state.apply(&mut world);

        assert_eq!(sync.total_triangles, 2);
        assert!(sync.in_flight_pack.is_empty());

        // 滞后的旧异步打包结果到达必须被丢弃，不能覆写编辑结果。
        sync.apply_pack_done(PackDone {
            coord,
            ticket: 99,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        assert_eq!(sync.total_triangles, 2);
        assert!(sync.pending_install.is_empty());
    }

    #[test]
    fn runtime_view_config_lod_max_syncs_world_streamer_without_reset() {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 4,
                ..StreamerConfig::default()
            },
        );
        let mut sync = WorldSyncState::new(false);
        let focus = ChunkCoord::new(0, 0, 0);
        let cam_pos = [8.0, 15.5, 8.0];
        let cam_fwd = [0.0, 0.0, -1.0];
        let fov = std::f32::consts::FRAC_PI_4;

        sync.sync_streamer_view(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 4,
                lod_quality: LodQuality::Medium,
            },
            focus,
            cam_pos,
            cam_fwd,
            fov,
            720.0,
        );
        assert_eq!(streamer.max_lod(), 4);
        assert_eq!(streamer.lod_quality(), LodQuality::Medium);
        assert_eq!(sync.last_lod_max, Some(4));
        assert_eq!(sync.last_focus, Some(focus));

        sync.sync_streamer_view(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 1,
                lod_quality: LodQuality::High,
            },
            focus,
            cam_pos,
            cam_fwd,
            fov,
            720.0,
        );
        assert_eq!(streamer.max_lod(), 1);
        assert_eq!(streamer.lod_quality(), LodQuality::High);
        assert_eq!(sync.last_lod_max, Some(1));

        sync.sync_streamer_view(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 2,
                lod_quality: LodQuality::Low,
            },
            focus,
            cam_pos,
            cam_fwd,
            fov,
            720.0,
        );
        assert_eq!(streamer.max_lod(), 2);
        assert_eq!(streamer.lod_quality(), LodQuality::Low);
        assert_eq!(sync.last_lod_max, Some(2));

        // 原地 360° 转向（即使已超过 33ms 节拍）不得触发 update_view。
        let t0 = sync
            .last_view_sync_at
            .expect("view sync timestamp recorded");
        let before_rot = sync.last_view;
        for (i, fwd) in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
            .into_iter()
            .enumerate()
        {
            sync.sync_streamer_view_at(
                &mut streamer,
                ViewConfig {
                    radius_chunks: 2,
                    lod_max: 2,
                    lod_quality: LodQuality::Low,
                },
                focus,
                cam_pos,
                fwd,
                fov,
                720.0,
                t0 + Duration::from_millis(50 * (i as u64 + 1)),
            );
            assert_eq!(sync.last_view, before_rot);
        }

        // 小于 1.5m 的微抖动（例如 0.2m root_jitter）即使已超过 33ms 也不触发 update_view。
        let jitter_pos = [cam_pos[0] + 1.0, cam_pos[1], cam_pos[2]];
        sync.sync_streamer_view_at(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 2,
                lod_quality: LodQuality::Low,
            },
            focus,
            jitter_pos,
            cam_fwd,
            fov,
            720.0,
            t0 + Duration::from_millis(100),
        );
        assert_eq!(sync.last_view, before_rot);

        // 位移达到 1.5m 但间隔不足 33ms 时受 30Hz 节拍限流，暂不触发。
        let shifted_pos = [cam_pos[0] + 1.5, cam_pos[1], cam_pos[2]];
        sync.sync_streamer_view_at(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 2,
                lod_quality: LodQuality::Low,
            },
            focus,
            shifted_pos,
            cam_fwd,
            fov,
            720.0,
            t0 + Duration::from_millis(16),
        );
        assert_eq!(sync.last_view, before_rot);

        // 位移 >= 1.5m 且间隔 >= 33ms 时立即触发增量视图同步。
        let t1 = t0 + Duration::from_millis(33);
        sync.sync_streamer_view_at(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 2,
                lod_quality: LodQuality::Low,
            },
            focus,
            shifted_pos,
            cam_fwd,
            fov,
            720.0,
            t1,
        );
        assert_eq!(sync.last_view.map(|v| v.camera_pos), Some(shifted_pos));

        // 瞬移 >= 16m 即使在 1ms 内也必须绕过 33ms 限频立即生效。
        let teleport_pos = [shifted_pos[0] + 16.0, shifted_pos[1], shifted_pos[2]];
        sync.sync_streamer_view_at(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 2,
                lod_quality: LodQuality::Low,
            },
            focus,
            teleport_pos,
            cam_fwd,
            fov,
            720.0,
            t1 + Duration::from_millis(1),
        );
        assert_eq!(sync.last_view.map(|v| v.camera_pos), Some(teleport_pos));
    }

    #[test]
    fn window_resize_and_borderless_keep_sse_view_and_lod_tree_invariant() {
        use bevy::app::TaskPoolPlugin;
        use bevy::camera::{Camera3d, RenderTarget};
        use bevy::window::{MonitorSelection, PrimaryWindow, WindowMode, WindowResolution};
        use world::LodTree;

        use crate::camera::{RenderScalePresenter, sync_camera_render_pipeline};
        use crate::settings::{RenderScale, scaled_3d_size};

        let mut app = App::new();
        app.add_plugins(TaskPoolPlugin::default())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<RenderScalePresenter>()
            .insert_resource(SharedTerrainMaterial(Handle::default()))
            .insert_resource(CameraState::new(false))
            .insert_resource(ViewConfig {
                radius_chunks: 2,
                lod_max: 4,
                lod_quality: LodQuality::Medium,
            })
            .insert_resource(WorldSyncState::new(false))
            .add_systems(
                Update,
                sync_camera_render_pipeline.before(drive_world_streaming),
            )
            .add_systems(Update, drive_world_streaming);

        let streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 4,
                ..StreamerConfig::default()
            },
        );
        app.insert_non_send(StreamerHost::from_streamer(streamer));

        let window_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                Window {
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                },
            ))
            .id();
        let cam_entity = app
            .world_mut()
            .spawn((
                FlyCamera,
                Camera3d::default(),
                Transform::from_xyz(8.0, 15.5, 8.0),
                Projection::Perspective(PerspectiveProjection::default()),
            ))
            .id();

        app.update();
        let baseline_view = app
            .world()
            .resource::<WorldSyncState>()
            .last_view
            .expect("首帧后必须记录 LodViewParams");
        assert_eq!(baseline_view.viewport_height_px, SSE_REFERENCE_HEIGHT_PX);

        let mut tree = LodTree::default();
        let initial_diff = tree.update(
            baseline_view,
            world::LodContentBounds::default(),
            |_, _, _| world::RegionClass::MaybeSurface,
        );
        assert!(!initial_diff.is_empty());

        for (w, h, mode, scale) in [
            (2560, 1334, WindowMode::Windowed, RenderScale::Scale85),
            (3840, 2160, WindowMode::Windowed, RenderScale::Scale50),
            (
                2560,
                1440,
                WindowMode::BorderlessFullscreen(MonitorSelection::Current),
                RenderScale::Scale75,
            ),
            (
                2560,
                1440,
                WindowMode::BorderlessFullscreen(MonitorSelection::Current),
                RenderScale::Scale100,
            ),
        ] {
            app.world_mut().resource_mut::<RenderScalePresenter>().scale = scale;
            {
                let mut win = app.world_mut().entity_mut(window_entity);
                let mut win = win.get_mut::<Window>().unwrap();
                win.mode = mode;
                win.resolution.set_physical_resolution(w, h);
            }
            app.update();

            if scale == RenderScale::Scale100 {
                assert!(
                    app.world()
                        .entity(cam_entity)
                        .get::<RenderTarget>()
                        .unwrap()
                        .as_image()
                        .is_none()
                );
            } else {
                let target_handle = app
                    .world()
                    .entity(cam_entity)
                    .get::<RenderTarget>()
                    .unwrap()
                    .as_image()
                    .cloned()
                    .expect("scaled 3D must target offscreen image");
                let img = app
                    .world()
                    .resource::<Assets<Image>>()
                    .get(&target_handle)
                    .unwrap();
                assert_eq!((img.width(), img.height()), scaled_3d_size((w, h), scale));
            }

            let current_view = app
                .world()
                .resource::<WorldSyncState>()
                .last_view
                .expect("view params present");
            assert_eq!(current_view, baseline_view);
            assert_eq!(current_view.viewport_height_px, 720.0);

            let diff = tree.update(
                current_view,
                world::LodContentBounds::default(),
                |_, _, _| world::RegionClass::MaybeSurface,
            );
            assert!(
                diff.is_empty(),
                "窗口/渲染缩放切换到 {w}x{h} ({}%) 不得触发 LodTree 变更: {diff:?}",
                scale.percent()
            );
        }
    }

    #[test]
    fn zero_skylight_chunks_skip_shadow_casting_and_restore_on_in_place_edit() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(true);

        let dark_coord = ChunkCoord::new(0, -3, 0);
        let coord = LodCoord::l0(dark_coord);
        sync.l0_skylight.insert(dark_coord, false);
        sync.insert_pending_install(
            coord,
            PendingInstallItem::Fresh {
                packed: Box::new(sample_packed()),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut world, &mut sync, &mat);
        let entity = sync.installed[&coord].entity;
        assert!(
            world.entity(entity).contains::<NotShadowCaster>(),
            "零天光地下 L0 块必须挂 NotShadowCaster"
        );

        // 模拟玩家挖穿洞顶后天光进入：仅通过解耦光照切片更新即可原位移除 NotShadowCaster，无需重建网格。
        let lit_tile = LightChunkUpdate {
            coord: dark_coord,
            has_skylight: true,
            data: world::LightTileData::Uniform {
                rgba: [0, 0, 0, 153],
                valid: 255,
            },
        };
        {
            let mut state: SystemState<Commands> = SystemState::new(&mut world);
            let mut commands = state.get_mut(&mut world).unwrap();
            sync.apply_light_tile_state(&lit_tile, &mut commands, None);
            state.apply(&mut world);
        }
        assert!(
            !world.entity(entity).contains::<NotShadowCaster>(),
            "受天光照射后光照元数据更新必须立即原位移除 NotShadowCaster"
        );

        // 再次封顶至零天光后，仅通过光照切片即可恢复 NotShadowCaster。
        let dark_tile = LightChunkUpdate {
            coord: dark_coord,
            has_skylight: false,
            data: world::LightTileData::Uniform {
                rgba: [0, 0, 0, 0],
                valid: 0,
            },
        };
        {
            let mut state: SystemState<Commands> = SystemState::new(&mut world);
            let mut commands = state.get_mut(&mut world).unwrap();
            sync.apply_light_tile_state(&dark_tile, &mut commands, None);
            state.apply(&mut world);
        }
        assert!(
            world.entity(entity).contains::<NotShadowCaster>(),
            "重新封闭为零天光后必须恢复 NotShadowCaster"
        );

        // L1 地下封闭洞穴块同样直接凭 enclosed_underground 免投射太阳阴影。
        let l1_coord = LodCoord::new(1, ChunkCoord::new(0, -2, 0));
        let mut l1_geom = (*sample_geometry()).clone();
        l1_geom.enclosed_underground = true;
        let mut scratch = MeshPackScratch::default();
        let l1_packed = pack_terrain_mesh(&l1_geom, &mut scratch).unwrap();
        assert!(l1_packed.enclosed_underground);
        sync.insert_pending_install(
            l1_coord,
            PendingInstallItem::Fresh {
                packed: Box::new(l1_packed),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut world, &mut sync, &mat);
        assert!(
            world
                .entity(sync.installed[&l1_coord].entity)
                .contains::<NotShadowCaster>(),
            "L1 地下封闭洞穴块必须挂 NotShadowCaster"
        );

        // 暴露在地表的 L2 粗块与 L0/L1 一样参与阴影投射，封闭地下 L2 则跳过阴影投射（阴影与 LOD 层级解耦）。
        let l2_exposed = LodCoord::new(2, ChunkCoord::new(1, 0, 0));
        sync.insert_pending_install(
            l2_exposed,
            PendingInstallItem::Fresh {
                packed: Box::new(sample_packed()),
                source_geom: Weak::new(),
            },
        );
        let l2_enclosed = LodCoord::new(2, ChunkCoord::new(1, -2, 0));
        let mut l2_enc_geom = (*sample_geometry()).clone();
        l2_enc_geom.enclosed_underground = true;
        let l2_enc_packed = pack_terrain_mesh(&l2_enc_geom, &mut scratch).unwrap();
        sync.insert_pending_install(
            l2_enclosed,
            PendingInstallItem::Fresh {
                packed: Box::new(l2_enc_packed),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut world, &mut sync, &mat);
        assert!(
            !world
                .entity(sync.installed[&l2_exposed].entity)
                .contains::<NotShadowCaster>(),
            "地表暴露 L2 块必须参与阴影投射"
        );
        assert!(
            world
                .entity(sync.installed[&l2_enclosed].entity)
                .contains::<NotShadowCaster>(),
            "封闭地下 L2 块必须挂 NotShadowCaster"
        );
    }

    #[test]
    fn gpu_lru_parks_hidden_restores_same_arc_invalidates_new_arc_and_clears() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        let coord = LodCoord::new(1, ChunkCoord::new(2, 0, -1));
        let cached_arc = sample_geometry();
        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&cached_arc, &mut scratch).unwrap();

        sync.insert_in_flight_pack(coord, 1);
        sync.apply_pack_done(PackDone {
            coord,
            ticket: 1,
            packed: Some(packed),
            source_geom: Arc::downgrade(&cached_arc),
        });
        step_ecs(&mut world, &mut sync, &mat);
        let orig_entity = sync.installed[&coord].entity;
        assert_eq!(sync.visible_mesh_count(), 1);
        let packed_bytes = sync.installed[&coord].gpu_bytes;
        assert_eq!(sync.resident_gpu_bytes(), packed_bytes);

        // 卸载时上游仍持有强引用 -> 隐藏泊入 GPU LRU，不销毁实体与网格；resident_gpu_bytes 必须仍计入。
        sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.visible_mesh_count(), 0);
        assert_eq!(sync.gpu_lru.entries.len(), 1);
        assert_eq!(sync.resident_gpu_bytes(), packed_bytes);
        assert_eq!(
            *world.entity(orig_entity).get::<Visibility>().unwrap(),
            Visibility::Hidden
        );

        // 上游折返返回同一 Arc -> 直接 O(1) 恢复原实体并切回 Visibility::Inherited（零打包）。
        sync.apply_world_event(WorldEvent::MeshReady {
            coord,
            geometry: Arc::clone(&cached_arc),
        });
        assert!(sync.pending_pack.is_empty(), "GPU LRU 命中不得重新入队打包");
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.installed[&coord].entity, orig_entity);
        assert_eq!(sync.gpu_lru_restores_total, 1);
        assert_eq!(
            *world.entity(orig_entity).get::<Visibility>().unwrap(),
            Visibility::Inherited
        );

        // 再次泊入后，上游发来新编辑后的不同 Arc -> 淘汰旧缓存实体并走新打包路径。
        sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
        step_ecs(&mut world, &mut sync, &mat);
        let edited_arc = sample_geometry();
        sync.apply_world_event(WorldEvent::MeshReady {
            coord,
            geometry: Arc::clone(&edited_arc),
        });
        assert!(sync.pending_pack.contains_key(&coord));
        step_ecs(&mut world, &mut sync, &mat);
        assert!(
            world.get_entity(orig_entity).is_err(),
            "新 Arc 到达后旧缓存实体必须销毁"
        );

        // 再次安装并泊入后执行 clear_all -> 零 TerrainChunk 实体与 Mesh 资产残留。
        let packed2 = pack_terrain_mesh(&edited_arc, &mut scratch).unwrap();
        sync.remove_pending_pack(coord);
        sync.insert_in_flight_pack(coord, 2);
        sync.apply_pack_done(PackDone {
            coord,
            ticket: 2,
            packed: Some(packed2),
            source_geom: Arc::downgrade(&edited_arc),
        });
        step_ecs(&mut world, &mut sync, &mat);
        sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.gpu_lru.entries.len(), 1);

        {
            type ClearParams<'w, 's> = (
                Commands<'w, 's>,
                ResMut<'w, Assets<Mesh>>,
                Query<'w, 's, Entity, With<TerrainChunk>>,
            );
            let mut state: SystemState<ClearParams> = SystemState::new(&mut world);
            let (mut commands, mut meshes, terrain_q) = state.get_mut(&mut world).unwrap();
            sync.clear_all(&mut commands, &mut meshes, &terrain_q);
            state.apply(&mut world);
        }
        assert!(sync.gpu_lru.entries.is_empty());
        assert_eq!(world.resource::<Assets<Mesh>>().len(), 0);
        let mut q = world.query_filtered::<Entity, With<TerrainChunk>>();
        assert_eq!(q.iter(&world).count(), 0);
    }

    #[test]
    fn edit_during_refinement_shares_superseded_swap_rule_without_parent_child_overlap() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );

        // 1. 安装 L1 粗父块。
        let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        sync.insert_in_flight_pack(anc, 1);
        sync.apply_pack_done(PackDone {
            coord: anc,
            ticket: 1,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        let anc_entity = sync.installed[&anc].entity;

        // 2. 开始细化为 2 个 L0 子块：通过权威 MeshSwapBatch 入队打包，粗父块保持在屏等待。
        let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry()), (c1, sample_geometry())],
            unload: vec![anc],
        }));
        assert_eq!(sync.superseded_count(), 1);
        assert_eq!(sync.installed.len(), 1);

        // 3. 在兄弟块 c1 仍在 pending_pack 时，即时编辑 c0：
        //    必须与流式安装共用换挡规则——不得提前安装 c0 导致父子同屏重叠！
        let v = |pos: [f32; 3]| SurfaceVertex {
            position: pos,
            normal: [0.0, 1.0, 0.0],
            materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let edited_c0 = Arc::new(SurfaceGeometry {
            vertices: vec![
                v([0.0, 0.0, 0.0]),
                v([1.0, 0.0, 0.0]),
                v([0.0, 0.0, 1.0]),
                v([1.0, 0.0, 1.0]),
            ],
            indices: vec![0, 1, 2, 1, 3, 2],
            enclosed_underground: false,
        });
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &[(c0, edited_c0)],
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }
        assert!(
            !sync.installed.contains_key(&c0),
            "兄弟块未打包完成前，编辑子块不得提前安装造成父子 Z-fighting"
        );
        assert!(sync.pending_install.contains_key(&c0));
        assert!(world.get_entity(anc_entity).is_ok());

        // 4. 兄弟块 c1 完成打包：整组（含编辑后的 2-tri c0）原子替换并退役粗父块。
        sync.remove_pending_pack(c1);
        sync.insert_in_flight_pack(c1, 2);
        sync.apply_pack_done(PackDone {
            coord: c1,
            ticket: 2,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);

        assert!(world.get_entity(anc_entity).is_err());
        assert_eq!(sync.superseded_count(), 0);
        assert!(sync.installed.contains_key(&c0));
        assert!(sync.installed.contains_key(&c1));
        assert_eq!(
            sync.installed[&c0].triangles, 2,
            "原子替换后必须使用编辑后的新几何"
        );
    }

    #[test]
    fn streaming_in_flight_limits_scale_with_worker_count_and_respect_backpressure() {
        assert_eq!(streaming_in_flight_limits(1, false, 0), (2, 2));
        assert_eq!(streaming_in_flight_limits(6, false, 0), (6, 6));
        assert_eq!(streaming_in_flight_limits(16, false, 0), (16, 16));
        assert_eq!(
            streaming_in_flight_limits(6, false, INTERACTIVE_MAX_PENDING_INSTALL),
            (6, 0)
        );
        assert_eq!(streaming_in_flight_limits(1, true, 0), (64, 64));
        assert_eq!(streaming_in_flight_limits(6, true, 0), (96, 96));
        assert_eq!(streaming_in_flight_limits(20, true, 0), (256, 256));
    }

    #[test]
    fn cpu_mesh_cache_bytes_reports_real_streamer_mesh_lru_bytes() {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );
        let mut events = Vec::new();
        let origin = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(origin, 2);
        streamer.wait_until_idle(&mut events);

        let mut sync = WorldSyncState::new(false);
        sync.last_stats = streamer.stats();
        assert_eq!(
            sync.cpu_mesh_cache_bytes(),
            sync.last_stats.mesh_cache_bytes
        );

        // 向 +X 移动使部分边缘网格离开当前 Render Cut 并落入 CPU MeshLruCache，验证直接上报真实字节数。
        events.clear();
        streamer.update_focus(ChunkCoord::new(4, 0, 0), 2);
        streamer.wait_until_idle(&mut events);
        sync.last_stats = streamer.stats();
        assert!(sync.last_stats.mesh_cache_bytes > 0);
        assert_eq!(
            sync.cpu_mesh_cache_bytes(),
            sync.last_stats.mesh_cache_bytes
        );
    }

    #[test]
    fn mesh_inventory_skips_traversal_when_no_consumer_and_collects_on_demand() {
        use bevy::render::MainWorld;

        let mut main_world = World::new();
        main_world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let packed = sample_packed();
        let expected_gpu_bytes = packed.stats.gpu_bytes;
        sync.insert_pending_install(
            coord,
            PendingInstallItem::Fresh {
                packed: Box::new(packed),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut main_world, &mut sync, &mat);
        assert_eq!(sync.resident_gpu_bytes(), expected_gpu_bytes);

        // 再安装一块进入待替换批次暂留与一块泊入 gpu_lru：resident_gpu_bytes 必须严格覆盖全部驻留网格。
        let sup_coord = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        let sup_packed = sample_packed();
        let sup_bytes = sup_packed.stats.gpu_bytes;
        sync.insert_pending_install(
            sup_coord,
            PendingInstallItem::Fresh {
                packed: Box::new(sup_packed),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut main_world, &mut sync, &mat);
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
            unload: vec![sup_coord],
        }));
        assert_eq!(sync.superseded_count(), 1);

        let lru_coord = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
        let lru_arc = sample_geometry();
        let mut scratch = MeshPackScratch::default();
        let lru_packed = pack_terrain_mesh(&lru_arc, &mut scratch).unwrap();
        let lru_bytes = lru_packed.stats.gpu_bytes;
        sync.insert_in_flight_pack(lru_coord, 99);
        sync.apply_pack_done(PackDone {
            coord: lru_coord,
            ticket: 99,
            packed: Some(lru_packed),
            source_geom: Arc::downgrade(&lru_arc),
        });
        step_ecs(&mut main_world, &mut sync, &mat);
        sync.apply_world_event(WorldEvent::MeshUnloaded(lru_coord));
        step_ecs(&mut main_world, &mut sync, &mat);
        assert_eq!(sync.gpu_lru.entries.len(), 1);
        assert_eq!(
            sync.resident_gpu_bytes(),
            expected_gpu_bytes + sup_bytes + lru_bytes
        );

        let telemetry = Arc::new(RenderTelemetry::default());
        let mut mw = MainWorld::default();
        *mw = main_world;
        let mut render_world = World::new();
        render_world.insert_resource(mw);
        render_world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
        render_world.init_resource::<ExtractedTerrainMeshes>();
        render_world.insert_resource(RenderAssets::<RenderMesh>::default());

        let mut extract_sched = Schedule::new(ExtractSchedule);
        extract_sched.add_systems(extract_terrain_meshes);
        let mut render_sched = Render::base_schedule();
        render_sched.add_systems(collect_render_metrics);

        // 1. 无活跃消费者（HUD 隐藏 + 非基准 + 非录制）：连续多帧执行零次全量地形网格盘点遍历，且 fresh 为 false。
        for _ in 0..5 {
            extract_sched.run(&mut render_world);
            render_sched.run(&mut render_world);
            let extracted = render_world.resource::<ExtractedTerrainMeshes>();
            assert!(!extracted.collect_inventory);
            assert!(extracted.meshes.is_empty());
            assert!(!telemetry.gpu_geom_bytes_is_fresh());
        }
        assert_eq!(telemetry.mesh_inventory_passes(), 0);

        // 2. HUD 打开时：按需执行地形网格提取并置位 gpu_geom_bytes_fresh=true。
        telemetry.set_hud_inventory_active(true);
        extract_sched.run(&mut render_world);
        render_sched.run(&mut render_world);
        {
            let extracted = render_world.resource::<ExtractedTerrainMeshes>();
            assert!(extracted.collect_inventory);
            assert_eq!(extracted.meshes.len(), 3);
        }
        assert_eq!(telemetry.mesh_inventory_passes(), 1);
        assert!(telemetry.gpu_geom_bytes_is_fresh());

        // 3. HUD 再次隐藏：立即使 gpu_geom_bytes_fresh=false，开启基准继续盘点，基准结束后停止盘点并清 fresh。
        telemetry.set_hud_inventory_active(false);
        assert!(!telemetry.gpu_geom_bytes_is_fresh());
        telemetry.set_bench_inventory_active(true);
        extract_sched.run(&mut render_world);
        render_sched.run(&mut render_world);
        assert_eq!(telemetry.mesh_inventory_passes(), 2);
        assert!(telemetry.gpu_geom_bytes_is_fresh());

        telemetry.set_bench_inventory_active(false);
        assert!(!telemetry.gpu_geom_bytes_is_fresh());
        extract_sched.run(&mut render_world);
        render_sched.run(&mut render_world);
        assert_eq!(telemetry.mesh_inventory_passes(), 2);
        assert!(!telemetry.gpu_geom_bytes_is_fresh());
        assert!(
            render_world
                .resource::<ExtractedTerrainMeshes>()
                .meshes
                .is_empty()
        );
    }

    #[test]
    fn resident_gpu_bytes_conserves_across_restored_and_pending_despawn_backlog() {
        use crate::mesh_pack::mesh_gpu_bytes;

        let live_ecs_bytes = |world: &mut World| -> usize {
            let mut q = world.query_filtered::<&Mesh3d, With<TerrainChunk>>();
            let mesh_ids: Vec<_> = q.iter(world).map(|m| m.0.id()).collect();
            let meshes = world.resource::<Assets<Mesh>>();
            mesh_ids
                .into_iter()
                .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
                .sum()
        };

        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut scratch = MeshPackScratch::default();

        // 1. 安装 4 个带 Arc 的区块并卸载入 gpu_lru，再同时命中返回使其跨帧滞留于 pending_install(Restored)。
        let arcs: Vec<_> = (0..4).map(|_| sample_geometry()).collect();
        for (i, arc) in arcs.iter().enumerate() {
            let coord = LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0));
            let packed = pack_terrain_mesh(arc, &mut scratch).unwrap();
            sync.insert_in_flight_pack(coord, (i + 1) as u64);
            sync.apply_pack_done(PackDone {
                coord,
                ticket: (i + 1) as u64,
                packed: Some(packed),
                source_geom: Arc::downgrade(arc),
            });
        }
        // 单帧预算 3 个：先分 2 帧安装全部 4 个。
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
        assert_eq!(sync.installed.len(), 4);

        for i in 0..4 {
            sync.apply_world_event(WorldEvent::MeshUnloaded(LodCoord::new(
                1,
                ChunkCoord::new(i, 0, 0),
            )));
        }
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.gpu_lru.entries.len(), 4);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));

        for (i, arc) in arcs.iter().enumerate() {
            sync.apply_world_event(WorldEvent::MeshReady {
                coord: LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0)),
                geometry: Arc::clone(arc),
            });
        }
        assert_eq!(sync.pending_install.len(), 4);
        // 预算 3 个 -> 第 1 帧恢复 3 个，剩 1 个 Restored 跨帧滞留于 pending_install。
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.pending_install.len(), 1);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.pending_install.is_empty());
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));

        // 2. 安装 15 个无弱引用快并全部卸载，制造 >12 个 pending_despawn 跨帧积压。
        for i in 0..15 {
            let coord = LodCoord::l0(ChunkCoord::new(i, 0, 1));
            sync.insert_pending_install(
                coord,
                PendingInstallItem::Fresh {
                    packed: Box::new(sample_packed()),
                    source_geom: Weak::new(),
                },
            );
        }
        for _ in 0..5 {
            step_ecs(&mut world, &mut sync, &mat);
            assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
        }
        assert!(sync.pending_install.is_empty());

        for i in 0..15 {
            sync.apply_world_event(WorldEvent::MeshUnloaded(LodCoord::l0(ChunkCoord::new(
                i, 0, 1,
            ))));
        }
        assert_eq!(sync.pending_despawn_count(), 15);
        // 第 1 帧受 INTERACTIVE_DESPAWN_CAP=12 限制保留 >=3 个跨帧积压实体，守恒值必须仍与存活实体精确相等。
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.pending_despawn_count() >= 3);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));

        // 排空剩余 pending_despawn 后继续精确相等。
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.pending_despawn_count(), 0);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
    }

    #[test]
    fn clear_all_removes_only_tracked_terrain_meshes_and_preserves_unrelated_meshes() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut scratch = MeshPackScratch::default();

        // 非地形 Mesh 资产与非地形实体（模拟 Gizmo / 预览网格）。
        let non_terrain_handle = world
            .resource_mut::<Assets<Mesh>>()
            .add(Mesh::from(Cuboid::default()));
        let non_terrain_entity = world
            .spawn((Transform::default(), Mesh3d(non_terrain_handle.clone())))
            .id();

        let mut terrain_handles = Vec::new();

        // 1. installed
        let c_inst = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        sync.insert_pending_install(
            c_inst,
            PendingInstallItem::Fresh {
                packed: Box::new(sample_packed()),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut world, &mut sync, &mat);
        terrain_handles.push(sync.installed[&c_inst].mesh.clone());

        // 2. 待替换批次暂留
        let c_sup = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        sync.insert_pending_install(
            c_sup,
            PendingInstallItem::Fresh {
                packed: Box::new(sample_packed()),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut world, &mut sync, &mat);
        terrain_handles.push(sync.installed[&c_sup].mesh.clone());
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
            unload: vec![c_sup],
        }));
        assert!(sync.is_pending_swap_unload(c_sup));

        // 3. gpu_lru
        let c_lru = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
        let arc_lru = sample_geometry();
        let packed_lru = pack_terrain_mesh(&arc_lru, &mut scratch).unwrap();
        sync.insert_in_flight_pack(c_lru, 10);
        sync.apply_pack_done(PackDone {
            coord: c_lru,
            ticket: 10,
            packed: Some(packed_lru),
            source_geom: Arc::downgrade(&arc_lru),
        });
        step_ecs(&mut world, &mut sync, &mat);
        terrain_handles.push(sync.installed[&c_lru].mesh.clone());
        sync.apply_world_event(WorldEvent::MeshUnloaded(c_lru));
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.gpu_lru.entries.len(), 1);

        // 4. pending_install (Restored)
        let c_restored = LodCoord::new(1, ChunkCoord::new(2, 0, 0));
        let arc_restored = sample_geometry();
        let packed_restored = pack_terrain_mesh(&arc_restored, &mut scratch).unwrap();
        sync.insert_in_flight_pack(c_restored, 11);
        sync.apply_pack_done(PackDone {
            coord: c_restored,
            ticket: 11,
            packed: Some(packed_restored),
            source_geom: Arc::downgrade(&arc_restored),
        });
        step_ecs(&mut world, &mut sync, &mat);
        terrain_handles.push(sync.installed[&c_restored].mesh.clone());
        sync.apply_world_event(WorldEvent::MeshUnloaded(c_restored));
        step_ecs(&mut world, &mut sync, &mat);
        sync.apply_world_event(WorldEvent::MeshReady {
            coord: c_restored,
            geometry: Arc::clone(&arc_restored),
        });
        assert!(matches!(
            sync.pending_install.get(&c_restored),
            Some(PendingInstallItem::Restored(_))
        ));

        // 5. pending_despawn
        let c_despawn = LodCoord::l0(ChunkCoord::new(0, 0, 2));
        sync.insert_pending_install(
            c_despawn,
            PendingInstallItem::Fresh {
                packed: Box::new(sample_packed()),
                source_geom: Weak::new(),
            },
        );
        step_ecs(&mut world, &mut sync, &mat);
        terrain_handles.push(sync.installed[&c_despawn].mesh.clone());
        sync.apply_world_event(WorldEvent::MeshUnloaded(c_despawn));
        assert_eq!(sync.pending_despawn.len(), 1);
        assert!(sync.resident_gpu_bytes() > 0);

        {
            type ClearParams<'w, 's> = (
                Commands<'w, 's>,
                ResMut<'w, Assets<Mesh>>,
                Query<'w, 's, Entity, With<TerrainChunk>>,
            );
            let mut state: SystemState<ClearParams> = SystemState::new(&mut world);
            let (mut commands, mut meshes, terrain_q) = state.get_mut(&mut world).unwrap();
            sync.clear_all(&mut commands, &mut meshes, &terrain_q);
            state.apply(&mut world);
        }

        let meshes = world.resource::<Assets<Mesh>>();
        for h in &terrain_handles {
            assert!(meshes.get(h).is_none(), "地形网格资产必须全部释放");
        }
        assert!(
            meshes.get(&non_terrain_handle).is_some(),
            "非地形网格资产在 clear_all 后必须完整保留"
        );
        assert_eq!(meshes.len(), 1);
        assert!(world.get_entity(non_terrain_entity).is_ok());
        assert_eq!(
            world
                .query_filtered::<Entity, With<TerrainChunk>>()
                .iter(&world)
                .count(),
            0
        );
        assert_eq!(sync.resident_gpu_bytes(), 0);
        assert!(sync.installed.is_empty());
        assert!(sync.pending_swaps.is_empty());
        assert!(sync.coord_to_swap.is_empty());
        assert_eq!(sync.superseded_count(), 0);
        assert!(sync.gpu_lru.entries.is_empty());
        assert!(sync.pending_install.is_empty());
        assert!(sync.pending_despawn.is_empty());
    }

    #[test]
    fn cross_neighbor_transition_spec_swap_commits_atomically_same_frame() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        // 1. 初始安装两个相邻 L1 粗块：anc (0,0,0) 与跨邻块 nb (1,0,0)。
        let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        for (idx, coord) in [anc, nb].into_iter().enumerate() {
            let ticket = (idx + 1) as u64;
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed: Some(sample_packed()),
                source_geom: Weak::new(),
            });
        }
        step_ecs(&mut world, &mut sync, &mat);
        let orig_anc_entity = sync.installed[&anc].entity;
        let orig_nb_entity = sync.installed[&nb].entity;

        // 2. 权威流式器发出单一原子换挡批次：细化 anc -> c0，并同步更新跨邻块 nb 的过渡面网格。
        let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry()), (nb, sample_geometry())],
            unload: vec![anc],
        }));

        // 仅 nb 先打包完成，c0 仍在 pending_pack：跨邻块 nb 不得提前热替，anc 不得提前销毁（零单边缝）。
        sync.remove_pending_pack(nb);
        sync.insert_in_flight_pack(nb, 10);
        sync.apply_pack_done(PackDone {
            coord: nb,
            ticket: 10,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(
            sync.installed[&nb].entity, orig_nb_entity,
            "跨邻块过渡面网格必须与被细化子块同帧原子提交，不得抢跑制造 1 帧边界缝"
        );
        assert!(sync.installed.contains_key(&anc));
        assert!(!sync.installed.contains_key(&c0));

        // c0 打包完成：同帧一次性提交 c0 + 新 nb 并退役 anc。
        sync.remove_pending_pack(c0);
        sync.insert_in_flight_pack(c0, 11);
        sync.apply_pack_done(PackDone {
            coord: c0,
            ticket: 11,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert!(world.get_entity(orig_anc_entity).is_err());
        assert!(sync.installed.contains_key(&c0));
        assert_ne!(sync.installed[&nb].entity, orig_nb_entity);
        assert_eq!(sync.superseded_count(), 0);
        assert!(sync.pending_swaps.is_empty());
    }

    #[test]
    fn chained_and_reversed_swap_batches_compose_cleanly_without_overlap_or_leak() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        // 安装初始 L2 祖块 A（保留强引用以验证快速折返零重打包）。
        let a = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
        let a_geom = sample_geometry();
        let mut scratch = MeshPackScratch::default();
        let a_packed = pack_terrain_mesh(&a_geom, &mut scratch).unwrap();
        sync.insert_in_flight_pack(a, 1);
        sync.apply_pack_done(PackDone {
            coord: a,
            ticket: 1,
            packed: Some(a_packed),
            source_geom: Arc::downgrade(&a_geom),
        });
        step_ecs(&mut world, &mut sync, &mat);
        let orig_a_entity = sync.installed[&a].entity;

        // 1. 快速折返：A -> {B0, B1} 尚未打包完成时，立即逆转 {B0, B1} -> A（同一 Arc）。
        let b0 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        let b1 = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(b0, sample_geometry()), (b1, sample_geometry())],
            unload: vec![a],
        }));
        assert_eq!(sync.superseded_count(), 1);
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(a, Arc::clone(&a_geom))],
            unload: vec![b0, b1],
        }));
        assert!(
            sync.pending_swaps.is_empty() && sync.pending_pack.is_empty(),
            "快速折返同一 Arc 必须直接抵消换挡批次且零重打包"
        );
        assert_eq!(sync.installed[&a].entity, orig_a_entity);
        assert_eq!(sync.superseded_count(), 0);

        // 2. 级联细化：A -> {B0, B1} 尚未打包完成时，B0 继续细化为 {C0, C1} -> 合并为净原子替换 A -> {B1, C0, C1}。
        let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(b0, sample_geometry()), (b1, sample_geometry())],
            unload: vec![a],
        }));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry()), (c1, sample_geometry())],
            unload: vec![b0],
        }));
        assert!(!sync.pending_pack.contains_key(&b0));
        assert_eq!(sync.pending_swaps.len(), 1);
        assert_eq!(sync.superseded_count(), 1);

        for (idx, coord) in [b1, c0, c1].into_iter().enumerate() {
            let ticket = (idx + 20) as u64;
            sync.remove_pending_pack(coord);
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed: Some(sample_packed()),
                source_geom: Weak::new(),
            });
        }
        step_ecs(&mut world, &mut sync, &mat);
        assert!(!sync.installed.contains_key(&a));
        assert!(!sync.installed.contains_key(&b0));
        assert!(sync.installed.contains_key(&b1));
        assert!(sync.installed.contains_key(&c0));
        assert!(sync.installed.contains_key(&c1));
        assert!(sync.pending_swaps.is_empty());
        assert_eq!(sync.superseded_count(), 0);
    }

    #[test]
    fn independent_child_mesh_ready_and_edit_inherit_pending_ancestor_unload_swap() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );

        // 1. 安装 L1 父块 P。
        let parent = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        sync.insert_in_flight_pack(parent, 1);
        sync.apply_pack_done(PackDone {
            coord: parent,
            ticket: 1,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.installed.contains_key(&parent));

        // 2. 局部细化：仅 C0 替换 P（P 留在待退役批次，等待 C0 打包）。
        let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
        let c2 = LodCoord::l0(ChunkCoord::new(0, 0, 1));
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(c0, sample_geometry())],
            unload: vec![parent],
        }));

        // 3. 视野扩展后世界层对已退役 P 下的另一子块 C1 发独立 MeshReady：
        //    必须自动并入 P 的未提交换挡批次，即使 C1 先打包完也不得与 P 同屏重叠。
        sync.apply_world_event(WorldEvent::MeshReady {
            coord: c1,
            geometry: sample_geometry(),
        });
        sync.remove_pending_pack(c1);
        sync.insert_in_flight_pack(c1, 2);
        sync.apply_pack_done(PackDone {
            coord: c1,
            ticket: 2,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert!(
            sync.installed.contains_key(&parent) && !sync.installed.contains_key(&c1),
            "C1 必须等待所属父块 P 换挡批次一起提交，不得与 P 同屏重叠"
        );

        // 4. 在 P 仍未退役时，另一子块 C2 经即时编辑直达 apply_edit_meshes_immediately：
        //    不得被 has_installed_ancestor 吞掉，而应并入 P 的换挡批次，随 C0 就绪后同帧原子上屏。
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &[(c2, sample_geometry())],
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }
        assert!(
            sync.installed.contains_key(&parent) && !sync.installed.contains_key(&c2),
            "C0 未打包前 C2 必须挂在 P 的换挡批次内等待，不得提前安装也不得被静默丢弃"
        );

        // 5. C0 完成打包：单帧原子安装 C0/C1/C2 并退役 P（零重叠、零永久缺失）。
        sync.remove_pending_pack(c0);
        sync.insert_in_flight_pack(c0, 3);
        sync.apply_pack_done(PackDone {
            coord: c0,
            ticket: 3,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert!(!sync.installed.contains_key(&parent));
        assert!(sync.installed.contains_key(&c0));
        assert!(sync.installed.contains_key(&c1));
        assert!(sync.installed.contains_key(&c2));
        assert!(sync.pending_swaps.is_empty());
        assert_eq!(sync.superseded_count(), 0);
    }

    #[test]
    fn empty_swap_install_slot_counts_as_queued_in_probe_and_demand_snapshot() {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        sync.insert_in_flight_pack(c0, 1);
        sync.apply_pack_done(PackDone {
            coord: c0,
            ticket: 1,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
        step_ecs(&mut world, &mut sync, &mat);

        // 粗化批次：anc 为空几何（SwapInstallSlot::Empty），但同批邻块 nb 仍在等待打包，故 c0 暂留屏幕。
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![
                (anc, Arc::new(SurfaceGeometry::default())),
                (nb, sample_geometry()),
            ],
            unload: vec![c0],
        }));

        assert_eq!(
            sync.probe_spatial_point([8.0, 8.0, 8.0], None),
            SpatialProbeStatus::ValidParentFallback,
            "空几何粗化槽等待同批邻块打包期间，旧细块合法在屏，必须分类为 ValidParentFallback"
        );
        let snap = sync.spatial_demand_snapshot(None);
        assert_eq!(
            snap.undelivered_target_chunks, 2,
            "pending_pack(nb) + SwapInstallSlot::Empty(anc) 必须均计入未交付排队数"
        );
    }

    #[test]
    fn interleaved_refinement_and_single_channel_edits_have_no_overlap_holes_or_byte_drift() {
        use crate::mesh_pack::mesh_gpu_bytes;

        let live_ecs_bytes = |world: &mut World| -> usize {
            let mut q = world.query_filtered::<&Mesh3d, With<TerrainChunk>>();
            let mesh_ids: Vec<_> = q.iter(world).map(|m| m.0.id()).collect();
            let meshes = world.resource::<Assets<Mesh>>();
            mesh_ids
                .into_iter()
                .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
                .sum()
        };

        let assert_no_overlap_and_conserved = |world: &mut World, sync: &WorldSyncState| {
            let live_coords: Vec<LodCoord> = sync.installed.keys().copied().collect();
            for &node in &live_coords {
                let mut cur = node;
                while cur.level < MAX_LOD_LEVEL {
                    cur = cur.parent();
                    assert!(
                        !live_coords.contains(&cur),
                        "细化/编辑交错期间不得出现父子重叠: child={node:?}, parent={cur:?}"
                    );
                }
            }
            assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(world));
        };

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 1,
            },
        )
        .with_content(Arc::clone(&content));

        // 1. 先在粗视距下稳态安装 L1 地形（确认 anc 作为 L1 已安装）。
        let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        let coarse_view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 45.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 2,
        };
        streamer.update_view(coarse_view);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);
        for ev in events.drain(..) {
            sync.apply_world_event(ev);
        }
        let mut ticket = 1_u64;
        while let Some((&coord, _)) = sync.pending_pack.iter().next() {
            let geom = sync.remove_pending_pack(coord).unwrap();
            let packed = pack_with_tls(&geom);
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed,
                source_geom: Arc::downgrade(&geom),
            });
            ticket += 1;
        }
        while !sync.pending_install.is_empty() {
            step_ecs(&mut world, &mut sync, &mat);
            assert_no_overlap_and_conserved(&mut world, &sync);
        }
        assert!(
            sync.installed.contains_key(&anc),
            "粗视距下应先安装 L1 节点"
        );
        let coarse_l0_count = sync.installed_by_level[0];

        // 2. 切入近距触发连续 L1 -> L0 细化，并在打包交错途中对已交付 L0 块执行即时本地编辑。
        let fine_view = LodViewParams {
            camera_pos: [40.0, 16.0, 8.0],
            viewport_height_px: 180.0,
            ..coarse_view
        };
        streamer.update_view(fine_view);
        let edited_lod = LodCoord::l0(ChunkCoord::new(0, 0, 0));
        let mut edited_arc: Option<Arc<SurfaceGeometry>> = None;
        let settle_deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < settle_deadline {
            events.clear();
            streamer.poll_with_budget(&mut events, None);
            for ev in events.drain(..) {
                sync.apply_world_event(ev);
            }

            // 每次仅打包少量队列，刻意拉长多帧细化换挡窗口并插入即时编辑。
            let batch: Vec<LodCoord> = sync.pending_pack.keys().copied().take(2).collect();
            for coord in batch {
                if let Some(geom) = sync.remove_pending_pack(coord) {
                    let packed = pack_with_tls(&geom);
                    sync.insert_in_flight_pack(coord, ticket);
                    sync.apply_pack_done(PackDone {
                        coord,
                        ticket,
                        packed,
                        source_geom: Arc::downgrade(&geom),
                    });
                    ticket += 1;
                }
            }

            if edited_arc.is_none()
                && sync.installed.contains_key(&edited_lod)
                && streamer.chunk(edited_lod.coord).is_some()
            {
                let outcome = streamer.edit_block([4, 16, 4], brick);
                assert_eq!(outcome.modified_voxels, 1);
                edited_arc = outcome
                    .updated_meshes
                    .iter()
                    .find(|(c, _)| *c == edited_lod)
                    .map(|(_, g)| Arc::clone(g));
                assert!(edited_arc.is_some(), "编辑区块必须出现在 updated_meshes 中");

                // 先断言 poll() 不重复发射已由 updated_meshes 返回的 MeshReady，再消费单通道更新。
                let mut poll_check = Vec::new();
                streamer.poll(&mut poll_check);
                assert!(
                    !poll_check.iter().any(|ev| matches!(
                        ev,
                        WorldEvent::MeshReady { coord, .. }
                            if outcome.updated_meshes.iter().any(|(c, _)| c == coord)
                    )),
                    "单通道交付后 poll() 不得重复发射 MeshReady"
                );
                for ev in poll_check {
                    sync.apply_world_event(ev);
                }

                let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                    SystemState::new(&mut world);
                let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
                sync.apply_edit_meshes_immediately(
                    &mut streamer,
                    &outcome.updated_meshes,
                    &mut commands,
                    &mut meshes,
                    &mat,
                    ChunkCoord::default(),
                );
                state.apply(&mut world);
                assert_no_overlap_and_conserved(&mut world, &sync);
            }

            step_ecs(&mut world, &mut sync, &mat);
            assert_no_overlap_and_conserved(&mut world, &sync);

            sync.streamer_idle = streamer.is_idle();
            if sync.is_settled() {
                break;
            }
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        let _edited_arc = edited_arc.expect("细化过程中应完成一次即时编辑");
        assert!(sync.is_settled(), "连续细化与编辑交错后必须完全收敛");
        assert_eq!(sync.superseded_count(), 0);
        assert!(!sync.installed.contains_key(&anc), "粗祖先细化后必须退役");
        assert!(sync.installed_by_level[0] > coarse_l0_count);
        assert_eq!(
            sync.installed_by_level[0],
            streamer.collider().len(),
            "收敛后已安装 L0 网格数必须与非空 L0 碰撞体严格一致（零遗漏、零空洞）"
        );
        for &coord in streamer.chunks().keys() {
            if streamer.collider().contains(coord) {
                assert!(
                    sync.installed.contains_key(&LodCoord::l0(coord)),
                    "非空期望 L0 块 {coord:?} 不得遗漏空洞"
                );
            }
        }
        let installed_edited = sync.installed[&edited_lod]
            .source_geom
            .upgrade()
            .expect("编辑块源几何应保持一致");
        let collider_edited = streamer
            .collider()
            .get(edited_lod.coord)
            .expect("编辑块应存在于共享碰撞体中")
            .geometry();
        assert!(
            Arc::ptr_eq(&installed_edited, collider_edited),
            "收敛后客户端与服务端共享几何必须严格一致（无陈旧网格覆写）"
        );
        let edited_lp = voxel::LocalPos::from_world_voxel(4, 16, 4);
        assert_eq!(
            streamer
                .chunk(edited_lod.coord)
                .unwrap()
                .get(edited_lp.index())
                .block,
            brick
        );
    }

    fn assert_ecs_visible_no_overlap_and_bytes_conserved(world: &mut World, sync: &WorldSyncState) {
        use crate::mesh_pack::mesh_gpu_bytes;

        let mut entity_coords: HashMap<Entity, LodCoord> = HashMap::new();
        for (&coord, chunk) in &sync.installed {
            entity_coords.insert(chunk.entity, coord);
        }
        for (&coord, entry) in &sync.gpu_lru.entries {
            entity_coords.insert(entry.chunk.entity, coord);
        }
        for old in &sync.pending_despawn {
            entity_coords.insert(old.entity, old.coord);
        }

        let mut q =
            world.query_filtered::<(Entity, Option<&Visibility>, &Mesh3d), With<TerrainChunk>>();
        let mut visible_coords = Vec::new();
        let mut live_mesh_ids = Vec::new();
        for (entity, vis, mesh3d) in q.iter(world) {
            live_mesh_ids.push(mesh3d.0.id());
            if !matches!(vis, Some(Visibility::Hidden)) {
                let coord = *entity_coords
                    .get(&entity)
                    .expect("可见 TerrainChunk 必须可追溯到 WorldSyncState 协调节点");
                visible_coords.push(coord);
            }
        }
        for (i, &a) in visible_coords.iter().enumerate() {
            for &b in &visible_coords[i + 1..] {
                assert!(
                    !lod_overlaps(a, b),
                    "ECS 同帧可见实体出现重叠: a={a:?}, b={b:?}"
                );
            }
        }

        let meshes = world.resource::<Assets<Mesh>>();
        let live_bytes: usize = live_mesh_ids
            .into_iter()
            .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
            .sum();
        assert_eq!(sync.resident_gpu_bytes(), live_bytes);
    }

    #[test]
    fn staged_edit_before_siblings_ready_defers_delivery_without_overlap_while_parent_pending_install()
     {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 1,
            },
        )
        .with_content(Arc::clone(&content));

        let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        let coarse_view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 45.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 2,
        };
        streamer.update_view(coarse_view);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);
        for ev in events.drain(..) {
            sync.apply_world_event(ev);
        }
        let mut ticket = 1_u64;
        while let Some((&coord, _)) = sync.pending_pack.iter().next() {
            let geom = sync.remove_pending_pack(coord).unwrap();
            let packed = pack_with_tls(&geom);
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed,
                source_geom: Arc::downgrade(&geom),
            });
            ticket += 1;
        }
        // 故意先让父块 anc 滞留在客户端 pending_install（尚未安装到 ECS）。
        assert!(sync.pending_install.contains_key(&anc));

        let fine_view = LodViewParams {
            camera_pos: [40.0, 16.0, 8.0],
            viewport_height_px: 180.0,
            ..coarse_view
        };
        streamer.set_in_flight_limits(1, 0);
        streamer.update_view(fine_view);

        // 在兄弟尚未齐备时编辑子块：updated_meshes 不得提前返回暂存子块，也不得抢装造成重叠。
        let target_lod = LodCoord::l0(ChunkCoord::new(2, 0, 0));
        let outcome = streamer.edit_block([2 * 32 + 4, 16, 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome.updated_meshes.is_empty(),
            "兄弟未齐时暂存子块绝不能通过 updated_meshes 提前交付"
        );
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &outcome.updated_meshes,
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }
        assert!(!sync.installed.contains_key(&target_lod));
        step_ecs(&mut world, &mut sync, &mat);
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);

        // 放开流式上限补齐剩余兄弟：target_lod 只通过 poll() 唯一交付一次且全程逐帧零重叠。
        streamer.set_in_flight_limits(16, 16);
        let mut target_mesh_ready_count = 0_usize;
        let settle_deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < settle_deadline {
            events.clear();
            streamer.poll_with_budget(&mut events, None);
            for ev in events.drain(..) {
                match &ev {
                    WorldEvent::MeshReady { coord, .. } if *coord == target_lod => {
                        target_mesh_ready_count += 1;
                    }
                    WorldEvent::MeshSwap(batch)
                        if batch.install.iter().any(|(coord, _)| *coord == target_lod) =>
                    {
                        target_mesh_ready_count += 1;
                    }
                    _ => {}
                }
                sync.apply_world_event(ev);
            }
            while let Some((&coord, _)) = sync.pending_pack.iter().next() {
                let geom = sync.remove_pending_pack(coord).unwrap();
                let packed = pack_with_tls(&geom);
                sync.insert_in_flight_pack(coord, ticket);
                sync.apply_pack_done(PackDone {
                    coord,
                    ticket,
                    packed,
                    source_geom: Arc::downgrade(&geom),
                });
                ticket += 1;
            }
            step_ecs(&mut world, &mut sync, &mat);
            assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
            sync.streamer_idle = streamer.is_idle();
            if sync.is_settled() {
                break;
            }
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(sync.is_settled());
        assert_eq!(
            target_mesh_ready_count, 1,
            "暂存子块释放后必须仅交付唯一一次 MeshReady"
        );
        assert!(!sync.installed.contains_key(&anc));
        assert!(sync.installed.contains_key(&target_lod));
    }

    #[test]
    fn edit_completing_refinement_with_seven_empty_siblings_hides_or_despawns_parent_same_frame() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let target_c0 = ChunkCoord::new(2, 2, 0);
        let target_lod = LodCoord::l0(target_c0);
        let anc = LodCoord::new(1, ChunkCoord::new(1, 1, 0));

        let cases = [(true, false), (false, false), (true, true), (false, true)];
        for (round, (keep_parent_arc, carve_to_empty)) in cases.into_iter().enumerate() {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = TempDirGuard(std::env::temp_dir().join(format!(
                "verdantor_seven_empty_siblings_{}_{}_{nanos}",
                std::process::id(),
                round
            )));
            std::fs::create_dir_all(&dir.0).unwrap();

            // 设定 y=30m 平坦地表（base_height=60 体素），使 (1,1,-1) (y=16..32m) 属于真实地表 L0 需求块，
            // 且 anc=L1(1,1,0) (y=32..64m) 的 L1 构网 Halo 触及地表带（挖空后仍保持裂分为 L0 切面，不依赖相机强制 L0 球），
            // 同时其 8 个 L0 子块自身 Halo 均严格高于 y=30m，因此 7 个兄弟为空、target_c0 挖空后亦严格为空几何。
            let generator = TerrainGenerator::new(TerrainConfig {
                base_height: 60,
                relief: 0.0,
                caves: false,
                ..TerrainConfig::default()
            });
            let storage = Arc::new(
                WorldStorage::create_new(
                    &dir.0,
                    world::WorldMeta::with_seed(generator.config().seed),
                )
                .unwrap(),
            );
            let mut seed_chunk = generator.generate_chunk(target_c0);
            let lp = voxel::LocalPos::from_world_voxel(2 * 32 + 4, 2 * 32 + 4, 4);
            let mut editor = seed_chunk.edit();
            editor.set_block(lp.index(), brick);
            seed_chunk = editor.finish();
            storage.mark_dirty(target_c0, Arc::new(seed_chunk));
            storage.flush().unwrap();

            let mut world = World::new();
            world.insert_resource(Assets::<Mesh>::default());
            let mat = SharedTerrainMaterial(Handle::default());
            let mut sync = WorldSyncState::new(false);
            let mut streamer = WorldStreamer::with_storage(
                generator,
                StreamerConfig {
                    max_in_flight_gen: 16,
                    max_in_flight_mesh: 16,
                    unload_hysteresis: 0,
                    max_lod: 1,
                },
                Arc::clone(&storage),
            )
            .with_content(Arc::clone(&content));

            // 1. 直接在粗视距加载：anc 作为非空 L1 交付并安装到客户端，且不提前生成任何 L0 块。
            let coarse_view = LodViewParams {
                camera_pos: [8.0, 40.0, 8.0],
                camera_forward: [0.0, 0.0, -1.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 1.0,
                max_lod: 1,
                quality: LodQuality::Low,
                root_radius: 2,
            };
            streamer.update_view(coarse_view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);
            let mut anc_arc = None;
            for e in ev.drain(..) {
                if let WorldEvent::MeshReady {
                    coord,
                    ref geometry,
                } = e
                    && coord == anc
                {
                    anc_arc = Some(Arc::clone(geometry));
                }
                sync.apply_world_event(e);
            }
            let anc_arc = anc_arc.expect("粗视距下应交付非空 L1 父块");
            assert!(!anc_arc.is_empty());
            let mut ticket = 1_u64;
            while let Some((&coord, _)) = sync.pending_pack.iter().next() {
                let geom = sync.remove_pending_pack(coord).unwrap();
                let packed = pack_with_tls(&geom);
                sync.insert_in_flight_pack(coord, ticket);
                sync.apply_pack_done(PackDone {
                    coord,
                    ticket,
                    packed,
                    source_geom: if coord == anc && !keep_parent_arc {
                        Weak::new()
                    } else {
                        Arc::downgrade(&geom)
                    },
                });
                ticket += 1;
            }
            while !sync.pending_install.is_empty() {
                step_ecs(&mut world, &mut sync, &mat);
            }
            if !keep_parent_arc {
                drop(anc_arc);
            }
            assert!(sync.installed.contains_key(&anc));
            let anc_entity = sync.installed[&anc].entity;

            // 2. 切入细化视图并让 7 个空兄弟及其 26 邻域（dist_sq <= 9）先就绪短路进 staged_meshes，
            //    而 target_c0=(2,2,0) 因邻块 (1,1,-1) (dist_sq = 12) 尚未生成而停留在 needs_mesh。
            //    焦点保持在 (3,3,1) 且使相邻 L1(0,1,0)/L1(1,1,-1) 位于相机近域半径内，确保挖空折叠后不触发邻块回粗挡住 anc 细化。
            let fine_view = LodViewParams {
                camera_pos: [48.0, 56.0, 16.0],
                viewport_height_px: 1440.0,
                root_radius: 3,
                ..coarse_view
            };
            streamer.set_in_flight_limits(1, 64);
            streamer.update_view(fine_view);
            let seven_siblings_meshed_ready = |s: &WorldStreamer| {
                anc.children()
                    .into_iter()
                    .filter(|&c| c != target_lod)
                    .all(|c| {
                        for dz in -1_i64..=1 {
                            for dy in -1_i64..=1 {
                                for dx in -1_i64..=1 {
                                    let nb = ChunkCoord::new(
                                        c.coord.x + dx,
                                        c.coord.y + dy,
                                        c.coord.z + dz,
                                    );
                                    if s.is_desired_l0(nb) && s.chunk(nb).is_none() {
                                        return false;
                                    }
                                }
                            }
                        }
                        true
                    })
            };
            let deadline = Instant::now() + Duration::from_secs(5);
            while !seven_siblings_meshed_ready(&streamer) || streamer.stats().in_flight_mesh > 0 {
                assert!(Instant::now() < deadline, "7 个空兄弟构网就绪轮询超时");
                ev.clear();
                streamer.poll_with_budget(&mut ev, None);
                for e in ev.drain(..) {
                    sync.apply_world_event(e);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(streamer.chunk(ChunkCoord::new(1, 1, -1)).is_none());
            assert!(streamer.chunk(target_c0).is_some());
            // 模拟本帧 ClientStep::Stream 刚执行完毕（下一帧 Stream 尚未到来）。
            step_ecs(&mut world, &mut sync, &mat);
            assert!(
                sync.installed.contains_key(&anc),
                "编辑前父块 anc 仍应处于已安装可见态"
            );

            // 3. 同帧编辑唯一非空子块（加砖或挖空至空几何）触发 release_refinement(anc)，
            //    并立即调用 apply_edit_meshes_immediately。
            let outcome = if carve_to_empty {
                streamer.edit_block([2 * 32 + 4, 2 * 32 + 4, 4], world::BLOCK_AIR)
            } else {
                streamer.edit_block([2 * 32 + 4, 2 * 32 + 8, 4], brick)
            };
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                outcome
                    .updated_meshes
                    .iter()
                    .any(|(c, g)| *c == target_lod && g.is_empty() == carve_to_empty)
            );
            {
                let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                    SystemState::new(&mut world);
                let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
                sync.apply_edit_meshes_immediately(
                    &mut streamer,
                    &outcome.updated_meshes,
                    &mut commands,
                    &mut meshes,
                    &mat,
                    ChunkCoord::default(),
                );
                state.apply(&mut world);
            }

            // 4. 严苛断言当帧（下帧 Stream 运行前）ECS 可见性绝无父子重叠、粗父块已隐藏/销毁且字节守恒。
            assert_eq!(sync.installed.contains_key(&target_lod), !carve_to_empty);
            assert!(!sync.installed.contains_key(&anc));
            if keep_parent_arc {
                assert!(sync.gpu_lru.contains_entity(anc, anc_entity));
                assert_eq!(
                    *world.entity(anc_entity).get::<Visibility>().unwrap(),
                    Visibility::Hidden
                );
            } else {
                assert!(world.get_entity(anc_entity).is_err());
            }
            assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);

            streamer.shutdown_discard();
            drop(storage);
        }
    }

    #[test]
    fn first_brick_in_empty_sky_4000m_and_cleared_high_sky_packs_and_installs_same_frame() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let sky_view = LodViewParams {
            camera_pos: [8.0, 4_000.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        let target_c0 = ChunkCoord::new(0, 250, 0);
        let target_lod = LodCoord::l0(target_c0);
        let orig = target_c0.origin_voxel().unwrap();

        // 1. +4000m 纯空天：零多余 L0 块，首砖当帧同步 GPU 打包并安装上屏。
        {
            let mut world = World::new();
            world.insert_resource(Assets::<Mesh>::default());
            let mat = SharedTerrainMaterial(Handle::default());
            let mut sync = WorldSyncState::new(false);
            let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
                .with_content(Arc::clone(&content));
            streamer.update_view(sky_view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);
            for e in ev.drain(..) {
                sync.apply_world_event(e);
            }
            step_ecs(&mut world, &mut sync, &mat);
            assert!(sync.installed.is_empty());
            assert!(sync.pending_swaps.is_empty() && sync.pending_pack.is_empty());
            assert_eq!(streamer.stats().loaded_chunks, 0);

            let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                outcome
                    .updated_meshes
                    .iter()
                    .any(|(c, g)| *c == target_lod && !g.is_empty())
            );
            {
                let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                    SystemState::new(&mut world);
                let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
                sync.apply_edit_meshes_immediately(
                    &mut streamer,
                    &outcome.updated_meshes,
                    &mut commands,
                    &mut meshes,
                    &mat,
                    ChunkCoord::default(),
                );
                state.apply(&mut world);
            }
            assert!(
                sync.installed.contains_key(&target_lod),
                "+4000m 纯空首砖必须在编辑当帧完成客户端 GPU 打包并安装上屏"
            );
            assert!(sync.pending_swaps.is_empty());
            assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
        }

        // 2. 已清空高空 270 历史脏块后放首砖：同样零多余 L0 块，当帧 GPU 打包上屏无上限截断。
        {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = TempDirGuard(std::env::temp_dir().join(format!(
                "verdantor_client_cleared_sky_{}_{nanos}",
                std::process::id()
            )));
            std::fs::create_dir_all(&dir.0).unwrap();
            let storage = Arc::new(
                WorldStorage::create_new(
                    &dir.0,
                    world::WorldMeta::with_seed(generator.config().seed),
                )
                .unwrap(),
            );
            let mut brick_chunk = voxel::ChunkData::uniform(voxel::VoxelSample::AIR);
            {
                let mut ed = brick_chunk.edit();
                ed.set_block(voxel::LocalPos::new(4, 4, 4).unwrap().index(), brick);
                brick_chunk = ed.finish_compacted();
            }
            let brick_arc = Arc::new(brick_chunk);
            let air_arc = Arc::new(voxel::ChunkData::uniform(voxel::VoxelSample::AIR));
            let mut coords = Vec::with_capacity(270);
            for cz in 0..5_i64 {
                for cy in 250..256_i64 {
                    for cx in 0..9_i64 {
                        coords.push(ChunkCoord::new(cx, cy, cz));
                    }
                }
            }
            let dirty_batch: Vec<_> = coords
                .iter()
                .map(|&c| (c, Arc::clone(&brick_arc)))
                .collect();
            storage.mark_dirty_batch(&dirty_batch);
            storage.flush().unwrap();
            let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
            storage.mark_dirty_batch(&clear_batch);
            storage.flush().unwrap();

            let mut world = World::new();
            world.insert_resource(Assets::<Mesh>::default());
            let mat = SharedTerrainMaterial(Handle::default());
            let mut sync = WorldSyncState::new(false);
            let mut streamer = WorldStreamer::with_storage(
                generator,
                StreamerConfig::default(),
                Arc::clone(&storage),
            )
            .with_content(Arc::clone(&content));
            streamer.update_view(sky_view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);
            for e in ev.drain(..) {
                sync.apply_world_event(e);
            }
            step_ecs(&mut world, &mut sync, &mat);
            assert!(sync.installed.is_empty());
            assert_eq!(streamer.stats().loaded_chunks, 0);

            let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
            assert_eq!(outcome.modified_voxels, 1);
            {
                let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                    SystemState::new(&mut world);
                let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
                sync.apply_edit_meshes_immediately(
                    &mut streamer,
                    &outcome.updated_meshes,
                    &mut commands,
                    &mut meshes,
                    &mat,
                    ChunkCoord::default(),
                );
                state.apply(&mut world);
            }
            assert!(
                sync.installed.contains_key(&target_lod),
                "已清空高空 270 历史脏块后放首砖必须在编辑当帧上屏"
            );
            assert!(sync.pending_swaps.is_empty());
            assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
            streamer.shutdown_discard();
            drop(storage);
        }
    }

    #[test]
    fn empty_ancestor_first_brick_during_in_flight_pending_swap_waits_conservatively_then_commits_atomically()
     {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let mut streamer =
            WorldStreamer::new(generator, StreamerConfig::default()).with_content(content);

        // 1. 客户端屏幕安装旧非空粗祖先 old_anc = L2(0, 62, 0)（覆盖 L0 y=248..252），模拟正在异步打包中的换挡批次：
        //    installs = { L1_empty(0,125,0): Empty, L1_other(1,125,0): Packing }, unloads = { old_anc }。
        let old_anc = LodCoord::new(2, ChunkCoord::new(0, 62, 0));
        let empty_l1 = LodCoord::new(1, ChunkCoord::new(0, 125, 0));
        let other_l1 = LodCoord::new(1, ChunkCoord::new(1, 125, 0));
        let target_c0 = ChunkCoord::new(0, 250, 0);
        let target_lod = LodCoord::l0(target_c0);
        assert!(empty_l1.has_ancestor(old_anc));
        assert!(target_lod.has_ancestor(empty_l1));

        let old_geom = sample_geometry();
        sync.apply_world_event(WorldEvent::MeshReady {
            coord: old_anc,
            geometry: Arc::clone(&old_geom),
        });
        sync.remove_pending_pack(old_anc);
        sync.insert_in_flight_pack(old_anc, 1);
        sync.apply_pack_done(PackDone {
            coord: old_anc,
            ticket: 1,
            packed: Some(sample_packed()),
            source_geom: Arc::downgrade(&old_geom),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.installed.contains_key(&old_anc));

        let other_geom = sample_geometry();
        sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![
                (empty_l1, Arc::new(SurfaceGeometry::default())),
                (other_l1, Arc::clone(&other_geom)),
            ],
            unload: vec![old_anc],
        }));
        assert_eq!(sync.pending_swaps.len(), 1);
        assert!(sync.pending_pack.contains_key(&other_l1));

        // 2. 在 other_l1 仍处异步打包瞬态窗口时，空祖先 empty_l1 退场并由首砖同步交付 target_lod：
        //    客户端必须将 target_lod 保守并入在途 pending_swap，不抢装、不重叠。
        let sky_view = LodViewParams {
            camera_pos: [8.0, 4_000.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        // 暂停后台异步构网派发，确保测试确定性维持 other_l1 的客户端在途打包瞬态窗口（不依赖线程时序）。
        streamer.set_in_flight_limits(1, 0);

        sync.apply_world_event(WorldEvent::MeshUnloaded(empty_l1));
        let orig = target_c0.origin_voxel().unwrap();
        let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty())
        );
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &outcome.updated_meshes,
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }

        // 当帧瞬态窗口：other_l1 仍在打包，old_anc 必须继续在屏，target_lod 绝不抢装重叠。
        assert_eq!(sync.pending_swaps.len(), 1);
        assert!(sync.installed.contains_key(&old_anc));
        assert!(
            !sync.installed.contains_key(&target_lod),
            "撞上在途 pending_swaps 瞬态窗口时，首砖必须保守等待整批原子提交"
        );
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);

        // 3. other_l1 完成异步打包后：同帧原子退役 old_anc 并同时安装 target_lod 与 other_l1。
        sync.remove_pending_pack(other_l1);
        sync.insert_in_flight_pack(other_l1, 2);
        sync.apply_pack_done(PackDone {
            coord: other_l1,
            ticket: 2,
            packed: Some(sample_packed()),
            source_geom: Arc::downgrade(&other_geom),
        });
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.pending_swaps.is_empty());
        assert!(!sync.installed.contains_key(&old_anc));
        assert!(sync.installed.contains_key(&target_lod));
        assert!(sync.installed.contains_key(&other_l1));
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
    }
}
