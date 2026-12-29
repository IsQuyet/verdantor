//! 纯视觉多尺度流式生产器：仅只读消费 `world::VoxelWorld`、`worldgen::TerrainGenerator`、
//! `mesher` 与 `content::ContentRegistry`，驱动八叉树 SSE LOD 切分、1.0m 光照求解、异步构网与原子换挡。
//!
//! 本模块不包含物理碰撞、世界写入、持久化检查点或任何测试注入后门；权威体素语义与输入版本
//! 均由 `&world::VoxelWorld` 唯一提供。

mod coarse_mesh;
mod delivery;
mod delivery_key;
mod edits;
mod lighting_state;
mod residency;
mod scheduler;
mod scheduling;
mod transition;
mod volume_state;

use std::{
    cell::RefCell,
    sync::{
        Arc, OnceLock,
        mpsc::{self, Receiver, Sender},
    },
    time::Duration,
};

use content::ContentRegistry;
use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch};
use voxel::{
    BlockId, ChunkCoord, ChunkData, LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL, RegionClass,
};
use world::{ColdChunkSource, VoxelWorld};
use worldgen::{TerrainGenerator, WorldgenScratch};

pub use self::scheduling::SchedulingFrustum;
pub(crate) use self::volume_state::NodeVolumeTag;
use self::{
    delivery::VisualDelivery,
    delivery_key::DeliveryKey,
    lighting_state::LightingScheduler,
    residency::{ChunkGenOrigin, VisualResidency},
    scheduling::ViewScheduler,
};
use crate::{
    lighting::{ChunkLightSummary, LightChunkUpdate},
    lod_tree::LodQuality,
    mesh_pack::{MeshPackScratch, PackedTerrainMesh, pack_terrain_mesh},
};

/// 交互游玩期主线程光照消费默认毫秒预算（按时间限流，跨硬件自适应）。
pub const DEFAULT_INTERACTIVE_LIGHT_BUDGET: Duration = Duration::from_micros(1_500);
/// 光照时间预算内的微批种子数：每微批完成后检查剩余时间，慢 CPU 至少保证 1 批前向推进。
const LIGHT_MICRO_BATCH_SEEDS: usize = 2;
const INTERACTIVE_GEN_LIMIT_THRESHOLD: usize = 32;
/// 单次 `dispatch_pending` 中主线程 O(1) 短路交付全均匀空块的数量上限，避免冷加载首帧单次过大突发。
const MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH: usize = 256;
const MAX_VISUAL_WORKER_THREADS: usize = 32;

/// 跨硬件统一 CPU 线程池核心预算（消除 Bevy TaskPool 与视觉流式 Rayon 池的超额订阅）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadBudget {
    pub total_logical_cpus: usize,
    pub bevy_io: usize,
    pub bevy_async_compute: usize,
    pub bevy_compute: usize,
    pub visual_workers: usize,
}

/// 根据本机逻辑处理器数量计算无超额订阅的统一线程池分配（预留主线程 + 渲染线程余量）。
#[must_use]
pub const fn compute_thread_budget(total_logical_cpus: usize) -> ThreadBudget {
    let total = if total_logical_cpus == 0 {
        1
    } else {
        total_logical_cpus
    };
    let reserved_main_render = if total >= 4 { 2 } else { 1 };
    let usable = if total > reserved_main_render {
        total - reserved_main_render
    } else {
        1
    };
    let io_raw = total / 8;
    let bevy_io = if io_raw < 1 {
        1
    } else if io_raw > 2 {
        2
    } else {
        io_raw
    };
    let async_raw = usable / 5;
    let bevy_async_compute = if async_raw < 1 {
        1
    } else if async_raw > 3 {
        3
    } else {
        async_raw
    };
    let cpu_budget = if usable > bevy_async_compute {
        usable - bevy_async_compute
    } else {
        1
    };
    let compute_raw = cpu_budget / 2;
    let bevy_compute = if compute_raw < 1 {
        1
    } else if compute_raw > 8 {
        8
    } else {
        compute_raw
    };
    let visual_raw = if cpu_budget > bevy_compute {
        cpu_budget - bevy_compute
    } else {
        1
    };
    let visual_workers = if visual_raw > MAX_VISUAL_WORKER_THREADS {
        MAX_VISUAL_WORKER_THREADS
    } else {
        visual_raw
    };
    ThreadBudget {
        total_logical_cpus: total,
        bevy_io,
        bevy_async_compute,
        bevy_compute,
        visual_workers,
    }
}

/// 读取当前宿主机的有效线程池预算（支持 `RAYON_NUM_THREADS` 覆盖视觉流式工作线程数）。
#[must_use]
pub fn active_thread_budget() -> ThreadBudget {
    let avail = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let env = std::env::var("RAYON_NUM_THREADS").ok();
    let mut budget = compute_thread_budget(avail);
    budget.visual_workers = resolve_worker_threads(env.as_deref(), avail);
    budget
}

/// 返回视觉流式工作线程池的有效工作线程数。
#[must_use]
pub fn visual_worker_threads() -> usize {
    active_thread_budget().visual_workers
}

thread_local! {
    static GEN_SCRATCH: RefCell<WorldgenScratch> = RefCell::new(WorldgenScratch::default());
    static MESH_SCRATCH: RefCell<SurfaceScratch> = RefCell::new(SurfaceScratch::default());
    static SURFACE_SCRATCH: RefCell<SurfaceGeometry> = RefCell::new(SurfaceGeometry::default());
    static PACK_SCRATCH: RefCell<MeshPackScratch> = RefCell::new(MeshPackScratch::default());
}

/// 视觉流式器计算完成的单次原子换挡批次（含父子细化/粗化与跨邻块过渡面同步更新）。
#[derive(Debug, Clone)]
pub struct VisualSwapBatch {
    pub install: Vec<(LodCoord, Option<Arc<PackedTerrainMesh>>)>,
    pub unload: Vec<LodCoord>,
}

/// 面向渲染消费端的增量视觉事件（几何与光照完全解耦）。
#[derive(Debug, Clone)]
pub enum VisualEvent {
    MeshReady {
        coord: LodCoord,
        mesh: Option<Arc<PackedTerrainMesh>>,
    },
    MeshUnloaded(LodCoord),
    MeshSwap(VisualSwapBatch),
    LightUpdated(LightChunkUpdate),
    LightUnloaded(ChunkCoord),
}

/// 视觉流式调度参数（`max_lod = 0` 退化为纯 L0 模式）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisualStreamerConfig {
    pub max_in_flight_gen: usize,
    pub max_in_flight_mesh: usize,
    pub unload_hysteresis: i64,
    pub max_lod: u8,
}

impl Default for VisualStreamerConfig {
    fn default() -> Self {
        Self {
            max_in_flight_gen: 256,
            max_in_flight_mesh: 256,
            unload_hysteresis: 2,
            max_lod: MAX_LOD_LEVEL,
        }
    }
}

/// 视觉流式缓存与队列统计快照（供 HUD 与基准测试读取）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VisualStats {
    pub loaded_chunks: usize,
    pub uniform_chunks: usize,
    pub mixed_chunks: usize,
    pub pending_gen: usize,
    pub in_flight_gen: usize,
    pub pending_mesh: usize,
    pub in_flight_mesh: usize,
    pub total_chunk_bytes: usize,
    pub bytes_per_voxel: f64,
    pub mesh_cache_bytes: usize,
    pub lod_chunks: [usize; LOD_LEVEL_COUNT],
}

enum WorkerDone {
    Gen {
        coord: ChunkCoord,
        ticket: u64,
        origin: ChunkGenOrigin,
        data: Arc<ChunkData>,
        summary: Option<ChunkLightSummary>,
    },
    Mesh {
        coord: ChunkCoord,
        ticket: u64,
        key: DeliveryKey,
        mesh: Option<Arc<PackedTerrainMesh>>,
    },
    LodMesh {
        coord: LodCoord,
        ticket: u64,
        key: DeliveryKey,
        mesh: Option<Arc<PackedTerrainMesh>>,
        error_scale: f32,
    },
}

type L0NeighborSlots = [Option<Arc<ChunkData>>; 27];

/// 纯视觉 L0–L4 八叉树 SSE 流式构网与光照生产器。
pub struct VisualStreamer {
    generator: TerrainGenerator,
    content: Arc<ContentRegistry>,
    config: VisualStreamerConfig,
    residency: VisualResidency,
    lighting: LightingScheduler,
    scheduling: ViewScheduler,
    delivery: VisualDelivery,
    done_tx: Sender<WorkerDone>,
    done_rx: Receiver<WorkerDone>,
}

impl VisualStreamer {
    /// 创建只读消费 `VoxelWorld` 的纯视觉流式生产器。
    #[must_use]
    pub fn new(
        generator: TerrainGenerator,
        content: Arc<ContentRegistry>,
        config: VisualStreamerConfig,
    ) -> Self {
        let (done_tx, done_rx) = mpsc::channel();
        Self {
            generator,
            content,
            config: VisualStreamerConfig {
                max_in_flight_gen: config.max_in_flight_gen.max(1),
                max_in_flight_mesh: config.max_in_flight_mesh.max(1),
                unload_hysteresis: config.unload_hysteresis.max(0),
                max_lod: config.max_lod.min(MAX_LOD_LEVEL),
            },
            residency: VisualResidency::new(generator.rock_sample()),
            lighting: LightingScheduler::new(),
            scheduling: ViewScheduler::new(),
            delivery: VisualDelivery::new(),
            done_tx,
            done_rx,
        }
    }

    /// 统一天光求解入口：委托 [`LightingScheduler`] 通过程序化地形场与 `VoxelWorld` 只读摘要计算未驻留列遮挡。
    pub(super) fn relight_dirty_chunks(
        &mut self,
        world: &VoxelWorld,
        dirty_coords: &[ChunkCoord],
    ) -> Vec<ChunkCoord> {
        self.lighting.relight_dirty_chunks(
            dirty_coords,
            lighting_state::SkyOcclusionContext {
                world,
                generator: self.generator,
                chunks: self.residency.chunks(),
                supply: self.residency.supply_chunks(),
            },
        )
    }

    #[inline]
    pub(super) fn classify_lod_node_cached(&self, node: LodCoord) -> RegionClass {
        self.scheduling.classify_lod_node(&self.generator, node)
    }

    #[inline]
    pub(super) fn classify_macro_lod_node_with_band_cached(
        &self,
        node: LodCoord,
        band_voxels: f32,
    ) -> RegionClass {
        self.scheduling
            .classify_macro_lod_node_with_band(&self.generator, node, band_voxels)
    }

    #[inline]
    pub(super) fn classify_chunk_uniform_cached(
        &self,
        coord: ChunkCoord,
    ) -> Option<voxel::VoxelSample> {
        let [_, oy, _] = coord.origin_voxel()?;
        if let Some(max_incl) = oy.checked_add(i64::from(voxel::CHUNK_EDGE) - 1)
            && let Some(sample) = self.generator.coarse_uniform_y_range(oy, max_incl)
        {
            return Some(sample);
        }
        let class = self.classify_lod_node_cached(LodCoord::l0(coord));
        self.generator.uniform_sample_for_class(class)
    }

    #[inline]
    pub(super) fn classify_macro_chunk_uniform_with_band_cached(
        &self,
        coord: ChunkCoord,
        band_voxels: f32,
    ) -> Option<voxel::VoxelSample> {
        let [_, oy, _] = coord.origin_voxel()?;
        if let Some(max_incl) = oy.checked_add(i64::from(voxel::CHUNK_EDGE) - 1)
            && let Some(sample) = self.generator.coarse_uniform_y_range(oy, max_incl)
        {
            return Some(sample);
        }
        let class = self.classify_macro_lod_node_with_band_cached(LodCoord::l0(coord), band_voxels);
        self.generator.uniform_sample_for_class(class)
    }

    /// 只读借用当前绑定的地形生成器。
    #[must_use]
    pub const fn generator(&self) -> &TerrainGenerator {
        &self.generator
    }

    /// 动态调整后台并发任务上限（`max_mesh = 0` 可对视觉构网施加 GPU 背压）。
    pub fn set_in_flight_limits(&mut self, max_gen: usize, max_mesh: usize) {
        self.config.max_in_flight_gen = max_gen.max(1);
        self.config.max_in_flight_mesh = max_mesh;
    }

    /// 返回当前生效的最大 LOD 层级。
    #[must_use]
    pub const fn max_lod(&self) -> u8 {
        self.config.max_lod
    }

    /// 返回当前生效的 LOD 屏幕空间细分质量档位。
    #[must_use]
    pub const fn lod_quality(&self) -> LodQuality {
        self.scheduling.lod_quality()
    }

    /// 运行时切换 LOD 质量档位（同时清除精细 SSE 阈值覆盖），并立即基于权威世界重新计算八叉树 SSE Cut。
    pub fn set_lod_quality(&mut self, world: &VoxelWorld, quality: LodQuality) {
        let has_override = self
            .scheduling
            .view()
            .is_some_and(|view| view.sse_threshold_override.is_some());
        if self.scheduling.lod_quality() == quality && !has_override {
            return;
        }
        self.scheduling.set_lod_quality(quality);
        if let Some(mut view) = self.scheduling.view() {
            view.quality = quality;
            view.sse_threshold_override = None;
            self.reconcile_view(world, view, true);
        }
    }

    /// 运行时切换最大 LOD 层级，并立即按当前视图重新协调八叉树与脏块叠加。
    pub fn set_max_lod(&mut self, world: &VoxelWorld, max_lod: u8) {
        let clamped = max_lod.min(MAX_LOD_LEVEL);
        if self.config.max_lod == clamped {
            return;
        }
        self.config.max_lod = clamped;
        if let Some(mut view) = self.scheduling.view() {
            view.max_lod = clamped;
            self.reconcile_view(world, view, true);
        }
    }

    /// 查询指定 L0 区块在当前切面下是否属于目标细尺度节点。
    #[must_use]
    pub fn is_desired_l0(&self, coord: ChunkCoord) -> bool {
        self.scheduling.lod_tree().contains_l0(coord)
    }

    /// 采样已加载 L0 区块内某 1.0m 光照格的 `[r, g, b, sky]` 值。
    #[must_use]
    pub fn light_sample_at(&self, coord: ChunkCoord, cell: [usize; 3]) -> Option<[u8; 4]> {
        self.lighting.sample_cell(coord, cell)
    }

    /// 提取已加载 L0 区块的 GPU 3D 光照体切片（供环形窗口滚动时按需补齐）。
    #[must_use]
    pub fn build_light_tile(&self, coord: ChunkCoord) -> Option<LightChunkUpdate> {
        self.lighting.build_tile_update(coord)
    }

    /// 返回光照图当前全部格点条目的堆内存字节数。
    #[must_use]
    pub fn light_heap_bytes(&self) -> usize {
        self.lighting.heap_bytes()
    }

    /// 返回当前视觉缓存与后台队列状态统计快照。
    #[must_use]
    pub fn stats(&self) -> VisualStats {
        let (loaded_chunks, uniform_chunks, mixed_chunks, total_chunk_bytes, bytes_per_voxel) =
            self.residency.resident_stats();
        let (pending_gen, in_flight_gen, pending_mesh, in_flight_mesh, mesh_cache_bytes) =
            self.scheduling.queue_stats();
        VisualStats {
            loaded_chunks,
            uniform_chunks,
            mixed_chunks,
            pending_gen,
            in_flight_gen,
            pending_mesh,
            in_flight_mesh,
            total_chunk_bytes,
            bytes_per_voxel,
            mesh_cache_bytes,
            lod_chunks: self.delivery.lod_delivered_counts(),
        }
    }

    /// 判断所有异步生成、构网、过渡换挡与光照推送是否已全部收敛。
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.scheduling.is_idle()
            && self.lighting.is_idle()
            && !self.delivery.has_pending_transitions()
    }

    fn is_target_delivered(&self, world: &VoxelWorld, lod: LodCoord) -> bool {
        if self.delivery.staged_contains(lod) || !self.is_delivered_key_current(world, lod) {
            return false;
        }
        if lod.level == 0 {
            !self.scheduling.has_pending_l0_mesh(lod.coord)
        } else {
            !self.scheduling.has_in_flight_lod(lod)
        }
    }

    /// 只读判断指定节点是否同时属于当前规范 Render Cut 且已完成最新视觉目标交付（供基准探针边界采样）。
    #[must_use]
    pub fn is_target_delivered_desired(&self, world: &VoxelWorld, lod: LodCoord) -> bool {
        self.is_desired(lod) && self.is_target_delivered(world, lod)
    }

    /// 只读返回当前规范 Render Cut 的唯一空间需求总数及已完成最新视觉目标交付的块数（供基准阶段边界调用）。
    #[must_use]
    pub fn spatial_demand_counts(&self, world: &VoxelWorld) -> (usize, usize) {
        let desired = self.scheduling.lod_tree().desired();
        let delivered_target = desired
            .iter()
            .filter(|&&lod| self.is_target_delivered(world, lod))
            .count();
        (desired.len(), delivered_target)
    }

    /// 只读查询单个世界坐标参考点的视觉目标覆盖与真实几何/介质状态（供基准阶段边界抽查）。
    ///
    /// 返回 `(desired_target, target_delivered_ready, target_has_geometry, delivered_cover_count, is_point_air)`。
    #[must_use]
    pub fn probe_point_coverage(
        &self,
        world: &VoxelWorld,
        world_pos_m: [f32; 3],
    ) -> (Option<LodCoord>, bool, bool, usize, bool) {
        let vx = (world_pos_m[0] / voxel::VOXEL_SIZE_METERS).floor() as i64;
        let vy = (world_pos_m[1] / voxel::VOXEL_SIZE_METERS).floor() as i64;
        let vz = (world_pos_m[2] / voxel::VOXEL_SIZE_METERS).floor() as i64;
        let l0_coord = ChunkCoord::from_world_voxel(vx, vy, vz);
        let l0 = LodCoord::l0(l0_coord);
        let desired = self.desired_covering_node(l0);
        let target_ready = desired.is_some_and(|d| self.is_target_delivered(world, d));
        let target_has_geometry = desired.is_some_and(|d| self.delivered_non_empty(d));

        let mut cover_count = 0_usize;
        let mut cur = l0;
        loop {
            if self.is_delivered(cur) {
                cover_count += 1;
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }

        let is_voxel_air = |sample: voxel::VoxelSample| -> bool {
            !sample.natural.is_inside()
                && sample.block == BlockId(0)
                && sample.liquid == voxel::LiquidId(0)
        };
        let is_point_air = if target_has_geometry {
            false
        } else if target_ready {
            world.sample_voxel([vx, vy, vz]).is_ok_and(is_voxel_air)
        } else if let Some(chunk) = world.vdb_chunk_arc(l0_coord) {
            chunk.uniform_value().is_some_and(is_voxel_air)
        } else {
            let persisted = world
                .cold_source()
                .map(|source| source.load_chunk(l0_coord));
            match persisted {
                Some(Ok(Some(chunk))) => chunk.uniform_value().is_some_and(is_voxel_air),
                Some(Err(_)) | None | Some(Ok(None)) => {
                    !world.lod_overlay().has_dirty_in_node(l0)
                        && desired.is_none_or(|d| !world.lod_overlay().has_dirty_in_node(d))
                        && self.generator.is_chunk_uniform_sky(l0_coord)
                }
            }
        };

        (
            desired,
            target_ready,
            target_has_geometry,
            cover_count,
            is_point_air,
        )
    }

    /// 清空调度队列并等待全部在途后台视觉任务安全结束。
    pub fn shutdown(mut self) {
        self.scheduling.clear();
        self.delivery.clear();
        self.lighting.clear_pending_and_sky_cache();
        self.residency.clear();

        let (dummy_tx, dummy_rx) = mpsc::channel();
        let done_tx = std::mem::replace(&mut self.done_tx, dummy_tx);
        let done_rx = std::mem::replace(&mut self.done_rx, dummy_rx);
        drop(done_tx);
        while done_rx.recv().is_ok() {}
    }
}

fn streamer_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = visual_worker_threads();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("verdantor-visual-{i}"))
            .start_handler(|_| lower_worker_thread_priority())
            .build()
            .expect("初始化视觉流式工作线程池")
    })
}

fn lower_worker_thread_priority() {
    let preferred = thread_priority::ThreadPriorityValue::try_from(25_u8)
        .map(thread_priority::ThreadPriority::Crossplatform)
        .unwrap_or(thread_priority::ThreadPriority::Min);
    if thread_priority::set_current_thread_priority(preferred).is_err() {
        let _ = thread_priority::set_current_thread_priority(thread_priority::ThreadPriority::Min);
    }
}

#[inline]
fn resolve_worker_threads(env_val: Option<&str>, available_cpus: usize) -> usize {
    env_val
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| compute_thread_budget(available_cpus).visual_workers)
}

pub(in crate::visual_streamer) fn load_or_generate_chunk_with_tag(
    cold_source: Option<&dyn ColdChunkSource>,
    generator: &TerrainGenerator,
    coord: ChunkCoord,
    tag: NodeVolumeTag,
) -> (Arc<ChunkData>, ChunkGenOrigin) {
    if let Some(source) = cold_source {
        match source.load_chunk(coord) {
            Ok(Some(chunk)) => return (chunk, ChunkGenOrigin::Authoritative),
            Ok(None) => {}
            Err(err) => {
                eprintln!(
                    "verdantor visual cold load failed for {coord:?}, falling back to baseline: {err}"
                );
            }
        }
    }
    let gen_with = |scratch: &mut WorldgenScratch| match tag.lazy_eval(LodCoord::l0(coord)) {
        Some(lazy) => generator.generate_chunk_with_lazy_volume(coord, lazy, scratch),
        None => {
            if tag.is_unevaluated() {
                ChunkData::uniform(generator.rock_sample())
            } else {
                generator.generate_chunk_with(coord, scratch)
            }
        }
    };
    let data = GEN_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            gen_with(&mut scratch)
        } else {
            gen_with(&mut WorldgenScratch::default())
        }
    });
    (Arc::new(data), ChunkGenOrigin::Procedural(tag))
}

#[inline]
fn within_radius(center: ChunkCoord, radius: i64, coord: ChunkCoord) -> bool {
    let r = i128::from(radius);
    let dx = (i128::from(coord.x) - i128::from(center.x)).abs();
    let dy = (i128::from(coord.y) - i128::from(center.y)).abs();
    let dz = (i128::from(coord.z) - i128::from(center.z)).abs();
    dx.max(dy).max(dz) <= r
}

/// 若中心块与全部已加载邻块均为相同纯自然均匀体素（无硬方块，忽略液体列），
/// 或 27 邻域全部满载且 `(natural, block)` 完全一致，则严格零几何。
#[inline]
fn is_guaranteed_empty_l0(slots: &[Option<Arc<ChunkData>>; 27]) -> bool {
    let Some((nat, blk)) = slots[13]
        .as_deref()
        .and_then(ChunkData::solid_uniform_value)
    else {
        return false;
    };
    if blk == BlockId(0) {
        slots
            .iter()
            .flatten()
            .all(|c| c.solid_uniform_value() == Some((nat, blk)))
    } else {
        slots.iter().all(|slot| {
            slot.as_deref().and_then(ChunkData::solid_uniform_value) == Some((nat, blk))
        })
    }
}

fn extract_chunk_mesh(
    slots: &[Option<Arc<ChunkData>>; 27],
    scratch: &mut SurfaceScratch,
    out: &mut SurfaceGeometry,
) {
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| slots[i].as_deref());
    let mut nb = ChunkNeighborhood::from_grid(refs).expect("中心 Chunk 槽位在构网前已保证非空");
    if let Some((natural, _)) = nb.center().solid_uniform_value() {
        nb = nb.with_missing_default(natural);
    }
    mesher::extract_surface_into(&nb, scratch, out);
}

fn with_surface_scratch<R>(f: impl FnOnce(&mut SurfaceScratch, &mut SurfaceGeometry) -> R) -> R {
    MESH_SCRATCH.with(|mesh_cell| {
        SURFACE_SCRATCH.with(|surf_cell| {
            match (mesh_cell.try_borrow_mut(), surf_cell.try_borrow_mut()) {
                (Ok(mut ms), Ok(mut out)) => f(&mut ms, &mut out),
                _ => f(
                    &mut SurfaceScratch::default(),
                    &mut SurfaceGeometry::default(),
                ),
            }
        })
    })
}

fn pack_surface_with_tls(geometry: &SurfaceGeometry) -> Option<Arc<PackedTerrainMesh>> {
    pack_surface_with_tls_scaled(geometry, 1.0)
}

fn pack_surface_with_tls_scaled(
    geometry: &SurfaceGeometry,
    error_scale: f32,
) -> Option<Arc<PackedTerrainMesh>> {
    if geometry.is_empty() || geometry.vertices.is_empty() {
        return None;
    }
    PACK_SCRATCH.with(|cell| {
        let mut packed = if let Ok(mut scratch) = cell.try_borrow_mut() {
            pack_terrain_mesh(geometry, &mut scratch)
        } else {
            let mut fallback = MeshPackScratch::default();
            pack_terrain_mesh(geometry, &mut fallback)
        };
        if let Some(ref mut mesh) = packed {
            mesh.error_scale = error_scale;
        }
        packed.map(Arc::new)
    })
}

fn build_l0_mesh(
    coord: ChunkCoord,
    slots: &[Option<Arc<ChunkData>>; 27],
) -> (ChunkCoord, Option<Arc<PackedTerrainMesh>>) {
    let mesh = with_surface_scratch(|scratch, out| {
        extract_chunk_mesh(slots, scratch, out);
        pack_surface_with_tls(out)
    });
    (coord, mesh)
}

#[inline]
fn distance_sq(center: ChunkCoord, coord: ChunkCoord) -> i128 {
    let dx = i128::from(coord.x) - i128::from(center.x);
    let dy = i128::from(coord.y) - i128::from(center.y);
    let dz = i128::from(coord.z) - i128::from(center.z);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn world_distance_sq(center_l0: ChunkCoord, lod: LodCoord) -> i128 {
    let cx = i128::from(center_l0.x) * 2 + 1;
    let cy = i128::from(center_l0.y) * 2 + 1;
    let cz = i128::from(center_l0.z) * 2 + 1;

    let lx = (i128::from(lod.coord.x) * 2 + 1) << lod.level;
    let ly = (i128::from(lod.coord.y) * 2 + 1) << lod.level;
    let lz = (i128::from(lod.coord.z) * 2 + 1) << lod.level;

    let dx = lx - cx;
    let dy = ly - cy;
    let dz = lz - cz;
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests;
