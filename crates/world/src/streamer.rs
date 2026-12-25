mod delivery_key;
mod edits;
mod physics;
mod scheduler;
mod transition;

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{
        Arc, OnceLock,
        mpsc::{self, Receiver, Sender},
    },
    time::Duration,
};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch};
use voxel::{
    BlockId, CHUNK_VOLUME, ChunkCoord, ChunkData, MemoryBreakdown, UndoConflict, VdbVolume,
};

use self::{
    delivery_key::{DeliveredNode, DeliveryKey, StagedNode},
    scheduler::PendingLodQueue,
    transition::TransitionDirtyState,
};
use crate::{
    collision::{CHUNK_SIZE_METERS, RaycastHit, WorldCollider},
    content::ContentRegistry,
    lighting::{ChunkLightSummary, LightChunkUpdate, LightWorld},
    lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodOverlay,
    lod_tree::{FastHashMap, LodQuality, LodTree, LodViewParams, RegionClass, RootGridBounds},
    mesh_cache::{
        DEFAULT_MESH_LRU_MAX_BYTES, DEFAULT_MESH_LRU_MAX_ENTRIES, L0GeometryStamp, MeshLruCache,
    },
    storage::{StorageStats, WorldStorage},
    worldgen::{MacroShellClass, TerrainFieldMode, TerrainGenerator, WorldgenScratch},
};

/// 交互游玩期主线程光照消费默认毫秒预算（跨硬件按时间限流，不写死机型块数）。
pub const DEFAULT_INTERACTIVE_LIGHT_BUDGET: Duration = Duration::from_micros(1_500);
/// 光照时间预算内的微批种子数：每微批完成后检查剩余时间，慢 CPU 至少保证 1 批前向推进。
const LIGHT_MICRO_BATCH_SEEDS: usize = 2;
const INTERACTIVE_GEN_LIMIT_THRESHOLD: usize = 32;
/// 单次 `dispatch_pending` 中主线程 O(1) 短路交付全均匀空块的数量上限，避免冷加载首帧单次过大突发。
const MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH: usize = 256;
/// 经典垂直有限世界沿 Y 轴在相机上下保留的最小根网格覆盖余量（米），保持既有地面/高空/深地垂直覆盖一致。
const CAMERA_ROOT_VERT_MARGIN_M: f32 = 64.0;
/// 玩家近身完整深洞域半径（米；360° 旋转不变，与锚点 8m 滞回结合保证玩家身周始终 >= 40m 全深洞覆盖）。
const NEAR_FIELD_FULL_RADIUS_M: f32 = 48.0;
/// 玩家近身完整域锚点重定位滞回死区（米；吸收 `root_jitter` 等跨界微动，避免深腹边界反复抖动）。
const NEAR_FIELD_ANCHOR_HYSTERESIS_M: f32 = 8.0;
const MAX_WORLD_WORKER_THREADS: usize = 32;
/// 物理/交互消费者保活掩码位（允许手动保活、步行扫掠与瞄准射线并发持有同一 L0 区块而不互撤）。
const PHYSICS_HOLD_MANUAL: u8 = 1 << 0;
const PHYSICS_HOLD_WALK: u8 = 1 << 1;
const PHYSICS_HOLD_RAYCAST: u8 = 1 << 2;

/// 本次权威编辑实际修改的精确世界体素集合视图（逐格精确判定，严格与分批方式无关）。
#[derive(Clone, Copy)]
pub(crate) enum EditedVoxels<'a> {
    Points(&'a [[i64; 3]]),
    UndoEntries(&'a [voxel::UndoEntry]),
}

/// 跨硬件统一 CPU 线程池核心预算（消除 Bevy TaskPool 与世界流式 Rayon 池的超额订阅）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadBudget {
    pub total_logical_cpus: usize,
    pub bevy_io: usize,
    pub bevy_async_compute: usize,
    pub bevy_compute: usize,
    pub world_workers: usize,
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
    let world_raw = if cpu_budget > bevy_compute {
        cpu_budget - bevy_compute
    } else {
        1
    };
    let world_workers = if world_raw > MAX_WORLD_WORKER_THREADS {
        MAX_WORLD_WORKER_THREADS
    } else {
        world_raw
    };
    ThreadBudget {
        total_logical_cpus: total,
        bevy_io,
        bevy_async_compute,
        bevy_compute,
        world_workers,
    }
}

/// 读取当前宿主机的有效线程池预算（支持 `RAYON_NUM_THREADS` 覆盖世界流式工作线程数）。
#[must_use]
pub fn active_thread_budget() -> ThreadBudget {
    let avail = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let env = std::env::var("RAYON_NUM_THREADS").ok();
    let mut budget = compute_thread_budget(avail);
    budget.world_workers = resolve_worker_threads(env.as_deref(), avail);
    budget
}

/// 返回世界流式工作线程池的有效工作线程数。
#[must_use]
pub fn world_worker_threads() -> usize {
    active_thread_budget().world_workers
}

thread_local! {
    static GEN_SCRATCH: RefCell<WorldgenScratch> = RefCell::new(WorldgenScratch::default());
    static MESH_SCRATCH: RefCell<SurfaceScratch> = RefCell::new(SurfaceScratch::default());
}

/// 权威流式器计算完成的单次原子换挡批次（含父子细化/粗化与跨邻块过渡面同步更新）。
///
/// 客户端仅需等待 `install` 中非空网格打包就绪后，在同帧一次性安装 `install` 并退役 `unload`，
/// 无需在渲染层重复维护父子空间包含树与推测式重叠栅栏（`N5` 单层权威交接契约）。
#[derive(Debug, Clone)]
pub struct MeshSwapBatch {
    pub install: Vec<(LodCoord, Arc<SurfaceGeometry>)>,
    pub unload: Vec<LodCoord>,
}

/// 局部查询（移动扫掠包围盒或瞄准射线）的权威几何就绪三态，供运动控制与交互按状态驱动决策。
///
/// - `Ready`：当前查询覆盖区域的权威几何事实已完整且安全可查（含已安装完整有效 `L0` 共享几何，
///   以及权威数据确证无表面的纯空气/均匀纯水区块，且 27 邻域无未折叠脏表面与读取故障）；
/// - `Loading`：存在可能含表面或仍待构网的正常加载中区块且不含故障块，应阻断穿越/截断射线并等待按需供给就绪；
/// - `Faulted`：至少覆盖一个磁盘读取故障块（优先级高于 `Loading`），应立刻触发故障拦截或截断射线。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AabbCollisionReadiness {
    Ready,
    Loading,
    Faulted,
}

impl AabbCollisionReadiness {
    #[must_use]
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }
}

/// 瞄准射线按由近到远检查沿途区块后的就绪校验与拾取结果。
///
/// - 遇到权威确证无表面（纯空气/均匀纯水且无未折叠脏表面与故障）的区块直接跳过；
/// - 遇到未就绪的可能有表面近墙或磁盘读取故障块时立即截断，拒绝采纳截断点之后的任何远墙命中，
///   并对正常未就绪近墙触发按需 `L0` 共享碰撞供给。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AimRaycastOutcome {
    /// 严格位于任何未就绪/故障截断点之前的最近合法表面命中；若无命中或被截断则为 `None`。
    pub hit: Option<RaycastHit>,
    /// 射线在最近命中之前（或全射程内）的权威几何就绪三态（`Faulted` 优先于 `Loading`）。
    pub readiness: AabbCollisionReadiness,
}

/// 面向客户端/渲染层的增量世界事件（几何与光照完全解耦）。
#[derive(Debug, Clone)]
pub enum WorldEvent {
    MeshReady {
        coord: LodCoord,
        geometry: Arc<SurfaceGeometry>,
    },
    MeshUnloaded(LodCoord),
    MeshSwap(MeshSwapBatch),
    LightUpdated(LightChunkUpdate),
    LightUnloaded(ChunkCoord),
}

/// 权威体素目录操作遇到不可读故障区块时的显式错误（绝不静默伪装为空提交或编造体素值）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkFaultError {
    pub coord: ChunkCoord,
    pub reason: String,
}

impl std::fmt::Display for ChunkFaultError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "chunk {:?} faulted: {}", self.coord, self.reason)
    }
}

impl std::error::Error for ChunkFaultError {}

/// `WorldStreamer::apply_vdb_undo` 的显式错误语义：严格区分真实撤销冲突与区块存储/读取故障。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VdbUndoError {
    /// 撤销记录与卷实例不匹配或目标体素已被后续编辑修改。
    Conflict(UndoConflict),
    /// 目标区块处于不可读故障态（磁盘损坏或 I/O 读取失败），整批拒绝且保持零修改。
    ChunkFaulted(ChunkFaultError),
}

impl std::fmt::Display for VdbUndoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict(conflict) => write!(f, "vdb undo conflict: {conflict:?}"),
            Self::ChunkFaulted(err) => write!(f, "vdb undo blocked by {err}"),
        }
    }
}

impl std::error::Error for VdbUndoError {}

/// 流式调度参数（`max_lod = 0` 退化为纯 L0 模式）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamerConfig {
    pub max_in_flight_gen: usize,
    pub max_in_flight_mesh: usize,
    pub unload_hysteresis: i64,
    pub max_lod: u8,
}

impl Default for StreamerConfig {
    fn default() -> Self {
        Self {
            max_in_flight_gen: 256,
            max_in_flight_mesh: 256,
            unload_hysteresis: 2,
            max_lod: MAX_LOD_LEVEL,
        }
    }
}

/// 权威世界内存与队列统计快照（供 HUD 与基准测试读取）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WorldStats {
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
        data: Arc<ChunkData>,
        summary: Option<ChunkLightSummary>,
    },
    GenFault {
        coord: ChunkCoord,
        ticket: u64,
        reason: String,
    },
    Mesh {
        coord: ChunkCoord,
        ticket: u64,
        key: DeliveryKey,
        geometry: Option<Arc<SurfaceGeometry>>,
    },
    LodMesh {
        coord: LodCoord,
        ticket: u64,
        key: DeliveryKey,
        geometry: Option<Arc<SurfaceGeometry>>,
        faulted: Vec<(ChunkCoord, String)>,
    },
}

/// 正在后台执行的 `L0` 单飞构网任务凭证（纯计算，数据闭包在派发前已由 `Gen` 层完整齐备）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlightL0Mesh {
    ticket: u64,
    key: DeliveryKey,
    /// 该在途生产者是否已占用物理/交互保底构网槽位；持续占用至回包到达或因过期/故障显式移除，
    /// 绝不因消费者提前释放成为孤儿就返还配额，确保持续视觉背压下在途物理生产者严格有界。
    physics_producer: bool,
}

/// 正在后台执行的粗尺度（`L1..=L4`）构网任务凭证。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlightLodMesh {
    ticket: u64,
    key: DeliveryKey,
    /// 该在途任务是否服务于远景粗化或阻滞粗化的邻块 `TransitionSpec` 更新，用于粗化/细化公平槽位配比。
    is_coarsening: bool,
}

type L0NeighborSlots = [Option<Arc<ChunkData>>; 27];

/// 同步构建 `L0` 区块时中心块可读的 `3×3×3` 邻域采集结果（`slots[13]` 必然非空）；
/// 中心块自身故障或首次读盘失败时由调用入口返回 `None`，严禁进入构网提取。
struct ReadySyncL0Neighborhood {
    slots: L0NeighborSlots,
    neighbor_faulted: bool,
}

/// 单个 `L0` 区块的跨消费者共享几何槽位（仅存放完整 `3×3×3` 健康邻域认证通过的有效 `Arc<SurfaceGeometry>`，
/// 与 `WorldCollider` 严格 1:1 对齐；故障降级视觉绝不进入本表）。
#[derive(Debug, Clone)]
struct L0GeometrySlot {
    geometry: Arc<SurfaceGeometry>,
    stamp: L0GeometryStamp,
    visual_held: bool,
    physics_held: bool,
}

#[cfg(test)]
struct L0MeshPauseState {
    spawned: usize,
    entered: bool,
    released: bool,
    sent: bool,
    sent_count: usize,
}

#[cfg(test)]
struct L0MeshPauseGate {
    state: std::sync::Mutex<L0MeshPauseState>,
    cvar: std::sync::Condvar,
}

#[cfg(test)]
impl L0MeshPauseGate {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(L0MeshPauseState {
                spawned: 0,
                entered: false,
                released: false,
                sent: false,
                sent_count: 0,
            }),
            cvar: std::sync::Condvar::new(),
        }
    }

    fn on_spawned(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.spawned += 1;
        self.cvar.notify_all();
    }

    fn on_enter_and_wait(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.entered = true;
        self.cvar.notify_all();
        while !guard.released {
            guard = self.cvar.wait(guard).unwrap();
        }
    }

    fn on_sent(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.sent = true;
        guard.sent_count += 1;
        self.cvar.notify_all();
    }

    fn spawned_count(&self) -> usize {
        self.state.lock().unwrap().spawned
    }

    fn wait_entered(&self) {
        let mut guard = self.state.lock().unwrap();
        while !guard.entered {
            guard = self.cvar.wait(guard).unwrap();
        }
    }

    fn release(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.released = true;
        self.cvar.notify_all();
    }

    fn wait_sent(&self) {
        let mut guard = self.state.lock().unwrap();
        while !guard.sent {
            guard = self.cvar.wait(guard).unwrap();
        }
    }

    fn wait_all_sent(&self) {
        let mut guard = self.state.lock().unwrap();
        while guard.sent_count < guard.spawned {
            guard = self.cvar.wait(guard).unwrap();
        }
    }
}

#[cfg(test)]
struct L0MeshTestHook {
    counts: std::sync::Mutex<HashMap<ChunkCoord, usize>>,
    gates: std::sync::Mutex<HashMap<ChunkCoord, Arc<L0MeshPauseGate>>>,
}

#[cfg(test)]
impl L0MeshTestHook {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            counts: std::sync::Mutex::new(HashMap::new()),
            gates: std::sync::Mutex::new(HashMap::new()),
        })
    }

    fn install_gate(&self, coord: ChunkCoord) -> Arc<L0MeshPauseGate> {
        let gate = Arc::new(L0MeshPauseGate::new());
        self.gates.lock().unwrap().insert(coord, Arc::clone(&gate));
        gate
    }

    fn record_build(&self, coord: ChunkCoord) {
        *self.counts.lock().unwrap().entry(coord).or_insert(0) += 1;
    }

    fn gate_for(&self, coord: ChunkCoord) -> Option<Arc<L0MeshPauseGate>> {
        self.gates.lock().unwrap().get(&coord).cloned()
    }

    fn build_count(&self, coord: ChunkCoord) -> usize {
        self.counts
            .lock()
            .unwrap()
            .get(&coord)
            .copied()
            .unwrap_or(0)
    }
}

/// 单个世代（`hot` 或 `warm`）的条目上限；双世代总上限为 `2 * NODE_SHELL_CACHE_HALF_CAP`。
///
/// 正常 `Medium` 质量（`max_lod = 4, root_radius = 8`）的活跃节点远低于 `half_cap`，
/// `warm` 保持空表零分配；在极端大视距或 `High` 质量下仍严格保证总条目不超过 `65_536`。
const NODE_SHELL_CACHE_HALF_CAP: usize = 32_768;
const NODE_BOX_CACHE_HALF_CAP: usize = 16_384;

type VoxelBoxCacheKey = ([i64; 3], [i64; 3]);

/// 双世代有界程序化节点与边界盒分类缓存。
///
/// - 节点缓存存储不可变 `TerrainGenerator` 配置下的非平凡 `MacroShellClass`（供 `Full`/`MacroShell` 共享复用）；
/// - 边界盒缓存存储 `is_authoritative_box_uniform_surface_free` 在 `Full` 域（含边带）的过渡面/棱盒分类；
/// - 全局空天/极深岩在 O(1) 解析早退处直接返回而不占缓存槽位；
/// - `LodTree` 根网格变化或清空时同步按活跃根范围（外扩 `L0` 余量）回收离窗条目，
///   确保长距离单向移动与极端视距下总条目严格有界。
#[derive(Default)]
struct NodeShellCache {
    hot: FastHashMap<LodCoord, MacroShellClass>,
    warm: FastHashMap<LodCoord, MacroShellClass>,
    box_hot: FastHashMap<VoxelBoxCacheKey, RegionClass>,
    box_warm: FastHashMap<VoxelBoxCacheKey, RegionClass>,
    last_roots: Option<RootGridBounds>,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
    #[cfg(test)]
    analytic_shortcuts: u64,
    #[cfg(test)]
    box_hits: u64,
    #[cfg(test)]
    box_misses: u64,
}

impl NodeShellCache {
    #[inline]
    fn classify_lod_node(
        &mut self,
        generator: &TerrainGenerator,
        node: LodCoord,
        mode: TerrainFieldMode,
    ) -> RegionClass {
        let shell = self.classify_macro_shell(generator, node);
        generator.region_class_for_lod_macro_shell(node, shell, mode)
    }

    #[inline]
    fn classify_voxel_box_full(
        &mut self,
        generator: &TerrainGenerator,
        min_v: [i128; 3],
        max_excl_v: [i128; 3],
    ) -> RegionClass {
        let max_incl_v = [max_excl_v[0] - 1, max_excl_v[1] - 1, max_excl_v[2] - 1];
        let (Ok(x0), Ok(y0), Ok(z0), Ok(x1), Ok(y1), Ok(z1)) = (
            i64::try_from(min_v[0]),
            i64::try_from(min_v[1]),
            i64::try_from(min_v[2]),
            i64::try_from(max_incl_v[0]),
            i64::try_from(max_incl_v[1]),
            i64::try_from(max_incl_v[2]),
        ) else {
            return generator
                .try_classify_voxel_box_full_analytic(min_v, max_excl_v)
                .unwrap_or_else(|| generator.classify_voxel_box_full_local(min_v, max_excl_v));
        };
        let key = ([x0, y0, z0], [x1, y1, z1]);
        if let Some(&class) = self.box_hot.get(&key) {
            #[cfg(test)]
            {
                self.box_hits += 1;
            }
            return class;
        }
        if let Some(class) = generator.try_classify_voxel_box_full_analytic(min_v, max_excl_v) {
            #[cfg(test)]
            {
                self.analytic_shortcuts += 1;
            }
            return class;
        }
        if let Some(class) = self.box_warm.remove(&key) {
            #[cfg(test)]
            {
                self.box_hits += 1;
            }
            self.insert_box(key, class);
            return class;
        }
        #[cfg(test)]
        {
            self.box_misses += 1;
        }
        let class = generator.classify_voxel_box_full_local(min_v, max_excl_v);
        self.insert_box(key, class);
        class
    }

    #[inline]
    fn classify_macro_shell(
        &mut self,
        generator: &TerrainGenerator,
        node: LodCoord,
    ) -> MacroShellClass {
        if let Some(&shell) = self.hot.get(&node) {
            #[cfg(test)]
            {
                self.hits += 1;
            }
            return shell;
        }
        if let Some(shell) = generator.try_classify_macro_shell_lod_node_analytic(node) {
            #[cfg(test)]
            {
                self.analytic_shortcuts += 1;
            }
            return shell;
        }
        if let Some(shell) = self.warm.remove(&node) {
            #[cfg(test)]
            {
                self.hits += 1;
            }
            self.insert(node, shell);
            return shell;
        }
        #[cfg(test)]
        {
            self.misses += 1;
        }
        let shell = generator.classify_macro_shell_lod_node_local(node);
        self.insert(node, shell);
        shell
    }

    #[inline]
    fn insert(&mut self, node: LodCoord, shell: MacroShellClass) {
        if self.hot.len() >= NODE_SHELL_CACHE_HALF_CAP {
            self.warm = std::mem::take(&mut self.hot);
        }
        self.hot.insert(node, shell);
    }

    #[inline]
    fn insert_box(&mut self, key: VoxelBoxCacheKey, class: RegionClass) {
        if self.box_hot.len() >= NODE_BOX_CACHE_HALF_CAP {
            self.box_warm = std::mem::take(&mut self.box_hot);
        }
        self.box_hot.insert(key, class);
    }

    fn sync_roots(&mut self, roots: Option<RootGridBounds>) {
        if self.last_roots == roots {
            return;
        }
        self.last_roots = roots;
        match roots {
            None => {
                self.hot.clear();
                self.warm.clear();
                self.box_hot.clear();
                self.box_warm.clear();
            }
            Some(bounds) => {
                self.hot
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                self.warm
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                self.box_hot
                    .retain(|&(lo, hi), _| bounds.overlaps_voxel_box_with_l0_margin(lo, hi, 2));
                self.box_warm
                    .retain(|&(lo, hi), _| bounds.overlaps_voxel_box_with_l0_margin(lo, hi, 2));
            }
        }
    }

    fn clear(&mut self) {
        self.hot.clear();
        self.warm.clear();
        self.box_hot.clear();
        self.box_warm.clear();
        self.last_roots = None;
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.hot.len() + self.warm.len()
    }

    #[cfg(test)]
    fn box_len(&self) -> usize {
        self.box_hot.len() + self.box_warm.len()
    }

    #[cfg(test)]
    fn reset_counters(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.analytic_shortcuts = 0;
        self.box_hits = 0;
        self.box_misses = 0;
    }
}

/// 单一权威内存驻留与 Rayon 异步流式加载/构网调度器（L0–L4 八叉树 SSE LOD）。
pub struct WorldStreamer {
    generator: TerrainGenerator,
    node_shell_cache: RefCell<NodeShellCache>,
    content: Arc<ContentRegistry>,
    config: StreamerConfig,
    storage: Option<Arc<WorldStorage>>,
    /// 解耦于视觉渲染切分的唯一稀疏体素权威目录与区域单态/活跃位摘要树。
    vdb: VdbVolume,
    /// 当前已物化在 `vdb` 中的 L0 区块坐标集合（含折叠回均匀 `AIR` 的页，避免与未加载程序化区块混淆）。
    vdb_present: HashSet<ChunkCoord>,
    /// 离开视觉 L0 驻留表但因无持久化或尚未确认刷盘而保活于 `vdb` 中的稀疏脏块集合。
    vdb_cold_retained: HashSet<ChunkCoord>,
    /// 持久化历史脏索引（与当前区域是否存在未折叠非空表面严格区分）。
    persisted_dirty: HashSet<ChunkCoord>,
    /// 当前确实偏离程序化基线均匀态（含未折叠表面、液体变化或故障保守标记）的活跃脏 L0 区块集合。
    active_dirty_l0: HashSet<ChunkCoord>,
    /// 仅追踪自然列或方块列偏离程序化基线（可能影响固体表面几何）的活跃脏 L0 区块集合；
    /// 纯液体列变化不入此集合，避免在纯水/纯空气区域误判存在固体表面并触发无效构网。
    active_surface_dirty_l0: HashSet<ChunkCoord>,
    /// 视觉驻留 L0 体素块（`visual_l0 ∪ hysteresis_l0`），同步驱动光照与驻留统计。
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 纯数据供给块缓存（`D \ chunks`）：仅服务于构网 `3×3×3` 输入闭包，不入光照/碰撞/网格/GPU，
    /// 对应构网需求全部派发或撤销后立即按引用计数回收。
    l0_supply_chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 已向 `supply_refcounts` 登记 `3×3×3` 数据闭包的待构网目标块集合（与 `supply_refcounts` 严格对称）。
    l0_mesh_closures: HashSet<ChunkCoord>,
    /// 数据供给引用计数：每个在 `l0_mesh_closures` 中的块为其 27 邻域各贡献 `+1`。
    supply_refcounts: HashMap<ChunkCoord, u32>,
    faulted_chunks: HashMap<ChunkCoord, String>,
    last_synced_storage_fault_seq: u64,
    last_evict_flushed_seq: u64,
    light: LightWorld,
    pending_light_dirty: Vec<ChunkCoord>,
    uniform_chunks: usize,
    mixed_chunks: usize,
    total_chunk_bytes: usize,
    view: Option<LodViewParams>,
    near_field_anchor: Option<[f32; 3]>,
    focus_chunk: ChunkCoord,
    lod_quality: LodQuality,
    lod_tree: LodTree,
    next_ticket: u64,
    /// 仅稀疏记录影响表面几何的权威体素输入版本号（未修改基线块隐式为 `0`，零内存开销）。
    surface_input_revs: HashMap<ChunkCoord, u64>,
    next_surface_input_rev: u64,
    /// 物理/交互消费者当前保活（含异步单飞等待中）的 `L0` 几何需求位图（`G` 的物理分量；按消费者位独立保活/释放）。
    physics_l0_demand: HashMap<ChunkCoord, u8>,
    /// 步行移动扫掠消费者当前活跃保活的 `L0` 区块集合（离开扫掠范围即刻释放，绝不退化为常驻球）。
    walk_l0_demand: HashSet<ChunkCoord>,
    /// 瞄准射线消费者当前活跃保活的 `L0` 区块集合（离开射线范围即刻释放，与步行需求互不覆盖）。
    raycast_l0_demand: HashSet<ChunkCoord>,
    /// 高优先级 `L0` 构网目标集合（物理合并请求优先派发）。
    priority_l0_mesh: HashSet<ChunkCoord>,
    /// 跨视觉渲染与物理碰撞的唯一完整有效 `L0` 共享几何表（仅完整 27 邻域认证结果，与 `collider` 1:1 同步）。
    l0_geometries: HashMap<ChunkCoord, L0GeometrySlot>,
    pending_gen: Vec<(bool, i128, ChunkCoord)>,
    pending_gen_set: HashSet<ChunkCoord>,
    priority_gen: HashSet<ChunkCoord>,
    in_flight_gen: HashMap<ChunkCoord, u64>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    in_flight_mesh: HashMap<ChunkCoord, InFlightL0Mesh>,
    pending_lod: PendingLodQueue,
    in_flight_lod: HashMap<LodCoord, InFlightLodMesh>,
    /// 按 LOD 层级分桶的唯一权威已交付节点表（统一封装 `DeliveryKey` 与 `non_empty` 标记）。
    delivered: [HashMap<ChunkCoord, DeliveredNode>; LOD_LEVEL_COUNT],
    /// 稀疏脏块 16×16 天光列遮挡缓存（供 `#76` 天光列顶解耦在未驻留脏块列上 O(1) 复用，编辑/撤销/折叠时失效）。
    dirty_sky_col_blocked: HashMap<ChunkCoord, [u64; 4]>,
    hysteresis_l0: HashSet<ChunkCoord>,
    /// 等待原子换挡栅栏的唯一权威暂存网格表（网格与完整 `DeliveryKey` 不可分割）。
    staged_meshes: HashMap<LodCoord, StagedNode>,
    stale_delivered: HashSet<LodCoord>,
    /// 每个粗祖先当前覆盖的 `stale_delivered` 严格后代计数（替代每帧全表重建 `stale_ancestors`）。
    stale_ancestor_counts: HashMap<LodCoord, u32>,
    /// `stale_delivered` 中当前处于空覆盖（`!delivered_non_empty`）的粗节点候选子集，供空祖先退场增量检查。
    empty_stale_refine_candidates: HashSet<LodCoord>,
    /// 当前在屏且期望 `TransitionSpec` 与已交付 `DeliveryKey` 不一致的粗节点增量集合。
    pending_spec_updates: HashSet<LodCoord>,
    /// 由真实换挡依赖图前向传播得到的粗化优先级映射（覆盖直接粗化节点及多跳传递 `UpdateSpec` 依赖）。
    coarsening_priorities: HashMap<LodCoord, u8>,
    /// 粗化优先级映射脏标志；仅在 `stale_ancestor_counts` 或 `pending_spec_updates` 变化时按需重算。
    coarsening_priorities_dirty: bool,
    #[cfg(test)]
    coarsening_priority_rebuilds: usize,
    #[cfg(test)]
    last_cut_diff: crate::lod_tree::LodCutDiff,
    /// `coarsen` 与 `regular` 在途数相等时的轮转偏好位，确保单槽/小并发下双队列交替推进不饿死任一侧。
    next_lod_prefer_coarsen: bool,
    /// 增量过渡脏队列与单跳阻塞等待索引（替代 `flush_ready_transitions` 每帧全表重扫）。
    transitions: TransitionDirtyState,
    /// 等待在下次 `poll()` 统一发射的已卸载光照区块集合（若同一区块在 `poll()` 前重载则自动取消）。
    pending_light_unloads: HashSet<ChunkCoord>,
    collider: WorldCollider,
    empty_geometry: Arc<SurfaceGeometry>,
    mesh_cache: MeshLruCache,
    lod_overlay: LodOverlay,
    done_tx: Sender<WorkerDone>,
    done_rx: Receiver<WorkerDone>,
    #[cfg(test)]
    mesh_test_hook: Option<Arc<L0MeshTestHook>>,
}

impl WorldStreamer {
    #[must_use]
    pub fn new(generator: TerrainGenerator, config: StreamerConfig) -> Self {
        let (done_tx, done_rx) = mpsc::channel();
        let content = ContentRegistry::builtin_core_arc();
        let vdb = VdbVolume::new(content.emissive_rules());
        Self {
            generator,
            node_shell_cache: RefCell::new(NodeShellCache::default()),
            content,
            config: StreamerConfig {
                max_in_flight_gen: config.max_in_flight_gen.max(1),
                max_in_flight_mesh: config.max_in_flight_mesh.max(1),
                unload_hysteresis: config.unload_hysteresis.max(0),
                max_lod: config.max_lod.min(MAX_LOD_LEVEL),
            },
            storage: None,
            vdb,
            vdb_present: HashSet::new(),
            vdb_cold_retained: HashSet::new(),
            persisted_dirty: HashSet::new(),
            active_dirty_l0: HashSet::new(),
            active_surface_dirty_l0: HashSet::new(),
            chunks: HashMap::new(),
            l0_supply_chunks: HashMap::new(),
            l0_mesh_closures: HashSet::new(),
            supply_refcounts: HashMap::new(),
            faulted_chunks: HashMap::new(),
            last_synced_storage_fault_seq: 0,
            last_evict_flushed_seq: 0,
            light: LightWorld::new(),
            pending_light_dirty: Vec::new(),
            uniform_chunks: 0,
            mixed_chunks: 0,
            total_chunk_bytes: 0,
            view: None,
            near_field_anchor: None,
            focus_chunk: ChunkCoord::default(),
            lod_quality: LodQuality::default(),
            lod_tree: LodTree::default(),
            next_ticket: 0,
            surface_input_revs: HashMap::new(),
            next_surface_input_rev: 1,
            physics_l0_demand: HashMap::new(),
            walk_l0_demand: HashSet::new(),
            raycast_l0_demand: HashSet::new(),
            priority_l0_mesh: HashSet::new(),
            l0_geometries: HashMap::new(),
            pending_gen: Vec::new(),
            pending_gen_set: HashSet::new(),
            priority_gen: HashSet::new(),
            in_flight_gen: HashMap::new(),
            needs_mesh: HashSet::new(),
            ready_mesh: HashSet::new(),
            in_flight_mesh: HashMap::new(),
            pending_lod: PendingLodQueue::default(),
            in_flight_lod: HashMap::new(),
            delivered: std::array::from_fn(|_| HashMap::new()),
            dirty_sky_col_blocked: HashMap::new(),
            hysteresis_l0: HashSet::new(),
            staged_meshes: HashMap::new(),
            stale_delivered: HashSet::new(),
            stale_ancestor_counts: HashMap::new(),
            empty_stale_refine_candidates: HashSet::new(),
            pending_spec_updates: HashSet::new(),
            coarsening_priorities: HashMap::new(),
            coarsening_priorities_dirty: false,
            #[cfg(test)]
            coarsening_priority_rebuilds: 0,
            #[cfg(test)]
            last_cut_diff: crate::lod_tree::LodCutDiff::default(),
            next_lod_prefer_coarsen: true,
            transitions: TransitionDirtyState::default(),
            pending_light_unloads: HashSet::new(),
            collider: WorldCollider::new(),
            empty_geometry: Arc::new(SurfaceGeometry::default()),
            mesh_cache: MeshLruCache::new(DEFAULT_MESH_LRU_MAX_ENTRIES, DEFAULT_MESH_LRU_MAX_BYTES),
            lod_overlay: LodOverlay::default(),
            done_tx,
            done_rx,
            #[cfg(test)]
            mesh_test_hook: None,
        }
    }

    #[must_use]
    pub fn with_storage(
        generator: TerrainGenerator,
        config: StreamerConfig,
        storage: Arc<WorldStorage>,
    ) -> Self {
        let mut streamer = Self::new(generator, config);
        let stored_coords = storage.dirty_coords();
        let uniform_stored = storage.peek_uniform_chunks(&stored_coords);
        let mut active_stored = Vec::new();
        for &coord in &stored_coords {
            streamer.persisted_dirty.insert(coord);
            // 与运行时折叠共用同一基线判据：
            // - 全三列均与基线一致的均匀块不注册为活跃脏块；
            // - 仅液体列变化而 (natural, block) 均匀匹配基线的块保留在 active_dirty_l0，但不入 active_surface_dirty_l0。
            if let Some(&summary) = uniform_stored.get(&coord) {
                if summary
                    .full
                    .is_some_and(|uni| streamer.uniform_matches_baseline(coord, uni))
                {
                    continue;
                }
                streamer.active_dirty_l0.insert(coord);
                active_stored.push(coord);
                if !streamer.solid_uniform_matches_baseline(coord, summary.solid) {
                    streamer.active_surface_dirty_l0.insert(coord);
                }
            } else {
                streamer.active_dirty_l0.insert(coord);
                streamer.active_surface_dirty_l0.insert(coord);
                active_stored.push(coord);
            }
        }
        streamer
            .lod_overlay
            .register_stored_coords(&active_stored, streamer.config.max_lod);
        streamer.storage = Some(storage);
        streamer
    }

    /// 绑定当前世界的内容注册表（同步重刷 `VdbVolume` 自发光摘要与已驻留块光照摘要）。
    #[must_use]
    pub fn with_content(mut self, content: Arc<ContentRegistry>) -> Self {
        self.content = content;
        self.vdb.rebuild_summaries(self.content.emissive_rules());
        self.dirty_sky_col_blocked.clear();
        if !self.chunks.is_empty() {
            let mut dirty = Vec::with_capacity(self.chunks.len());
            for (&coord, data) in &self.chunks {
                let summary = ChunkLightSummary::extract(data, &self.content);
                if self.light.upsert_summary(coord, summary) {
                    dirty.push(coord);
                }
            }
            let _ = self.relight_dirty_chunks(&dirty);
        }
        self
    }

    /// 统一天光求解入口：通过真 3D 宏壳与 `VdbVolume` 摘要共同计算未驻留上方列的天光遮挡基线，
    /// 彻底解耦 `LightWorld` 列顶入射与视觉 `L0` 驻留。
    pub(super) fn relight_dirty_chunks(&mut self, dirty_coords: &[ChunkCoord]) -> Vec<ChunkCoord> {
        if dirty_coords.is_empty() {
            return Vec::new();
        }
        let generator = self.generator;
        let vdb = &self.vdb;
        let vdb_present = &self.vdb_present;
        let chunks = &self.chunks;
        let supply = &self.l0_supply_chunks;
        let faulted_chunks = &self.faulted_chunks;
        let storage = self.storage.as_deref();
        let overlay = &self.lod_overlay;
        let dirty_cache = &mut self.dirty_sky_col_blocked;
        let mut newly_faulted: Vec<(ChunkCoord, String)> = Vec::new();

        let relit = self.light.relight_dirty_with_sky_occlusion(
            dirty_coords,
            |cx, cz, y_lo, y_hi_incl, beam| {
                let mut blocked = [0_u64; 4];
                let dirty_ys = overlay.dirty_ys_in_col(cx, cz);
                let mut unbacked_dirty_ys: Vec<i64> = Vec::new();

                // 1. 先叠加未驻留区间内的 VdbVolume / 热缓存 / 持久化脏块遮挡：
                //    优先 O(1) 复用缓存与 VdbVolume 区域单态摘要；故障块一律保守按全不透明遮挡并保留故障语义。
                for &cy in dirty_ys {
                    if cy < y_lo || y_hi_incl.is_some_and(|hi| cy > hi) {
                        continue;
                    }
                    let c = ChunkCoord::new(cx, cy, cz);
                    let mask = if faulted_chunks.contains_key(&c)
                        || storage.is_some_and(|s| s.is_chunk_faulted(c))
                    {
                        [u64::MAX; 4]
                    } else if let Some(&cached) = dirty_cache.get(&c) {
                        cached
                    } else if vdb_present.contains(&c) {
                        let computed = if let Some(origin) = c.origin_voxel() {
                            match vdb
                                .query_region_summary(origin, voxel::CHUNK_EDGE.into())
                                .state
                            {
                                voxel::RegionState::Empty => [0; 4],
                                voxel::RegionState::Solid(sample) => {
                                    if sample.block.0 != 0 || sample.natural.is_inside() {
                                        [u64::MAX; 4]
                                    } else {
                                        [0; 4]
                                    }
                                }
                                voxel::RegionState::Mixed => {
                                    let data = vdb.get_chunk32(c);
                                    ChunkLightSummary::extract_col_blocked(&data)
                                }
                            }
                        } else {
                            [0; 4]
                        };
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(data) = chunks.get(&c).or_else(|| supply.get(&c)) {
                        let computed = ChunkLightSummary::extract_col_blocked(data);
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(data) = overlay.get_cached_chunk(c) {
                        let computed = ChunkLightSummary::extract_col_blocked(&data);
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(store) = storage {
                        match store.load_chunk(c) {
                            Ok(Some(data)) => {
                                let computed = ChunkLightSummary::extract_col_blocked(&data);
                                dirty_cache.insert(c, computed);
                                computed
                            }
                            Ok(None) => {
                                // 盘上无该脏块覆写：交由下方程序化地形遮挡判定，绝不静默跳过该层。
                                unbacked_dirty_ys.push(cy);
                                [0; 4]
                            }
                            Err(err) => {
                                newly_faulted.push((c, err.to_string()));
                                [u64::MAX; 4]
                            }
                        }
                    } else {
                        unbacked_dirty_ys.push(cy);
                        [0; 4]
                    };
                    for (dst, &m) in blocked.iter_mut().zip(mask.iter()) {
                        *dst |= m;
                    }
                    if (beam[0] & !blocked[0]) == 0
                        && (beam[1] & !blocked[1]) == 0
                        && (beam[2] & !blocked[2]) == 0
                        && (beam[3] & !blocked[3]) == 0
                    {
                        return blocked;
                    }
                }

                // 2. 对剩余仍透光的 1.0m 列，由消费方无关的真 3D 宏壳与程序化地形场计算未脏区间遮挡。
                let remaining = [
                    beam[0] & !blocked[0],
                    beam[1] & !blocked[1],
                    beam[2] & !blocked[2],
                    beam[3] & !blocked[3],
                ];
                let effective_dirty_storage: Vec<i64>;
                let effective_dirty_ys: &[i64] = if unbacked_dirty_ys.is_empty() {
                    dirty_ys
                } else {
                    effective_dirty_storage = dirty_ys
                        .iter()
                        .copied()
                        .filter(|y| !unbacked_dirty_ys.contains(y))
                        .collect();
                    &effective_dirty_storage
                };
                let proc_blocked = generator.column_procedural_sky_blocked_mask(
                    cx,
                    cz,
                    y_lo,
                    y_hi_incl,
                    effective_dirty_ys,
                    remaining,
                );
                for (dst, &m) in blocked.iter_mut().zip(proc_blocked.iter()) {
                    *dst |= m;
                }
                blocked
            },
        );
        for (fc, reason) in newly_faulted {
            self.dirty_sky_col_blocked.remove(&fc);
            self.record_faulted_chunk_and_refresh_neighbors(fc, reason);
        }
        relit
    }

    #[inline]
    pub(super) fn update_near_field_anchor(&mut self, camera_pos: [f32; 3]) -> bool {
        match self.near_field_anchor {
            Some(anchor) => {
                let dx = camera_pos[0] - anchor[0];
                let dy = camera_pos[1] - anchor[1];
                let dz = camera_pos[2] - anchor[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > NEAR_FIELD_ANCHOR_HYSTERESIS_M * NEAR_FIELD_ANCHOR_HYSTERESIS_M {
                    self.near_field_anchor = Some(camera_pos);
                    true
                } else {
                    false
                }
            }
            None => {
                self.near_field_anchor = Some(camera_pos);
                true
            }
        }
    }

    #[inline]
    pub(super) fn is_box_in_near_field(anchor: [f32; 3], min_m: [f32; 3], max_m: [f32; 3]) -> bool {
        let mut d2 = 0.0_f32;
        for axis in 0..3 {
            let p = anchor[axis];
            let delta = if p < min_m[axis] {
                min_m[axis] - p
            } else if p > max_m[axis] {
                p - max_m[axis]
            } else {
                0.0
            };
            d2 += delta * delta;
        }
        d2 <= NEAR_FIELD_FULL_RADIUS_M * NEAR_FIELD_FULL_RADIUS_M
    }

    #[inline]
    pub(super) fn lod_bounds_m(lod: LodCoord) -> ([f32; 3], [f32; 3]) {
        let size = CHUNK_SIZE_METERS * (1_u32 << lod.level) as f32;
        let min = [
            lod.coord.x as f32 * size,
            lod.coord.y as f32 * size,
            lod.coord.z as f32 * size,
        ];
        (min, [min[0] + size, min[1] + size, min[2] + size])
    }

    #[inline]
    pub(super) fn is_lod_in_near_field(&self, lod: LodCoord) -> bool {
        let Some(anchor) = self.near_field_anchor else {
            return true;
        };
        let (min_m, max_m) = Self::lod_bounds_m(lod);
        Self::is_box_in_near_field(anchor, min_m, max_m)
    }

    /// 计算任意 LOD 节点当前应使用的地形场求值域：
    /// - 仅玩家近身完整域（含物理需求）、`max_lod == 0` 模式或含 `VdbVolume` 脏块覆盖区使用 `Full`；
    /// - 其余远景宏壳域全层 `L0..L4` 统一使用 `MacroShell`（深腹封洞）。
    #[inline]
    pub(super) fn desired_lod_field_mode(&self, lod: LodCoord) -> TerrainFieldMode {
        let max_lod = self.view.map_or(self.config.max_lod, |v| v.max_lod);
        if max_lod == 0 || !self.generator.config().caves {
            return TerrainFieldMode::Full;
        }
        if self.lod_overlay.has_dirty_in_node(lod) || self.is_lod_in_near_field(lod) {
            return TerrainFieldMode::Full;
        }
        if lod.level == 0
            && (self.physics_l0_demand.contains_key(&lod.coord)
                || self.lod_overlay.has_dirty_in_l0_neighborhood(lod.coord))
        {
            return TerrainFieldMode::Full;
        }
        TerrainFieldMode::default_macro_shell()
    }

    #[inline]
    pub(super) fn classify_lod_node_cached(
        &self,
        node: LodCoord,
        mode: TerrainFieldMode,
    ) -> RegionClass {
        self.node_shell_cache
            .borrow_mut()
            .classify_lod_node(&self.generator, node, mode)
    }

    #[inline]
    pub(super) fn classify_voxel_box_full_cached(
        &self,
        min_v: [i128; 3],
        max_excl_v: [i128; 3],
    ) -> RegionClass {
        self.node_shell_cache.borrow_mut().classify_voxel_box_full(
            &self.generator,
            min_v,
            max_excl_v,
        )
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
        let class = self.classify_lod_node_cached(LodCoord::l0(coord), TerrainFieldMode::Full);
        self.generator.uniform_sample_for_class(class)
    }

    /// 判定视觉 `L0` 区块是否被远景宏壳深腹剪枝为 `AlwaysSolid`（零体素生成、零构网、零显存）。
    #[inline]
    pub(super) fn is_l0_deep_interior_pruned(&self, coord: ChunkCoord) -> bool {
        let mode = self.desired_lod_field_mode(LodCoord::l0(coord));
        if !matches!(mode, TerrainFieldMode::MacroShell { .. }) {
            return false;
        }
        if self.is_chunk_faulted(coord)
            || self.neighborhood_faulted_mask(coord) != 0
            || self.physics_l0_demand.contains_key(&coord)
        {
            return false;
        }
        self.classify_lod_node_cached(LodCoord::l0(coord), mode)
            .is_solid()
    }

    /// 判定远景未编辑 `L0` 区块是否应走纯表壳视觉构网路径（`MacroShell` 域且确含被封死的深腹洞穴）。
    #[inline]
    pub(super) fn use_l0_macro_shell_mesh(&self, coord: ChunkCoord) -> bool {
        let lod = LodCoord::l0(coord);
        let TerrainFieldMode::MacroShell {
            cave_mouth_depth_voxels,
        } = self.desired_lod_field_mode(lod)
        else {
            return false;
        };
        if self.is_chunk_faulted(coord)
            || self.physics_l0_demand.contains_key(&coord)
            || self.neighborhood_faulted_mask(coord) != 0
        {
            return false;
        }
        self.generator
            .may_have_deep_caves_beyond_mouth(lod, cave_mouth_depth_voxels)
    }

    /// 只读访问稀疏体素权威目录（用于查询 `memory_breakdown`、`generation`、`emissive_rules` 等）。
    #[must_use]
    pub const fn vdb(&self) -> &VdbVolume {
        &self.vdb
    }

    /// 返回当前稀疏体素目录 `VdbVolume` 的完整内存分解统计。
    #[must_use]
    pub fn vdb_memory_breakdown(&self) -> MemoryBreakdown {
        self.vdb.memory_breakdown()
    }

    /// 查询指定 L0 区块是否存在于持久化历史脏索引（无论其后续是否已恢复为纯空气或基线均匀态）。
    #[must_use]
    pub fn has_persisted_dirty(&self, coord: ChunkCoord) -> bool {
        self.persisted_dirty.contains(&coord)
    }

    /// 查询指定 LOD 节点（含构网边带）当前是否包含未折叠的活跃偏离基线脏块。
    #[must_use]
    pub fn has_active_dirty_in_node(&self, coord: LodCoord) -> bool {
        self.lod_overlay.has_dirty_in_node(coord)
    }

    #[must_use]
    pub fn light_sample_at(&self, coord: ChunkCoord, cell: [usize; 3]) -> Option<[u8; 4]> {
        self.light.sample_cell(coord, cell)
    }

    /// 提取已加载 L0 区块的 GPU 3D 光照体切片（供环形窗口滚动时按需补齐已驻留区块）。
    #[must_use]
    pub fn build_light_tile(&self, coord: ChunkCoord) -> Option<LightChunkUpdate> {
        self.light.build_tile_update(coord)
    }

    #[must_use]
    pub fn light_heap_bytes(&self) -> usize {
        self.light.heap_bytes()
    }

    #[must_use]
    pub const fn generator(&self) -> &TerrainGenerator {
        &self.generator
    }

    #[must_use]
    pub fn storage(&self) -> Option<&Arc<WorldStorage>> {
        self.storage.as_ref()
    }

    #[must_use]
    pub fn storage_stats(&self) -> Option<StorageStats> {
        self.storage.as_deref().map(WorldStorage::stats)
    }

    pub fn flush_storage(&self) -> std::io::Result<()> {
        if let Some(storage) = self.storage.as_deref() {
            storage.flush()?;
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        Ok(())
    }

    /// 单笔 ACID 事务提交全部待落盘地形脏块、`WorldMeta`（含玩家位姿/朝向/移动模式）与可选 `PlayerProfile`（游玩模式/背包/快捷栏）。
    pub fn save_snapshot(
        &self,
        meta: crate::storage::WorldMeta,
        player: Option<&crate::inventory::PlayerProfile>,
    ) -> std::io::Result<()> {
        if let Some(storage) = self.storage.as_deref() {
            storage.commit_snapshot(meta, player)?;
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        Ok(())
    }

    #[must_use]
    pub fn is_chunk_faulted(&self, coord: ChunkCoord) -> bool {
        self.faulted_chunks.contains_key(&coord)
            || self
                .storage
                .as_deref()
                .is_some_and(|s| s.is_chunk_faulted(coord))
    }

    #[must_use]
    pub fn faulted_chunks(&self) -> Vec<(ChunkCoord, String)> {
        let mut out: Vec<(ChunkCoord, String)> = self
            .faulted_chunks
            .iter()
            .map(|(&c, r)| (c, r.clone()))
            .collect();
        if let Some(storage) = self.storage.as_deref() {
            for (c, r) in storage.faulted_chunks() {
                if !self.faulted_chunks.contains_key(&c) {
                    out.push((c, r));
                }
            }
        }
        out.sort_unstable_by_key(|(c, _)| (c.z, c.y, c.x));
        out
    }

    pub fn shutdown_storage(&self) -> std::io::Result<()> {
        self.storage
            .as_deref()
            .map_or(Ok(()), WorldStorage::flush_and_shutdown)
    }

    fn teardown_channels_and_take_storage(&mut self) -> Option<Arc<WorldStorage>> {
        self.view = None;
        self.lod_tree.clear();
        self.node_shell_cache.borrow_mut().clear();
        self.hysteresis_l0.clear();
        self.l0_supply_chunks.clear();
        self.l0_mesh_closures.clear();
        self.supply_refcounts.clear();
        self.physics_l0_demand.clear();
        self.walk_l0_demand.clear();
        self.raycast_l0_demand.clear();
        self.priority_l0_mesh.clear();
        self.pending_gen.clear();
        self.pending_gen_set.clear();
        self.priority_gen.clear();
        self.in_flight_gen.clear();
        self.needs_mesh.clear();
        self.ready_mesh.clear();
        self.in_flight_mesh.clear();
        self.pending_lod.clear();
        self.in_flight_lod.clear();
        for bucket in &mut self.delivered {
            bucket.clear();
        }
        self.staged_meshes.clear();
        self.stale_delivered.clear();
        self.stale_ancestor_counts.clear();
        self.empty_stale_refine_candidates.clear();
        self.pending_spec_updates.clear();
        self.coarsening_priorities.clear();
        self.coarsening_priorities_dirty = false;
        #[cfg(test)]
        {
            self.coarsening_priority_rebuilds = 0;
            self.last_cut_diff = crate::lod_tree::LodCutDiff::default();
        }
        self.next_lod_prefer_coarsen = true;
        self.transitions.clear();
        self.pending_light_dirty.clear();
        self.pending_light_unloads.clear();
        self.l0_geometries.clear();
        self.collider.clear();
        self.mesh_cache.clear();
        self.surface_input_revs.clear();

        let (dummy_tx, dummy_rx) = mpsc::channel();
        let done_tx = std::mem::replace(&mut self.done_tx, dummy_tx);
        let done_rx = std::mem::replace(&mut self.done_rx, dummy_rx);
        drop(done_tx);
        while done_rx.recv().is_ok() {}

        self.storage.take()
    }

    /// 清空调度队列、等待全部在途异步任务结束并刷盘关闭持久化存储，确保切世界零句柄/线程残留。
    pub fn shutdown(mut self) -> std::io::Result<()> {
        let storage = self.teardown_channels_and_take_storage();
        drop(self);
        match storage {
            Some(s) => s.flush_and_shutdown(),
            None => Ok(()),
        }
    }

    /// 立即关闭持久化写者线程并丢弃未刷盘脏块，再等待在途异步任务结束并清理通道。
    pub fn shutdown_discard(mut self) {
        if let Some(s) = self.storage.as_ref() {
            s.shutdown_without_flush();
        }
        let storage = self.teardown_channels_and_take_storage();
        drop(self);
        drop(storage);
    }

    #[must_use]
    pub fn collider(&self) -> &WorldCollider {
        &self.collider
    }

    pub fn collider_mut(&mut self) -> &mut WorldCollider {
        &mut self.collider
    }

    #[must_use]
    pub fn is_desired_l0(&self, coord: ChunkCoord) -> bool {
        self.lod_tree.contains_l0(coord)
    }

    pub fn chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
        self.chunks.get(&coord)
    }

    #[must_use]
    pub fn chunks(&self) -> &HashMap<ChunkCoord, Arc<ChunkData>> {
        &self.chunks
    }

    /// 动态调整后台并发任务上限（冷加载高并发，移动态保留主线程/渲染核余量；
    /// `max_mesh = 0` 仅对纯视觉构网施加 GPU 背压，活跃物理/交互需求仍保底独立构网槽位）。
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
        self.lod_quality
    }

    /// 运行时切换 LOD 质量档位，立即重新计算八叉树 SSE Cut。
    pub fn set_lod_quality(&mut self, quality: LodQuality) {
        if self.lod_quality == quality {
            return;
        }
        self.lod_quality = quality;
        if let Some(mut view) = self.view {
            view.quality = quality;
            self.reconcile_view(view, true);
        }
    }

    /// 运行时切换最大 LOD 层级，并立即按当前视图重新协调八叉树与脏块叠加。
    pub fn set_max_lod(&mut self, max_lod: u8) {
        let clamped = max_lod.min(MAX_LOD_LEVEL);
        if self.config.max_lod == clamped {
            return;
        }
        if clamped > self.config.max_lod {
            self.lod_overlay.expand_max_lod(clamped);
        }
        self.config.max_lod = clamped;
        if let Some(mut view) = self.view {
            view.max_lod = clamped;
            self.reconcile_view(view, true);
        }
    }

    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.pending_gen.is_empty()
            && self.in_flight_gen.is_empty()
            && self.needs_mesh.is_empty()
            && self.ready_mesh.is_empty()
            && self.in_flight_mesh.is_empty()
            && self.pending_lod.is_empty()
            && self.in_flight_lod.is_empty()
            && self.pending_light_dirty.is_empty()
            && self.pending_light_unloads.is_empty()
            && !self.light.has_unpushed_tiles()
            && !self.transitions.has_pending_work()
            && !self.has_unsynced_storage_faults()
    }

    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "统计指标仅用于监控展示，不参与确定性计算"
    )]
    pub fn stats(&self) -> WorldStats {
        let loaded_chunks = self.chunks.len();
        let total_voxels = loaded_chunks * CHUNK_VOLUME;
        let bytes_per_voxel = if total_voxels > 0 {
            self.total_chunk_bytes as f64 / total_voxels as f64
        } else {
            0.0
        };
        WorldStats {
            loaded_chunks,
            uniform_chunks: self.uniform_chunks,
            mixed_chunks: self.mixed_chunks,
            pending_gen: self.pending_gen.len(),
            in_flight_gen: self.in_flight_gen.len(),
            pending_mesh: self.needs_mesh.len() + self.ready_mesh.len() + self.pending_lod.len(),
            in_flight_mesh: self.in_flight_mesh.len() + self.in_flight_lod.len(),
            total_chunk_bytes: self.total_chunk_bytes,
            bytes_per_voxel,
            mesh_cache_bytes: self.mesh_cache.total_bytes(),
            lod_chunks: std::array::from_fn(|i| self.delivered[i].len()),
        }
    }

    #[inline]
    fn is_target_delivered(&self, lod: LodCoord) -> bool {
        if self.staged_meshes.contains_key(&lod) || !self.is_delivered_key_current(lod) {
            return false;
        }
        if lod.level == 0 {
            let c = lod.coord;
            !self.needs_mesh.contains(&c)
                && !self.ready_mesh.contains(&c)
                && !self.in_flight_mesh.contains_key(&c)
        } else {
            !self.in_flight_lod.contains_key(&lod)
        }
    }

    /// 只读判断指定节点是否同时属于当前规范 Render Cut 且已在权威流式器完成最新目标交付（仅供基准探针边界采样）。
    #[must_use]
    pub fn is_target_delivered_desired(&self, lod: LodCoord) -> bool {
        self.is_desired(lod) && self.is_target_delivered(lod)
    }

    /// 只读返回当前规范 Render Cut 的唯一空间需求总数及权威流式器已完成目标交付的块数（仅基准阶段边界调用）。
    #[must_use]
    pub fn spatial_demand_counts(&self) -> (usize, usize) {
        let desired = self.lod_tree.desired();
        let delivered_target = desired
            .iter()
            .filter(|&&lod| self.is_target_delivered(lod))
            .count();
        (desired.len(), delivered_target)
    }

    /// 只读查询单个世界坐标参考点在权威流式器中的目标覆盖与真实几何/介质状态（仅供基准阶段边界抽查）。
    ///
    /// 返回 `(desired_target, target_delivered_ready, target_has_geometry, delivered_cover_count, is_point_air)`：
    /// - `target_has_geometry`: 目标节点在权威流式器中是否实际交付了非空表面三角形（L0 查 `collider`，L1+ 查 `delivered_non_empty_lod`）；
    /// - `is_point_air`: 仅在目标非故障且该点由纯空天或真实解码/生成体素确证为空气时为 `true`（绝不把缺失网格或地下纯实体误判为空域）。
    #[must_use]
    pub fn probe_point_coverage(
        &self,
        world_pos_m: [f32; 3],
    ) -> (Option<LodCoord>, bool, bool, usize, bool) {
        let vx = (world_pos_m[0] / crate::collision::VOXEL_SIZE_METERS).floor() as i64;
        let vy = (world_pos_m[1] / crate::collision::VOXEL_SIZE_METERS).floor() as i64;
        let vz = (world_pos_m[2] / crate::collision::VOXEL_SIZE_METERS).floor() as i64;
        let l0_coord = ChunkCoord::from_world_voxel(vx, vy, vz);
        let l0 = LodCoord::l0(l0_coord);
        let desired = self.desired_covering_node(l0);
        let is_faulted = self.is_chunk_faulted(l0_coord);
        let target_ready = !is_faulted && desired.is_some_and(|d| self.is_target_delivered(d));
        let target_has_geometry = desired.is_some_and(|d| {
            if d.level == 0 {
                self.collider.contains(d.coord)
                    || self
                        .delivered_node(d)
                        .is_some_and(|n| n.key.is_l0_macro_shell() && n.non_empty)
            } else {
                self.delivered_non_empty(d)
            }
        });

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
        let is_point_air = if is_faulted || target_has_geometry {
            false
        } else if target_ready {
            self.sample_voxel([vx, vy, vz]).is_some_and(is_voxel_air)
        } else if self.vdb_present.contains(&l0_coord) {
            self.vdb
                .get_chunk32(l0_coord)
                .uniform_value()
                .is_some_and(is_voxel_air)
        } else {
            let persisted = self
                .storage
                .as_deref()
                .map(|storage| storage.load_chunk(l0_coord));
            match persisted {
                Some(Ok(Some(chunk))) => chunk.uniform_value().is_some_and(is_voxel_air),
                Some(Err(_)) => false,
                None | Some(Ok(None)) => {
                    !self.lod_overlay.has_dirty_in_node(l0)
                        && desired.is_none_or(|d| !self.lod_overlay.has_dirty_in_node(d))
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

    #[cfg(test)]
    fn clear_pending_gen(&mut self) {
        self.pending_gen.clear();
        self.pending_gen_set.clear();
        self.priority_gen.clear();
    }

    #[cfg(test)]
    fn set_mesh_test_hook(&mut self, hook: Arc<L0MeshTestHook>) {
        self.mesh_test_hook = Some(hook);
    }
}

fn streamer_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = world_worker_threads();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("verdantor-world-{i}"))
            .start_handler(|_| lower_worker_thread_priority())
            .build()
            .expect("初始化世界流式工作线程池")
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
        .unwrap_or_else(|| compute_thread_budget(available_cpus).world_workers)
}

fn load_or_generate_chunk(
    storage: Option<&WorldStorage>,
    generator: &TerrainGenerator,
    coord: ChunkCoord,
) -> Result<Arc<ChunkData>, String> {
    if let Some(storage) = storage {
        match storage.load_chunk(coord) {
            Ok(Some(chunk)) => return Ok(chunk),
            Ok(None) => {}
            Err(err) => {
                eprintln!("verdantor storage load failed for {coord:?}: {err}");
                return Err(err.to_string());
            }
        }
    }
    let data = GEN_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            generator.generate_chunk_with(coord, &mut scratch)
        } else {
            generator.generate_chunk(coord)
        }
    });
    Ok(Arc::new(data))
}

#[inline]
fn within_radius(center: ChunkCoord, radius: i64, coord: ChunkCoord) -> bool {
    let r = i128::from(radius);
    let dx = (i128::from(coord.x) - i128::from(center.x)).abs();
    let dy = (i128::from(coord.y) - i128::from(center.y)).abs();
    let dz = (i128::from(coord.z) - i128::from(center.z)).abs();
    dx.max(dy).max(dz) <= r
}

/// 若中心块与全部已加载邻块均为相同纯自然均匀体素（无硬方块，忽略液体列），或 27 邻域全部满载且 `(natural, block)` 完全一致，则严格零几何。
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

fn build_l0_mesh(
    coord: ChunkCoord,
    slots: &[Option<Arc<ChunkData>>; 27],
    empty: &Arc<SurfaceGeometry>,
) -> (ChunkCoord, Arc<SurfaceGeometry>) {
    let geometry = MESH_SCRATCH.with(|cell| {
        let mut out = SurfaceGeometry::default();
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            extract_chunk_mesh(slots, &mut scratch, &mut out);
        } else {
            let mut fallback = SurfaceScratch::default();
            extract_chunk_mesh(slots, &mut fallback, &mut out);
        }
        out
    });
    if geometry.is_empty() {
        (coord, Arc::clone(empty))
    } else {
        (coord, Arc::new(geometry))
    }
}

#[inline]
fn same_view_geometry(a: LodViewParams, b: LodViewParams) -> bool {
    a.camera_pos == b.camera_pos
        && a.fov_y_rad == b.fov_y_rad
        && a.viewport_height_px == b.viewport_height_px
        && a.max_lod == b.max_lod
        && a.quality == b.quality
        && a.root_radius == b.root_radius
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
