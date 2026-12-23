use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{
        Arc, OnceLock,
        mpsc::{self, Receiver, Sender},
    },
    time::{Duration, Instant},
};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec};
use rayon::prelude::*;
use voxel::{
    BlockId, CHUNK_EDGE, CHUNK_VOLUME, ChunkCoord, ChunkData, EditUndo, LocalPos, MemoryBreakdown,
    NaturalId, NaturalSample, RegionState, RegionSummary, SummaryFlags, UndoConflict, VdbVolume,
    VoxelSample, WorldVoxel,
};

use crate::{
    collision::{
        RaycastHit, WorldCollider, aabb_overhang_chunk_bounds, collect_ray_overhang_chunks,
        normalize_ray,
    },
    content::ContentRegistry,
    edit::{self, EditOutcome, MinedVoxel, PickedVoxel},
    lighting::{ChunkLightSummary, LightChunkUpdate, LightWorld},
    lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL},
    lod_overlay::{LodOverlay, LodOverlayJob, LodRefreshState},
    lod_tree::{
        LodContentBounds, LodQuality, LodTree, LodViewParams, RegionClass, TRANSITION_FACE_DIRS,
    },
    mesh_cache::{
        DEFAULT_MESH_LRU_MAX_BYTES, DEFAULT_MESH_LRU_MAX_ENTRIES, L0GeometryStamp, MeshLruCache,
    },
    storage::{StorageStats, WorldStorage},
    worldgen::{TerrainGenerator, WorldgenScratch},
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
const MAX_WORLD_WORKER_THREADS: usize = 32;
/// 物理/交互消费者保活掩码位（允许手动保活、步行扫掠与瞄准射线并发持有同一 L0 区块而不互撤）。
const PHYSICS_HOLD_MANUAL: u8 = 1 << 0;
const PHYSICS_HOLD_WALK: u8 = 1 << 1;
const PHYSICS_HOLD_RAYCAST: u8 = 1 << 2;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TransitionAction {
    Refine(LodCoord),
    Deliver(LodCoord),
    UpdateSpec(LodCoord),
}

#[derive(Default)]
struct ClusterScratch {
    cluster: Vec<TransitionAction>,
    visited: HashSet<TransitionAction>,
    queue: Vec<TransitionAction>,
    /// 单轮（两次状态变更之间）已确证因依赖未就绪而不可释放的动作集合，消除失败巨团的 O(N²) 重复 BFS。
    known_blocked: HashSet<TransitionAction>,
    /// 本次簇搜索记录的反向依赖边 `dep -> [act, ...]`，命中未就绪点时仅精确回溯标黑可达祖先（不误伤无关就绪分支）。
    rev_edges: HashMap<TransitionAction, Vec<TransitionAction>>,
    back_queue: Vec<TransitionAction>,
}

impl ClusterScratch {
    fn mark_blocked_ancestors(&mut self, start: TransitionAction) {
        self.back_queue.clear();
        if self.known_blocked.insert(start) {
            self.back_queue.push(start);
        }
        while let Some(node) = self.back_queue.pop() {
            if let Some(parents) = self.rev_edges.get(&node) {
                for &parent in parents {
                    if self.known_blocked.insert(parent) {
                        self.back_queue.push(parent);
                    }
                }
            }
        }
    }
}

#[inline]
const fn opposite_face(face: TransitionFace) -> TransitionFace {
    match face {
        TransitionFace::NegX => TransitionFace::PosX,
        TransitionFace::PosX => TransitionFace::NegX,
        TransitionFace::NegY => TransitionFace::PosY,
        TransitionFace::PosY => TransitionFace::NegY,
        TransitionFace::NegZ => TransitionFace::PosZ,
        TransitionFace::PosZ => TransitionFace::NegZ,
    }
}

#[inline]
const fn face_axis(face: TransitionFace) -> usize {
    match face {
        TransitionFace::NegX | TransitionFace::PosX => 0,
        TransitionFace::NegY | TransitionFace::PosY => 1,
        TransitionFace::NegZ | TransitionFace::PosZ => 2,
    }
}

#[inline]
const fn face_is_pos(face: TransitionFace) -> bool {
    matches!(
        face,
        TransitionFace::PosX | TransitionFace::PosY | TransitionFace::PosZ
    )
}

#[inline]
const fn offset_to_face(dx: i64, dy: i64, dz: i64) -> Option<TransitionFace> {
    match (dx, dy, dz) {
        (-1, 0, 0) => Some(TransitionFace::NegX),
        (1, 0, 0) => Some(TransitionFace::PosX),
        (0, -1, 0) => Some(TransitionFace::NegY),
        (0, 1, 0) => Some(TransitionFace::PosY),
        (0, 0, -1) => Some(TransitionFace::NegZ),
        (0, 0, 1) => Some(TransitionFace::PosZ),
        _ => None,
    }
}

/// 本次权威编辑实际修改的精确世界体素集合视图（逐格精确判定，严格与分批方式无关）。
#[derive(Clone, Copy)]
pub(crate) enum EditedVoxels<'a> {
    Points(&'a [[i64; 3]]),
    UndoEntries(&'a [voxel::UndoEntry]),
}

/// 将两条垂直面交棱规范映射为 12 位唯一棱掩码（对称且独立于顺序）。
#[inline]
const fn transition_edge_bit(face_a: TransitionFace, face_b: TransitionFace) -> u16 {
    let ax_a = face_axis(face_a);
    let ax_b = face_axis(face_b);
    if ax_a == ax_b {
        return 0;
    }
    let (lo_ax, hi_ax, lo_pos, hi_pos) = if ax_a < ax_b {
        (ax_a, ax_b, face_is_pos(face_a), face_is_pos(face_b))
    } else {
        (ax_b, ax_a, face_is_pos(face_b), face_is_pos(face_a))
    };
    let group = match (lo_ax, hi_ax) {
        (0, 1) => 0_u32,
        (0, 2) => 1_u32,
        _ => 2_u32,
    };
    let slot = group * 4 + ((lo_pos as u32) << 1) + (hi_pos as u32);
    1_u16 << slot
}

const ALL_TRANSITION_FACES_MASK: u8 = 0b0011_1111;
const ALL_TRANSITION_EDGES_MASK: u16 = 0x0FFF;

/// 逐格精确计算本次体素编辑对粗节点 `lod` 的采样带与共享面/共享棱影响掩码：
/// - 满足集合并同态 `impact(E1 ∪ E2) == impact(E1) | impact(E2)`，无任何批量压缩阈值或分批依赖；
/// - 若没有任何修改体素落入 `lod` 的真实采样带，返回 `None`；
/// - 否则返回 `Some((dirty_face_mask, dirty_edge_mask))`，与 `transition_face_influence_box` /
///   `transition_edge_influence_box` 逐格严格等价。
fn compute_lod_edit_impact(lod: LodCoord, edited: EditedVoxels<'_>) -> Option<(u8, u16)> {
    if lod.level == 0 {
        return None;
    }
    let Some((origin, step, span)) = lod_voxel_span_i128(lod) else {
        return Some((ALL_TRANSITION_FACES_MASK, ALL_TRANSITION_EDGES_MASK));
    };
    let half = step >> 1;
    let fine_half = half >> 1;
    let inner = 3 * step + half;
    let tang_neg = 2 * step + half;
    let tang_pos = step + half + 1;
    let outer_pos = 3 * half + fine_half + 1;

    let band_lo = [
        origin[0] - tang_neg,
        origin[1] - tang_neg,
        origin[2] - tang_neg,
    ];
    let band_hi = [
        origin[0] + span + outer_pos,
        origin[1] + span + outer_pos,
        origin[2] + span + outer_pos,
    ];
    let tang_hi = [
        origin[0] + span + tang_pos,
        origin[1] + span + tang_pos,
        origin[2] + span + tang_pos,
    ];
    let neg_hi = [
        origin[0] + inner + 1,
        origin[1] + inner + 1,
        origin[2] + inner + 1,
    ];
    let pos_lo = [
        origin[0] + span - inner,
        origin[1] + span - inner,
        origin[2] + span - inner,
    ];

    let mut touched_band = false;
    let mut face_mask = 0_u8;
    let mut edge_mask = 0_u16;

    let mut visit = |v: [i64; 3]| -> bool {
        let p = [i128::from(v[0]), i128::from(v[1]), i128::from(v[2])];
        if p[0] < band_lo[0]
            || p[0] >= band_hi[0]
            || p[1] < band_lo[1]
            || p[1] >= band_hi[1]
            || p[2] < band_lo[2]
            || p[2] >= band_hi[2]
        {
            return false;
        }
        touched_band = true;

        let in_tang = [p[0] < tang_hi[0], p[1] < tang_hi[1], p[2] < tang_hi[2]];
        let in_neg = [p[0] < neg_hi[0], p[1] < neg_hi[1], p[2] < neg_hi[2]];
        let in_pos = [p[0] >= pos_lo[0], p[1] >= pos_lo[1], p[2] >= pos_lo[2]];

        if in_tang[1] && in_tang[2] {
            if in_neg[0] {
                face_mask |= TransitionFace::NegX.bit();
            }
            if in_pos[0] {
                face_mask |= TransitionFace::PosX.bit();
            }
        }
        if in_tang[0] && in_tang[2] {
            if in_neg[1] {
                face_mask |= TransitionFace::NegY.bit();
            }
            if in_pos[1] {
                face_mask |= TransitionFace::PosY.bit();
            }
        }
        if in_tang[0] && in_tang[1] {
            if in_neg[2] {
                face_mask |= TransitionFace::NegZ.bit();
            }
            if in_pos[2] {
                face_mask |= TransitionFace::PosZ.bit();
            }
        }

        if in_tang[2] {
            if in_neg[0] && in_neg[1] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::NegY);
            }
            if in_neg[0] && in_pos[1] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::PosY);
            }
            if in_pos[0] && in_neg[1] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::NegY);
            }
            if in_pos[0] && in_pos[1] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::PosY);
            }
        }
        if in_tang[1] {
            if in_neg[0] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::NegZ);
            }
            if in_neg[0] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::PosZ);
            }
            if in_pos[0] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::NegZ);
            }
            if in_pos[0] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::PosZ);
            }
        }
        if in_tang[0] {
            if in_neg[1] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegY, TransitionFace::NegZ);
            }
            if in_neg[1] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegY, TransitionFace::PosZ);
            }
            if in_pos[1] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosY, TransitionFace::NegZ);
            }
            if in_pos[1] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosY, TransitionFace::PosZ);
            }
        }

        face_mask == ALL_TRANSITION_FACES_MASK && edge_mask == ALL_TRANSITION_EDGES_MASK
    };

    let any_input = match edited {
        EditedVoxels::Points(pts) => {
            for &v in pts {
                if visit(v) {
                    break;
                }
            }
            !pts.is_empty()
        }
        EditedVoxels::UndoEntries(entries) => {
            for e in entries {
                if visit([e.world.x, e.world.y, e.world.z]) {
                    break;
                }
            }
            !entries.is_empty()
        }
    };
    if !any_input {
        return Some((ALL_TRANSITION_FACES_MASK, ALL_TRANSITION_EDGES_MASK));
    }
    touched_band.then_some((face_mask, edge_mask))
}

#[inline]
fn lod_voxel_span_i128(lod: LodCoord) -> Option<([i128; 3], i128, i128)> {
    let origin = lod.origin_voxel()?;
    let step = 1_i128 << lod.level;
    let span = i128::from(CHUNK_EDGE) * step;
    Some((
        [
            i128::from(origin[0]),
            i128::from(origin[1]),
            i128::from(origin[2]),
        ],
        step,
        span,
    ))
}

#[inline]
const fn face_normal_voxel_range(
    origin: i128,
    span: i128,
    step: i128,
    face: TransitionFace,
) -> (i128, i128) {
    let half = step >> 1;
    let fine_half = half >> 1;
    let inner_margin = 3 * step + half;
    if face_is_pos(face) {
        let face_pos = origin + span;
        // 粗块正侧 Halo 延伸 `step + half`，相邻细子块内侧延伸 `3*half + fine_half`。
        let outer_pos = 3 * half + fine_half;
        (face_pos - inner_margin, face_pos + outer_pos + 1)
    } else {
        let face_pos = origin;
        // 粗块负侧 Halo 延伸 `2*step + half`（已严格涵盖相邻细子块内侧采样带）。
        let outer_neg = 2 * step + half;
        (face_pos - outer_neg, face_pos + inner_margin + 1)
    }
}

/// 计算粗节点 `lod`（`level >= 1`）在过渡面 `face` 发生变化时的双侧完整采样带与过渡模板影响半开体素盒。
///
/// 覆盖规则网格内缩层（`0..=1` / `31..=32` 粗格）、`36³` 粗 Halo + 27-tap 半步、`69×69×3` 细过渡板条、
/// `34³` 硬方块 Halo 以及共享面外侧相邻细子块对应采样带。
fn transition_face_influence_box(
    lod: LodCoord,
    face: TransitionFace,
) -> Option<([i128; 3], [i128; 3])> {
    if lod.level == 0 {
        return None;
    }
    let (origin, step, span) = lod_voxel_span_i128(lod)?;
    let half = step >> 1;
    let tang_neg = 2 * step + half;
    let tang_pos = step + half + 1;
    let axis = face_axis(face);
    let (n_lo, n_hi) = face_normal_voxel_range(origin[axis], span, step, face);
    let mut min_v = [0_i128; 3];
    let mut max_excl_v = [0_i128; 3];
    for i in 0..3 {
        if i == axis {
            min_v[i] = n_lo;
            max_excl_v[i] = n_hi;
        } else {
            min_v[i] = origin[i] - tang_neg;
            max_excl_v[i] = origin[i] + span + tang_pos;
        }
    }
    Some((min_v, max_excl_v))
}

/// 计算粗节点 `lod`（`level >= 1`）在两条垂直面共享棱边（含两端角点）处的双侧完整采样带与过渡模板影响半开体素盒。
fn transition_edge_influence_box(
    lod: LodCoord,
    face_a: TransitionFace,
    face_b: TransitionFace,
) -> Option<([i128; 3], [i128; 3])> {
    if lod.level == 0 {
        return None;
    }
    let axis_a = face_axis(face_a);
    let axis_b = face_axis(face_b);
    if axis_a == axis_b {
        return None;
    }
    let (origin, step, span) = lod_voxel_span_i128(lod)?;
    let half = step >> 1;
    let tang_neg = 2 * step + half;
    let tang_pos = step + half + 1;
    let (a_lo, a_hi) = face_normal_voxel_range(origin[axis_a], span, step, face_a);
    let (b_lo, b_hi) = face_normal_voxel_range(origin[axis_b], span, step, face_b);
    let mut min_v = [0_i128; 3];
    let mut max_excl_v = [0_i128; 3];
    for i in 0..3 {
        if i == axis_a {
            min_v[i] = a_lo;
            max_excl_v[i] = a_hi;
        } else if i == axis_b {
            min_v[i] = b_lo;
            max_excl_v[i] = b_hi;
        } else {
            min_v[i] = origin[i] - tang_neg;
            max_excl_v[i] = origin[i] + span + tang_pos;
        }
    }
    Some((min_v, max_excl_v))
}

/// 计算两个相邻节点（共面、共棱或共角）接触边界处的双侧完整采样带半开体素盒。
fn node_contact_influence_box(a: LodCoord, b: LodCoord) -> Option<([i128; 3], [i128; 3])> {
    let (a_o, a_step, a_span) = lod_voxel_span_i128(a)?;
    let (b_o, b_step, b_span) = lod_voxel_span_i128(b)?;
    let step = a_step.max(b_step);
    let half = step >> 1;
    let margin = 3 * step + half;
    let mut min_v = [0_i128; 3];
    let mut max_excl_v = [0_i128; 3];
    for i in 0..3 {
        let lo = a_o[i].max(b_o[i]);
        let hi = (a_o[i] + a_span).min(b_o[i] + b_span);
        if lo > hi {
            return None;
        }
        min_v[i] = lo - margin;
        max_excl_v[i] = hi + margin + 1;
    }
    Some((min_v, max_excl_v))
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
        input_rev: u64,
        fault_degraded: bool,
        geometry: Option<Arc<SurfaceGeometry>>,
    },
    LodMesh {
        coord: LodCoord,
        ticket: u64,
        spec: TransitionSpec,
        geometry: Option<Arc<SurfaceGeometry>>,
        faulted: Vec<(ChunkCoord, String)>,
    },
}

/// 正在后台执行的 `L0` 单飞构网任务凭证（纯计算，数据闭包在派发前已由 `Gen` 层完整齐备）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlightL0Mesh {
    ticket: u64,
    input_rev: u64,
    fault_degraded: bool,
    /// 该在途生产者是否已占用物理/交互保底构网槽位；持续占用至回包到达或因过期/故障显式移除，
    /// 绝不因消费者提前释放成为孤儿就返还配额，确保持续视觉背压下在途物理生产者严格有界。
    physics_producer: bool,
}

type L0NeighborSlots = [Option<Arc<ChunkData>>; 27];

/// 同步构建 `L0` 区块时中心块可读的 `3×3×3` 邻域采集结果（`slots[13]` 必然非空）；
/// 中心块自身故障或首次读盘失败时由调用入口返回 `None`，严禁进入构网提取。
struct ReadySyncL0Neighborhood {
    slots: L0NeighborSlots,
    neighbor_faulted: bool,
}

struct DirtyL0Refresh {
    updated_meshes: Vec<(LodCoord, Arc<SurfaceGeometry>)>,
    fresh_visuals: HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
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

/// 单一权威内存驻留与 Rayon 异步流式加载/构网调度器（L0–L4 八叉树 SSE LOD）。
pub struct WorldStreamer {
    generator: TerrainGenerator,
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
    /// 仅追踪故障块或邻接故障块的降级视觉渲染版本（绝不入 `l0_geometries`、`collider` 或 `mesh_cache`）。
    fault_degraded_visual_revs: HashMap<ChunkCoord, u64>,
    pending_gen: Vec<(bool, i128, ChunkCoord)>,
    pending_gen_set: HashSet<ChunkCoord>,
    priority_gen: HashSet<ChunkCoord>,
    in_flight_gen: HashMap<ChunkCoord, u64>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    in_flight_mesh: HashMap<ChunkCoord, InFlightL0Mesh>,
    pending_lod: Vec<(i128, LodCoord)>,
    in_flight_lod: HashMap<LodCoord, (u64, TransitionSpec, Option<u64>)>,
    delivered: [HashSet<ChunkCoord>; LOD_LEVEL_COUNT],
    delivered_lod_specs: HashMap<LodCoord, TransitionSpec>,
    delivered_non_empty_lod: HashSet<LodCoord>,
    /// 记录尚留在 `pending_events` 中未发出 `MeshSwap` 卸载列表里的原非空粗节点，供回滚时精确还原 `delivered_non_empty_lod`。
    pending_swap_unloaded_non_empty: HashSet<LodCoord>,
    /// 记录尚留在 `pending_events` 中未发出 `MeshSwap` 卸载列表里的粗节点原未完成刷新义务，供回滚时精确还原。
    pending_swap_unloaded_refreshes: HashMap<LodCoord, LodRefreshState>,
    hysteresis_l0: HashSet<ChunkCoord>,
    staged_meshes: HashMap<LodCoord, Arc<SurfaceGeometry>>,
    staged_lod_specs: HashMap<LodCoord, TransitionSpec>,
    /// 记录暂存粗块网格构建时对应的内容刷新版本，保证未交付的内容刷新义务在派发、撤回与暂存期间绝不丢失。
    staged_lod_refresh_revs: HashMap<LodCoord, u64>,
    stale_delivered: HashSet<LodCoord>,
    pending_events: Vec<WorldEvent>,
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
            fault_degraded_visual_revs: HashMap::new(),
            pending_gen: Vec::new(),
            pending_gen_set: HashSet::new(),
            priority_gen: HashSet::new(),
            in_flight_gen: HashMap::new(),
            needs_mesh: HashSet::new(),
            ready_mesh: HashSet::new(),
            in_flight_mesh: HashMap::new(),
            pending_lod: Vec::new(),
            in_flight_lod: HashMap::new(),
            delivered: std::array::from_fn(|_| HashSet::new()),
            delivered_lod_specs: HashMap::new(),
            delivered_non_empty_lod: HashSet::new(),
            pending_swap_unloaded_non_empty: HashSet::new(),
            pending_swap_unloaded_refreshes: HashMap::new(),
            hysteresis_l0: HashSet::new(),
            staged_meshes: HashMap::new(),
            staged_lod_specs: HashMap::new(),
            staged_lod_refresh_revs: HashMap::new(),
            stale_delivered: HashSet::new(),
            pending_events: Vec::new(),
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
        if !self.chunks.is_empty() {
            let mut dirty = Vec::with_capacity(self.chunks.len());
            for (&coord, data) in &self.chunks {
                let summary = ChunkLightSummary::extract(data, &self.content);
                if self.light.upsert_summary(coord, summary) {
                    dirty.push(coord);
                }
            }
            let changed = self.light.relight_dirty(&dirty);
            for tile in self.collect_light_tile_updates(&dirty, &changed) {
                self.pending_events.push(WorldEvent::LightUpdated(tile));
            }
        }
        self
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
        self.delivered_lod_specs.clear();
        self.delivered_non_empty_lod.clear();
        self.pending_swap_unloaded_non_empty.clear();
        self.pending_swap_unloaded_refreshes.clear();
        self.staged_meshes.clear();
        self.staged_lod_specs.clear();
        self.staged_lod_refresh_revs.clear();
        self.stale_delivered.clear();
        self.pending_light_dirty.clear();
        self.pending_events.clear();
        self.l0_geometries.clear();
        self.fault_degraded_visual_revs.clear();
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

    /// 只读访问当前仍满足完整权威有效性的 `L0` 共享几何（渲染与碰撞同源 `Arc<SurfaceGeometry>`）。
    ///
    /// 仅当该区块及其 `3×3×3` 邻域均无故障、全部 27 槽位来自权威输入且版本号未过期时返回 `Some`；
    /// 故障降级视觉绝不通过本共享认证出口。
    #[must_use]
    pub fn shared_l0_geometry(&self, coord: ChunkCoord) -> Option<&Arc<SurfaceGeometry>> {
        let slot = self.l0_geometries.get(&coord)?;
        if self.is_l0_stamp_complete_and_valid(coord, slot.stamp) {
            Some(&slot.geometry)
        } else {
            None
        }
    }

    /// 查询指定 `L0` 区块当前是否由任一物理/交互消费者独立保活（含异步单飞等待中）。
    #[must_use]
    pub fn is_l0_collision_retained(&self, coord: ChunkCoord) -> bool {
        self.physics_l0_demand.contains_key(&coord)
    }

    /// 返回当前由步行移动扫掠消费者保活的 `L0` 区块数量（仅单测校验离开后即刻释放，无常驻球膨胀）。
    #[cfg(test)]
    #[must_use]
    fn walk_collision_retained_count(&self) -> usize {
        self.walk_l0_demand.len()
    }

    /// 返回当前由瞄准射线消费者保活的 `L0` 区块数量（仅单测校验离开后即刻释放）。
    #[cfg(test)]
    #[must_use]
    fn raycast_collision_retained_count(&self) -> usize {
        self.raycast_l0_demand.len()
    }

    #[inline]
    fn add_physics_hold(&mut self, coord: ChunkCoord, mask: u8) {
        *self.physics_l0_demand.entry(coord).or_insert(0) |= mask;
    }

    fn retain_l0_collision_deferred(
        &mut self,
        coord: ChunkCoord,
        mask: u8,
        need_dispatch: &mut bool,
        need_sort_gen: &mut bool,
    ) -> AabbCollisionReadiness {
        if self.neighborhood_faulted_mask(coord) != 0 {
            self.cleanup_faulted_physics_demand(coord);
            return AabbCollisionReadiness::Faulted;
        }

        self.add_physics_hold(coord, mask);

        let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
        if let Some(&in_flight) = self.in_flight_mesh.get(&coord) {
            if in_flight.input_rev == expected.input_rev && !in_flight.fault_degraded {
                return AabbCollisionReadiness::Loading;
            }
            self.in_flight_mesh.remove(&coord);
        }

        if let Some(slot) = self.l0_geometries.get(&coord)
            && slot.stamp == expected
        {
            if slot.physics_held
                && !self.needs_mesh.contains(&coord)
                && !self.ready_mesh.contains(&coord)
            {
                return AabbCollisionReadiness::Ready;
            }
            let geom = Arc::clone(&slot.geometry);
            self.install_physics_reused_l0(coord, &geom, expected);
            return AabbCollisionReadiness::Ready;
        }

        if let Some(geom) = self.mesh_cache.get_l0(coord, expected) {
            self.install_physics_reused_l0(coord, &geom, expected);
            return AabbCollisionReadiness::Ready;
        }

        *need_sort_gen |= self.schedule_l0_mesh_deferred(coord, true);
        *need_dispatch = true;
        AabbCollisionReadiness::Loading
    }

    fn retain_l0_collision_with_mask(
        &mut self,
        coord: ChunkCoord,
        mask: u8,
    ) -> AabbCollisionReadiness {
        let mut need_dispatch = false;
        let mut need_sort_gen = false;
        let state =
            self.retain_l0_collision_deferred(coord, mask, &mut need_dispatch, &mut need_sort_gen);
        if state != AabbCollisionReadiness::Loading || !need_dispatch {
            return state;
        }
        if need_sort_gen {
            self.sort_pending_gen();
        }
        let mut pending = std::mem::take(&mut self.pending_events);
        if self.dispatch_pending(&mut pending) {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;

        if self.neighborhood_faulted_mask(coord) != 0 {
            self.cleanup_faulted_physics_demand(coord);
            AabbCollisionReadiness::Faulted
        } else if self.has_valid_physics_l0(coord)
            && !self.needs_mesh.contains(&coord)
            && !self.ready_mesh.contains(&coord)
            && !self.in_flight_mesh.contains_key(&coord)
        {
            AabbCollisionReadiness::Ready
        } else {
            AabbCollisionReadiness::Loading
        }
    }

    fn release_l0_collision_with_mask(&mut self, coord: ChunkCoord, mask: u8) {
        let still_held = match self.physics_l0_demand.get_mut(&coord) {
            Some(bits) => {
                *bits &= !mask;
                if *bits == 0 {
                    self.physics_l0_demand.remove(&coord);
                    false
                } else {
                    true
                }
            }
            None => false,
        };
        if still_held {
            return;
        }
        self.priority_l0_mesh.remove(&coord);
        if !self.lod_tree.contains_l0(coord) {
            // 仅取消尚未派发到后台线程的排队闭包；已在途执行的同输入 in_flight_mesh 票据保留，
            // 使跨消费者接手时可直接复用同一单飞生产者，到包时若仍无需求则在 handle_done 中自然落缓存/丢弃。
            self.cancel_l0_mesh(coord);
        }
        let Some(slot) = self.l0_geometries.get_mut(&coord) else {
            return;
        };
        if !slot.physics_held {
            return;
        }
        slot.physics_held = false;
        if slot.visual_held {
            return;
        }
        let removed = self
            .l0_geometries
            .remove(&coord)
            .expect("方才已确认存在该共享几何槽位");
        let _ = self.collider.remove_geometry(coord);
        if self.authoritative_complete_stamp(coord) == Some(removed.stamp) {
            self.mesh_cache
                .insert_l0(coord, removed.stamp, removed.geometry);
        }
    }

    /// 供物理/交互消费者按需保活并申请指定 `L0` 区块的完整有效几何（严格遵循同输入 Single-Flight）：
    ///
    /// - 先非阻塞收割已完成待 `poll` 接收的后台回包，直接复用已完成结果，绝不启动新构网；
    /// - 自身或 `3×3×3` 邻域存在不可读故障态时立即清理残留碰撞体并显式返回 `Faulted`；
    /// - 已完成且有效或命中 `MeshLruCache` 时零拷贝共享同一 `Arc` 并返回 `Ready`；
    /// - 正在后台执行或排队中且输入相同时合并需求（并提升排队优先级），绝不另起第二遍构网，返回 `Loading`；
    /// - 输入已变化时建立新任务，旧结果自动失去交付资格。
    pub fn retain_l0_collision(&mut self, coord: ChunkCoord) -> AabbCollisionReadiness {
        let _ = self.sync_storage_faults_into_pending();
        if self.neighborhood_faulted_mask(coord) != 0 {
            self.cleanup_faulted_physics_demand(coord);
            return AabbCollisionReadiness::Faulted;
        }
        self.drain_ready_worker_results_into_pending();
        self.retain_l0_collision_with_mask(coord, PHYSICS_HOLD_MANUAL)
    }

    /// 释放手动物理/交互消费者对指定 `L0` 区块的独立保活（绝不误撤步行或射线消费者持有的同一区块）。
    ///
    /// 若视觉层或其他物理消费者仍在持有或需求该区块，保持共享几何与后台任务原位不动；若所有消费者均已释放，
    /// 则同步取消无消费者任务、回收碰撞体，并仅当该几何仍满足当前权威有效性印记时回填 `MeshLruCache`。
    pub fn release_l0_collision(&mut self, coord: ChunkCoord) {
        self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_MANUAL);
    }

    /// 释放步行移动扫掠消费者当前保活的全部 `L0` 区块（例如切换为飞行模式时调用，防止残留常驻碰撞体）。
    pub fn clear_walk_collision_demand(&mut self) {
        if self.walk_l0_demand.is_empty() {
            return;
        }
        let prev = std::mem::take(&mut self.walk_l0_demand);
        for coord in prev {
            self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_WALK);
        }
    }

    /// 释放瞄准射线消费者当前保活的全部 `L0` 区块（例如暂停菜单或禁用瞄准时调用）。
    pub fn clear_raycast_collision_demand(&mut self) {
        if self.raycast_l0_demand.is_empty() {
            return;
        }
        let prev = std::mem::take(&mut self.raycast_l0_demand);
        for coord in prev {
            self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_RAYCAST);
        }
    }

    /// 为步行移动扫掠包围盒（含跨块悬挑余量）同步就绪检查与按需 `L0` 共享碰撞供给：
    ///
    /// - 完全独立于视觉 `LodTree` 细分、`2:1` 平衡传播与 GPU 网格切换；
    /// - 权威确证无表面（纯空气/均匀纯水且 27 邻域无未折叠脏表面与故障）的区块直接判定 `Ready`，零加载/零冻结；
    /// - 故障态具有最高优先级，覆盖任一故障块时立即返回 `Faulted`；
    /// - 其余可能含表面区块通过 Single-Flight 按需保活并触发局部 `L0` 加载与共享构网，离开扫掠范围后立即释放。
    pub fn prepare_walk_collision_aabb(
        &mut self,
        min_m: [f32; 3],
        max_m: [f32; 3],
    ) -> AabbCollisionReadiness {
        let _ = self.sync_storage_faults_into_pending();
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            self.clear_walk_collision_demand();
            return AabbCollisionReadiness::Loading;
        }
        self.drain_ready_worker_results_into_pending();

        let lo_m = [
            min_m[0].min(max_m[0]),
            min_m[1].min(max_m[1]),
            min_m[2].min(max_m[2]),
        ];
        let hi_m = [
            min_m[0].max(max_m[0]),
            min_m[1].max(max_m[1]),
            min_m[2].max(max_m[2]),
        ];
        let (min_c, max_c) = aabb_overhang_chunk_bounds(lo_m, hi_m);

        let mut any_faulted = false;
        let mut maybe_surface = Vec::new();
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    if self.neighborhood_faulted_mask(coord) != 0 {
                        self.cleanup_faulted_physics_demand(coord);
                        any_faulted = true;
                        continue;
                    }
                    if self.is_l0_known_surface_free(coord) {
                        continue;
                    }
                    maybe_surface.push(coord);
                }
            }
        }

        if any_faulted {
            let mut keep = HashSet::new();
            for &coord in &maybe_surface {
                if self.walk_l0_demand.contains(&coord) {
                    keep.insert(coord);
                }
            }
            let prev = std::mem::replace(&mut self.walk_l0_demand, keep);
            for old in prev {
                if !self.walk_l0_demand.contains(&old) {
                    self.release_l0_collision_with_mask(old, PHYSICS_HOLD_WALK);
                }
            }
            return AabbCollisionReadiness::Faulted;
        }

        let mut next_demand = HashSet::with_capacity(maybe_surface.len());
        let mut need_dispatch = false;
        let mut need_sort_gen = false;
        let mut any_loading = false;

        for coord in maybe_surface {
            next_demand.insert(coord);
            match self.retain_l0_collision_deferred(
                coord,
                PHYSICS_HOLD_WALK,
                &mut need_dispatch,
                &mut need_sort_gen,
            ) {
                AabbCollisionReadiness::Faulted => {
                    next_demand.remove(&coord);
                    any_faulted = true;
                }
                AabbCollisionReadiness::Loading => {
                    any_loading = true;
                }
                AabbCollisionReadiness::Ready => {}
            }
        }

        let prev = std::mem::replace(&mut self.walk_l0_demand, next_demand);
        for old in prev {
            if !self.walk_l0_demand.contains(&old) {
                self.release_l0_collision_with_mask(old, PHYSICS_HOLD_WALK);
            }
        }

        if need_sort_gen {
            self.sort_pending_gen();
        }
        if need_dispatch {
            let mut pending = std::mem::take(&mut self.pending_events);
            if self.dispatch_pending(&mut pending) {
                self.flush_ready_transitions(&mut pending);
            }
            self.pending_events = pending;
        }

        if any_faulted {
            return AabbCollisionReadiness::Faulted;
        }
        if !any_loading && !need_dispatch {
            return AabbCollisionReadiness::Ready;
        }

        // 派发期间可能同步到后台新故障并清理 walk_l0_demand 中的唯一条目；
        // 必须按完整原始扫掠区块范围重判最终三态，绝不可仅遍历残留持有集导致空集误报 Ready。
        self.evaluate_aabb_chunks_readiness_and_cleanup_faults(min_c, max_c)
    }

    fn evaluate_aabb_chunks_readiness_and_cleanup_faults(
        &mut self,
        min_c: [i64; 3],
        max_c: [i64; 3],
    ) -> AabbCollisionReadiness {
        let mut still_loading = false;
        let mut post_faulted = Vec::new();
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    match self.chunk_collision_readiness(coord) {
                        AabbCollisionReadiness::Faulted => post_faulted.push(coord),
                        AabbCollisionReadiness::Loading => still_loading = true,
                        AabbCollisionReadiness::Ready => {}
                    }
                }
            }
        }
        if !post_faulted.is_empty() {
            for coord in post_faulted {
                self.cleanup_faulted_physics_demand(coord);
            }
            return AabbCollisionReadiness::Faulted;
        }
        if still_loading {
            AabbCollisionReadiness::Loading
        } else {
            AabbCollisionReadiness::Ready
        }
    }

    /// 供步行/飞行模式共用的瞄准射线查询与按需 `L0` 碰撞供给（按精确悬挑包围盒进入距离由近到远严格遍历）：
    ///
    /// - 沿射线跳过权威确证无表面（纯空气/均匀纯水且无未折叠脏表面与故障）的区块；
    /// - 遇到未就绪的可能有表面近墙或磁盘读取故障块时，在其进入距离 `t_enter_m` 处立即截断，
    ///   拒绝采纳任何位于截断点之后的远墙命中（杜绝隔着未就绪近墙误选后墙）；
    /// - 对正常未就绪近墙触发与步行共享的按需 `L0` 碰撞供给，且绝不触发视觉 `LodTree` 细分或 GPU 切换；
    /// - 离开当前射线覆盖范围的区块立即释放射线保活位（不影响步行或手动保活位）。
    pub fn raycast_aim(
        &mut self,
        origin_m: [f32; 3],
        dir: [f32; 3],
        max_dist_m: f32,
    ) -> AimRaycastOutcome {
        let _ = self.sync_storage_faults_into_pending();
        let Some((norm_dir, inv_dir)) = normalize_ray(origin_m, dir, max_dist_m) else {
            self.clear_raycast_collision_demand();
            return AimRaycastOutcome {
                hit: None,
                readiness: AabbCollisionReadiness::Ready,
            };
        };
        self.drain_ready_worker_results_into_pending();

        let fault_count_before = self.faulted_chunks.len();
        let candidates = collect_ray_overhang_chunks(origin_m, norm_dir, inv_dir, max_dist_m);
        let mut next_demand = HashSet::new();
        let mut best_hit: Option<RaycastHit> = None;
        let mut limit_dist = max_dist_m;
        let mut cutoff_dist = f32::INFINITY;
        let mut cutoff_state = AabbCollisionReadiness::Ready;

        for &(t_enter_m, coord) in &candidates {
            if t_enter_m > limit_dist {
                break;
            }
            if let Some(hit) = best_hit
                && t_enter_m > hit.distance
            {
                break;
            }

            if self.neighborhood_faulted_mask(coord) != 0 {
                self.cleanup_faulted_physics_demand(coord);
                if t_enter_m < cutoff_dist {
                    cutoff_dist = t_enter_m;
                    cutoff_state = AabbCollisionReadiness::Faulted;
                } else if (t_enter_m - cutoff_dist).abs() <= f32::EPSILON {
                    cutoff_state = AabbCollisionReadiness::Faulted;
                }
                limit_dist = limit_dist.min(cutoff_dist);
                continue;
            }

            if self.is_l0_known_surface_free(coord) {
                continue;
            }

            match self.retain_l0_collision_with_mask(coord, PHYSICS_HOLD_RAYCAST) {
                AabbCollisionReadiness::Faulted => {
                    if t_enter_m < cutoff_dist {
                        cutoff_dist = t_enter_m;
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    } else if (t_enter_m - cutoff_dist).abs() <= f32::EPSILON {
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    }
                    limit_dist = limit_dist.min(cutoff_dist);
                }
                AabbCollisionReadiness::Loading => {
                    next_demand.insert(coord);
                    if t_enter_m < cutoff_dist {
                        cutoff_dist = t_enter_m;
                        cutoff_state = AabbCollisionReadiness::Loading;
                    }
                    limit_dist = limit_dist.min(cutoff_dist);
                }
                AabbCollisionReadiness::Ready => {
                    next_demand.insert(coord);
                    if let Some(hit) = self
                        .collider
                        .raycast_chunk(coord, origin_m, norm_dir, inv_dir, limit_dist)
                        && best_hit.is_none_or(|prev| hit.distance < prev.distance)
                    {
                        best_hit = Some(hit);
                        limit_dist = limit_dist.min(hit.distance);
                    }
                }
            }
        }

        // 若本轮派发期间同步到新的后台存储故障，复核截断点之前沿途块，防止早先跳过的近端块已转故障。
        if self.faulted_chunks.len() > fault_count_before {
            for &(t_enter_m, coord) in &candidates {
                if t_enter_m > limit_dist {
                    break;
                }
                if self.neighborhood_faulted_mask(coord) != 0 {
                    self.cleanup_faulted_physics_demand(coord);
                    next_demand.remove(&coord);
                    if t_enter_m < cutoff_dist {
                        cutoff_dist = t_enter_m;
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    } else if (t_enter_m - cutoff_dist).abs() <= f32::EPSILON {
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    }
                    limit_dist = limit_dist.min(cutoff_dist);
                }
            }
        }

        let prev = std::mem::replace(&mut self.raycast_l0_demand, next_demand);
        for old in prev {
            if !self.raycast_l0_demand.contains(&old) {
                self.release_l0_collision_with_mask(old, PHYSICS_HOLD_RAYCAST);
            }
        }

        if let Some(hit) = best_hit
            && hit.distance < cutoff_dist
        {
            AimRaycastOutcome {
                hit: Some(hit),
                readiness: AabbCollisionReadiness::Ready,
            }
        } else {
            AimRaycastOutcome {
                hit: None,
                readiness: cutoff_state,
            }
        }
    }

    /// 唯一权威体素只读采样入口（内存 `VdbVolume` 目录 -> 持久化 `WorldStorage` -> 程序化地形基线）。
    ///
    /// 仅当目标区块处于不可读故障态时返回 `None`，绝不将故障块静默伪造为程序化地形。
    #[must_use]
    pub fn sample_voxel(&self, world_voxel: [i64; 3]) -> Option<VoxelSample> {
        let mut cold_cache = None;
        self.sample_voxel_with_cache(world_voxel, &mut cold_cache)
    }

    pub(crate) fn sample_voxel_with_cache(
        &self,
        world_voxel: [i64; 3],
        cold_cache: &mut Option<(ChunkCoord, Option<Arc<ChunkData>>)>,
    ) -> Option<VoxelSample> {
        let cc = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        if self.is_chunk_faulted(cc) {
            return None;
        }
        if self.vdb_present.contains(&cc) {
            return Some(
                self.vdb
                    .get_voxel(world_voxel[0], world_voxel[1], world_voxel[2]),
            );
        }
        if let Some(storage) = self.storage.as_deref() {
            let lp = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            let cached = match cold_cache {
                Some((cached_cc, cached_chunk)) if *cached_cc == cc => cached_chunk.as_deref(),
                _ => {
                    let loaded = storage.load_chunk(cc).ok()?;
                    *cold_cache = Some((cc, loaded));
                    cold_cache.as_ref().and_then(|(_, c)| c.as_deref())
                }
            };
            if let Some(chunk) = cached {
                return Some(chunk.get(lp.index()));
            }
        }
        Some(
            self.generator
                .sample_l0_voxel(world_voxel[0], world_voxel[1], world_voxel[2]),
        )
    }

    /// 权威只读提取单个 32³ L0 区块数据（内存 `VdbVolume` -> `WorldStorage` -> 程序化基线）。
    ///
    /// 目标区块处于不可读故障态时返回 `None`。
    #[must_use]
    pub fn sample_chunk(&self, coord: ChunkCoord) -> Option<ChunkData> {
        if self.is_chunk_faulted(coord) {
            return None;
        }
        if self.vdb_present.contains(&coord) {
            return Some(self.vdb.get_chunk32(coord));
        }
        if let Some(storage) = self.storage.as_deref() {
            match storage.load_chunk(coord) {
                Ok(Some(chunk)) => return Some((*chunk).clone()),
                Ok(None) => {}
                Err(_) => return None,
            }
        }
        Some(GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(coord, &mut scratch)
            } else {
                self.generator.generate_chunk(coord)
            }
        }))
    }

    /// 权威只读批量采样轴对齐体素盒 `[min_voxel, min_voxel + dims)`（Z 主序写入 `out`）。
    ///
    /// 若盒内任意重叠区块处于不可读故障态则返回 `false` 并清空 `out`。
    pub fn read_voxel_box(
        &self,
        min_voxel: [i64; 3],
        dims: [u32; 3],
        out: &mut Vec<VoxelSample>,
    ) -> bool {
        let total = (dims[0] as usize)
            .saturating_mul(dims[1] as usize)
            .saturating_mul(dims[2] as usize);
        if total == 0 {
            out.clear();
            return true;
        }
        let min_i128 = [
            i128::from(min_voxel[0]),
            i128::from(min_voxel[1]),
            i128::from(min_voxel[2]),
        ];
        let max_excl = [
            min_i128[0] + i128::from(dims[0]),
            min_i128[1] + i128::from(dims[1]),
            min_i128[2] + i128::from(dims[2]),
        ];
        let max_valid_i128 = i128::from(i64::MAX);
        let max_incl = [
            (max_excl[0] - 1).min(max_valid_i128) as i64,
            (max_excl[1] - 1).min(max_valid_i128) as i64,
            (max_excl[2] - 1).min(max_valid_i128) as i64,
        ];
        let cmin = ChunkCoord::from_world_voxel(min_voxel[0], min_voxel[1], min_voxel[2]);
        let cmax = ChunkCoord::from_world_voxel(max_incl[0], max_incl[1], max_incl[2]);

        let mut all_in_vdb = true;
        for cz in cmin.z..=cmax.z {
            for cy in cmin.y..=cmax.y {
                for cx in cmin.x..=cmax.x {
                    let cc = ChunkCoord::new(cx, cy, cz);
                    if self.is_chunk_faulted(cc) {
                        out.clear();
                        return false;
                    }
                    if !self.vdb_present.contains(&cc) {
                        all_in_vdb = false;
                    }
                }
            }
        }
        let dst_dims = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
        out.clear();
        out.resize(total, VoxelSample::AIR);
        if all_in_vdb {
            self.vdb.read_box(min_voxel, dst_dims, out);
            return true;
        }
        let chunk_edge_i128 = i128::from(CHUNK_EDGE);
        for cz in cmin.z..=cmax.z {
            for cy in cmin.y..=cmax.y {
                for cx in cmin.x..=cmax.x {
                    let cc = ChunkCoord::new(cx, cy, cz);
                    let Some(chunk) = self.sample_chunk(cc) else {
                        out.clear();
                        return false;
                    };
                    let origin = [
                        i128::from(cc.x) << voxel::CHUNK_SHIFT,
                        i128::from(cc.y) << voxel::CHUNK_SHIFT,
                        i128::from(cc.z) << voxel::CHUNK_SHIFT,
                    ];
                    let ov_min = [
                        min_i128[0].max(origin[0]),
                        min_i128[1].max(origin[1]),
                        min_i128[2].max(origin[2]),
                    ];
                    let ov_max = [
                        max_excl[0].min(origin[0] + chunk_edge_i128),
                        max_excl[1].min(origin[1] + chunk_edge_i128),
                        max_excl[2].min(origin[2] + chunk_edge_i128),
                    ];
                    if ov_min[0] >= ov_max[0] || ov_min[1] >= ov_max[1] || ov_min[2] >= ov_max[2] {
                        continue;
                    }
                    let src_min = [
                        (ov_min[0] - origin[0]) as u8,
                        (ov_min[1] - origin[1]) as u8,
                        (ov_min[2] - origin[2]) as u8,
                    ];
                    let span = [
                        (ov_max[0] - ov_min[0]) as u8,
                        (ov_max[1] - ov_min[1]) as u8,
                        (ov_max[2] - ov_min[2]) as u8,
                    ];
                    let dst_off = [
                        (ov_min[0] - min_i128[0]) as usize,
                        (ov_min[1] - min_i128[1]) as usize,
                        (ov_min[2] - min_i128[2]) as usize,
                    ];
                    chunk.read_box_overlap(src_min, span, dst_off, dst_dims, out);
                }
            }
        }
        true
    }

    /// 查询立方体素区域 `[min_voxel, min_voxel + edge_voxels)` 的权威单态与活跃位摘要（含 `FLUID_ACTIVE` / `EMISSIVE`）。
    #[must_use]
    pub fn query_region_summary(&self, min_voxel: [i64; 3], edge_voxels: u32) -> RegionSummary {
        self.query_box_summary(min_voxel, [edge_voxels; 3])
    }

    /// 查询单个 32³ L0 区块的权威单态与活跃位摘要。
    #[must_use]
    pub fn query_chunk_summary(&self, coord: ChunkCoord) -> RegionSummary {
        let Some(origin) = coord.origin_voxel() else {
            return RegionSummary::EMPTY;
        };
        self.query_box_summary(origin, [u32::from(CHUNK_EDGE); 3])
    }

    /// 查询轴对齐体素盒 `[min_voxel, min_voxel + dims)` 的权威精确单态与活跃位摘要（热/冷/程序化路径口径严格一致）。
    #[must_use]
    pub fn query_box_summary(&self, min_voxel: [i64; 3], dims: [u32; 3]) -> RegionSummary {
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return RegionSummary::EMPTY;
        }
        let max_excl = [
            i128::from(min_voxel[0]) + i128::from(dims[0]),
            i128::from(min_voxel[1]) + i128::from(dims[1]),
            i128::from(min_voxel[2]) + i128::from(dims[2]),
        ];
        let max_valid_excl = i128::from(i64::MAX) + 1;
        let out_of_world_air = max_excl.iter().any(|&v| v > max_valid_excl);
        let max_incl = [
            (max_excl[0] - 1).min(i128::from(i64::MAX)) as i64,
            (max_excl[1] - 1).min(i128::from(i64::MAX)) as i64,
            (max_excl[2] - 1).min(i128::from(i64::MAX)) as i64,
        ];
        let cmin = ChunkCoord::from_world_voxel(min_voxel[0], min_voxel[1], min_voxel[2]);
        let cmax = ChunkCoord::from_world_voxel(max_incl[0], max_incl[1], max_incl[2]);
        let dx = (i128::from(cmax.x) - i128::from(cmin.x) + 1).max(0) as u128;
        let dy = (i128::from(cmax.y) - i128::from(cmin.y) + 1).max(0) as u128;
        let dz = (i128::from(cmax.z) - i128::from(cmin.z) + 1).max(0) as u128;
        let chunk_count = dx.saturating_mul(dy).saturating_mul(dz);

        if chunk_count <= 64 {
            let mut all_present = true;
            let mut any_faulted = false;
            'scan: for cz in cmin.z..=cmax.z {
                for cy in cmin.y..=cmax.y {
                    for cx in cmin.x..=cmax.x {
                        let cc = ChunkCoord::new(cx, cy, cz);
                        if self.is_chunk_faulted(cc) {
                            any_faulted = true;
                            all_present = false;
                            break 'scan;
                        }
                        if !self.vdb_present.contains(&cc) {
                            all_present = false;
                        }
                    }
                }
            }
            if all_present && !any_faulted {
                return self.vdb.query_box_summary(min_voxel, dims);
            }
        }

        let emissive = self.vdb.emissive_rules();
        let mut base_uniform = self
            .generator
            .coarse_uniform_y_range(min_voxel[1], max_incl[1]);
        if base_uniform.is_none() && !out_of_world_air {
            let vs = crate::collision::VOXEL_SIZE_METERS;
            let min_m = [
                min_voxel[0] as f32 * vs,
                min_voxel[1] as f32 * vs,
                min_voxel[2] as f32 * vs,
            ];
            let max_m = [
                max_excl[0] as f32 * vs,
                max_excl[1] as f32 * vs,
                max_excl[2] as f32 * vs,
            ];
            base_uniform = self
                .generator
                .uniform_sample_for_class(self.generator.classify_region(min_m, max_m));
        }

        let active_hits = self.intersecting_active_dirty(cmin, cmax);
        let has_faulted = self.has_faulted_in_chunk_box(cmin, cmax);

        if let Some(base_sample) = base_uniform {
            let mut acc: Option<RegionSummary> = out_of_world_air.then_some(RegionSummary::EMPTY);
            if active_hits.is_empty() && !has_faulted {
                let uni = RegionSummary::from_uniform(base_sample, emissive);
                return acc.map_or(uni, |prev| prev.merge(uni));
            }
            if (active_hits.len() as u128) < chunk_count {
                let uni = RegionSummary::from_uniform(base_sample, emissive);
                acc = Some(acc.map_or(uni, |prev| prev.merge(uni)));
            }
            if has_faulted {
                let fault_summary = RegionSummary {
                    state: RegionState::Mixed,
                    flags: SummaryFlags::NONE,
                };
                acc = Some(acc.map_or(fault_summary, |prev| prev.merge(fault_summary)));
            }
            for cc in active_hits {
                let sub = self.query_chunk_subbox_summary(cc, min_voxel, max_excl);
                acc = Some(acc.map_or(sub, |prev| prev.merge(sub)));
            }
            return acc.unwrap_or(RegionSummary::EMPTY);
        }

        let full_flags = if emissive.is_empty() {
            SummaryFlags::FLUID_ACTIVE
        } else {
            SummaryFlags::FLUID_ACTIVE.union(SummaryFlags::EMISSIVE)
        };
        let mut acc: Option<RegionSummary> = out_of_world_air.then_some(RegionSummary::EMPTY);
        let chunk_edge_i128 = i128::from(CHUNK_EDGE);
        let clamped_max_excl = [
            max_excl[0].min(max_valid_excl),
            max_excl[1].min(max_valid_excl),
            max_excl[2].min(max_valid_excl),
        ];

        'outer: for cy in cmin.y..=cmax.y {
            let slice_oy = i128::from(cy) << voxel::CHUNK_SHIFT;
            let slice_min_y = i128::from(min_voxel[1]).max(slice_oy) as i64;
            let slice_max_incl_y = (clamped_max_excl[1].min(slice_oy + chunk_edge_i128) - 1) as i64;
            if let Some(slice_uni) = self
                .generator
                .coarse_uniform_y_range(slice_min_y, slice_max_incl_y)
                && !active_hits.iter().any(|c| c.y == cy)
                && !self.has_faulted_in_chunk_box(
                    ChunkCoord::new(cmin.x, cy, cmin.z),
                    ChunkCoord::new(cmax.x, cy, cmax.z),
                )
            {
                let sub = RegionSummary::from_uniform(slice_uni, emissive);
                acc = Some(acc.map_or(sub, |prev| prev.merge(sub)));
                if acc
                    .is_some_and(|s| s.state == RegionState::Mixed && s.flags.contains(full_flags))
                {
                    break 'outer;
                }
                continue;
            }
            for cz in cmin.z..=cmax.z {
                for cx in cmin.x..=cmax.x {
                    let cc = ChunkCoord::new(cx, cy, cz);
                    let sub = self.query_chunk_subbox_summary(cc, min_voxel, clamped_max_excl);
                    acc = Some(acc.map_or(sub, |prev| prev.merge(sub)));
                    if acc.is_some_and(|s| {
                        s.state == RegionState::Mixed && s.flags.contains(full_flags)
                    }) {
                        break 'outer;
                    }
                }
            }
        }
        acc.unwrap_or(RegionSummary::EMPTY)
    }

    fn intersecting_active_dirty(&self, cmin: ChunkCoord, cmax: ChunkCoord) -> Vec<ChunkCoord> {
        if self.active_dirty_l0.is_empty() {
            return Vec::new();
        }
        if cmin == cmax {
            return if self.active_dirty_l0.contains(&cmin) {
                vec![cmin]
            } else {
                Vec::new()
            };
        }
        self.active_dirty_l0
            .iter()
            .copied()
            .filter(|c| {
                c.x >= cmin.x
                    && c.x <= cmax.x
                    && c.y >= cmin.y
                    && c.y <= cmax.y
                    && c.z >= cmin.z
                    && c.z <= cmax.z
            })
            .collect()
    }

    fn has_faulted_in_chunk_box(&self, cmin: ChunkCoord, cmax: ChunkCoord) -> bool {
        let in_box = |c: ChunkCoord| {
            c.x >= cmin.x
                && c.x <= cmax.x
                && c.y >= cmin.y
                && c.y <= cmax.y
                && c.z >= cmin.z
                && c.z <= cmax.z
        };
        if self.faulted_chunks.keys().any(|&c| in_box(c)) {
            return true;
        }
        if let Some(storage) = self.storage.as_deref() {
            if cmin == cmax {
                return storage.is_chunk_faulted(cmin);
            }
            return storage.faulted_chunks().into_iter().any(|(c, _)| in_box(c));
        }
        false
    }

    fn query_chunk_subbox_summary(
        &self,
        cc: ChunkCoord,
        min_voxel: [i64; 3],
        max_excl: [i128; 3],
    ) -> RegionSummary {
        if self.is_chunk_faulted(cc) {
            return RegionSummary {
                state: RegionState::Mixed,
                flags: SummaryFlags::NONE,
            };
        }
        let origin = [
            i128::from(cc.x) << voxel::CHUNK_SHIFT,
            i128::from(cc.y) << voxel::CHUNK_SHIFT,
            i128::from(cc.z) << voxel::CHUNK_SHIFT,
        ];
        let chunk_edge_i128 = i128::from(CHUNK_EDGE);
        let ov_min = [
            i128::from(min_voxel[0]).max(origin[0]),
            i128::from(min_voxel[1]).max(origin[1]),
            i128::from(min_voxel[2]).max(origin[2]),
        ];
        let ov_max = [
            max_excl[0].min(origin[0] + chunk_edge_i128),
            max_excl[1].min(origin[1] + chunk_edge_i128),
            max_excl[2].min(origin[2] + chunk_edge_i128),
        ];
        if ov_min[0] >= ov_max[0] || ov_min[1] >= ov_max[1] || ov_min[2] >= ov_max[2] {
            return RegionSummary::EMPTY;
        }
        if self.vdb_present.contains(&cc) {
            let sub_origin = [ov_min[0] as i64, ov_min[1] as i64, ov_min[2] as i64];
            let sub_dims = [
                (ov_max[0] - ov_min[0]) as u32,
                (ov_max[1] - ov_min[1]) as u32,
                (ov_max[2] - ov_min[2]) as u32,
            ];
            return self.vdb.query_box_summary(sub_origin, sub_dims);
        }
        let emissive = self.vdb.emissive_rules();
        let local_min = [
            (ov_min[0] - origin[0]) as u8,
            (ov_min[1] - origin[1]) as u8,
            (ov_min[2] - origin[2]) as u8,
        ];
        let local_max = [
            (ov_max[0] - origin[0]) as u8,
            (ov_max[1] - origin[1]) as u8,
            (ov_max[2] - origin[2]) as u8,
        ];
        if let Some(storage) = self.storage.as_deref() {
            match storage.load_chunk(cc) {
                Ok(Some(chunk)) => {
                    return RegionSummary::from_chunk_subbox(
                        &chunk, local_min, local_max, emissive,
                    );
                }
                Ok(None) => {}
                Err(_) => {
                    return RegionSummary {
                        state: RegionState::Mixed,
                        flags: SummaryFlags::NONE,
                    };
                }
            }
        }
        if let Some(uni) = self
            .generator
            .coarse_uniform_y_range(ov_min[1] as i64, (ov_max[1] - 1) as i64)
        {
            return RegionSummary::from_uniform(uni, emissive);
        }
        let sub_vol = (ov_max[0] - ov_min[0])
            .saturating_mul(ov_max[1] - ov_min[1])
            .saturating_mul(ov_max[2] - ov_min[2]);
        if sub_vol <= 4096 {
            let mut acc: Option<RegionSummary> = None;
            for wz in (ov_min[2] as i64)..=(ov_max[2] - 1) as i64 {
                for wy in (ov_min[1] as i64)..=(ov_max[1] - 1) as i64 {
                    for wx in (ov_min[0] as i64)..=(ov_max[0] - 1) as i64 {
                        let s = self.generator.sample_l0_voxel(wx, wy, wz);
                        let rs = RegionSummary::from_uniform(s, emissive);
                        acc = Some(acc.map_or(rs, |prev| prev.merge(rs)));
                    }
                }
            }
            return acc.unwrap_or(RegionSummary::EMPTY);
        }
        let generated = GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(cc, &mut scratch)
            } else {
                self.generator.generate_chunk(cc)
            }
        });
        RegionSummary::from_chunk_subbox(&generated, local_min, local_max, emissive)
    }

    fn chunk_fault_reason(&self, coord: ChunkCoord) -> Option<String> {
        if let Some(reason) = self.faulted_chunks.get(&coord) {
            return Some(reason.clone());
        }
        self.storage.as_deref().and_then(|s| {
            if !s.is_chunk_faulted(coord) {
                return None;
            }
            Some(
                s.faulted_chunks()
                    .into_iter()
                    .find(|(c, _)| *c == coord)
                    .map_or_else(|| "storage chunk fault".to_owned(), |(_, r)| r),
            )
        })
    }

    /// 经由稀疏体素权威目录 `VdbVolume` 原子批量提交体素编辑，返回构网/光照结果与可冲突校验的 [`EditUndo`]。
    ///
    /// 若任一目标区块处于不可读故障态（或冷读取存储失败），返回 [`ChunkFaultError`] 并保持整批零修改，
    /// 绝不静默伪装为空提交。
    pub fn commit_vdb_edits(
        &mut self,
        edits: &[(WorldVoxel, VoxelSample)],
    ) -> Result<(EditOutcome, EditUndo), ChunkFaultError> {
        if edits.is_empty() {
            let empty_undo = self.vdb.commit_edits(&[]);
            return Ok((EditOutcome::default(), empty_undo));
        }
        let mut target_chunks: Vec<ChunkCoord> = edits
            .iter()
            .map(|(w, _)| ChunkCoord::from_world_voxel(w.x, w.y, w.z))
            .collect();
        target_chunks.sort_unstable();
        target_chunks.dedup();

        for &coord in &target_chunks {
            if let Some(reason) = self.chunk_fault_reason(coord) {
                return Err(ChunkFaultError { coord, reason });
            }
        }

        let temp_materialized = match self.materialize_chunks_in_vdb(&target_chunks) {
            Ok(temp) => temp,
            Err((coord, reason)) => {
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason.clone());
                return Err(ChunkFaultError { coord, reason });
            }
        };

        let undo = self.vdb.commit_edits(edits);
        if undo.is_empty() {
            self.evict_temp_vdb_chunks(&temp_materialized);
            return Ok((EditOutcome::default(), undo));
        }

        let (modified_coords, dirty_set) = collect_undo_entry_impacts(undo.entries());
        for cc in temp_materialized {
            if !modified_coords.contains(&cc) && !self.chunks.contains_key(&cc) {
                self.vdb_cold_retained.remove(&cc);
                if self.vdb_present.remove(&cc) {
                    self.vdb
                        .insert_chunk32(cc, ChunkData::uniform(VoxelSample::AIR));
                }
            }
        }

        let modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)> = modified_coords
            .into_iter()
            .map(|cc| (cc, Arc::new(self.vdb.get_chunk32(cc))))
            .collect();
        let outcome = self.finalize_vdb_chunk_edits(
            modified_chunks,
            dirty_set,
            undo.entries().len(),
            EditedVoxels::UndoEntries(undo.entries()),
        );
        Ok((outcome, undo))
    }

    /// 原子校验并应用 [`EditUndo`]：严格区分真实撤销冲突（[`VdbUndoError::Conflict`]）与区块存储故障（[`VdbUndoError::ChunkFaulted`]），
    /// 任一失败均整批拒绝且保持零修改。
    pub fn apply_vdb_undo(&mut self, undo: EditUndo) -> Result<EditOutcome, VdbUndoError> {
        if undo.is_empty() {
            return Ok(EditOutcome::default());
        }
        if undo.volume_id() != self.vdb.volume_id() {
            return Err(VdbUndoError::Conflict(UndoConflict::VolumeMismatch {
                expected: undo.volume_id(),
                actual: self.vdb.volume_id(),
            }));
        }
        let (modified_coords, dirty_set) = collect_undo_entry_impacts(undo.entries());
        let edited_points: Vec<[i64; 3]> = undo
            .entries()
            .iter()
            .map(|e| [e.world.x, e.world.y, e.world.z])
            .collect();
        for &coord in &modified_coords {
            if let Some(reason) = self.chunk_fault_reason(coord) {
                return Err(VdbUndoError::ChunkFaulted(ChunkFaultError {
                    coord,
                    reason,
                }));
            }
        }

        let temp_materialized = match self.materialize_chunks_in_vdb(&modified_coords) {
            Ok(temp) => temp,
            Err((coord, reason)) => {
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason.clone());
                return Err(VdbUndoError::ChunkFaulted(ChunkFaultError {
                    coord,
                    reason,
                }));
            }
        };

        let modified_voxels = undo.entries().len();
        if let Err(conflict) = self.vdb.apply_undo(undo) {
            self.evict_temp_vdb_chunks(&temp_materialized);
            return Err(VdbUndoError::Conflict(conflict));
        }

        let modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)> = modified_coords
            .into_iter()
            .map(|cc| (cc, Arc::new(self.vdb.get_chunk32(cc))))
            .collect();
        Ok(self.finalize_vdb_chunk_edits(
            modified_chunks,
            dirty_set,
            modified_voxels,
            EditedVoxels::Points(&edited_points),
        ))
    }

    fn materialize_chunks_in_vdb(
        &mut self,
        coords: &[ChunkCoord],
    ) -> Result<Vec<ChunkCoord>, (ChunkCoord, String)> {
        let mut temp_materialized = Vec::new();
        for &cc in coords {
            if !self.vdb_present.contains(&cc) {
                match load_or_generate_chunk(self.storage.as_deref(), &self.generator, cc) {
                    Ok(loaded) => {
                        self.vdb.insert_chunk32(cc, (*loaded).clone());
                        self.vdb_present.insert(cc);
                        if !self.chunks.contains_key(&cc) {
                            self.vdb_cold_retained.insert(cc);
                            temp_materialized.push(cc);
                        }
                    }
                    Err(reason) => {
                        self.evict_temp_vdb_chunks(&temp_materialized);
                        return Err((cc, reason));
                    }
                }
            }
        }
        Ok(temp_materialized)
    }

    fn evict_temp_vdb_chunks(&mut self, coords: &[ChunkCoord]) {
        for &cc in coords {
            if !self.chunks.contains_key(&cc) {
                self.vdb_cold_retained.remove(&cc);
                if self.vdb_present.remove(&cc) {
                    self.vdb
                        .insert_chunk32(cc, ChunkData::uniform(VoxelSample::AIR));
                }
            }
        }
    }

    fn finalize_vdb_chunk_edits(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_voxels: EditedVoxels<'_>,
    ) -> EditOutcome {
        self.finalize_authoritative_chunk_edits(
            modified_chunks,
            dirty_set,
            modified_voxels,
            false,
            edited_voxels,
        )
    }

    #[inline]
    fn is_visual_l0_target(&self, coord: ChunkCoord) -> bool {
        self.view.is_some()
            && (self.lod_tree.contains_l0(coord) || self.hysteresis_l0.contains(&coord))
    }

    /// 经由唯一权威体素目录读取或按需生成任意有效 3D 区块用于编辑（与当前 `LodTree` 视觉 L0 切分解耦）。
    ///
    /// 若区块已故障或持久化读取失败，记录故障并通知等待邻块，返回 `None` 拒绝写入。
    pub(crate) fn resolve_chunk_for_edit(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        if self.is_chunk_faulted(coord) {
            return None;
        }
        if let Some(chunk) = self.chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if self.vdb_present.contains(&coord) {
            return Some(Arc::new(self.vdb.get_chunk32(coord)));
        }
        if let Some(supply) = self.l0_supply_chunks.get(&coord) {
            return Some(Arc::clone(supply));
        }
        match load_or_generate_chunk(self.storage.as_deref(), &self.generator, coord) {
            Ok(loaded) => Some(loaded),
            Err(reason) => {
                self.in_flight_gen.remove(&coord);
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                self.deliver_center_faulted_l0_into_pending(coord);
                None
            }
        }
    }

    /// 物化指定期望 L0 区块；若本次实际新装入非全不透明区块（需要列顶天光封顶检查），返回 `true`。
    fn materialize_desired_l0_chunk_for_edit(&mut self, coord: ChunkCoord) -> bool {
        if self.chunks.contains_key(&coord)
            || self.is_chunk_faulted(coord)
            || !self.is_visual_l0_target(coord)
        {
            return false;
        }
        let loaded = if self.vdb_present.contains(&coord) {
            Ok(Arc::new(self.vdb.get_chunk32(coord)))
        } else if let Some(supply) = self.l0_supply_chunks.remove(&coord) {
            Ok(supply)
        } else {
            load_or_generate_chunk(self.storage.as_deref(), &self.generator, coord)
        };
        self.in_flight_gen.remove(&coord);
        match loaded {
            Ok(data) => {
                let summary = ChunkLightSummary::extract(&data, &self.content);
                let needs_sky_roof = !summary.is_all_opaque();
                let mut pending = std::mem::take(&mut self.pending_events);
                let need_flush = self.install_loaded_l0_chunk(coord, data, summary, &mut pending);
                if need_flush {
                    self.flush_ready_transitions(&mut pending);
                }
                self.pending_events = pending;
                needs_sky_roof
            }
            Err(reason) => {
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                self.deliver_center_faulted_l0_into_pending(coord);
                false
            }
        }
    }

    fn finalize_authoritative_chunk_edits(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        write_to_vdb: bool,
        edited_voxels: EditedVoxels<'_>,
    ) -> EditOutcome {
        if modified_voxels == 0
            || modified_chunks.is_empty()
            || modified_chunks
                .iter()
                .any(|(coord, _)| self.is_chunk_faulted(*coord))
        {
            return EditOutcome::default();
        }
        if let Some(storage) = &self.storage {
            storage.mark_dirty_batch(&modified_chunks);
        }
        for (coord, chunk) in &modified_chunks {
            self.in_flight_gen.remove(coord);
            self.l0_supply_chunks.remove(coord);
            if write_to_vdb {
                self.vdb.insert_chunk32(*coord, (**chunk).clone());
            }
            self.sync_resident_chunk_from_vdb(*coord, Arc::clone(chunk));
            self.wake_waiting_l0_meshes_for_data(*coord);
        }

        self.bump_surface_input_revs(dirty_set.iter().copied());
        let swap_affected = self.invalidate_dirty_l0_pending_and_detached(&dirty_set);
        let dispatch_after_refresh = self.record_dirty_l0_chunks(&modified_chunks, edited_voxels);

        // 先完成视图切面协调（含冷块首次变脏拆入 L0），再物化落入视觉 L0 的变更块及其必需光照邻域。
        let mut visual_modified: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::new();
        for (coord, chunk) in &modified_chunks {
            if self.chunks.contains_key(coord) {
                visual_modified.push((*coord, Arc::clone(chunk)));
            } else if self.is_visual_l0_target(*coord) {
                self.insert_chunk(*coord, Arc::clone(chunk));
                self.wake_waiting_l0_meshes_for_data(*coord);
                visual_modified.push((*coord, Arc::clone(chunk)));
            }
        }

        if !visual_modified.is_empty() {
            let summaries: Vec<(ChunkCoord, ChunkLightSummary)> = if visual_modified.len() <= 1 {
                visual_modified
                    .iter()
                    .map(|(coord, chunk)| {
                        (*coord, ChunkLightSummary::extract(chunk, &self.content))
                    })
                    .collect()
            } else {
                let content = &self.content;
                streamer_pool().install(|| {
                    visual_modified
                        .par_iter()
                        .map(|(coord, chunk)| (*coord, ChunkLightSummary::extract(chunk, content)))
                        .collect()
                })
            };
            let mut emissive_centers: Vec<ChunkCoord> = Vec::new();
            let mut sky_cols: HashMap<(i64, i64), i64> = HashMap::new();
            for (coord, summary) in summaries {
                let needs_rgb_neighbors =
                    summary.has_emitters() || self.light.chunk_has_rgb_or_emitters(coord);
                let needs_sky_roof = !summary.is_all_opaque();
                if self.light.upsert_summary(coord, summary) {
                    self.pending_light_dirty.push(coord);
                }
                if needs_rgb_neighbors {
                    emissive_centers.push(coord);
                }
                if needs_sky_roof {
                    sky_cols
                        .entry((coord.x, coord.z))
                        .and_modify(|min_y| *min_y = (*min_y).min(coord.y))
                        .or_insert(coord.y);
                }
            }

            // 仅当变更块涉及发光体或既有 RGB 光照时，提前物化其未加载期望 L0 3×3×3 邻域，
            // 避免非发光编辑强行把冷邻块拖入 chunks，同时确保冷启动边界发光块点光直达邻块；
            // 新物化的非全不透明邻块须并入 `sky_cols`，避免其上方 dy>=2 地表封顶未物化导致天光泄漏。
            for coord in emissive_centers {
                for dz in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            if let Some(nb) = coord.offset(dx, dy, dz)
                                && self.materialize_desired_l0_chunk_for_edit(nb)
                            {
                                sky_cols
                                    .entry((nb.x, nb.z))
                                    .and_modify(|min_y| *min_y = (*min_y).min(nb.y))
                                    .or_insert(nb.y);
                            }
                        }
                    }
                }
            }
            if !sky_cols.is_empty()
                && let Some((_, max_ry)) = self.lod_tree.root_y_span()
            {
                let top_bound = (i128::from(max_ry) + 1) << self.config.max_lod;
                for ((cx, cz), min_y) in sky_cols {
                    let max_y = top_bound
                        .min(i128::from(min_y) + 64)
                        .min(i128::from(i64::MAX)) as i64;
                    let mut cy = min_y.saturating_add(1);
                    while cy <= max_y {
                        self.materialize_desired_l0_chunk_for_edit(ChunkCoord::new(cx, cy, cz));
                        if cy == i64::MAX {
                            break;
                        }
                        cy += 1;
                    }
                }
            }
        }

        let (dirty_chunks, updated_meshes) = self.finish_dirty_l0_geometry_refresh(
            &dirty_set,
            &swap_affected,
            dispatch_after_refresh,
        );

        // 在全部受影响 L0 区块与邻域均已物化就绪后一次性结算光照，避免冷启动漏推邻块点光或深岩暗瓦片。
        let light_seeds = std::mem::take(&mut self.pending_light_dirty);
        let light_changed = self.light.relight_dirty(&light_seeds);
        let updated_lights = self.collect_light_tile_updates(&light_seeds, &light_changed);

        EditOutcome {
            modified_voxels,
            dirty_chunks,
            updated_meshes,
            updated_lights,
        }
    }

    /// 直接依据碰撞层命中形态（`hit.is_block`）经唯一权威体素只读路径定位破坏目标格与外侧放置格。
    #[must_use]
    pub fn pick_voxel_from_hit(&self, hit: crate::collision::RaycastHit) -> Option<PickedVoxel> {
        let mut cold_cache = None;
        edit::pick_voxel_from_hit_with(|v| self.sample_voxel_with_cache(v, &mut cold_cache), hit)
    }

    /// 按已确认的命中形态（`is_block`）经唯一权威体素只读路径定位射线命中点的破坏目标格与外侧空气放置格。
    #[must_use]
    pub fn pick_voxel(
        &self,
        hit_point: [f32; 3],
        hit_normal: [f32; 3],
        is_block: bool,
    ) -> Option<PickedVoxel> {
        let mut cold_cache = None;
        edit::pick_voxel_with(
            |v| self.sample_voxel_with_cache(v, &mut cold_cache),
            hit_point,
            hit_normal,
            is_block,
        )
    }

    /// 直接权威 COW 编辑任意有效 3D 坐标的单格硬方块（解耦于 `LodTree` 视觉 L0 切分，按需同步 L0 或刷新远距 `Ln`）。
    pub fn edit_block(&mut self, world_voxel: [i64; 3], block: BlockId) -> EditOutcome {
        let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let Some(chunk) = self.resolve_chunk_for_edit(center) else {
            return EditOutcome::default();
        };
        if chunk.get(local.index()).block == block {
            return EditOutcome::default();
        }
        let mut editor = chunk.edit();
        editor.set_block(local.index(), block);
        let updated = Arc::new(editor.finish_compacted());
        let dirty_set = edit::block_dirty_chunks(center, local)
            .into_iter()
            .collect();
        let edited_points = [world_voxel];
        self.commit_chunk_batch(
            vec![(center, updated)],
            dirty_set,
            1,
            EditedVoxels::Points(&edited_points),
        )
    }

    /// 单格自然体素增量放置（仅在目标空气格且无硬方块时生效，绝不覆写原山坡实体，解耦于视觉 L0 切分）。
    pub fn place_natural_voxel(
        &mut self,
        world_voxel: [i64; 3],
        material: NaturalId,
    ) -> EditOutcome {
        let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let Some(chunk) = self.resolve_chunk_for_edit(center) else {
            return EditOutcome::default();
        };
        let Some(updated) = edit::apply_single_natural_place(&chunk, local, material) else {
            return EditOutcome::default();
        };
        let dirty_set = edit::natural_dirty_chunks(center, local)
            .into_iter()
            .collect();
        let edited_points = [world_voxel];
        self.commit_chunk_batch(
            vec![(center, Arc::new(updated))],
            dirty_set,
            1,
            EditedVoxels::Points(&edited_points),
        )
    }

    fn commit_prepared_break(
        &mut self,
        world_voxel: [i64; 3],
        prepare: impl FnOnce(
            &ChunkData,
            ChunkCoord,
            LocalPos,
        ) -> Option<(ChunkData, MinedVoxel, Vec<ChunkCoord>)>,
    ) -> (EditOutcome, Option<MinedVoxel>) {
        let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let Some(chunk) = self.resolve_chunk_for_edit(center) else {
            return (EditOutcome::default(), None);
        };
        let Some((updated, mined, dirty)) = prepare(&chunk, center, local) else {
            return (EditOutcome::default(), None);
        };
        let dirty_set = dirty.into_iter().collect();
        let edited_points = [world_voxel];
        let outcome = self.commit_chunk_batch(
            vec![(center, Arc::new(updated))],
            dirty_set,
            1,
            EditedVoxels::Points(&edited_points),
        );
        (outcome, Some(mined))
    }

    /// 单格自然体素原子破坏（检查 `diggable`，推回空气并更新受影响块，返回 `MinedVoxel`）。
    pub fn break_natural_voxel(
        &mut self,
        world_voxel: [i64; 3],
        registry: &ContentRegistry,
    ) -> (EditOutcome, Option<MinedVoxel>) {
        self.commit_prepared_break(world_voxel, |chunk, center, local| {
            edit::prepare_single_natural_break(chunk, center, local, world_voxel, registry)
        })
    }

    /// 统一体素格原子破坏入口（硬方块优先，否则破坏自然体素格并返回 `MinedVoxel`）。
    pub fn break_voxel(
        &mut self,
        world_voxel: [i64; 3],
        registry: &ContentRegistry,
    ) -> (EditOutcome, Option<MinedVoxel>) {
        self.commit_prepared_break(world_voxel, |chunk, center, local| {
            edit::prepare_single_voxel_break(chunk, center, local, world_voxel, registry)
        })
    }

    /// 直接权威 COW 球形雕刻/填充任意有效 3D 坐标的自然地形（解耦于视觉 L0 切分，按需同步 L0 或刷新远距 `Ln`）。
    pub fn edit_natural_sphere(
        &mut self,
        center_m: [f32; 3],
        radius_m: f32,
        delta_density: i16,
        material: NaturalId,
    ) -> EditOutcome {
        if delta_density == 0 {
            return EditOutcome::default();
        }
        let Some((min_c, max_c)) = edit::sphere_candidate_chunks(center_m, radius_m) else {
            return EditOutcome::default();
        };
        let mut modified_chunks = Vec::new();
        let mut dirty_set = HashSet::new();
        let mut edited_points = Vec::new();
        let mut modified_voxels = 0_usize;

        let default_material = self.generator.palette().rock;
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let Some(chunk) = self.resolve_chunk_for_edit(coord) else {
                        return EditOutcome::default();
                    };
                    if let Some(chunk_edit) = edit::apply_sphere_to_chunk(
                        &chunk,
                        coord,
                        center_m,
                        radius_m,
                        delta_density,
                        material,
                        default_material,
                    ) {
                        modified_voxels += chunk_edit.edited_points.len();
                        edited_points.extend(chunk_edit.edited_points);
                        modified_chunks.push((coord, Arc::new(chunk_edit.updated)));
                        edit::insert_natural_dirty_neighbors(
                            coord,
                            chunk_edit.dirty_min,
                            chunk_edit.dirty_max,
                            &mut dirty_set,
                        );
                    }
                }
            }
        }

        self.commit_chunk_batch(
            modified_chunks,
            dirty_set,
            modified_voxels,
            EditedVoxels::Points(&edited_points),
        )
    }

    pub(crate) fn commit_chunk_batch(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_voxels: EditedVoxels<'_>,
    ) -> EditOutcome {
        self.finalize_authoritative_chunk_edits(
            modified_chunks,
            dirty_set,
            modified_voxels,
            true,
            edited_voxels,
        )
    }

    fn finish_dirty_l0_geometry_refresh(
        &mut self,
        dirty_set: &HashSet<ChunkCoord>,
        swap_affected: &HashSet<ChunkCoord>,
        dispatch_after_refresh: bool,
    ) -> (Vec<ChunkCoord>, Vec<(LodCoord, Arc<SurfaceGeometry>)>) {
        if dirty_set.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let dirty_chunks: Vec<ChunkCoord> = dirty_set
            .iter()
            .copied()
            .filter(|c| self.chunks.contains_key(c))
            .collect();
        let mut refresh = self.rebuild_dirty_l0_targets(dirty_set);
        if !swap_affected.is_empty() {
            self.reconcile_pending_mesh_swaps(
                swap_affected,
                &refresh.fresh_visuals,
                Some(&mut refresh.updated_meshes),
            );
        }
        if dispatch_after_refresh {
            let mut pending = std::mem::take(&mut self.pending_events);
            if self.dispatch_pending(&mut pending) {
                self.flush_ready_transitions(&mut pending);
            }
            self.pending_events = pending;
        }
        (dirty_chunks, refresh.updated_meshes)
    }

    fn invalidate_dirty_l0_pending_and_detached(
        &mut self,
        dirty_set: &HashSet<ChunkCoord>,
    ) -> HashSet<ChunkCoord> {
        let mut swap_affected = HashSet::new();
        if !self.pending_events.is_empty() {
            self.pending_events.retain(|ev| match ev {
                WorldEvent::MeshReady { coord, .. }
                    if coord.level == 0 && dirty_set.contains(&coord.coord) =>
                {
                    false
                }
                WorldEvent::MeshSwap(batch) => {
                    for (lod, _) in &batch.install {
                        if lod.level == 0 && dirty_set.contains(&lod.coord) {
                            swap_affected.insert(lod.coord);
                        }
                    }
                    true
                }
                _ => true,
            });
        }

        let mut requeued_gen = false;
        for &coord in dirty_set {
            if self.chunks.contains_key(&coord) {
                continue;
            }
            let lod = LodCoord::l0(coord);
            self.in_flight_mesh.remove(&coord);
            self.cancel_l0_mesh(coord);
            self.staged_meshes.remove(&lod);
            self.fault_degraded_visual_revs.remove(&coord);
            let physics_held = self.physics_l0_demand.contains_key(&coord);
            if !physics_held {
                self.l0_geometries.remove(&coord);
                let _ = self.collider.remove_geometry(coord);
            }
            if self.is_desired(lod) && !self.is_chunk_faulted(coord) {
                requeued_gen |= self.enqueue_gen(coord, false);
                if !physics_held {
                    requeued_gen |= self.schedule_l0_mesh_deferred(coord, false);
                }
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        swap_affected
    }

    /// 对 `pending_events` 中受影响的待发 `MeshSwap` 做严格分类处理：
    /// - 历史已卸载块或自身故障块仅更新批次载荷为 `empty_geometry`，严禁复活已释放槽位或碰撞体；
    /// - 仍在活跃视觉切面且已有最新有效几何的成员原地替换为最新 `Arc`；
    /// - 仍在活跃视觉切面但缺有效结果（待异步重算）的成员绝不冒充为 `empty_geometry` 照发父卸载，
    ///   而是将整批尚未发出的 `MeshSwap` 回退至 `staged_meshes` 与 `stale_delivered`，待异步结果齐备再原子换挡。
    fn reconcile_pending_mesh_swaps(
        &mut self,
        affected: &HashSet<ChunkCoord>,
        fresh_visuals: &HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
        updated_meshes: Option<&mut Vec<(LodCoord, Arc<SurfaceGeometry>)>>,
    ) {
        if self.pending_events.is_empty() || affected.is_empty() {
            return;
        }
        let old_events = std::mem::take(&mut self.pending_events);
        let mut new_events = Vec::with_capacity(old_events.len());
        let mut rolled_back_lods: HashSet<LodCoord> = HashSet::new();
        let mut in_place_updated_l0: HashSet<ChunkCoord> = HashSet::new();
        let mut requeued_gen = false;

        for ev in old_events {
            let WorldEvent::MeshSwap(mut batch) = ev else {
                new_events.push(ev);
                continue;
            };

            let mut touches_affected = false;
            let mut needs_rollback = false;
            for (lod, _) in &batch.install {
                if lod.level != 0 || !affected.contains(&lod.coord) {
                    continue;
                }
                touches_affected = true;
                let coord = lod.coord;
                let has_fresh = fresh_visuals.contains_key(&coord)
                    || (self.neighborhood_faulted_mask(coord) == 0
                        && self.is_l0_slot_complete_and_valid(coord));
                if has_fresh || self.is_chunk_faulted(coord) {
                    continue;
                }
                let active_in_cut = self.is_desired(*lod) || self.delivered[0].contains(&coord);
                if active_in_cut {
                    needs_rollback = true;
                    break;
                }
            }

            if !touches_affected {
                new_events.push(WorldEvent::MeshSwap(batch));
                continue;
            }

            if needs_rollback {
                requeued_gen |= self.rollback_pending_mesh_swap(
                    batch,
                    affected,
                    fresh_visuals,
                    &mut rolled_back_lods,
                );
                continue;
            }

            for (lod, geom) in &mut batch.install {
                if lod.level != 0 || !affected.contains(&lod.coord) {
                    continue;
                }
                let coord = lod.coord;
                if let Some(fresh) = fresh_visuals.get(&coord) {
                    *geom = Arc::clone(fresh);
                    in_place_updated_l0.insert(coord);
                } else if self.neighborhood_faulted_mask(coord) == 0
                    && self.is_l0_slot_complete_and_valid(coord)
                {
                    *geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                    in_place_updated_l0.insert(coord);
                } else {
                    *geom = Arc::clone(&self.empty_geometry);
                }
            }
            new_events.push(WorldEvent::MeshSwap(batch));
        }

        if !rolled_back_lods.is_empty() || !in_place_updated_l0.is_empty() {
            new_events.retain(|ev| match ev {
                WorldEvent::MeshReady { coord, .. } => {
                    !rolled_back_lods.contains(coord)
                        && !(coord.level == 0 && in_place_updated_l0.contains(&coord.coord))
                }
                _ => true,
            });
            if let Some(updated) = updated_meshes {
                updated.retain(|(lod, _)| !rolled_back_lods.contains(lod));
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        self.pending_events = new_events;
    }

    fn rollback_pending_mesh_swap(
        &mut self,
        batch: MeshSwapBatch,
        affected: &HashSet<ChunkCoord>,
        fresh_visuals: &HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
        rolled_back_lods: &mut HashSet<LodCoord>,
    ) -> bool {
        let mut requeued_gen = false;
        let mut requeued_lod = false;
        // 1. 恢复尚未发送给客户端的待卸载旧节点（其在客户端屏幕上仍然完整在屏）。
        for &u in &batch.unload {
            self.insert_delivered(u);
            if u.level > 0 {
                if self.pending_swap_unloaded_non_empty.remove(&u) {
                    self.delivered_non_empty_lod.insert(u);
                }
                if let Some(prev_refresh) = self.pending_swap_unloaded_refreshes.remove(&u) {
                    self.lod_overlay.merge_or_restore_refresh(u, prev_refresh);
                }
            }
            if !self.is_desired(u) {
                self.stale_delivered.insert(u);
            }
        }

        // 2. 撤销本批次中尚未发出的安装项并回退至暂存等待齐备。
        for (lod, geom) in batch.install {
            let is_spec_update = lod.level > 0
                && !batch.unload.iter().any(|&u| {
                    (u.level > lod.level && lod.has_ancestor(u))
                        || (u.level < lod.level && u.has_ancestor(lod))
                });
            if is_spec_update {
                let spec = self
                    .delivered_lod_specs
                    .remove(&lod)
                    .unwrap_or_else(|| self.lod_tree.transition_spec(lod));
                if self.is_desired(lod) {
                    if self.lod_overlay.has_refresh(lod) {
                        // 已被编辑标为待刷新的粗节点严禁把编辑前旧几何复活进 staged_meshes，
                        // 维持 delivered_lod_specs 移除后的换批栅栏并确保刷新任务在队列中。
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                        if !self.in_flight_lod.contains_key(&lod)
                            && !self.pending_lod.iter().any(|&(_, c)| c == lod)
                        {
                            self.pending_lod
                                .push((world_distance_sq(self.focus_chunk, lod), lod));
                            requeued_lod = true;
                        }
                    } else if !self.in_flight_lod.contains_key(&lod) {
                        self.staged_meshes.insert(lod, geom);
                        self.staged_lod_specs.insert(lod, spec);
                        self.staged_lod_refresh_revs.remove(&lod);
                    }
                }
                continue;
            }

            let prev_spec = if lod.level > 0 {
                self.delivered_lod_specs.get(&lod).copied()
            } else {
                None
            };
            let _ = self.remove_delivered(lod);
            self.stale_delivered.remove(&lod);
            rolled_back_lods.insert(lod);

            if !self.is_desired(lod) {
                if lod.level == 0 {
                    self.release_visual_l0_geometry(lod.coord);
                }
                continue;
            }

            if lod.level == 0 {
                let coord = lod.coord;
                if affected.contains(&coord) {
                    if let Some(fresh) = fresh_visuals.get(&coord) {
                        self.staged_meshes.insert(lod, Arc::clone(fresh));
                        self.staged_lod_specs.remove(&lod);
                    } else if self.neighborhood_faulted_mask(coord) == 0
                        && self.is_l0_slot_complete_and_valid(coord)
                    {
                        let valid_geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                        self.staged_meshes.insert(lod, valid_geom);
                        self.staged_lod_specs.remove(&lod);
                    } else if self.is_chunk_faulted(coord) {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        self.staged_meshes
                            .insert(lod, Arc::clone(&self.empty_geometry));
                        self.staged_lod_specs.remove(&lod);
                    } else {
                        self.staged_meshes.remove(&lod);
                        if !self.in_flight_mesh.contains_key(&coord) {
                            requeued_gen |= self.schedule_l0_mesh_deferred(
                                coord,
                                self.physics_l0_demand.contains_key(&coord),
                            );
                        }
                    }
                } else {
                    self.staged_meshes.insert(lod, geom);
                    self.staged_lod_specs.remove(&lod);
                }
            } else {
                let spec = prev_spec.unwrap_or_else(|| self.lod_tree.transition_spec(lod));
                if self.lod_overlay.has_refresh(lod) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    self.staged_lod_refresh_revs.remove(&lod);
                    if !self.in_flight_lod.contains_key(&lod)
                        && !self.pending_lod.iter().any(|&(_, c)| c == lod)
                    {
                        self.pending_lod
                            .push((world_distance_sq(self.focus_chunk, lod), lod));
                        requeued_lod = true;
                    }
                } else if !self.in_flight_lod.contains_key(&lod) {
                    self.staged_meshes.insert(lod, geom);
                    self.staged_lod_specs.insert(lod, spec);
                    self.staged_lod_refresh_revs.remove(&lod);
                }
            }
        }
        if requeued_lod {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }
        requeued_gen
    }

    /// 即时编辑热路径的统一同步构建入口：对所有受影响且存在活跃消费者（驻留视觉 ∪ 物理保活）的 `L0` 区块，
    /// 按权威完整 `3×3×3` 邻域（含已淘汰冷盘邻块）同步构建一次并统一安装交付；不绕开有效性认证或故障隔离。
    fn rebuild_dirty_l0_targets(&mut self, dirty_set: &HashSet<ChunkCoord>) -> DirtyL0Refresh {
        let mut targets = Vec::with_capacity(dirty_set.len());
        for &coord in dirty_set {
            if self.is_chunk_faulted(coord) {
                continue;
            }
            let lod = LodCoord::l0(coord);
            let visual_resident_active = self.chunks.contains_key(&coord)
                && (self.view.is_none() || self.is_desired(lod) || self.is_delivered(lod));
            let physics_active = self.physics_l0_demand.contains_key(&coord);
            if !visual_resident_active && !physics_active {
                if self.chunks.contains_key(&coord) {
                    self.in_flight_mesh.remove(&coord);
                    self.cancel_l0_mesh(coord);
                    self.staged_meshes.remove(&lod);
                    self.fault_degraded_visual_revs.remove(&coord);
                    self.l0_geometries.remove(&coord);
                    let _ = self.collider.remove_geometry(coord);
                }
                continue;
            }
            self.in_flight_mesh.remove(&coord);
            self.cancel_l0_mesh(coord);
            self.staged_meshes.remove(&lod);
            targets.push(coord);
        }
        if targets.is_empty() {
            return DirtyL0Refresh {
                updated_meshes: Vec::new(),
                fresh_visuals: HashMap::new(),
            };
        }

        let mut jobs: Vec<(ChunkCoord, L0NeighborSlots, bool)> = Vec::with_capacity(targets.len());
        for coord in targets {
            let Some(ReadySyncL0Neighborhood {
                slots,
                neighbor_faulted,
            }) = self.collect_l0_neighborhood_sync(coord)
            else {
                // 中心块自身不可读/故障：绝不进入构网提取，直接完成故障清理与空降级视觉交付。
                self.deliver_center_faulted_l0_into_pending(coord);
                continue;
            };
            let lod = LodCoord::l0(coord);
            let visual_active = self.chunks.contains_key(&coord)
                || self.is_desired(lod)
                || self.delivered[0].contains(&coord);
            if neighbor_faulted && !visual_active {
                // 仅有物理需求但邻域出现故障：直接清除物理保活与碰撞体，无需构网。
                self.cleanup_faulted_physics_demand(coord);
                continue;
            }
            jobs.push((coord, slots, neighbor_faulted));
        }

        let mut built: Vec<(ChunkCoord, Arc<SurfaceGeometry>, bool)> =
            Vec::with_capacity(jobs.len());
        #[cfg(test)]
        let hook = self.mesh_test_hook.clone();
        if jobs.len() == 1 {
            let (coord, slots, fault_degraded) = jobs.pop().expect("长度已确认为 1");
            let geom = if !fault_degraded && is_guaranteed_empty_l0(&slots) {
                Arc::clone(&self.empty_geometry)
            } else {
                #[cfg(test)]
                if let Some(ref h) = hook {
                    h.record_build(coord);
                }
                build_l0_mesh(coord, &slots, &self.empty_geometry).1
            };
            built.push((coord, geom, fault_degraded));
        } else if !jobs.is_empty() {
            let empty = &self.empty_geometry;
            let parallel_built: Vec<(ChunkCoord, Arc<SurfaceGeometry>, bool)> = streamer_pool()
                .install(|| {
                    jobs.into_par_iter()
                        .map(|(coord, slots, fault_degraded)| {
                            let geom = if !fault_degraded && is_guaranteed_empty_l0(&slots) {
                                Arc::clone(empty)
                            } else {
                                #[cfg(test)]
                                if let Some(ref h) = hook {
                                    h.record_build(coord);
                                }
                                build_l0_mesh(coord, &slots, empty).1
                            };
                            (coord, geom, fault_degraded)
                        })
                        .collect()
                });
            built.extend(parallel_built);
        }

        let mut candidates = Vec::with_capacity(built.len());
        let mut fresh_visuals = HashMap::with_capacity(built.len());
        for (coord, geom, fault_degraded) in built {
            let lod = LodCoord::l0(coord);
            let now_faulted = fault_degraded || self.neighborhood_faulted_mask(coord) != 0;
            let visual_resident_active = self.chunks.contains_key(&coord)
                && (self.view.is_none() || self.is_desired(lod) || self.is_delivered(lod));
            let visual_desired = self.is_desired(lod);
            let visual_delivered = self.delivered[0].contains(&coord);
            let visual_active = visual_resident_active || visual_desired || visual_delivered;
            let need_physics = self.physics_l0_demand.contains_key(&coord);

            if now_faulted {
                self.cleanup_faulted_physics_demand(coord);
                self.cancel_l0_mesh(coord);
                if visual_active && !self.is_chunk_faulted(coord) {
                    self.fault_degraded_visual_revs
                        .insert(coord, self.surface_input_rev(coord));
                    let mut pending = std::mem::take(&mut self.pending_events);
                    if self.deliver_l0_visual_degraded(coord, Arc::clone(&geom), &mut pending) {
                        self.flush_ready_transitions(&mut pending);
                    }
                    self.pending_events = pending;
                    fresh_visuals.insert(coord, Arc::clone(&geom));
                    if visual_resident_active {
                        candidates.push((lod, geom));
                    }
                }
                continue;
            }

            let stamp = L0GeometryStamp::new(self.surface_input_rev(coord));
            self.fault_degraded_visual_revs.remove(&coord);
            let visual_held = visual_active || self.staged_meshes.contains_key(&lod);
            self.install_complete_l0_slot(coord, &geom, stamp, visual_held, need_physics);

            if visual_active {
                let mut pending = std::mem::take(&mut self.pending_events);
                if self.deliver_l0_visual_event(coord, Arc::clone(&geom), &mut pending) {
                    self.flush_ready_transitions(&mut pending);
                }
                self.pending_events = pending;
                fresh_visuals.insert(coord, Arc::clone(&geom));
                if visual_resident_active {
                    candidates.push((lod, geom));
                }
            }
        }

        // 仅返回本轮实际交付（未继续滞留 staged_meshes 等待未齐兄弟）的更新，避免延迟双交付与客户端抢装重叠。
        let updated_meshes: Vec<(LodCoord, Arc<SurfaceGeometry>)> = candidates
            .into_iter()
            .filter(|(lod, _)| self.is_delivered(*lod) && !self.staged_meshes.contains_key(lod))
            .collect();

        if !updated_meshes.is_empty() {
            self.pending_events.retain(|ev| {
                !matches!(
                    ev,
                    WorldEvent::MeshReady { coord, .. }
                        if updated_meshes.iter().any(|(u, _)| u == coord)
                )
            });
        }
        DirtyL0Refresh {
            updated_meshes,
            fresh_visuals,
        }
    }

    fn chunk_matches_uniform_baseline(&self, coord: ChunkCoord, chunk: &ChunkData) -> bool {
        chunk
            .uniform_value()
            .is_some_and(|uni| self.uniform_matches_baseline(coord, uni))
    }

    fn uniform_matches_baseline(&self, coord: ChunkCoord, uni: VoxelSample) -> bool {
        if let Some(base) = self.generator.classify_chunk_uniform(coord) {
            return base == uni;
        }
        let baseline = GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(coord, &mut scratch)
            } else {
                self.generator.generate_chunk(coord)
            }
        });
        baseline.uniform_value() == Some(uni)
    }

    fn chunk_solid_matches_baseline(&self, coord: ChunkCoord, chunk: &ChunkData) -> bool {
        chunk
            .solid_uniform_value()
            .is_some_and(|solid| self.solid_uniform_matches_baseline(coord, solid))
    }

    fn solid_uniform_matches_baseline(
        &self,
        coord: ChunkCoord,
        solid: (voxel::NaturalSample, voxel::BlockId),
    ) -> bool {
        if let Some(base) = self.generator.classify_chunk_uniform(coord) {
            return (base.natural, base.block) == solid;
        }
        let baseline = GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(coord, &mut scratch)
            } else {
                self.generator.generate_chunk(coord)
            }
        });
        baseline.solid_uniform_value() == Some(solid)
    }

    fn maybe_fold_loaded_uniform_dirty(&mut self, coord: ChunkCoord, chunk: &ChunkData) {
        if self.active_surface_dirty_l0.contains(&coord)
            && self.chunk_solid_matches_baseline(coord, chunk)
        {
            self.active_surface_dirty_l0.remove(&coord);
        }
        if self.active_dirty_l0.contains(&coord)
            && self.chunk_matches_uniform_baseline(coord, chunk)
        {
            self.active_dirty_l0.remove(&coord);
            let _ = self
                .lod_overlay
                .remove_dirty_coord(coord, self.config.max_lod);
            crate::lod_overlay::for_each_affected_lod(coord, MAX_LOD_LEVEL, |lod| {
                self.mesh_cache.invalidate(lod);
            });
        }
    }

    #[inline]
    fn highest_delivered_lod(&self) -> u8 {
        (1..=MAX_LOD_LEVEL)
            .rev()
            .find(|&lvl| !self.delivered[lvl as usize].is_empty())
            .unwrap_or(0)
    }

    fn record_dirty_l0_chunks(
        &mut self,
        dirty: &[(ChunkCoord, Arc<ChunkData>)],
        edited_voxels: EditedVoxels<'_>,
    ) -> bool {
        let mut active_upsert: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::new();
        let mut affected: Vec<LodCoord> = Vec::new();
        let mut coverage_changed = false;
        // 即使当前 config.max_lod 被临时降档，仍在屏的高层已交付粗节点也必须纳入影响枚举并登记刷新义务。
        let affected_max_lod = self.config.max_lod.max(self.highest_delivered_lod());

        for (coord, chunk) in dirty {
            let coord = *coord;
            if self.storage.is_some() {
                self.persisted_dirty.insert(coord);
            }
            if self.chunk_solid_matches_baseline(coord, chunk) {
                self.active_surface_dirty_l0.remove(&coord);
            } else {
                self.active_surface_dirty_l0.insert(coord);
            }
            // 无论当前 max_lod 是否临时降档，一律失效 1..=MAX_LOD_LEVEL 全部受影响粗节点缓存，
            // 防止降档期间编辑/折叠后再次升档复用过期高层网格缓存。
            crate::lod_overlay::for_each_affected_lod(coord, MAX_LOD_LEVEL, |lod| {
                self.mesh_cache.invalidate(lod);
            });
            if self.chunk_matches_uniform_baseline(coord, chunk) {
                if self.active_dirty_l0.remove(&coord) {
                    coverage_changed = true;
                }
                for lod in self.lod_overlay.remove_dirty_coord(coord, affected_max_lod) {
                    if !affected.contains(&lod) {
                        affected.push(lod);
                    }
                }
                if !self.chunks.contains_key(&coord) && self.vdb_cold_retained.remove(&coord) {
                    if self.supply_refcounts.contains_key(&coord) {
                        self.l0_supply_chunks.insert(coord, Arc::clone(chunk));
                    }
                    self.vdb_present.remove(&coord);
                    self.vdb
                        .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
                }
            } else {
                if self.active_dirty_l0.insert(coord) {
                    coverage_changed = true;
                }
                active_upsert.push((coord, Arc::clone(chunk)));
            }
        }
        if !active_upsert.is_empty() {
            for lod in self
                .lod_overlay
                .upsert_dirty_batch(&active_upsert, affected_max_lod)
            {
                if !affected.contains(&lod) {
                    affected.push(lod);
                }
            }
        }
        let Some(view) = self.view else {
            return false;
        };
        // 先按本次实际修改的精确体素坐标，为采样带真正受影响的粗节点登记内容刷新义务与接缝脏掩码，
        // 并失效旧暂存/在途任务，再执行切面协调；未触及粗节点实际采样带的远端编辑不制造伪刷新。
        let mut impacted_lods = Vec::new();
        for &lod in &affected {
            let Some((dirty_face_mask, dirty_edge_mask)) =
                compute_lod_edit_impact(lod, edited_voxels)
            else {
                continue;
            };
            impacted_lods.push(lod);
            self.in_flight_lod.remove(&lod);
            if self.staged_meshes.remove(&lod).is_some() {
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
            }
            let _ = self
                .lod_overlay
                .mark_refresh(lod, dirty_face_mask, dirty_edge_mask);
        }
        if coverage_changed {
            // 先更新切面与队列，暂缓后台异步派发，避免与随后的同步编辑构建并发重算同一新版本。
            self.reconcile_view_inner(view, true, false);
        }
        let center = self.focus_chunk;
        let mut queued = 0_usize;
        for lod in impacted_lods {
            if !self.is_desired(lod) {
                // 仍在屏（stale_delivered）的粗节点必须保留其未交付内容刷新义务，直至真正退场或折返后完成刷新交付。
                if !self.is_delivered(lod) {
                    self.lod_overlay.clear_refresh(lod);
                }
                continue;
            }
            if !self.in_flight_lod.contains_key(&lod)
                && !self.pending_lod.iter().any(|&(_, c)| c == lod)
            {
                self.pending_lod.push((world_distance_sq(center, lod), lod));
                queued += 1;
            }
        }
        if queued > 0 {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }
        coverage_changed || queued > 0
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

    /// 判断单个 `L0` 区块在当前查询下的权威几何就绪三态（完全独立于视觉 `LodTree` 层级、2:1 平衡与 GPU 交付）：
    ///
    /// - 自身或其 `3×3×3` 邻域存在不可读故障块时恒定返回 `AabbCollisionReadiness::Faulted`（最高优先级）；
    /// - 已安装完整有效 `L0` 共享几何且无待构网/在途重算任务时返回 `AabbCollisionReadiness::Ready`；
    /// - 权威数据确证绝对无表面（纯空气/均匀纯水且 27 邻域无未折叠脏表面与故障）时返回 `AabbCollisionReadiness::Ready`；
    /// - 其余可能含表面或仍待加载/构网的区块返回 `AabbCollisionReadiness::Loading`。
    #[must_use]
    pub fn chunk_collision_readiness(&self, coord: ChunkCoord) -> AabbCollisionReadiness {
        if self.neighborhood_faulted_mask(coord) != 0 {
            return AabbCollisionReadiness::Faulted;
        }
        if self.is_l0_slot_complete_and_valid(coord)
            && !self.needs_mesh.contains(&coord)
            && !self.ready_mesh.contains(&coord)
            && !self.in_flight_mesh.contains_key(&coord)
        {
            return AabbCollisionReadiness::Ready;
        }
        if self.is_l0_known_surface_free(coord) {
            return AabbCollisionReadiness::Ready;
        }
        AabbCollisionReadiness::Loading
    }

    /// 判断单个 `L0` 区块（或由生成器确证的纯空天覆盖区域）的局部碰撞几何是否已就绪。
    #[must_use]
    pub fn is_chunk_collision_ready(&self, coord: ChunkCoord) -> bool {
        self.chunk_collision_readiness(coord).is_ready()
    }

    /// 针对给定世界坐标轴对齐包围盒（含跨块悬挑余量）返回局部碰撞三态就绪结果。
    ///
    /// 若有限包围盒同时覆盖正常加载中区块（含 `view.is_none()` 尚未建立视锥）与故障块，
    /// 故障态具有最高优先级并立即返回 `AabbCollisionReadiness::Faulted`；非有限坐标返回 `Loading`。
    #[must_use]
    pub fn aabb_collision_readiness(
        &self,
        min_m: [f32; 3],
        max_m: [f32; 3],
    ) -> AabbCollisionReadiness {
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            return AabbCollisionReadiness::Loading;
        }
        let lo_m = [
            min_m[0].min(max_m[0]),
            min_m[1].min(max_m[1]),
            min_m[2].min(max_m[2]),
        ];
        let hi_m = [
            min_m[0].max(max_m[0]),
            min_m[1].max(max_m[1]),
            min_m[2].max(max_m[2]),
        ];
        let (min_c, max_c) = aabb_overhang_chunk_bounds(lo_m, hi_m);
        let mut any_loading = false;
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    match self.chunk_collision_readiness(ChunkCoord::new(cx, cy, cz)) {
                        AabbCollisionReadiness::Faulted => return AabbCollisionReadiness::Faulted,
                        AabbCollisionReadiness::Loading => any_loading = true,
                        AabbCollisionReadiness::Ready => {}
                    }
                }
            }
        }
        if any_loading {
            AabbCollisionReadiness::Loading
        } else {
            AabbCollisionReadiness::Ready
        }
    }

    /// 仅针对给定世界坐标轴对齐包围盒（含跨块悬挑余量）覆盖的空间区块集合判定局部碰撞是否全部就绪。
    #[must_use]
    pub fn is_aabb_collision_ready(&self, min_m: [f32; 3], max_m: [f32; 3]) -> bool {
        self.aabb_collision_readiness(min_m, max_m).is_ready()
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
            && !self.light.has_unpushed_tiles()
            && self.pending_events.is_empty()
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
    fn has_pending_mesh_ready(&self, lod: LodCoord) -> bool {
        !self.pending_events.is_empty()
            && self.pending_events.iter().any(|ev| match ev {
                WorldEvent::MeshReady { coord, .. } => *coord == lod,
                WorldEvent::MeshSwap(batch) => batch.install.iter().any(|(c, _)| *c == lod),
                _ => false,
            })
    }

    #[inline]
    fn is_target_delivered(&self, lod: LodCoord) -> bool {
        if !self.is_delivered(lod)
            || self.staged_meshes.contains_key(&lod)
            || self.lod_overlay.has_refresh(lod)
        {
            return false;
        }
        if lod.level == 0 {
            let c = lod.coord;
            let current_visual = if self.neighborhood_faulted_mask(c) != 0 {
                self.fault_degraded_visual_revs.get(&c) == Some(&self.surface_input_rev(c))
            } else {
                self.is_l0_slot_complete_and_valid(c)
            };
            current_visual
                && !self.needs_mesh.contains(&c)
                && !self.ready_mesh.contains(&c)
                && !self.in_flight_mesh.contains_key(&c)
        } else {
            self.delivered_lod_specs.get(&lod) == Some(&self.lod_tree.transition_spec(lod))
                && !self.in_flight_lod.contains_key(&lod)
        }
    }

    /// 只读判断指定节点是否同时属于当前规范 Render Cut 且已在权威流式器完成最新目标交付（仅供基准探针边界采样）。
    #[must_use]
    pub fn is_target_delivered_desired(&self, lod: LodCoord) -> bool {
        self.is_desired(lod) && self.is_target_delivered(lod) && !self.has_pending_mesh_ready(lod)
    }

    /// 只读返回当前规范 Render Cut 的唯一空间需求总数及权威流式器已完成目标交付的块数（仅基准阶段边界调用）。
    #[must_use]
    pub fn spatial_demand_counts(&self) -> (usize, usize) {
        let desired = self.lod_tree.desired();
        let delivered_target = desired
            .iter()
            .filter(|&&lod| self.is_target_delivered(lod) && !self.has_pending_mesh_ready(lod))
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
        let target_ready = !is_faulted
            && desired
                .is_some_and(|d| self.is_target_delivered(d) && !self.has_pending_mesh_ready(d));
        let target_has_geometry = desired.is_some_and(|d| {
            if d.level == 0 {
                self.collider.contains(d.coord)
            } else {
                self.delivered_non_empty_lod.contains(&d)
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

    /// 使用默认投影参数（45° FOV / 720p SSE 参考高度）更新关注中心与根网格半径。
    pub fn update_focus(&mut self, center: ChunkCoord, load_radius: i64) {
        self.update_focus_with_projection(
            center,
            load_radius,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            crate::lod_tree::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        );
    }

    /// 使用显式透视投影参数更新关注中心与根网格半径，并委托给 `reconcile_view` 驱动八叉树 Cut。
    pub fn update_focus_with_projection(
        &mut self,
        center: ChunkCoord,
        root_radius: i64,
        fov_y_rad: f32,
        viewport_height_px: f32,
    ) {
        let view = LodViewParams::from_focus(
            center,
            root_radius,
            fov_y_rad,
            viewport_height_px,
            self.config.max_lod,
            self.lod_quality,
        );
        self.reconcile_view(view, false);
    }

    /// 使用完整相机视图参数更新自顶向下八叉树 SSE Cut 并调度异步加载与原子替换。
    pub fn update_view(&mut self, mut view: LodViewParams) {
        let clamped_lod = view.max_lod.min(MAX_LOD_LEVEL);
        let lod_changed = self.config.max_lod != clamped_lod;
        if clamped_lod > self.config.max_lod {
            self.lod_overlay.expand_max_lod(clamped_lod);
        }
        self.config.max_lod = clamped_lod;
        self.lod_quality = view.quality;
        view.max_lod = clamped_lod;
        self.reconcile_view(view, lod_changed);
    }

    fn reconcile_view(&mut self, view: LodViewParams, force: bool) {
        self.reconcile_view_inner(view, force, true);
    }

    fn reconcile_view_inner(&mut self, mut view: LodViewParams, force: bool, dispatch_async: bool) {
        let synced_faults = self.sync_storage_faults_into_pending();
        view.max_lod = view.max_lod.min(MAX_LOD_LEVEL);
        view.root_radius = view.root_radius.max(0);
        if !force && !synced_faults && self.view.is_some_and(|prev| same_view_geometry(prev, view))
        {
            self.view = Some(view);
            return;
        }

        let prev_view = self.view;
        let prev_focus_chunk = self.focus_chunk;
        let focus_chunk = view.focus_chunk();
        self.view = Some(view);
        self.focus_chunk = focus_chunk;

        let content = if view.max_lod == 0 {
            LodContentBounds::unbounded()
        } else {
            let root_size_m = crate::collision::CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
            let gen_bounds = self.generator.content_bounds();
            let mut active = [None; 3];
            for (axis, slot) in active.iter_mut().enumerate() {
                let Some(gen_interval) = gen_bounds.axis(axis) else {
                    continue;
                };
                if !gen_interval.0.is_finite() || !gen_interval.1.is_finite() {
                    continue;
                }
                let rc = (view.camera_pos[axis] / root_size_m).floor() as i64;
                let view_min_m = rc.saturating_sub(view.root_radius) as f32 * root_size_m;
                let view_max_m =
                    (rc.saturating_add(view.root_radius).saturating_add(1)) as f32 * root_size_m;
                let camera_margin = (axis == 1).then_some((
                    view.camera_pos[1] - CAMERA_ROOT_VERT_MARGIN_M,
                    view.camera_pos[1] + CAMERA_ROOT_VERT_MARGIN_M,
                ));
                let dirty_interval = self.lod_overlay.dirty_axis_bounds_in_range_m(
                    axis,
                    view_min_m,
                    view_max_m,
                    view.max_lod,
                );
                // 有限轴在当前视窗内无内容时保留空有限区间 `(0.0, 0.0)`，避免退化为 `None`（无界）。
                let merged = LodContentBounds::union_intervals_in_window(
                    (view_min_m, view_max_m),
                    [Some(gen_interval), dirty_interval, camera_margin],
                )
                .unwrap_or((0.0, 0.0));
                *slot = Some(merged);
            }
            LodContentBounds::from_axes(active[0], active[1], active[2])
        };
        let overlay = &self.lod_overlay;
        let generator = &self.generator;
        let diff = self.lod_tree.update(view, content, |node, min_m, max_m| {
            if overlay.has_dirty_in_node(node) {
                RegionClass::MaybeSurface
            } else {
                generator.classify_region(min_m, max_m)
            }
        });
        let cut_changed = !diff.is_empty();
        if !cut_changed && !force && prev_view.is_some() && prev_focus_chunk == focus_chunk {
            return;
        }

        let max_lod = self.config.max_lod;
        let keep_radius = view
            .root_radius
            .saturating_add(self.config.unload_hysteresis);
        let mut dropped_chunks = Vec::new();
        let mut immediate_unloads = Vec::new();

        for &lod in &diff.removed {
            if lod.level == 0 {
                let coord = lod.coord;
                let phys_held = self.physics_l0_demand.contains_key(&coord);
                if !phys_held {
                    self.cancel_l0_mesh(coord);
                }
                if self
                    .in_flight_mesh
                    .get(&coord)
                    .is_some_and(|m| m.fault_degraded)
                {
                    self.in_flight_mesh.remove(&coord);
                }
                if self.staged_meshes.remove(&lod).is_some() {
                    self.release_visual_l0_geometry(coord);
                }

                if max_lod == 0
                    && self.config.unload_hysteresis > 0
                    && within_radius(focus_chunk, keep_radius, coord)
                {
                    if self.chunks.contains_key(&coord)
                        || self.in_flight_gen.contains_key(&coord)
                        || self.is_delivered(lod)
                    {
                        self.hysteresis_l0.insert(coord);
                    }
                } else {
                    self.hysteresis_l0.remove(&coord);
                    if let Some(prev) = self.remove_chunk(coord) {
                        if self.supply_refcounts.contains_key(&coord)
                            && !self.vdb_present.contains(&coord)
                            && !self.is_chunk_faulted(coord)
                            && self.clean_uniform_baseline_chunk(coord).is_none()
                        {
                            self.l0_supply_chunks.insert(coord, prev);
                        } else {
                            dropped_chunks.push(prev);
                        }
                    }
                    if !self.supply_refcounts.contains_key(&coord) {
                        self.in_flight_gen.remove(&coord);
                        self.priority_gen.remove(&coord);
                    }
                    if self.is_delivered(lod) {
                        if self.find_desired_ancestor(lod).is_some() {
                            self.stale_delivered.insert(lod);
                        } else {
                            immediate_unloads.push(lod);
                        }
                    }
                }
            } else {
                self.in_flight_lod.remove(&lod);
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
                if self.is_delivered(lod) {
                    let has_replacement = self.find_desired_ancestor(lod).is_some()
                        || self.overlaps_desired_space(lod);
                    if has_replacement {
                        // 留在屏上等待原子换挡退场的旧粗节点严禁提前清空刷新义务：
                        // 若相机折返使其重回 desired，仍须继续完成最新内容刷新。
                        self.stale_delivered.insert(lod);
                    } else {
                        immediate_unloads.push(lod);
                    }
                } else {
                    self.lod_overlay.clear_refresh(lod);
                }
            }
        }

        if !self.hysteresis_l0.is_empty() {
            let expired: Vec<ChunkCoord> = self
                .hysteresis_l0
                .iter()
                .copied()
                .filter(|&coord| {
                    self.lod_tree.contains_l0(coord)
                        || max_lod > 0
                        || !within_radius(focus_chunk, keep_radius, coord)
                })
                .collect();
            for coord in expired {
                self.hysteresis_l0.remove(&coord);
                if self.lod_tree.contains_l0(coord) {
                    continue;
                }
                if let Some(prev) = self.remove_chunk(coord) {
                    if self.supply_refcounts.contains_key(&coord)
                        && !self.vdb_present.contains(&coord)
                        && !self.is_chunk_faulted(coord)
                        && self.clean_uniform_baseline_chunk(coord).is_none()
                    {
                        self.l0_supply_chunks.insert(coord, prev);
                    } else {
                        dropped_chunks.push(prev);
                    }
                }
                if !self.supply_refcounts.contains_key(&coord) {
                    self.in_flight_gen.remove(&coord);
                    self.priority_gen.remove(&coord);
                }
                let lod = LodCoord::l0(coord);
                if self.is_delivered(lod) {
                    if max_lod > 0 && self.find_desired_ancestor(lod).is_some() {
                        self.stale_delivered.insert(lod);
                    } else {
                        immediate_unloads.push(lod);
                    }
                }
            }
        }

        if !dropped_chunks.is_empty() {
            streamer_pool().spawn(move || drop(dropped_chunks));
        }
        if let Some(storage) = self.storage.as_deref() {
            self.last_evict_flushed_seq = storage.flushed_seq();
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        self.evict_persisted_cold_vdb();

        if (cut_changed || force) && !self.stale_delivered.is_empty() {
            let mut drop_stale = Vec::new();
            for &lod in &self.stale_delivered {
                if !self.is_delivered(lod) || self.is_desired(lod) {
                    drop_stale.push(lod);
                    continue;
                }
                let has_replacement = self.find_desired_ancestor(lod).is_some()
                    || (lod.level > 0 && self.overlaps_desired_space(lod));
                if !has_replacement {
                    drop_stale.push(lod);
                    immediate_unloads.push(lod);
                }
            }
            for lod in drop_stale {
                self.stale_delivered.remove(&lod);
            }
        }

        for lod in immediate_unloads {
            self.stale_delivered.remove(&lod);
            if self.remove_delivered(lod) {
                self.emit_mesh_unloaded_pending(lod);
            }
        }

        let lod_tree = &self.lod_tree;
        let chunks = &self.chunks;
        let vdb_present = &self.vdb_present;
        let l0_supply_chunks = &self.l0_supply_chunks;
        let supply_refcounts = &self.supply_refcounts;
        let faulted_chunks = &self.faulted_chunks;
        let storage = self.storage.as_deref();
        let in_flight_gen = &self.in_flight_gen;
        let pending_gen_set = &mut self.pending_gen_set;
        let priority_gen = &mut self.priority_gen;
        self.pending_gen.retain_mut(|(prio, dist2, coord)| {
            let c = *coord;
            let need_visual = lod_tree.contains_l0(c);
            let need_supply = supply_refcounts.contains_key(&c);
            let keep = (need_visual || need_supply)
                && !chunks.contains_key(&c)
                && (need_visual
                    || (!vdb_present.contains(&c) && !l0_supply_chunks.contains_key(&c)))
                && !faulted_chunks.contains_key(&c)
                && !storage.is_some_and(|s| s.is_chunk_faulted(c))
                && !in_flight_gen.contains_key(&c);
            if keep {
                *prio = priority_gen.contains(&c);
                *dist2 = distance_sq(focus_chunk, c);
                true
            } else {
                pending_gen_set.remove(&c);
                priority_gen.remove(&c);
                false
            }
        });

        let delivered = &self.delivered;
        let delivered_lod_specs = &self.delivered_lod_specs;
        let staged_meshes = &self.staged_meshes;
        let in_flight_lod = &self.in_flight_lod;
        let lod_overlay = &mut self.lod_overlay;
        self.pending_lod.retain_mut(|(dist2, lod)| {
            let needs_spec_remesh = lod.level > 0
                && delivered[lod.level as usize].contains(&lod.coord)
                && delivered_lod_specs.get(lod) != Some(&lod_tree.transition_spec(*lod));
            if lod_tree.is_desired(*lod)
                && (!delivered[lod.level as usize].contains(&lod.coord)
                    || lod_overlay.has_refresh(*lod)
                    || needs_spec_remesh)
                && !staged_meshes.contains_key(lod)
                && !in_flight_lod.contains_key(lod)
            {
                *dist2 = world_distance_sq(focus_chunk, *lod);
                true
            } else {
                if !lod_tree.is_desired(*lod) && !delivered[lod.level as usize].contains(&lod.coord)
                {
                    lod_overlay.clear_refresh(*lod);
                }
                false
            }
        });

        let mut flushed = std::mem::take(&mut self.pending_events);
        for &lod in &diff.added {
            self.stale_delivered.remove(&lod);
            if lod.level == 0 {
                let coord = lod.coord;
                self.hysteresis_l0.remove(&coord);
                if !self.chunks.contains_key(&coord)
                    && let Some(supply) = self.l0_supply_chunks.remove(&coord)
                {
                    self.maybe_fold_loaded_uniform_dirty(coord, &supply);
                    let summary = ChunkLightSummary::extract(&supply, &self.content);
                    self.insert_chunk(coord, supply);
                    if self.light.upsert_summary(coord, summary) {
                        self.pending_light_dirty.push(coord);
                    }
                }

                let is_visual_active =
                    self.delivered[0].contains(&coord) || self.staged_meshes.contains_key(&lod);

                if self.is_chunk_faulted(coord) {
                    self.record_faulted_from_storage(coord);
                    if !is_visual_active {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        let _ = self.deliver_l0_visual_degraded(
                            coord,
                            Arc::clone(&self.empty_geometry),
                            &mut flushed,
                        );
                    }
                    continue;
                }

                if !self.chunks.contains_key(&coord) {
                    self.enqueue_gen(coord, false);
                }

                let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if !fault_degraded {
                    let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
                    if is_visual_active && self.is_l0_slot_complete_and_valid(coord) {
                        continue;
                    }
                    if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                        self.cancel_l0_mesh(coord);
                        self.in_flight_mesh.remove(&coord);
                        self.fault_degraded_visual_revs.remove(&coord);
                        let phys_held = self.physics_l0_demand.contains_key(&coord);
                        self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                        let _ = self.deliver_l0_visual_event(coord, geom, &mut flushed);
                        continue;
                    }
                    if self
                        .in_flight_mesh
                        .get(&coord)
                        .is_some_and(|m| m.input_rev == expected.input_rev && !m.fault_degraded)
                    {
                        continue;
                    }
                    self.in_flight_mesh.remove(&coord);
                    let _ = self.schedule_l0_mesh_deferred(
                        coord,
                        self.physics_l0_demand.contains_key(&coord),
                    );
                } else {
                    let current_rev = self.surface_input_rev(coord);
                    if is_visual_active
                        && self.fault_degraded_visual_revs.get(&coord) == Some(&current_rev)
                    {
                        continue;
                    }
                    if self
                        .in_flight_mesh
                        .get(&coord)
                        .is_some_and(|m| m.input_rev == current_rev && m.fault_degraded)
                    {
                        continue;
                    }
                    self.in_flight_mesh.remove(&coord);
                    let _ = self.schedule_l0_mesh_deferred(coord, false);
                }
            } else {
                let spec = self.lod_tree.transition_spec(lod);
                let needs_spec_remesh =
                    self.is_delivered(lod) && self.delivered_lod_specs.get(&lod) != Some(&spec);
                if (!self.is_delivered(lod)
                    || self.lod_overlay.has_refresh(lod)
                    || needs_spec_remesh)
                    && !self.staged_meshes.contains_key(&lod)
                    && !self.in_flight_lod.contains_key(&lod)
                {
                    self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
                }
            }
        }

        // 当邻近细化/粗化改变了留在 Cut 中粗块的 TransitionSpec 时，失效在途/暂存旧版并触发重构或缓存热替换。
        if cut_changed || force {
            let stale_staged: Vec<LodCoord> = self
                .staged_lod_specs
                .iter()
                .filter_map(|(&lod, &old_spec)| {
                    if self.is_desired(lod) && self.lod_tree.transition_spec(lod) != old_spec {
                        Some(lod)
                    } else {
                        None
                    }
                })
                .collect();
            for lod in stale_staged {
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
                let spec = self.lod_tree.transition_spec(lod);
                self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
            }

            let stale_in_flight: Vec<LodCoord> = self
                .in_flight_lod
                .iter()
                .filter_map(|(&lod, &(_, old_spec, _))| {
                    if self.is_desired(lod) && self.lod_tree.transition_spec(lod) != old_spec {
                        Some(lod)
                    } else {
                        None
                    }
                })
                .collect();
            for lod in stale_in_flight {
                self.in_flight_lod.remove(&lod);
                if self.staged_meshes.contains_key(&lod) {
                    continue;
                }
                let spec = self.lod_tree.transition_spec(lod);
                self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
            }

            let stale_delivered: Vec<LodCoord> = self
                .delivered_lod_specs
                .iter()
                .filter_map(|(&lod, &old_spec)| {
                    if self.is_desired(lod)
                        && self.is_delivered(lod)
                        && self.lod_tree.transition_spec(lod) != old_spec
                    {
                        Some(lod)
                    } else {
                        None
                    }
                })
                .collect();
            for lod in stale_delivered {
                let spec = self.lod_tree.transition_spec(lod);
                if self.try_promote_surface_free_delivered_spec(lod, spec) {
                    continue;
                }
                if self.staged_meshes.contains_key(&lod) || self.in_flight_lod.contains_key(&lod) {
                    continue;
                }
                self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
            }
        }

        // 升序排列 (priority, Reverse(dist2))，使 pop() 优先弹出高优先级且距焦点最近的区块。
        if !self.pending_gen.is_empty() {
            self.sort_pending_gen();
        }
        if !self.pending_lod.is_empty() {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }

        self.flush_ready_transitions(&mut flushed);
        if dispatch_async && self.dispatch_pending(&mut flushed) {
            self.flush_ready_transitions(&mut flushed);
        }
        self.pending_events = flushed;
    }

    /// 非阻塞收集已完成区块与网格事件，并按默认时间预算消化光照与补齐后台在途任务。
    pub fn poll(&mut self, events: &mut Vec<WorldEvent>) {
        let light_budget = if self.config.max_in_flight_gen <= INTERACTIVE_GEN_LIMIT_THRESHOLD {
            Some(DEFAULT_INTERACTIVE_LIGHT_BUDGET)
        } else {
            None
        };
        self.poll_with_budget(events, light_budget);
    }

    /// 按显式墙钟毫秒预算非阻塞推进流式收集、光照求解与后台派发（`None` 表示不限时全量消化）。
    pub fn poll_with_budget(
        &mut self,
        events: &mut Vec<WorldEvent>,
        light_budget: Option<Duration>,
    ) {
        let mut need_transition_flush = self.sync_storage_faults_into_pending();
        if !self.pending_events.is_empty() {
            events.append(&mut self.pending_events);
        }
        self.pending_swap_unloaded_non_empty.clear();
        self.pending_swap_unloaded_refreshes.clear();
        while let Ok(done) = self.done_rx.try_recv() {
            need_transition_flush |= self.handle_done(done, events);
        }
        self.flush_pending_light(light_budget, events);
        need_transition_flush |= self.dispatch_pending(events);
        if need_transition_flush {
            self.flush_ready_transitions(events);
        }
        if self.pending_events.is_empty() {
            self.pending_swap_unloaded_non_empty.clear();
            self.pending_swap_unloaded_refreshes.clear();
        }
        if let Some(storage) = self.storage.as_deref() {
            let flushed_seq = storage.flushed_seq();
            if flushed_seq != self.last_evict_flushed_seq {
                self.last_evict_flushed_seq = flushed_seq;
                self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
                self.evict_persisted_cold_vdb();
            }
        }
    }

    /// 阻塞等待所有待生成与待构网任务收敛到稳态（供基准与测试使用）。
    pub fn wait_until_idle(&mut self, events: &mut Vec<WorldEvent>) {
        self.poll_with_budget(events, None);
        while !self.is_idle() {
            if !self.pending_events.is_empty() {
                events.append(&mut self.pending_events);
                self.pending_swap_unloaded_non_empty.clear();
                self.pending_swap_unloaded_refreshes.clear();
                if self.is_idle() {
                    break;
                }
            }
            if !self.pending_light_dirty.is_empty()
                || self.light.has_unpushed_tiles()
                || !self.ready_mesh.is_empty()
                || !self.pending_gen.is_empty()
                || !self.pending_lod.is_empty()
            {
                self.flush_pending_light(None, events);
                if self.dispatch_pending(events) {
                    self.flush_ready_transitions(events);
                }
                if !self.pending_events.is_empty() {
                    events.append(&mut self.pending_events);
                }
                if self.pending_events.is_empty() {
                    self.pending_swap_unloaded_non_empty.clear();
                    self.pending_swap_unloaded_refreshes.clear();
                }
                if self.is_idle() {
                    break;
                }
            }
            debug_assert!(
                !self.in_flight_gen.is_empty()
                    || !self.in_flight_mesh.is_empty()
                    || !self.in_flight_lod.is_empty(),
                "调度队列非空时必然存在可等待的后台任务"
            );
            let Ok(done) = self.done_rx.recv() else {
                break;
            };
            let mut need_transition_flush = self.handle_done(done, events);
            while let Ok(more) = self.done_rx.try_recv() {
                need_transition_flush |= self.handle_done(more, events);
            }
            self.flush_pending_light(None, events);
            need_transition_flush |= self.dispatch_pending(events);
            if need_transition_flush {
                self.flush_ready_transitions(events);
            }
        }
    }

    fn flush_pending_light(&mut self, budget: Option<Duration>, events: &mut Vec<WorldEvent>) {
        if self.pending_light_dirty.is_empty() {
            if budget.is_none() && self.light.has_unpushed_tiles() {
                let tiles = self.light.drain_unpushed_tile_updates();
                self.prune_obsolete_light_unloads(&tiles);
                for tile in tiles {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            return;
        }
        if budget.is_none() {
            let mut seeds = std::mem::take(&mut self.pending_light_dirty);
            seeds.retain(|c| self.chunks.contains_key(c));
            if !seeds.is_empty() {
                let changed = self.light.relight_dirty(&seeds);
                for tile in self.collect_light_tile_updates(&seeds, &changed) {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            if self.light.has_unpushed_tiles() {
                let tiles = self.light.drain_unpushed_tile_updates();
                self.prune_obsolete_light_unloads(&tiles);
                for tile in tiles {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            return;
        }

        // 交互期按距焦点从近到远消费，并以墙钟微批时间预算限流（每帧至少消化 1 批保证前向推进）。
        let center = self.focus_chunk;
        let mut seen = HashSet::with_capacity(self.pending_light_dirty.len());
        self.pending_light_dirty
            .retain(|c| self.chunks.contains_key(c) && seen.insert(*c));
        if self.pending_light_dirty.is_empty() {
            return;
        }
        self.pending_light_dirty
            .sort_unstable_by_key(|&c| std::cmp::Reverse(distance_sq(center, c)));

        let max_dur = budget.unwrap_or(DEFAULT_INTERACTIVE_LIGHT_BUDGET);
        let start = Instant::now();
        let mut batch = Vec::with_capacity(LIGHT_MICRO_BATCH_SEEDS);
        loop {
            batch.clear();
            while batch.len() < LIGHT_MICRO_BATCH_SEEDS {
                let Some(coord) = self.pending_light_dirty.pop() else {
                    break;
                };
                if self.chunks.contains_key(&coord) {
                    batch.push(coord);
                }
            }
            if batch.is_empty() {
                break;
            }
            let changed = self.light.relight_dirty(&batch);
            for tile in self.collect_light_tile_updates(&batch, &changed) {
                events.push(WorldEvent::LightUpdated(tile));
            }
            if self.pending_light_dirty.is_empty() || start.elapsed() >= max_dur {
                break;
            }
        }
    }

    /// 收集本次光照求解后需要推送给 GPU 3D 光照体的切片（统一由 `LightWorld` 版本号与已推送版本号差异驱动）；
    /// 光照已与几何完全解耦，此处绝不触发任何几何重构网或缓存失效。
    fn collect_light_tile_updates(
        &mut self,
        seeds: &[ChunkCoord],
        changed: &[ChunkCoord],
    ) -> Vec<LightChunkUpdate> {
        let mut tiles = Vec::with_capacity(changed.len() + seeds.len());
        for &coord in changed.iter().chain(seeds.iter()) {
            if let Some(tile) = self.light.take_tile_update_if_unpushed(coord) {
                tiles.push(tile);
            }
        }
        self.prune_obsolete_light_unloads(&tiles);
        tiles
    }

    fn prune_obsolete_light_unloads(&mut self, emitted: &[LightChunkUpdate]) {
        if emitted.is_empty() || self.pending_events.is_empty() {
            return;
        }
        self.pending_events.retain(|ev| {
            !matches!(
                ev,
                WorldEvent::LightUnloaded(unloaded)
                    if emitted.iter().any(|t| t.coord == *unloaded)
            )
        });
    }

    fn handle_done(&mut self, done: WorkerDone, events: &mut Vec<WorldEvent>) -> bool {
        match done {
            WorkerDone::Gen {
                coord,
                ticket,
                data,
                summary,
            } => {
                if self.in_flight_gen.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_gen.remove(&coord);
                self.priority_gen.remove(&coord);

                let keep_visual =
                    self.lod_tree.contains_l0(coord) || self.hysteresis_l0.contains(&coord);
                let keep_supply = self.supply_refcounts.contains_key(&coord);
                if !keep_visual && !keep_supply {
                    return false;
                }

                // 防止在途旧基线生成结果覆写已在 VDB 权威目录生效的写入或撤销。
                let (auth_data, auth_summary) = if self.vdb_present.contains(&coord) {
                    let current = Arc::new(self.vdb.get_chunk32(coord));
                    let fresh_summary =
                        keep_visual.then(|| ChunkLightSummary::extract(&current, &self.content));
                    (current, fresh_summary)
                } else {
                    let s = if keep_visual {
                        summary.or_else(|| Some(ChunkLightSummary::extract(&data, &self.content)))
                    } else {
                        None
                    };
                    (data, s)
                };

                if keep_visual {
                    self.install_loaded_l0_chunk(
                        coord,
                        auth_data,
                        auth_summary.expect("视觉驻留块必具光照摘要"),
                        events,
                    )
                } else {
                    self.maybe_fold_loaded_uniform_dirty(coord, &auth_data);
                    if !self.vdb_present.contains(&coord) && !self.chunks.contains_key(&coord) {
                        self.l0_supply_chunks.insert(coord, auth_data);
                    }
                    self.wake_waiting_l0_meshes_for_data(coord);
                    false
                }
            }
            WorkerDone::GenFault {
                coord,
                ticket,
                reason,
            } => {
                if self.in_flight_gen.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_gen.remove(&coord);
                self.priority_gen.remove(&coord);
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                let lod = LodCoord::l0(coord);
                if self.is_desired(lod) {
                    self.fault_degraded_visual_revs
                        .insert(coord, self.surface_input_rev(coord));
                    self.deliver_l0_visual_degraded(coord, Arc::clone(&self.empty_geometry), events)
                } else {
                    false
                }
            }
            WorkerDone::Mesh {
                coord,
                ticket,
                input_rev,
                fault_degraded,
                geometry,
            } => {
                let Some(&in_flight) = self.in_flight_mesh.get(&coord) else {
                    return false;
                };
                if in_flight.ticket != ticket {
                    return false;
                }
                self.in_flight_mesh.remove(&coord);

                let need_visual = self.lod_tree.contains_l0(coord);
                let need_physics = self.physics_l0_demand.contains_key(&coord);
                if !need_visual && !need_physics {
                    // 消费者均已释放：不安装槽位或碰撞体，仅当该在途结果仍严格匹配当前权威完整印记时顺带入 LRU 缓存。
                    if !fault_degraded
                        && !self.is_chunk_faulted(coord)
                        && self.neighborhood_faulted_mask(coord) == 0
                        && input_rev == self.surface_input_rev(coord)
                    {
                        let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                        self.mesh_cache
                            .insert_l0(coord, L0GeometryStamp::new(input_rev), geom);
                    }
                    return false;
                }

                if self.is_chunk_faulted(coord) {
                    self.cleanup_faulted_physics_demand(coord);
                    if need_visual {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        return self.deliver_l0_visual_degraded(
                            coord,
                            Arc::clone(&self.empty_geometry),
                            events,
                        );
                    }
                    return false;
                }

                let current_rev = self.surface_input_rev(coord);
                let current_fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if input_rev != current_rev || fault_degraded != current_fault_degraded {
                    if current_fault_degraded {
                        self.cleanup_faulted_physics_demand(coord);
                    }
                    let still_phys =
                        !current_fault_degraded && self.physics_l0_demand.contains_key(&coord);
                    if need_visual || still_phys {
                        self.schedule_l0_mesh(coord, still_phys);
                    }
                    return false;
                }

                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                if fault_degraded {
                    // 故障降级视觉绝不进入 l0_geometries、collider 或 mesh_cache。
                    self.cleanup_faulted_physics_demand(coord);
                    if need_visual {
                        self.fault_degraded_visual_revs.insert(coord, current_rev);
                        return self.deliver_l0_visual_degraded(coord, geom, events);
                    }
                    return false;
                }

                let stamp = L0GeometryStamp::new(current_rev);
                self.fault_degraded_visual_revs.remove(&coord);
                self.install_complete_l0_slot(coord, &geom, stamp, need_visual, need_physics);
                if need_visual {
                    self.deliver_l0_visual_event(coord, geom, events)
                } else {
                    false
                }
            }
            WorkerDone::LodMesh {
                coord,
                ticket,
                spec,
                geometry,
                faulted,
            } => {
                let Some(&(in_flight_ticket, in_flight_spec, job_refresh_rev)) =
                    self.in_flight_lod.get(&coord)
                else {
                    return false;
                };
                if in_flight_ticket != ticket || in_flight_spec != spec {
                    return false;
                }
                self.in_flight_lod.remove(&coord);
                let has_faulted = !faulted.is_empty();
                for (fc, reason) in faulted {
                    self.record_faulted_chunk_and_refresh_neighbors(fc, reason);
                }
                let current_refresh_rev = self.lod_overlay.refresh_rev(coord);
                if current_refresh_rev.is_some() && current_refresh_rev != job_refresh_rev {
                    if self.is_desired(coord) && !self.pending_lod.iter().any(|&(_, c)| c == coord)
                    {
                        self.pending_lod
                            .push((world_distance_sq(self.focus_chunk, coord), coord));
                        self.pending_lod
                            .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
                    }
                    return false;
                }
                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                if !has_faulted {
                    self.mesh_cache.insert(coord, spec, Arc::clone(&geom));
                }
                if !self.is_desired(coord) {
                    if !self.is_delivered(coord) {
                        self.lod_overlay.clear_refresh(coord);
                    }
                    return false;
                }
                if self.lod_tree.transition_spec(coord) != spec {
                    return false;
                }
                self.deliver_lod_mesh(coord, spec, job_refresh_rev, geom, events)
            }
        }
    }

    fn drain_ready_worker_results_into_pending(&mut self) {
        let mut pending = std::mem::take(&mut self.pending_events);
        let mut need_transition_flush = false;
        while let Ok(done) = self.done_rx.try_recv() {
            need_transition_flush |= self.handle_done(done, &mut pending);
        }
        if need_transition_flush {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;
    }

    fn enqueue_or_deliver_cached_lod(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        focus_chunk: ChunkCoord,
        events: &mut Vec<WorldEvent>,
    ) {
        if self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) == Some(&spec)
            && !self.lod_overlay.has_refresh(lod)
        {
            return;
        }
        if !self.lod_overlay.has_refresh(lod)
            && let Some(geom) = self.mesh_cache.get(lod, spec)
        {
            let _ = self.deliver_lod_mesh(lod, spec, None, geom, events);
        } else if !self.in_flight_lod.contains_key(&lod)
            && !self.pending_lod.iter().any(|&(_, c)| c == lod)
        {
            self.pending_lod
                .push((world_distance_sq(focus_chunk, lod), lod));
        }
    }

    fn deliver_lod_mesh(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        refresh_rev: Option<u64>,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        if self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) == Some(&spec)
            && !self.staged_meshes.contains_key(&lod)
        {
            if self.is_desired(lod) {
                self.stale_delivered.remove(&lod);
            }
            self.lod_overlay
                .complete_refresh_if_matches(lod, refresh_rev);
            self.push_mesh_ready_event(lod, geom, events);
            self.unload_stale_descendants(lod, events);
            return false;
        }
        self.staged_meshes.insert(lod, geom);
        self.staged_lod_specs.insert(lod, spec);
        if let Some(rev) = refresh_rev {
            self.staged_lod_refresh_revs.insert(lod, rev);
        } else {
            self.staged_lod_refresh_revs.remove(&lod);
        }
        true
    }

    fn deliver_l0_visual_event(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        let lod = LodCoord::l0(coord);
        if self.is_delivered(lod) && !self.staged_meshes.contains_key(&lod) {
            if self.is_desired(lod) {
                self.stale_delivered.remove(&lod);
            }
            self.push_mesh_ready_event(lod, geom, events);
            return false;
        }
        if self.find_delivered_ancestor(lod).is_none() {
            let mut blocked = false;
            self.push_leaf_boundary_deps(lod, &mut |_| blocked = true);
            if !blocked {
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                if self.is_desired(lod) {
                    self.stale_delivered.remove(&lod);
                }
                self.insert_delivered(lod);
                self.push_mesh_ready_event(lod, geom, events);
                return false;
            }
        }
        self.staged_meshes.insert(lod, geom);
        self.staged_lod_specs.remove(&lod);
        true
    }

    /// 交付故障块或邻接故障块的降级视觉画面（绝不写入 `l0_geometries`、`collider` 或 `mesh_cache`）。
    fn deliver_l0_visual_degraded(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.deliver_l0_visual_event(coord, geom, events)
    }

    fn flush_ready_transitions(&mut self, events: &mut Vec<WorldEvent>) {
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            return;
        }
        let mut stale_ancestors = self.collect_stale_ancestors();
        let mut scratch = ClusterScratch::default();
        loop {
            let mut progressed = false;

            if self.retire_safe_empty_ancestors(events) {
                stale_ancestors = self.collect_stale_ancestors();
                scratch.known_blocked.clear();
                progressed = true;
            }
            if self.promote_surface_free_delivered_specs() {
                scratch.known_blocked.clear();
                progressed = true;
            }

            if !self.stale_delivered.is_empty() {
                let stale_snapshot: Vec<LodCoord> = self.stale_delivered.iter().copied().collect();
                for stale in stale_snapshot {
                    if !self.stale_delivered.contains(&stale) {
                        continue;
                    }
                    if let Some(anc) = self.find_desired_ancestor(stale) {
                        if self.is_delivered(anc) {
                            self.stale_delivered.remove(&stale);
                            if self.remove_delivered(stale) {
                                self.push_mesh_unloaded_event(stale, events);
                                scratch.known_blocked.clear();
                                progressed = true;
                            }
                        }
                    } else if self.is_eligible_refine(stale) {
                        if self.try_release_cluster(
                            TransitionAction::Refine(stale),
                            &stale_ancestors,
                            &mut scratch,
                            events,
                        ) {
                            stale_ancestors = self.collect_stale_ancestors();
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                    } else {
                        self.stale_delivered.remove(&stale);
                        if self.remove_delivered(stale) {
                            self.push_mesh_unloaded_event(stale, events);
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                    }
                }
                if progressed {
                    stale_ancestors = self.collect_stale_ancestors();
                }
            }

            if !self.staged_meshes.is_empty() {
                let staged_snapshot: Vec<LodCoord> = self.staged_meshes.keys().copied().collect();
                for lod in staged_snapshot {
                    if !self.staged_meshes.contains_key(&lod) {
                        continue;
                    }
                    if !self.is_desired(lod) {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                        if lod.level == 0 {
                            self.release_visual_l0_geometry(lod.coord);
                        }
                        continue;
                    }
                    if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                        self.staged_meshes.remove(&lod);
                        self.release_visual_l0_geometry(lod.coord);
                        if !self.is_chunk_faulted(lod.coord) {
                            let prio = self.physics_l0_demand.contains_key(&lod.coord);
                            let mut need_sort = false;
                            if !self.chunks.contains_key(&lod.coord) {
                                need_sort |= self.enqueue_gen(lod.coord, prio);
                            }
                            need_sort |= self.schedule_l0_mesh_deferred(lod.coord, prio);
                            if need_sort {
                                self.sort_pending_gen();
                            }
                        }
                        continue;
                    }
                    let act = if !self.is_delivered(lod) {
                        if self.find_delivered_ancestor(lod).is_some() {
                            continue;
                        }
                        TransitionAction::Deliver(lod)
                    } else if self.needs_delivered_spec_update(lod) {
                        TransitionAction::UpdateSpec(lod)
                    } else {
                        let is_fresh_refresh = lod.level > 0
                            && self.lod_overlay.has_refresh(lod)
                            && self.is_staged_lod_content_current(lod);
                        let staged_geom = self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                        if is_fresh_refresh && let Some(geom) = staged_geom {
                            self.stale_delivered.remove(&lod);
                            self.lod_overlay
                                .complete_refresh_if_matches(lod, staged_refresh_rev);
                            self.push_mesh_ready_event(lod, geom, events);
                            self.unload_stale_descendants(lod, events);
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                        continue;
                    };
                    if self.try_release_cluster(act, &stale_ancestors, &mut scratch, events) {
                        stale_ancestors = self.collect_stale_ancestors();
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            if !progressed {
                break;
            }
        }
    }

    fn collect_stale_ancestors(&self) -> HashSet<LodCoord> {
        let mut out = HashSet::new();
        for &d in &self.stale_delivered {
            let mut cur = d;
            while cur.level < self.config.max_lod {
                cur = cur.parent();
                if !out.insert(cur) {
                    break;
                }
            }
        }
        out
    }

    fn try_release_cluster(
        &mut self,
        root: TransitionAction,
        stale_ancestors: &HashSet<LodCoord>,
        scratch: &mut ClusterScratch,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        if !self.try_collect_ready_cluster(root, stale_ancestors, scratch) {
            return false;
        }
        let mut batch_events = Vec::new();
        let mut unloaded_non_empty = Vec::new();
        let mut unloaded_refreshes = Vec::new();
        for act in scratch.cluster.drain(..) {
            match act {
                TransitionAction::Refine(anc) => self.release_refinement_tracked(
                    anc,
                    &mut batch_events,
                    &mut unloaded_non_empty,
                    &mut unloaded_refreshes,
                ),
                TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                    if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                        self.staged_meshes.remove(&lod);
                        self.release_visual_l0_geometry(lod.coord);
                        continue;
                    }
                    if let Some(geom) = self.staged_meshes.remove(&lod) {
                        let staged_spec = self.staged_lod_specs.remove(&lod);
                        let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                        self.stale_delivered.remove(&lod);
                        self.insert_delivered(lod);
                        if let Some(spec) = staged_spec {
                            self.delivered_lod_specs.insert(lod, spec);
                        }
                        if lod.level > 0 {
                            self.lod_overlay
                                .complete_refresh_if_matches(lod, staged_refresh_rev);
                        }
                        self.push_mesh_ready_event(lod, geom, &mut batch_events);
                        if matches!(act, TransitionAction::Deliver(_)) {
                            self.unload_stale_descendants_tracked(
                                lod,
                                &mut batch_events,
                                &mut unloaded_non_empty,
                                &mut unloaded_refreshes,
                            );
                        }
                    }
                }
            }
        }
        if batch_events.len() <= 1 {
            events.extend(batch_events);
        } else {
            let mut install = Vec::new();
            let mut unload = Vec::new();
            for ev in batch_events {
                match ev {
                    WorldEvent::MeshReady { coord, geometry } => install.push((coord, geometry)),
                    WorldEvent::MeshUnloaded(coord) => unload.push(coord),
                    other => events.push(other),
                }
            }
            if !install.is_empty() || !unload.is_empty() {
                self.pending_swap_unloaded_non_empty
                    .extend(unloaded_non_empty);
                for (u, state) in unloaded_refreshes {
                    self.pending_swap_unloaded_refreshes.insert(u, state);
                }
                events.push(WorldEvent::MeshSwap(MeshSwapBatch { install, unload }));
            }
        }
        true
    }

    fn try_collect_ready_cluster(
        &self,
        root: TransitionAction,
        stale_ancestors: &HashSet<LodCoord>,
        scratch: &mut ClusterScratch,
    ) -> bool {
        if scratch.known_blocked.contains(&root) {
            return false;
        }
        if !self.is_action_locally_ready(root) {
            scratch.known_blocked.insert(root);
            return false;
        }
        scratch.cluster.clear();
        scratch.visited.clear();
        scratch.queue.clear();
        scratch.rev_edges.clear();
        scratch.visited.insert(root);
        scratch.queue.push(root);

        while let Some(act) = scratch.queue.pop() {
            if scratch.known_blocked.contains(&act) || !self.is_action_locally_ready(act) {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return false;
            }
            scratch.cluster.push(act);
            let mut hit_blocked = false;
            self.push_action_dependencies(act, stale_ancestors, &mut |dep| {
                if hit_blocked {
                    return;
                }
                if scratch.known_blocked.contains(&dep) {
                    hit_blocked = true;
                    return;
                }
                scratch.rev_edges.entry(dep).or_default().push(act);
                if scratch.visited.insert(dep) {
                    scratch.queue.push(dep);
                }
            });
            if hit_blocked {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return false;
            }
        }
        true
    }

    #[inline]
    fn delivered_covering_node(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_delivered(lod) {
            Some(lod)
        } else {
            self.find_delivered_ancestor(lod)
        }
    }

    #[inline]
    fn desired_covering_node(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_desired(lod) {
            Some(lod)
        } else {
            self.find_desired_ancestor(lod)
        }
    }

    #[inline]
    fn is_eligible_refine(&self, anc: LodCoord) -> bool {
        anc.level > 0
            && self.stale_delivered.contains(&anc)
            && self.overlaps_desired_space(anc)
            && self.find_desired_ancestor(anc).is_none()
    }

    #[inline]
    fn needs_delivered_spec_update(&self, lod: LodCoord) -> bool {
        lod.level > 0
            && self.is_desired(lod)
            && self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) != Some(&self.lod_tree.transition_spec(lod))
    }

    fn for_each_desired_leaf(&self, node: LodCoord, f: &mut impl FnMut(LodCoord)) {
        if self.is_desired(node) {
            f(node);
            return;
        }
        if node.level == 0 || !self.overlaps_desired_space(node) {
            return;
        }
        for child in node.children() {
            self.for_each_desired_leaf(child, f);
        }
    }

    #[inline]
    fn is_staged_lod_content_current(&self, lod: LodCoord) -> bool {
        match self.lod_overlay.refresh_rev(lod) {
            None => true,
            Some(rev) => self.staged_lod_refresh_revs.get(&lod) == Some(&rev),
        }
    }

    fn is_action_locally_ready(&self, act: TransitionAction) -> bool {
        match act {
            TransitionAction::Refine(anc) => {
                self.is_eligible_refine(anc) && self.are_desired_descendants_ready(anc)
            }
            TransitionAction::Deliver(lod) => {
                self.is_desired(lod)
                    && !self.is_delivered(lod)
                    && self.find_delivered_ancestor(lod).is_none()
                    && self.staged_meshes.contains_key(&lod)
                    && if lod.level == 0 {
                        self.is_staged_l0_valid(lod.coord)
                    } else {
                        self.is_staged_lod_content_current(lod)
                            && self.staged_lod_specs.get(&lod).copied()
                                == Some(self.lod_tree.transition_spec(lod))
                    }
            }
            TransitionAction::UpdateSpec(lod) => {
                self.needs_delivered_spec_update(lod)
                    && self.is_staged_lod_content_current(lod)
                    && self.staged_meshes.contains_key(&lod)
                    && self.staged_lod_specs.get(&lod).copied()
                        == Some(self.lod_tree.transition_spec(lod))
            }
        }
    }

    fn push_action_dependencies(
        &self,
        act: TransitionAction,
        stale_ancestors: &HashSet<LodCoord>,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        match act {
            TransitionAction::Refine(anc) => {
                self.for_each_desired_leaf(anc, &mut |leaf| {
                    self.push_leaf_boundary_deps(leaf, push_dep);
                });
            }
            TransitionAction::Deliver(lod) => {
                self.push_leaf_boundary_deps(lod, push_dep);
                if lod.level > 0 && stale_ancestors.contains(&lod) {
                    self.push_coarsen_neighbor_spec_deps(lod, push_dep);
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                let old_spec = self
                    .delivered_lod_specs
                    .get(&lod)
                    .copied()
                    .unwrap_or(TransitionSpec::NONE);
                let new_spec = self.lod_tree.transition_spec(lod);
                for (face, dir) in TRANSITION_FACE_DIRS {
                    let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) else {
                        continue;
                    };
                    let nb_same = LodCoord::new(lod.level, nb_c);
                    if (new_spec.faces & face.bit()) != 0 {
                        if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                            && self.is_eligible_refine(nb_anc)
                        {
                            push_dep(TransitionAction::Refine(nb_anc));
                        }
                    } else if (old_spec.faces & face.bit()) != 0
                        && stale_ancestors.contains(&nb_same)
                        && let Some(target) = self.desired_covering_node(nb_same)
                        && !self.is_delivered(target)
                        && self.find_delivered_ancestor(target).is_none()
                    {
                        push_dep(TransitionAction::Deliver(target));
                    }
                    if new_spec.neighbor_faces[face.index()]
                        != old_spec.neighbor_faces[face.index()]
                        && self.needs_delivered_spec_update(nb_same)
                        && !self.is_delivered_spec_update_boundary_free(nb_same)
                    {
                        push_dep(TransitionAction::UpdateSpec(nb_same));
                    }
                }
            }
        }
    }

    fn push_leaf_boundary_deps(&self, leaf: LodCoord, push_dep: &mut impl FnMut(TransitionAction)) {
        let leaf_spec = if leaf.level > 0 {
            self.lod_tree.transition_spec(leaf)
        } else {
            TransitionSpec::NONE
        };
        for (face, dir) in TRANSITION_FACE_DIRS {
            let Some(nb_c) = leaf.coord.offset(dir[0], dir[1], dir[2]) else {
                continue;
            };
            let nb_same = LodCoord::new(leaf.level, nb_c);
            if (leaf_spec.faces & face.bit()) != 0 {
                if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                    && self.is_eligible_refine(nb_anc)
                {
                    push_dep(TransitionAction::Refine(nb_anc));
                }
            } else if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                && nb_anc.level > leaf.level
                && self.is_desired(nb_anc)
                && self.needs_delivered_spec_update(nb_anc)
                && !self.is_delivered_spec_face_update_boundary_free(nb_anc, opposite_face(face))
            {
                push_dep(TransitionAction::UpdateSpec(nb_anc));
            }
            if leaf_spec.neighbor_faces[face.index()] != 0
                && self.needs_delivered_spec_update(nb_same)
                && !self.is_delivered_spec_face_update_boundary_free(nb_same, opposite_face(face))
            {
                push_dep(TransitionAction::UpdateSpec(nb_same));
            }
        }
    }

    fn push_coarsen_neighbor_spec_deps(
        &self,
        parent: LodCoord,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let mut check_neighbor = |opp_face: mesher::TransitionFace, nb: LodCoord| {
            if !self.needs_delivered_spec_update(nb) {
                return;
            }
            let delivered_spec = self
                .delivered_lod_specs
                .get(&nb)
                .copied()
                .unwrap_or(TransitionSpec::NONE);
            let desired_spec = self.lod_tree.transition_spec(nb);
            if (delivered_spec.faces & opp_face.bit()) != (desired_spec.faces & opp_face.bit())
                || delivered_spec.neighbor_faces[opp_face.index()]
                    != desired_spec.neighbor_faces[opp_face.index()]
            {
                push_dep(TransitionAction::UpdateSpec(nb));
            }
        };

        for (face, dir) in TRANSITION_FACE_DIRS {
            let opp = opposite_face(face);
            if let Some(nb_c) = parent.coord.offset(dir[0], dir[1], dir[2]) {
                check_neighbor(opp, LodCoord::new(parent.level, nb_c));
            }
            if parent.level >= 2 {
                for child in parent.children() {
                    let touches_face = (dir[0] == 0
                        || (child.coord.x & 1) == i64::from(dir[0] > 0))
                        && (dir[1] == 0 || (child.coord.y & 1) == i64::from(dir[1] > 0))
                        && (dir[2] == 0 || (child.coord.z & 1) == i64::from(dir[2] > 0));
                    if touches_face
                        && let Some(nb_sub_c) = child.coord.offset(dir[0], dir[1], dir[2])
                    {
                        check_neighbor(opp, LodCoord::new(child.level, nb_sub_c));
                    }
                }
            }
        }
    }

    /// 对已在屏且受影响共享面及棱角全处于权威均匀无表面态的粗节点，原位零拷贝晋升 `delivered_lod_specs`，
    /// 消除无意义重构网并保证任意帧内 `delivered_lod_specs` 与已交付切面拓扑严格一致（无单边过渡接缝）。
    fn promote_surface_free_delivered_specs(&mut self) -> bool {
        if self.delivered_lod_specs.is_empty() {
            return false;
        }
        let candidates: Vec<(LodCoord, TransitionSpec)> = self
            .delivered_lod_specs
            .iter()
            .filter_map(|(&lod, &old_spec)| {
                if self.is_desired(lod) && self.is_delivered(lod) {
                    let new_spec = self.lod_tree.transition_spec(lod);
                    (new_spec != old_spec).then_some((lod, new_spec))
                } else {
                    None
                }
            })
            .collect();
        let mut promoted = false;
        for (lod, new_spec) in candidates {
            promoted |= self.try_promote_surface_free_delivered_spec(lod, new_spec);
        }
        promoted
    }

    fn try_promote_surface_free_delivered_spec(
        &mut self,
        lod: LodCoord,
        new_spec: TransitionSpec,
    ) -> bool {
        if lod.level == 0
            || !self.is_desired(lod)
            || !self.is_delivered(lod)
            || self.lod_overlay.has_refresh(lod)
        {
            return false;
        }
        let Some(&old_spec) = self.delivered_lod_specs.get(&lod) else {
            return false;
        };
        if old_spec == new_spec {
            return false;
        }
        let added_faces = new_spec.faces & !old_spec.faces;
        if added_faces != 0 {
            for (face, dir) in TRANSITION_FACE_DIRS {
                if (added_faces & face.bit()) == 0 {
                    continue;
                }
                if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2])
                    && self.is_delivered(LodCoord::new(lod.level, nb_c))
                {
                    return false;
                }
            }
        }
        if !self.is_transition_spec_change_surface_free(lod, old_spec, new_spec) {
            return false;
        }
        self.delivered_lod_specs.insert(lod, new_spec);
        self.staged_meshes.remove(&lod);
        self.staged_lod_specs.remove(&lod);
        self.staged_lod_refresh_revs.remove(&lod);
        self.in_flight_lod.remove(&lod);
        self.pending_lod.retain(|&(_, c)| c != lod);
        true
    }

    /// 统一空祖先退场转局部新增：当旧粗祖先在客户端屏幕上为空覆盖（`!delivered_non_empty_lod`），
    /// 且整组退场不改变任何退场后仍在屏节点的边界匹配要求（共享面及棱角两侧的完整采样带与过渡模板影响范围
    /// 均在权威体素数据中处于同一均匀无表面态）时，直接卸载旧空祖先，使其期望后代各自按独立局部新增交付，
    /// 无需等待无关空兄弟或纯空邻居重构，且无硬编码粗节点数量上限截断。
    fn retire_safe_empty_ancestors(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        if self.stale_delivered.is_empty() {
            return false;
        }
        let mut candidates: HashSet<LodCoord> = self
            .stale_delivered
            .iter()
            .copied()
            .filter(|&anc| {
                self.is_eligible_refine(anc) && !self.delivered_non_empty_lod.contains(&anc)
            })
            .collect();
        if candidates.is_empty() {
            return false;
        }
        loop {
            let mut removed_any = false;
            let snapshot: Vec<LodCoord> = candidates.iter().copied().collect();
            for anc in snapshot {
                if !self.can_retire_empty_ancestor(anc, &candidates) {
                    candidates.remove(&anc);
                    removed_any = true;
                }
            }
            if !removed_any || candidates.is_empty() {
                break;
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let mut retired: Vec<LodCoord> = candidates.into_iter().collect();
        retired.sort_unstable_by_key(|n| (n.level, n.coord.z, n.coord.y, n.coord.x));
        let mut progressed = false;
        for anc in retired {
            self.stale_delivered.remove(&anc);
            if self.remove_delivered(anc) {
                self.push_mesh_unloaded_event(anc, events);
                progressed = true;
            }
        }
        progressed
    }

    fn can_retire_empty_ancestor(&self, anc: LodCoord, retiring: &HashSet<LodCoord>) -> bool {
        let mut safe = true;
        self.for_each_split_in_subtree(anc, &mut |m| {
            if !safe {
                return;
            }
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let Some(nb_c) = m.coord.offset(dx, dy, dz) else {
                            continue;
                        };
                        let nb_same = LodCoord::new(m.level, nb_c);
                        let Some(nb_cov) = self.delivered_covering_node(nb_same) else {
                            continue;
                        };
                        if nb_cov == anc || retiring.contains(&nb_cov) {
                            continue;
                        }
                        if self.is_desired(nb_cov) {
                            // 仅检验 m 裂开对同层邻居 nb_cov 实际触及的共享面或共享棱的 spec 变化：
                            // 更粗的 nb_cov（nb_cov.level > m.level）由同层父节点或既有裂开状态独立覆盖，
                            // 共角邻居（3 轴均非零）不影响 TransitionSpec，均不因无关远端面变化错误拦截退场。
                            if nb_cov.level == m.level && self.needs_delivered_spec_update(nb_cov) {
                                let mut faces_to_m = [TransitionFace::NegX; 3];
                                let mut count = 0_usize;
                                if let Some(f) = offset_to_face(-dx, 0, 0) {
                                    faces_to_m[count] = f;
                                    count += 1;
                                }
                                if let Some(f) = offset_to_face(0, -dy, 0) {
                                    faces_to_m[count] = f;
                                    count += 1;
                                }
                                if let Some(f) = offset_to_face(0, 0, -dz) {
                                    faces_to_m[count] = f;
                                    count += 1;
                                }
                                let boundary_free = match count {
                                    1 => self.is_delivered_spec_face_update_boundary_free(
                                        nb_cov,
                                        faces_to_m[0],
                                    ),
                                    2 => self.is_delivered_spec_edge_update_boundary_free(
                                        nb_cov,
                                        faces_to_m[0],
                                        faces_to_m[1],
                                    ),
                                    _ => true,
                                };
                                if !boundary_free {
                                    safe = false;
                                    return;
                                }
                            }
                        } else if !self.is_contact_boundary_surface_free(m, nb_cov) {
                            safe = false;
                            return;
                        }
                    }
                }
            }
        });
        safe
    }

    fn for_each_split_in_subtree(&self, node: LodCoord, f: &mut impl FnMut(LodCoord)) {
        if node.level == 0 || !self.overlaps_desired_space(node) || self.is_desired(node) {
            return;
        }
        f(node);
        if node.level > 1 {
            for child in node.children() {
                if self.lod_tree.is_split(child) || !self.is_desired(child) {
                    self.for_each_split_in_subtree(child, f);
                }
            }
        }
    }

    /// 判断已在屏粗节点 `nb` 的 `TransitionSpec` 变更是否在全部受影响共享面与棱角采样带内权威无表面。
    ///
    /// 严格依据权威体素数据判定，绝不以粗采样空网格代替精细无表面判定；缺失旧 `spec` 记录或
    /// 非空在屏节点在本次变更涉及的共享面/棱上带有未交付刷新义务时保守返回 `false`。
    fn is_delivered_spec_update_boundary_free(&self, nb: LodCoord) -> bool {
        if !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(&old_spec) = self.delivered_lod_specs.get(&nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if self.delivered_non_empty_lod.contains(&nb) {
            let changed_faces = old_spec.faces ^ new_spec.faces;
            if changed_faces != 0 && self.lod_overlay.has_refresh_on_face(nb, changed_faces) {
                return false;
            }
            let active_faces = old_spec.faces | new_spec.faces;
            if active_faces != 0 {
                for nb_dir in TransitionFace::ALL {
                    let affected_t_faces = (old_spec.neighbor_faces[nb_dir.index()]
                        ^ new_spec.neighbor_faces[nb_dir.index()])
                        & active_faces;
                    if affected_t_faces == 0 {
                        continue;
                    }
                    let nb_axis = face_axis(nb_dir);
                    for t_face in TransitionFace::ALL {
                        if (affected_t_faces & t_face.bit()) == 0 || face_axis(t_face) == nb_axis {
                            continue;
                        }
                        if self
                            .lod_overlay
                            .has_refresh_on_edge(nb, transition_edge_bit(t_face, nb_dir))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        self.is_transition_spec_change_surface_free(nb, old_spec, new_spec)
    }

    /// 精准判定已在屏粗节点 `nb` 在指定单面 `face`（含该面关联棱位）上的 `TransitionSpec` 变更是否权威无表面，
    /// 避免被 `nb` 其余无关远端面的待更新 `spec` 或无关整块刷新误拦。
    fn is_delivered_spec_face_update_boundary_free(
        &self,
        nb: LodCoord,
        face: TransitionFace,
    ) -> bool {
        if nb.level == 0 || !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(&old_spec) = self.delivered_lod_specs.get(&nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if old_spec == new_spec {
            return true;
        }
        let non_empty_on_screen = self.delivered_non_empty_lod.contains(&nb);
        if ((old_spec.faces ^ new_spec.faces) & face.bit()) != 0 {
            if non_empty_on_screen && self.lod_overlay.has_refresh_on_face(nb, face.bit()) {
                return false;
            }
            let Some((min_v, max_excl_v)) = transition_face_influence_box(nb, face) else {
                return false;
            };
            return self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v);
        }
        let active_faces = old_spec.faces | new_spec.faces;
        if active_faces == 0 {
            return true;
        }
        let f_axis = face_axis(face);
        let nf_on_face_diff =
            old_spec.neighbor_faces[face.index()] ^ new_spec.neighbor_faces[face.index()];
        for perp in TransitionFace::ALL {
            if face_axis(perp) == f_axis {
                continue;
            }
            let edge_via_face_changed = (nf_on_face_diff & perp.bit() & active_faces) != 0;
            let edge_via_perp_changed = ((old_spec.neighbor_faces[perp.index()]
                ^ new_spec.neighbor_faces[perp.index()])
                & face.bit()
                & active_faces)
                != 0;
            if (edge_via_face_changed || edge_via_perp_changed)
                && non_empty_on_screen
                && self
                    .lod_overlay
                    .has_refresh_on_edge(nb, transition_edge_bit(face, perp))
            {
                return false;
            }
            if edge_via_face_changed {
                let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, perp, face)
                else {
                    return false;
                };
                if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                    return false;
                }
            }
            if edge_via_perp_changed {
                let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, face, perp)
                else {
                    return false;
                };
                if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                    return false;
                }
            }
        }
        true
    }

    /// 精准判定已在屏粗节点 `nb` 在共享棱 `(face_a, face_b)` 上的 `TransitionSpec` 棱位变更是否权威无表面，
    /// 避免共棱对角邻居因自身无关面的 `spec` 更新或无关整块刷新错误否决本侧空祖先退场。
    fn is_delivered_spec_edge_update_boundary_free(
        &self,
        nb: LodCoord,
        face_a: TransitionFace,
        face_b: TransitionFace,
    ) -> bool {
        if nb.level == 0 || !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(&old_spec) = self.delivered_lod_specs.get(&nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if old_spec == new_spec {
            return true;
        }
        let active_faces = old_spec.faces | new_spec.faces;
        if active_faces == 0 {
            return true;
        }
        let edge_a_changed = ((old_spec.neighbor_faces[face_b.index()]
            ^ new_spec.neighbor_faces[face_b.index()])
            & face_a.bit()
            & active_faces)
            != 0;
        let edge_b_changed = ((old_spec.neighbor_faces[face_a.index()]
            ^ new_spec.neighbor_faces[face_a.index()])
            & face_b.bit()
            & active_faces)
            != 0;
        if (edge_a_changed || edge_b_changed)
            && self.delivered_non_empty_lod.contains(&nb)
            && self
                .lod_overlay
                .has_refresh_on_edge(nb, transition_edge_bit(face_a, face_b))
        {
            return false;
        }
        if edge_a_changed {
            let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, face_a, face_b)
            else {
                return false;
            };
            if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                return false;
            }
        }
        if edge_b_changed {
            let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, face_b, face_a)
            else {
                return false;
            };
            if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                return false;
            }
        }
        true
    }

    fn is_transition_spec_change_surface_free(
        &self,
        nb: LodCoord,
        old_spec: TransitionSpec,
        new_spec: TransitionSpec,
    ) -> bool {
        if nb.level == 0 || old_spec == new_spec {
            return true;
        }
        let changed_faces = old_spec.faces ^ new_spec.faces;
        if changed_faces != 0 {
            for face in TransitionFace::ALL {
                if (changed_faces & face.bit()) == 0 {
                    continue;
                }
                let Some((min_v, max_excl_v)) = transition_face_influence_box(nb, face) else {
                    return false;
                };
                if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                    return false;
                }
            }
        }
        let active_faces = old_spec.faces | new_spec.faces;
        if active_faces != 0 {
            for nb_dir in TransitionFace::ALL {
                let nf_diff = old_spec.neighbor_faces[nb_dir.index()]
                    ^ new_spec.neighbor_faces[nb_dir.index()];
                let affected_t_faces = nf_diff & active_faces;
                if affected_t_faces == 0 {
                    continue;
                }
                let nb_axis = face_axis(nb_dir);
                for t_face in TransitionFace::ALL {
                    if (affected_t_faces & t_face.bit()) == 0 || face_axis(t_face) == nb_axis {
                        continue;
                    }
                    let Some((min_v, max_excl_v)) =
                        transition_edge_influence_box(nb, t_face, nb_dir)
                    else {
                        return false;
                    };
                    if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn is_contact_boundary_surface_free(&self, a: LodCoord, b: LodCoord) -> bool {
        let Some((min_v, max_excl_v)) = node_contact_influence_box(a, b) else {
            return false;
        };
        self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v)
    }

    /// 纯内存、零 I/O 保守判定体素半开盒 `[min_v, max_excl_v)` 是否在权威体素数据中处于同一均匀无表面态。
    ///
    /// - 任一故障块、未同步存储故障、非单态程序化基线或未加载冷盘活跃表面脏块均保守返回 `false`；
    /// - 内存已驻留的活跃表面脏块精确校验交集子盒摘要，确保不把同块远端砖块误判为贴界，也不放过任何落入采样带的真实体素改动。
    fn is_authoritative_box_uniform_surface_free(
        &self,
        min_v: [i128; 3],
        max_excl_v: [i128; 3],
    ) -> bool {
        if min_v[0] >= max_excl_v[0] || min_v[1] >= max_excl_v[1] || min_v[2] >= max_excl_v[2] {
            return true;
        }
        let min_i64 = i128::from(i64::MIN);
        let max_excl_i64 = i128::from(i64::MAX) + 1;
        if min_v.iter().any(|&v| v < min_i64) || max_excl_v.iter().any(|&v| v > max_excl_i64) {
            return false;
        }
        if let Some(storage) = self.storage.as_deref()
            && storage.faulted_seq() != self.last_synced_storage_fault_seq
        {
            return false;
        }

        let max_incl_v = [max_excl_v[0] - 1, max_excl_v[1] - 1, max_excl_v[2] - 1];
        let edge = i128::from(CHUNK_EDGE);
        let cmin = ChunkCoord::new(
            min_v[0].div_euclid(edge) as i64,
            min_v[1].div_euclid(edge) as i64,
            min_v[2].div_euclid(edge) as i64,
        );
        let cmax = ChunkCoord::new(
            max_incl_v[0].div_euclid(edge) as i64,
            max_incl_v[1].div_euclid(edge) as i64,
            max_incl_v[2].div_euclid(edge) as i64,
        );
        if self.has_faulted_in_chunk_box(cmin, cmax) {
            return false;
        }

        let mut base_uniform = self
            .generator
            .coarse_uniform_y_range(min_v[1] as i64, max_incl_v[1] as i64);
        if base_uniform.is_none() {
            const MAX_EXACT_F32_VOXEL: i128 = 1 << 23;
            if min_v
                .iter()
                .chain(max_excl_v.iter())
                .any(|&v| v.abs() > MAX_EXACT_F32_VOXEL)
            {
                return false;
            }
            let vs = crate::collision::VOXEL_SIZE_METERS;
            let min_m = [
                min_v[0] as f32 * vs,
                min_v[1] as f32 * vs,
                min_v[2] as f32 * vs,
            ];
            let max_m = [
                max_excl_v[0] as f32 * vs,
                max_excl_v[1] as f32 * vs,
                max_excl_v[2] as f32 * vs,
            ];
            base_uniform = self
                .generator
                .uniform_sample_for_class(self.generator.classify_region(min_m, max_m));
        }
        let Some(base_sample) = base_uniform else {
            return false;
        };
        if base_sample.block != BlockId(0) {
            return false;
        }
        if self.active_surface_dirty_l0.is_empty() {
            return true;
        }

        let check_dirty_chunk = |cc: ChunkCoord| -> bool {
            let Some(origin) = cc.origin_voxel() else {
                return false;
            };
            let sub_min = [
                min_v[0].max(i128::from(origin[0])),
                min_v[1].max(i128::from(origin[1])),
                min_v[2].max(i128::from(origin[2])),
            ];
            let sub_max_excl = [
                max_excl_v[0].min(i128::from(origin[0]) + edge),
                max_excl_v[1].min(i128::from(origin[1]) + edge),
                max_excl_v[2].min(i128::from(origin[2]) + edge),
            ];
            if sub_max_excl[0] <= sub_min[0]
                || sub_max_excl[1] <= sub_min[1]
                || sub_max_excl[2] <= sub_min[2]
            {
                return true;
            }
            if !self.vdb_present.contains(&cc) {
                return false;
            }
            let sub_dims = [
                (sub_max_excl[0] - sub_min[0]) as u32,
                (sub_max_excl[1] - sub_min[1]) as u32,
                (sub_max_excl[2] - sub_min[2]) as u32,
            ];
            let sub = self.vdb.query_box_summary(
                [sub_min[0] as i64, sub_min[1] as i64, sub_min[2] as i64],
                sub_dims,
            );
            match sub.state {
                RegionState::Empty => base_sample.natural == NaturalSample::AIR,
                RegionState::Solid(s) => s.natural == base_sample.natural && s.block == BlockId(0),
                RegionState::Mixed => false,
            }
        };

        let dx = (i128::from(cmax.x) - i128::from(cmin.x) + 1).max(0) as u128;
        let dy = (i128::from(cmax.y) - i128::from(cmin.y) + 1).max(0) as u128;
        let dz = (i128::from(cmax.z) - i128::from(cmin.z) + 1).max(0) as u128;
        let box_chunks = dx.saturating_mul(dy).saturating_mul(dz);
        if box_chunks <= self.active_surface_dirty_l0.len() as u128 {
            for cz in cmin.z..=cmax.z {
                for cy in cmin.y..=cmax.y {
                    for cx in cmin.x..=cmax.x {
                        let cc = ChunkCoord::new(cx, cy, cz);
                        if self.active_surface_dirty_l0.contains(&cc) && !check_dirty_chunk(cc) {
                            return false;
                        }
                    }
                }
            }
        } else {
            for &cc in &self.active_surface_dirty_l0 {
                if cc.x >= cmin.x
                    && cc.x <= cmax.x
                    && cc.y >= cmin.y
                    && cc.y <= cmax.y
                    && cc.z >= cmin.z
                    && cc.z <= cmax.z
                    && !check_dirty_chunk(cc)
                {
                    return false;
                }
            }
        }
        true
    }

    fn release_refinement_tracked(
        &mut self,
        anc: LodCoord,
        events: &mut Vec<WorldEvent>,
        unloaded_non_empty: &mut Vec<LodCoord>,
        unloaded_refreshes: &mut Vec<(LodCoord, LodRefreshState)>,
    ) {
        self.release_staged_descendants_tracked(
            anc,
            events,
            unloaded_non_empty,
            unloaded_refreshes,
        );
        self.stale_delivered.remove(&anc);
        let was_non_empty = anc.level > 0 && self.delivered_non_empty_lod.contains(&anc);
        let prev_refresh = if anc.level > 0 {
            self.lod_overlay.refresh_state(anc)
        } else {
            None
        };
        if self.remove_delivered(anc) {
            if was_non_empty {
                unloaded_non_empty.push(anc);
            }
            if let Some(state) = prev_refresh {
                unloaded_refreshes.push((anc, state));
            }
            self.push_mesh_unloaded_event(anc, events);
        }
    }

    fn release_staged_descendants_tracked(
        &mut self,
        lod: LodCoord,
        events: &mut Vec<WorldEvent>,
        unloaded_non_empty: &mut Vec<LodCoord>,
        unloaded_refreshes: &mut Vec<(LodCoord, LodRefreshState)>,
    ) {
        if self.is_desired(lod) {
            if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                self.staged_meshes.remove(&lod);
                self.release_visual_l0_geometry(lod.coord);
                return;
            }
            if let Some(geom) = self.staged_meshes.remove(&lod) {
                let staged_spec = self.staged_lod_specs.remove(&lod);
                let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                self.stale_delivered.remove(&lod);
                self.insert_delivered(lod);
                if let Some(spec) = staged_spec {
                    self.delivered_lod_specs.insert(lod, spec);
                }
                if lod.level > 0 {
                    self.lod_overlay
                        .complete_refresh_if_matches(lod, staged_refresh_rev);
                }
                self.push_mesh_ready_event(lod, geom, events);
                self.unload_stale_descendants_tracked(
                    lod,
                    events,
                    unloaded_non_empty,
                    unloaded_refreshes,
                );
            }
            return;
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return;
        }
        for child in lod.children() {
            self.release_staged_descendants_tracked(
                child,
                events,
                unloaded_non_empty,
                unloaded_refreshes,
            );
        }
    }

    fn unload_stale_descendants(&mut self, anc: LodCoord, events: &mut Vec<WorldEvent>) {
        let mut ignored = Vec::new();
        let mut ignored_refreshes = Vec::new();
        self.unload_stale_descendants_tracked(anc, events, &mut ignored, &mut ignored_refreshes);
    }

    fn unload_stale_descendants_tracked(
        &mut self,
        anc: LodCoord,
        events: &mut Vec<WorldEvent>,
        unloaded_non_empty: &mut Vec<LodCoord>,
        unloaded_refreshes: &mut Vec<(LodCoord, LodRefreshState)>,
    ) {
        if self.stale_delivered.is_empty() || anc.level == 0 {
            return;
        }
        if anc.level == 1 {
            for child in anc.children() {
                if self.stale_delivered.remove(&child) && self.remove_delivered(child) {
                    self.push_mesh_unloaded_event(child, events);
                }
            }
            return;
        }
        let descendants: Vec<LodCoord> = self
            .stale_delivered
            .iter()
            .copied()
            .filter(|&d| d.level < anc.level && d.has_ancestor(anc))
            .collect();
        for d in descendants {
            self.stale_delivered.remove(&d);
            let was_non_empty = d.level > 0 && self.delivered_non_empty_lod.contains(&d);
            let prev_refresh = if d.level > 0 {
                self.lod_overlay.refresh_state(d)
            } else {
                None
            };
            if self.remove_delivered(d) {
                if was_non_empty {
                    unloaded_non_empty.push(d);
                }
                if let Some(state) = prev_refresh {
                    unloaded_refreshes.push((d, state));
                }
                self.push_mesh_unloaded_event(d, events);
            }
        }
    }

    #[inline]
    fn sync_l0_collider(&mut self, coord: ChunkCoord, geom: &Arc<SurfaceGeometry>) {
        self.collider.upsert(coord, Arc::clone(geom));
    }

    fn push_mesh_ready_event(
        &mut self,
        lod: LodCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) {
        if lod.level > 0 {
            if geom.is_empty() {
                self.delivered_non_empty_lod.remove(&lod);
            } else {
                self.delivered_non_empty_lod.insert(lod);
            }
        }
        events.push(WorldEvent::MeshReady {
            coord: lod,
            geometry: geom,
        });
    }

    fn release_unloaded_l0(&mut self, lod: LodCoord) {
        if lod.level == 0 {
            self.release_visual_l0_geometry(lod.coord);
        }
    }

    fn push_mesh_unloaded_event(&mut self, lod: LodCoord, events: &mut Vec<WorldEvent>) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 {
            self.lod_overlay.clear_refresh(lod);
        }
        events.push(WorldEvent::MeshUnloaded(lod));
    }

    fn emit_mesh_unloaded_pending(&mut self, lod: LodCoord) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 {
            self.lod_overlay.clear_refresh(lod);
        }
        self.pending_events.push(WorldEvent::MeshUnloaded(lod));
    }

    fn are_desired_descendants_ready(&self, lod: LodCoord) -> bool {
        if self.is_desired(lod) {
            return self.is_delivered(lod)
                || (self.staged_meshes.contains_key(&lod)
                    && if lod.level > 0 {
                        self.is_staged_lod_content_current(lod)
                    } else {
                        self.is_staged_l0_valid(lod.coord)
                    })
                || (lod.level == 0 && self.is_chunk_faulted(lod.coord));
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return true;
        }
        for child in lod.children() {
            if !self.are_desired_descendants_ready(child) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn overlaps_desired_space(&self, lod: LodCoord) -> bool {
        self.lod_tree.overlaps_desired_space(lod)
    }

    fn dispatch_pending(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        let center = self.focus_chunk;
        let mut need_transition_flush = self.sync_storage_faults(events);

        while self.in_flight_gen.len() < self.config.max_in_flight_gen {
            let Some(coord) = self.pop_pending_gen() else {
                break;
            };
            if self.is_chunk_faulted(coord) {
                if !self.faulted_chunks.contains_key(&coord) {
                    need_transition_flush |= self.sync_storage_faults(events);
                }
                self.priority_gen.remove(&coord);
                continue;
            }
            let need_visual = self.view.is_some()
                && (self.lod_tree.contains_l0(coord) || self.hysteresis_l0.contains(&coord));
            let need_supply = self.supply_refcounts.contains_key(&coord);
            if (!need_visual && !need_supply)
                || self.chunks.contains_key(&coord)
                || self.in_flight_gen.contains_key(&coord)
            {
                self.priority_gen.remove(&coord);
                continue;
            }
            if !need_visual && self.has_l0_chunk_data(coord) {
                self.priority_gen.remove(&coord);
                self.wake_waiting_l0_meshes_for_data(coord);
                continue;
            }
            if self.vdb_present.contains(&coord) {
                self.priority_gen.remove(&coord);
                if need_visual {
                    let data = Arc::new(self.vdb.get_chunk32(coord));
                    let summary = ChunkLightSummary::extract(&data, &self.content);
                    need_transition_flush |=
                        self.install_loaded_l0_chunk(coord, data, summary, events);
                } else {
                    self.wake_waiting_l0_meshes_for_data(coord);
                }
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_gen.insert(coord, ticket);
            let generator = self.generator;
            let storage = self.storage.clone();
            let content = need_visual.then(|| Arc::clone(&self.content));
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                match load_or_generate_chunk(storage.as_deref(), &generator, coord) {
                    Ok(data) => {
                        let summary = content
                            .as_deref()
                            .map(|c| ChunkLightSummary::extract(&data, c));
                        let _ = tx.send(WorkerDone::Gen {
                            coord,
                            ticket,
                            data,
                            summary,
                        });
                    }
                    Err(reason) => {
                        let _ = tx.send(WorkerDone::GenFault {
                            coord,
                            ticket,
                            reason,
                        });
                    }
                }
            });
        }

        let total_mesh_in_flight = self.in_flight_mesh.len() + self.in_flight_lod.len();
        let visual_mesh_slots = self
            .config
            .max_in_flight_mesh
            .saturating_sub(total_mesh_in_flight);
        // 视觉 GPU 打包/安装背压（max_in_flight_mesh == 0）仅暂停纯视觉构网；
        // 活跃物理/交互需求（Walk / Raycast / 手动保活）保底独立构网并发槽位，使物理正确性完全独立于 GPU 交付生命周期。
        const MIN_PHYSICS_MESH_IN_FLIGHT: usize = 2;
        let physics_in_flight = self
            .in_flight_mesh
            .iter()
            .filter(|(coord, meta)| {
                meta.physics_producer || self.physics_l0_demand.contains_key(coord)
            })
            .count();
        let physics_mesh_budget = self
            .config
            .max_in_flight_mesh
            .max(MIN_PHYSICS_MESH_IN_FLIGHT)
            .saturating_sub(physics_in_flight);
        let has_ready_physics = self
            .ready_mesh
            .iter()
            .any(|coord| self.physics_l0_demand.contains_key(coord));
        if (visual_mesh_slots == 0 && (!has_ready_physics || physics_mesh_budget == 0))
            || (self.ready_mesh.is_empty() && self.pending_lod.is_empty())
        {
            return need_transition_flush;
        }

        // L0 优先占槽；若存在待粗化/远景 LOD 队列则为其保底 2 槽，避免大视距移动时远景粗化被 L0 饿死。
        let lod_reserve =
            if self.view.is_some() && !self.pending_lod.is_empty() && visual_mesh_slots >= 4 {
                2
            } else {
                0
            };
        let visual_l0_budget = visual_mesh_slots.saturating_sub(lod_reserve);
        let mut spawned_visual_l0 = 0_usize;
        let mut spawned_physics_l0 = 0_usize;
        if !self.ready_mesh.is_empty()
            && (visual_l0_budget > 0 || (has_ready_physics && physics_mesh_budget > 0))
        {
            let mut ready: Vec<(bool, i128, ChunkCoord)> = self
                .ready_mesh
                .iter()
                .copied()
                .map(|coord| {
                    (
                        self.physics_l0_demand.contains_key(&coord)
                            || self.priority_l0_mesh.contains(&coord),
                        distance_sq(center, coord),
                        coord,
                    )
                })
                .collect();
            ready.sort_unstable_by_key(|&(prio, dist2, _)| (std::cmp::Reverse(prio), dist2));

            let mut short_circuited = 0_usize;
            let mut requeued_gen_for_mesh = false;
            for (_, _, coord) in ready {
                let need_visual = self.lod_tree.contains_l0(coord);
                let need_physics = self.physics_l0_demand.contains_key(&coord);
                if (!need_visual && !need_physics) || self.is_chunk_faulted(coord) {
                    self.cancel_l0_mesh(coord);
                    continue;
                }
                if !need_physics && visual_l0_budget == 0 {
                    continue;
                }
                let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if fault_degraded && !need_visual {
                    self.cleanup_faulted_physics_demand(coord);
                    self.cancel_l0_mesh(coord);
                    continue;
                }

                let input_rev = self.surface_input_rev(coord);
                if !fault_degraded {
                    if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                        self.cancel_l0_mesh(coord);
                        self.fault_degraded_visual_revs.remove(&coord);
                        let prev_visual_same = self.l0_geometries.get(&coord).is_some_and(|s| {
                            s.visual_held && s.stamp == stamp && Arc::ptr_eq(&s.geometry, &geom)
                        });
                        self.install_complete_l0_slot(
                            coord,
                            &geom,
                            stamp,
                            need_visual || prev_visual_same,
                            need_physics,
                        );
                        if need_visual && !prev_visual_same {
                            need_transition_flush |=
                                self.deliver_l0_visual_event(coord, geom, events);
                        }
                        continue;
                    }
                } else if self.fault_degraded_visual_revs.get(&coord) == Some(&input_rev)
                    && (self.delivered[0].contains(&coord)
                        || self.staged_meshes.contains_key(&LodCoord::l0(coord)))
                {
                    self.cancel_l0_mesh(coord);
                    continue;
                }

                if !self.is_ready_to_mesh(coord) {
                    self.ready_mesh.remove(&coord);
                    self.needs_mesh.insert(coord);
                    requeued_gen_for_mesh |= self.ensure_closure_gen_queued(coord, need_physics);
                    continue;
                }

                let slots = self.collect_l0_neighborhood_ready(coord);
                if !fault_degraded && is_guaranteed_empty_l0(&slots) {
                    if short_circuited < MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH {
                        self.cancel_l0_mesh(coord);
                        let empty = Arc::clone(&self.empty_geometry);
                        let stamp = L0GeometryStamp::new(input_rev);
                        self.fault_degraded_visual_revs.remove(&coord);
                        self.install_complete_l0_slot(
                            coord,
                            &empty,
                            stamp,
                            need_visual,
                            need_physics,
                        );
                        if need_visual {
                            need_transition_flush |=
                                self.deliver_l0_visual_event(coord, empty, events);
                        }
                        short_circuited += 1;
                    }
                    continue;
                }
                let can_spawn = if need_physics {
                    spawned_physics_l0 < physics_mesh_budget || spawned_visual_l0 < visual_l0_budget
                } else {
                    spawned_visual_l0 < visual_l0_budget
                };
                if !can_spawn {
                    if !need_physics {
                        break;
                    }
                    continue;
                }
                self.cancel_l0_mesh(coord);
                self.next_ticket += 1;
                let ticket = self.next_ticket;
                self.in_flight_mesh.insert(
                    coord,
                    InFlightL0Mesh {
                        ticket,
                        input_rev,
                        fault_degraded,
                        physics_producer: need_physics,
                    },
                );
                let tx = self.done_tx.clone();
                let empty = Arc::clone(&self.empty_geometry);
                #[cfg(test)]
                let gate = self.mesh_test_hook.as_ref().and_then(|h| h.gate_for(coord));
                #[cfg(test)]
                if let Some(ref g) = gate {
                    g.on_spawned();
                }
                #[cfg(test)]
                let hook = self.mesh_test_hook.clone();
                streamer_pool().spawn(move || {
                    #[cfg(test)]
                    if let Some(ref g) = gate {
                        g.on_enter_and_wait();
                    }
                    let geometry = if is_guaranteed_empty_l0(&slots) {
                        None
                    } else {
                        #[cfg(test)]
                        if let Some(ref h) = hook {
                            h.record_build(coord);
                        }
                        let (_, geom) = build_l0_mesh(coord, &slots, &empty);
                        if geom.is_empty() { None } else { Some(geom) }
                    };
                    let _ = tx.send(WorkerDone::Mesh {
                        coord,
                        ticket,
                        input_rev,
                        fault_degraded,
                        geometry,
                    });
                    #[cfg(test)]
                    if let Some(ref g) = gate {
                        g.on_sent();
                    }
                });
                if need_physics {
                    spawned_physics_l0 += 1;
                }
                if spawned_visual_l0 < visual_l0_budget {
                    spawned_visual_l0 += 1;
                }
            }
            if requeued_gen_for_mesh {
                self.sort_pending_gen();
            }
        }

        if self.view.is_none() {
            return need_transition_flush;
        }

        let lod_slots = visual_mesh_slots.saturating_sub(spawned_visual_l0);
        let mut dispatched_lod = 0_usize;
        while dispatched_lod < lod_slots {
            let Some((_, coord)) = self.pending_lod.pop() else {
                break;
            };
            if !self.is_desired(coord) || self.in_flight_lod.contains_key(&coord) {
                continue;
            }
            let refresh_rev = self.lod_overlay.refresh_rev(coord);
            let force_refresh = refresh_rev.is_some();
            let spec = self.lod_tree.transition_spec(coord);
            let needs_spec_remesh =
                self.is_delivered(coord) && self.delivered_lod_specs.get(&coord) != Some(&spec);
            let has_current_staged = self.staged_meshes.contains_key(&coord)
                && self.staged_lod_specs.get(&coord) == Some(&spec)
                && self.is_staged_lod_content_current(coord);
            if has_current_staged {
                continue;
            }
            if force_refresh {
                self.staged_meshes.remove(&coord);
                self.staged_lod_specs.remove(&coord);
                self.staged_lod_refresh_revs.remove(&coord);
            } else if (self.is_delivered(coord) && !needs_spec_remesh)
                || self.staged_meshes.contains_key(&coord)
            {
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_lod
                .insert(coord, (ticket, spec, refresh_rev));
            dispatched_lod += 1;
            let generator = self.generator;
            let overlay_job = self
                .lod_overlay
                .prepare_lod_job(coord, self.storage.as_ref());
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let (geometry, faulted) = GEN_SCRATCH.with(|gen_cell| {
                    MESH_SCRATCH.with(|mesh_cell| {
                        let mut out = SurfaceGeometry::default();
                        let build = |gs: &mut WorldgenScratch, ms: &mut SurfaceScratch| {
                            LodOverlayJob::run_or_procedural(
                                overlay_job,
                                &generator,
                                coord,
                                gs,
                                ms,
                                spec,
                                &mut out,
                            )
                        };
                        let faulted = match (gen_cell.try_borrow_mut(), mesh_cell.try_borrow_mut())
                        {
                            (Ok(mut gs), Ok(mut ms)) => build(&mut gs, &mut ms),
                            _ => build(
                                &mut WorldgenScratch::default(),
                                &mut SurfaceScratch::default(),
                            ),
                        };
                        (out, faulted)
                    })
                });
                let payload = if geometry.is_empty() {
                    None
                } else {
                    Some(Arc::new(geometry))
                };
                let _ = tx.send(WorkerDone::LodMesh {
                    coord,
                    ticket,
                    spec,
                    geometry: payload,
                    faulted,
                });
            });
        }
        need_transition_flush
    }

    #[inline]
    fn is_desired(&self, lod: LodCoord) -> bool {
        self.lod_tree.is_desired(lod)
    }

    #[inline]
    fn is_delivered(&self, lod: LodCoord) -> bool {
        self.delivered[lod.level as usize].contains(&lod.coord)
    }

    fn find_delivered_ancestor(&self, lod: LodCoord) -> Option<LodCoord> {
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            if self.is_delivered(cur) {
                return Some(cur);
            }
        }
        None
    }

    fn find_desired_ancestor(&self, lod: LodCoord) -> Option<LodCoord> {
        self.lod_tree
            .find_desired_ancestor(lod, self.config.max_lod)
    }

    fn insert_delivered(&mut self, lod: LodCoord) {
        self.delivered[lod.level as usize].insert(lod.coord);
    }

    fn remove_delivered(&mut self, lod: LodCoord) -> bool {
        if lod.level > 0 {
            self.delivered_lod_specs.remove(&lod);
            self.delivered_non_empty_lod.remove(&lod);
        }
        self.delivered[lod.level as usize].remove(&lod.coord)
    }

    fn enqueue_gen(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if self.is_chunk_faulted(coord)
            || self.chunks.contains_key(&coord)
            || self.in_flight_gen.contains_key(&coord)
        {
            return false;
        }
        if high_priority {
            self.priority_gen.insert(coord);
        }
        if self.pending_gen_set.insert(coord) {
            let prio = self.priority_gen.contains(&coord);
            self.pending_gen
                .push((prio, distance_sq(self.focus_chunk, coord), coord));
            return true;
        }
        if high_priority {
            for (prio, _, c) in &mut self.pending_gen {
                if *c == coord {
                    if !*prio {
                        *prio = true;
                        return true;
                    }
                    break;
                }
            }
        }
        false
    }

    fn sort_pending_gen(&mut self) {
        self.pending_gen
            .sort_unstable_by_key(|&(prio, dist2, _)| (prio, std::cmp::Reverse(dist2)));
    }

    fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        let (_, _, coord) = self.pending_gen.pop()?;
        self.pending_gen_set.remove(&coord);
        Some(coord)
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

    #[inline]
    fn has_l0_chunk_data(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
            || self.vdb_present.contains(&coord)
            || self.l0_supply_chunks.contains_key(&coord)
            || self.clean_uniform_baseline_chunk(coord).is_some()
    }

    fn is_ready_to_mesh(&self, coord: ChunkCoord) -> bool {
        if self.in_flight_mesh.contains_key(&coord) || self.is_chunk_faulted(coord) {
            return false;
        }
        if !self.lod_tree.contains_l0(coord) && !self.physics_l0_demand.contains_key(&coord) {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.is_chunk_faulted(nb) && !self.has_l0_chunk_data(nb) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn ensure_closure_gen_queued(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        let mut need_sort = false;
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.is_chunk_faulted(nb) && !self.has_l0_chunk_data(nb) {
                        need_sort |= self.enqueue_gen(nb, high_priority);
                    }
                }
            }
        }
        need_sort
    }

    fn register_l0_closure(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if self.l0_mesh_closures.insert(coord) {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if let Some(nb) = coord.offset(dx, dy, dz) {
                            *self.supply_refcounts.entry(nb).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        self.ensure_closure_gen_queued(coord, high_priority)
    }

    fn unregister_l0_closure(&mut self, coord: ChunkCoord) {
        if !self.l0_mesh_closures.remove(&coord) {
            return;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    let mut release = false;
                    if let Some(rc) = self.supply_refcounts.get_mut(&nb) {
                        *rc = rc.saturating_sub(1);
                        if *rc == 0 {
                            release = true;
                        }
                    }
                    if release {
                        self.supply_refcounts.remove(&nb);
                        self.l0_supply_chunks.remove(&nb);
                        if !self.lod_tree.contains_l0(nb) && !self.hysteresis_l0.contains(&nb) {
                            self.in_flight_gen.remove(&nb);
                            self.priority_gen.remove(&nb);
                        }
                    }
                }
            }
        }
    }

    fn schedule_l0_mesh_deferred(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if self.is_chunk_faulted(coord) || self.in_flight_mesh.contains_key(&coord) {
            return false;
        }
        if high_priority {
            self.priority_l0_mesh.insert(coord);
        }
        let need_sort = self.register_l0_closure(coord, high_priority);
        if self.is_ready_to_mesh(coord) {
            self.needs_mesh.remove(&coord);
            self.ready_mesh.insert(coord);
        } else {
            self.ready_mesh.remove(&coord);
            self.needs_mesh.insert(coord);
        }
        need_sort
    }

    fn schedule_l0_mesh(&mut self, coord: ChunkCoord, high_priority: bool) {
        if self.schedule_l0_mesh_deferred(coord, high_priority) {
            self.sort_pending_gen();
        }
    }

    fn cancel_l0_mesh(&mut self, coord: ChunkCoord) {
        self.needs_mesh.remove(&coord);
        self.ready_mesh.remove(&coord);
        self.priority_l0_mesh.remove(&coord);
        self.unregister_l0_closure(coord);
    }

    fn wake_waiting_l0_meshes_for_data(&mut self, coord: ChunkCoord) {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.needs_mesh.contains(&nb) && self.is_ready_to_mesh(nb) {
                        self.needs_mesh.remove(&nb);
                        self.ready_mesh.insert(nb);
                    }
                }
            }
        }
    }

    fn record_faulted_from_storage(&mut self, coord: ChunkCoord) {
        if self.faulted_chunks.contains_key(&coord) {
            return;
        }
        let reason = self
            .storage
            .as_deref()
            .and_then(|s| {
                s.faulted_chunks()
                    .into_iter()
                    .find(|(c, _)| *c == coord)
                    .map(|(_, r)| r)
            })
            .unwrap_or_else(|| "storage chunk fault".to_owned());
        self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
    }

    fn install_loaded_l0_chunk(
        &mut self,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        summary: ChunkLightSummary,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.maybe_fold_loaded_uniform_dirty(coord, &data);
        self.insert_chunk(coord, data);
        if self.light.upsert_summary(coord, summary) {
            self.pending_light_dirty.push(coord);
        }
        let mut need_transition_flush = false;
        if self.lod_tree.contains_l0(coord) {
            let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
            if !fault_degraded {
                let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
                let slot_state = self.l0_geometries.get(&coord).map(|slot| {
                    (
                        slot.visual_held,
                        slot.stamp == expected,
                        Arc::clone(&slot.geometry),
                        slot.stamp,
                    )
                });
                match slot_state {
                    Some((true, true, _, _)) => {}
                    Some((false, true, geom, stamp)) => {
                        self.cancel_l0_mesh(coord);
                        self.in_flight_mesh.remove(&coord);
                        self.fault_degraded_visual_revs.remove(&coord);
                        let phys_held = self.physics_l0_demand.contains_key(&coord);
                        self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                        need_transition_flush |= self.deliver_l0_visual_event(coord, geom, events);
                    }
                    _ => {
                        let in_flight_matches = self.in_flight_mesh.get(&coord).is_some_and(|m| {
                            m.input_rev == expected.input_rev && !m.fault_degraded
                        });
                        if !in_flight_matches {
                            self.in_flight_mesh.remove(&coord);
                            self.schedule_l0_mesh(
                                coord,
                                self.physics_l0_demand.contains_key(&coord),
                            );
                        }
                    }
                }
            } else {
                let current_rev = self.surface_input_rev(coord);
                let already_delivered = self.fault_degraded_visual_revs.get(&coord)
                    == Some(&current_rev)
                    && (self.delivered[0].contains(&coord)
                        || self.staged_meshes.contains_key(&LodCoord::l0(coord)));
                let in_flight_matches = self
                    .in_flight_mesh
                    .get(&coord)
                    .is_some_and(|m| m.input_rev == current_rev && m.fault_degraded);
                if !already_delivered && !in_flight_matches {
                    self.in_flight_mesh.remove(&coord);
                    self.schedule_l0_mesh(coord, false);
                }
            }
        }
        self.wake_waiting_l0_meshes_for_data(coord);
        need_transition_flush
    }

    /// 同步 `WorldStorage` 通过只读冷查询或后台刷盘新登记的故障块进入流式状态机。
    /// 正常健康路径仅做一次无锁原子读比较，零开销。
    fn sync_storage_faults(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        let Some(storage) = self.storage.as_deref() else {
            return false;
        };
        let seq = storage.faulted_seq();
        if seq == self.last_synced_storage_fault_seq {
            return false;
        }
        self.last_synced_storage_fault_seq = seq;
        let newly_faulted: Vec<(ChunkCoord, String)> = storage
            .faulted_chunks()
            .into_iter()
            .filter(|(c, _)| !self.faulted_chunks.contains_key(c))
            .collect();
        if newly_faulted.is_empty() {
            return false;
        }
        let mut need_transition_flush = false;
        for (coord, reason) in newly_faulted {
            self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
            if self.is_desired(LodCoord::l0(coord)) {
                self.fault_degraded_visual_revs
                    .insert(coord, self.surface_input_rev(coord));
                need_transition_flush |= self.deliver_l0_visual_degraded(
                    coord,
                    Arc::clone(&self.empty_geometry),
                    events,
                );
            }
        }
        need_transition_flush
    }

    fn sync_storage_faults_into_pending(&mut self) -> bool {
        let mut degraded_events = Vec::new();
        let need_flush = self.sync_storage_faults(&mut degraded_events);
        if !degraded_events.is_empty() {
            self.pending_events.extend(degraded_events);
        }
        need_flush
    }

    fn record_faulted_chunk_and_refresh_neighbors(&mut self, coord: ChunkCoord, reason: String) {
        self.faulted_chunks.insert(coord, reason);
        self.l0_supply_chunks.remove(&coord);
        self.in_flight_gen.remove(&coord);
        self.priority_gen.remove(&coord);
        if self.pending_gen_set.remove(&coord) {
            self.pending_gen.retain(|&(_, _, c)| c != coord);
        }

        let mut affected = Vec::with_capacity(27);
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz) {
                        affected.push(nb);
                    }
                }
            }
        }
        let affected_set: HashSet<ChunkCoord> = affected.iter().copied().collect();
        // 故障邻居导致 3×3×3 受影响邻域表面输入不再完整，必须推进全部受影响邻块版本号并失效 LRU 缓存。
        self.bump_surface_input_revs(affected.iter().copied());
        if !self.pending_events.is_empty() {
            self.pending_events.retain(|ev| {
                !matches!(
                    ev,
                    WorldEvent::MeshReady { coord: lod, .. }
                        if lod.level == 0 && affected_set.contains(&lod.coord)
                )
            });
        }
        self.cleanup_faulted_physics_demand(coord);
        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        self.staged_meshes.remove(&LodCoord::l0(coord));
        self.fault_degraded_visual_revs.remove(&coord);
        self.vdb_cold_retained.remove(&coord);
        if self.vdb_present.remove(&coord) {
            self.vdb
                .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
        }
        if let Some(prev) = self.remove_chunk(coord) {
            drop(prev);
        }
        let mut requeued_gen = false;
        for nb in affected {
            if nb == coord {
                continue;
            }
            // 邻块因缺少故障邻居而不再拥有完整有效碰撞输入，立即清除共享槽、物理保活与碰撞体。
            self.cleanup_faulted_physics_demand(nb);
            self.in_flight_mesh.remove(&nb);
            self.staged_meshes.remove(&LodCoord::l0(nb));
            self.fault_degraded_visual_revs.remove(&nb);
            if self.lod_tree.contains_l0(nb) && !self.is_chunk_faulted(nb) {
                requeued_gen |= self.schedule_l0_mesh_deferred(nb, false);
            } else {
                self.cancel_l0_mesh(nb);
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        if !self.pending_events.is_empty() {
            let empty_fresh = HashMap::new();
            self.reconcile_pending_mesh_swaps(&affected_set, &empty_fresh, None);
        }
    }

    #[inline]
    fn surface_input_rev(&self, coord: ChunkCoord) -> u64 {
        self.surface_input_revs.get(&coord).copied().unwrap_or(0)
    }

    fn bump_surface_input_revs(&mut self, coords: impl IntoIterator<Item = ChunkCoord>) {
        for coord in coords {
            let rev = self.next_surface_input_rev;
            self.next_surface_input_rev = self.next_surface_input_rev.wrapping_add(1);
            if self.next_surface_input_rev == 0 {
                self.next_surface_input_rev = 1;
            }
            self.surface_input_revs.insert(coord, rev);
            self.mesh_cache.invalidate(LodCoord::l0(coord));
        }
    }

    fn neighborhood_faulted_mask(&self, coord: ChunkCoord) -> u32 {
        let mut mask = self
            .storage
            .as_deref()
            .map_or(0, |s| s.faulted_neighborhood_mask(coord));
        if self.faulted_chunks.is_empty() {
            return mask;
        }
        for slot in 0..27_u32 {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            if let Some(nb) = coord.offset(dx, dy, dz)
                && self.faulted_chunks.contains_key(&nb)
            {
                mask |= 1_u32 << slot;
            }
        }
        mask
    }

    #[inline]
    fn has_active_surface_dirty_in_neighborhood(&self, coord: ChunkCoord) -> bool {
        if self.active_surface_dirty_l0.is_empty() {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz)
                        && self.active_surface_dirty_l0.contains(&nb)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// 判定指定 `L0` 区块是否已被权威数据确证绝对无固体表面（纯空气或均匀纯水，且 27 邻域无故障、无固体表面脏变更）。
    ///
    /// 该判定完全独立于视觉 `LodTree` 节点层级与交付状态，且不受纯液体列变化干扰；故意不将均匀纯实心岩（`AlwaysSolid`）
    /// 归入无表面快路径，保持数据语义区分，不在此处预裁实心内部脱困策略。
    fn is_l0_known_surface_free(&self, coord: ChunkCoord) -> bool {
        if self.neighborhood_faulted_mask(coord) != 0
            || self.has_active_surface_dirty_in_neighborhood(coord)
            || self.collider.contains(coord)
        {
            return false;
        }
        let chunk_m = crate::collision::CHUNK_SIZE_METERS;
        let min_m = [
            coord.x as f32 * chunk_m,
            coord.y as f32 * chunk_m,
            coord.z as f32 * chunk_m,
        ];
        let max_m = [min_m[0] + chunk_m, min_m[1] + chunk_m, min_m[2] + chunk_m];
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            return false;
        }
        matches!(
            self.generator.classify_region(min_m, max_m),
            RegionClass::AlwaysAir | RegionClass::AlwaysWater
        )
    }

    #[inline]
    fn clean_uniform_baseline_chunk(&self, coord: ChunkCoord) -> Option<VoxelSample> {
        if self.active_dirty_l0.contains(&coord)
            || self.persisted_dirty.contains(&coord)
            || self.is_chunk_faulted(coord)
        {
            return None;
        }
        self.generator.classify_chunk_uniform(coord)
    }

    fn authoritative_complete_stamp(&self, coord: ChunkCoord) -> Option<L0GeometryStamp> {
        if self.neighborhood_faulted_mask(coord) != 0 {
            return None;
        }
        Some(L0GeometryStamp::new(self.surface_input_rev(coord)))
    }

    /// 唯一权威完整有效性判据：无故障邻居 + 版本号匹配。
    #[inline]
    fn is_l0_stamp_complete_and_valid(&self, coord: ChunkCoord, stamp: L0GeometryStamp) -> bool {
        self.authoritative_complete_stamp(coord) == Some(stamp)
    }

    #[inline]
    fn is_l0_slot_complete_and_valid(&self, coord: ChunkCoord) -> bool {
        self.l0_geometries
            .get(&coord)
            .is_some_and(|slot| self.is_l0_stamp_complete_and_valid(coord, slot.stamp))
    }

    /// 校验暂存在 `staged_meshes` 中的 `L0` 网格在放行前是否仍未因编辑或故障而过期。
    fn is_staged_l0_valid(&self, coord: ChunkCoord) -> bool {
        let current_visual = if self.neighborhood_faulted_mask(coord) != 0 {
            self.fault_degraded_visual_revs.get(&coord) == Some(&self.surface_input_rev(coord))
        } else {
            self.is_l0_slot_complete_and_valid(coord)
        };
        current_visual
            && !self.needs_mesh.contains(&coord)
            && !self.ready_mesh.contains(&coord)
            && !self.in_flight_mesh.contains_key(&coord)
    }

    fn has_valid_physics_l0(&self, coord: ChunkCoord) -> bool {
        self.physics_l0_demand.contains_key(&coord)
            && self.l0_geometries.get(&coord).is_some_and(|slot| {
                slot.physics_held && self.is_l0_stamp_complete_and_valid(coord, slot.stamp)
            })
    }

    fn try_reuse_complete_l0_geometry(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<(Arc<SurfaceGeometry>, L0GeometryStamp)> {
        let expected = self.authoritative_complete_stamp(coord)?;
        if let Some(slot) = self.l0_geometries.get(&coord)
            && slot.stamp == expected
        {
            return Some((Arc::clone(&slot.geometry), slot.stamp));
        }
        self.mesh_cache
            .get_l0(coord, expected)
            .map(|geom| (geom, expected))
    }

    /// 唯一写入可信共享槽 `l0_geometries` 与 `WorldCollider` 的出口（仅接收完整 27 邻域健康权威结果）。
    fn install_complete_l0_slot(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
        visual_held: bool,
        physics_held: bool,
    ) {
        debug_assert_eq!(self.neighborhood_faulted_mask(coord), 0);
        if !visual_held && !physics_held {
            return;
        }
        self.l0_geometries.insert(
            coord,
            L0GeometrySlot {
                geometry: Arc::clone(geom),
                stamp,
                visual_held,
                physics_held,
            },
        );
        self.sync_l0_collider(coord, geom);
    }

    fn install_physics_reused_l0(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
    ) {
        let lod = LodCoord::l0(coord);
        let prev_visual_same = self.l0_geometries.get(&coord).is_some_and(|slot| {
            slot.visual_held && slot.stamp == stamp && Arc::ptr_eq(&slot.geometry, geom)
        });
        let needs_visual = self.is_desired(lod)
            || self.delivered[0].contains(&coord)
            || self.staged_meshes.contains_key(&lod);

        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        self.fault_degraded_visual_revs.remove(&coord);
        self.install_complete_l0_slot(coord, geom, stamp, prev_visual_same || needs_visual, true);

        if !needs_visual || prev_visual_same {
            return;
        }

        if !self.pending_events.is_empty() {
            self.pending_events.retain(
                |ev| !matches!(ev, WorldEvent::MeshReady { coord: ev_lod, .. } if *ev_lod == lod),
            );
        }
        let mut pending = std::mem::take(&mut self.pending_events);
        if self.deliver_l0_visual_event(coord, Arc::clone(geom), &mut pending) {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;
    }

    fn release_visual_l0_geometry(&mut self, coord: ChunkCoord) {
        if self.delivered[0].contains(&coord)
            || self.staged_meshes.contains_key(&LodCoord::l0(coord))
        {
            return;
        }
        self.fault_degraded_visual_revs.remove(&coord);
        let Some(slot) = self.l0_geometries.get_mut(&coord) else {
            let _ = self.collider.remove_geometry(coord);
            return;
        };
        slot.visual_held = false;
        if slot.physics_held {
            let stamp = slot.stamp;
            if self.is_l0_stamp_complete_and_valid(coord, stamp) {
                return;
            }
            // 视觉卸载时物理仍在保活，但原槽位已过期或邻域故障：移除过期槽并走统一单飞重建或故障清理。
            self.l0_geometries.remove(&coord);
            let _ = self.collider.remove_geometry(coord);
            if self.neighborhood_faulted_mask(coord) != 0 {
                self.cleanup_faulted_physics_demand(coord);
            } else {
                self.schedule_l0_mesh(coord, true);
            }
            return;
        }
        let removed = self
            .l0_geometries
            .remove(&coord)
            .expect("方才已确认存在该共享几何槽位");
        let _ = self.collider.remove_geometry(coord);
        if self.authoritative_complete_stamp(coord) == Some(removed.stamp) {
            self.mesh_cache
                .insert_l0(coord, removed.stamp, removed.geometry);
        }
    }

    fn cleanup_faulted_physics_demand(&mut self, coord: ChunkCoord) {
        self.physics_l0_demand.remove(&coord);
        self.walk_l0_demand.remove(&coord);
        self.raycast_l0_demand.remove(&coord);
        self.priority_l0_mesh.remove(&coord);
        self.l0_geometries.remove(&coord);
        let _ = self.collider.remove_geometry(coord);
        if !self.lod_tree.contains_l0(coord) {
            self.in_flight_mesh.remove(&coord);
            self.cancel_l0_mesh(coord);
        }
    }

    fn collect_l0_neighborhood_ready(&self, coord: ChunkCoord) -> [Option<Arc<ChunkData>>; 27] {
        let faulted_mask = self.neighborhood_faulted_mask(coord);
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = coord.offset(dx, dy, dz)?;
            if (faulted_mask & (1_u32 << slot)) != 0 {
                return None;
            }
            if let Some(chunk) = self.chunks.get(&nb) {
                return Some(Arc::clone(chunk));
            }
            if self.vdb_present.contains(&nb) {
                return Some(Arc::new(self.vdb.get_chunk32(nb)));
            }
            if let Some(chunk) = self.l0_supply_chunks.get(&nb) {
                return Some(Arc::clone(chunk));
            }
            self.clean_uniform_baseline_chunk(nb)
                .map(|uni| Arc::new(ChunkData::uniform(uni)))
        })
    }

    fn deliver_center_faulted_l0_into_pending(&mut self, coord: ChunkCoord) {
        self.cleanup_faulted_physics_demand(coord);
        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        let lod = LodCoord::l0(coord);
        let visual_active = self.chunks.contains_key(&coord)
            || self.is_desired(lod)
            || self.delivered[0].contains(&coord);
        if !visual_active {
            return;
        }
        let rev = self.surface_input_rev(coord);
        if self.fault_degraded_visual_revs.get(&coord) == Some(&rev)
            && (self.delivered[0].contains(&coord) || self.staged_meshes.contains_key(&lod))
        {
            return;
        }
        self.fault_degraded_visual_revs.insert(coord, rev);
        let mut pending = std::mem::take(&mut self.pending_events);
        if self.deliver_l0_visual_degraded(coord, Arc::clone(&self.empty_geometry), &mut pending) {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;
    }

    fn resolve_l0_chunk_sync(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        if self.is_chunk_faulted(coord) {
            return None;
        }
        if let Some(chunk) = self.chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if self.vdb_present.contains(&coord) {
            return Some(Arc::new(self.vdb.get_chunk32(coord)));
        }
        if let Some(chunk) = self.l0_supply_chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if let Some(uni) = self.clean_uniform_baseline_chunk(coord) {
            return Some(Arc::new(ChunkData::uniform(uni)));
        }
        match load_or_generate_chunk(self.storage.as_deref(), &self.generator, coord) {
            Ok(chunk) => Some(chunk),
            Err(reason) => {
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                None
            }
        }
    }

    fn collect_l0_neighborhood_sync(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<ReadySyncL0Neighborhood> {
        let center = self.resolve_l0_chunk_sync(coord)?;
        let mut neighbor_faulted = self.neighborhood_faulted_mask(coord) != 0;
        let mut slots: L0NeighborSlots = std::array::from_fn(|_| None);
        slots[13] = Some(center);
        for (slot, slot_entry) in slots.iter_mut().enumerate() {
            if slot == 13 {
                continue;
            }
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let Some(nb) = coord.offset(dx, dy, dz) else {
                continue;
            };
            let was_faulted = self.is_chunk_faulted(nb);
            match self.resolve_l0_chunk_sync(nb) {
                Some(chunk) => {
                    *slot_entry = Some(chunk);
                }
                None => {
                    neighbor_faulted = true;
                    if !was_faulted {
                        self.deliver_center_faulted_l0_into_pending(nb);
                    }
                }
            }
        }
        Some(ReadySyncL0Neighborhood {
            slots,
            neighbor_faulted,
        })
    }

    fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.l0_supply_chunks.remove(&coord);
        self.vdb.insert_chunk32(coord, (*chunk).clone());
        self.vdb_present.insert(coord);
        self.vdb_cold_retained.remove(&coord);
        if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
            self.sub_chunk_stats(&prev);
        }
        self.add_chunk_stats(&chunk);
    }

    fn sync_resident_chunk_from_vdb(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.l0_supply_chunks.remove(&coord);
        self.vdb_present.insert(coord);
        if self.chunks.contains_key(&coord) {
            self.vdb_cold_retained.remove(&coord);
            if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
                self.sub_chunk_stats(&prev);
            }
            self.add_chunk_stats(&chunk);
        } else {
            self.vdb_cold_retained.insert(coord);
        }
    }

    fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        let prev = self.chunks.remove(&coord)?;
        self.sub_chunk_stats(&prev);
        let keep_in_vdb = !self.is_chunk_faulted(coord)
            && self.active_dirty_l0.contains(&coord)
            && !self
                .storage
                .as_deref()
                .is_some_and(|s| s.is_chunk_persisted_clean(coord));
        if keep_in_vdb {
            self.vdb_cold_retained.insert(coord);
        } else {
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
        let light_dirty = self.light.remove_chunk(coord);
        self.pending_light_dirty.extend(light_dirty);
        self.pending_events.push(WorldEvent::LightUnloaded(coord));
        Some(prev)
    }

    fn evict_persisted_cold_vdb(&mut self) {
        let Some(storage) = self.storage.as_deref() else {
            return;
        };
        if self.vdb_cold_retained.is_empty() {
            return;
        }
        let to_evict: Vec<ChunkCoord> = self
            .vdb_cold_retained
            .iter()
            .copied()
            .filter(|&coord| {
                !self.chunks.contains_key(&coord)
                    && !self.supply_refcounts.contains_key(&coord)
                    && (!self.active_dirty_l0.contains(&coord)
                        || storage.is_chunk_persisted_clean(coord))
            })
            .collect();
        for coord in to_evict {
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
    }

    fn add_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes += chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks += 1;
        } else {
            self.mixed_chunks += 1;
        }
    }

    fn sub_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes -= chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks -= 1;
        } else {
            self.mixed_chunks -= 1;
        }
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

fn collect_undo_entry_impacts(
    entries: &[voxel::UndoEntry],
) -> (Vec<ChunkCoord>, HashSet<ChunkCoord>) {
    let mut modified_coords = Vec::new();
    let mut dirty_set = HashSet::new();
    for entry in entries {
        let cc = ChunkCoord::from_world_voxel(entry.world.x, entry.world.y, entry.world.z);
        let lp = LocalPos::from_world_voxel(entry.world.x, entry.world.y, entry.world.z);
        modified_coords.push(cc);
        if entry.before.block != entry.after.block {
            dirty_set.extend(edit::block_dirty_chunks(cc, lp));
        }
        // 当前 L0 表面几何提取仅消费 natural 与 block 两列，纯 liquid 变更不得触发无效几何重构。
        if entry.before.natural != entry.after.natural {
            dirty_set.extend(edit::natural_dirty_chunks(cc, lp));
        }
    }
    modified_coords.sort_unstable();
    modified_coords.dedup();
    (modified_coords, dirty_set)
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
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::worldgen::TerrainConfig;

    fn drive_with_timeout(streamer: &mut WorldStreamer, timeout: Duration) -> Vec<WorldEvent> {
        let mut events = Vec::new();
        let deadline = Instant::now() + timeout;
        while !streamer.is_idle() {
            assert!(Instant::now() < deadline, "流式调度未在超时时间内收敛");
            streamer.poll(&mut events);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        events
    }

    fn m1_config(max_in_flight: usize, unload_hysteresis: i64) -> StreamerConfig {
        StreamerConfig {
            max_in_flight_gen: max_in_flight,
            max_in_flight_mesh: max_in_flight,
            unload_hysteresis,
            max_lod: 0,
        }
    }

    #[test]
    fn small_radius_streams_and_meshes_all_chunks_cleanly() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, m1_config(256, 2));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);

        let events = drive_with_timeout(&mut streamer, Duration::from_secs(5));
        let stats = streamer.stats();
        assert_eq!(stats.loaded_chunks, 27);
        assert_eq!(stats.lod_chunks, [27, 0, 0, 0, 0]);
        assert_eq!(stats.pending_gen, 0);
        assert_eq!(stats.in_flight_gen, 0);
        assert_eq!(stats.pending_mesh, 0);
        assert_eq!(stats.in_flight_mesh, 0);

        let mut meshed = HashMap::new();
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    assert_eq!(coord.level, 0);
                    meshed.insert(coord.coord, geometry);
                }
                WorldEvent::MeshUnloaded(c) => panic!("未移动焦点不应卸载 {c:?}"),
                WorldEvent::MeshSwap(batch) => {
                    assert!(batch.unload.is_empty(), "未移动焦点不应卸载");
                    for (coord, geometry) in batch.install {
                        assert_eq!(coord.level, 0);
                        meshed.insert(coord.coord, geometry);
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
        assert_eq!(meshed.len(), 27);
        assert!(meshed.values().any(|g| !g.is_empty()));
    }

    #[test]
    fn moving_focus_unloads_old_chunks_and_drops_stale_events() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, m1_config(8, 1));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let _ = drive_with_timeout(&mut streamer, Duration::from_secs(5));
        let before_bytes = streamer.stats().total_chunk_bytes;
        assert_eq!(streamer.stats().loaded_chunks, 27);

        streamer.update_focus(ChunkCoord::new(100, 0, 0), 1);
        let events = drive_with_timeout(&mut streamer, Duration::from_secs(5));

        let mut unloaded = HashSet::new();
        let mut live_meshes = HashSet::new();
        for ev in events {
            match ev {
                WorldEvent::MeshUnloaded(c) => {
                    unloaded.insert(c);
                }
                WorldEvent::MeshReady { coord, .. } => {
                    assert!(!unloaded.contains(&coord), "不得投递已卸载区块 {coord:?}");
                    live_meshes.insert(coord.coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, _) in batch.install {
                        assert!(!unloaded.contains(&coord), "不得投递已卸载区块 {coord:?}");
                        live_meshes.insert(coord.coord);
                    }
                    for c in batch.unload {
                        unloaded.insert(c);
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
        assert_eq!(unloaded.len(), 27);
        assert_eq!(live_meshes.len(), 27);
        assert!(live_meshes.iter().all(|c| c.x >= 99 && c.x <= 101));

        let after = streamer.stats();
        assert_eq!(after.loaded_chunks, 27);
        assert!(after.total_chunk_bytes > 0 && before_bytes > 0);
    }

    #[test]
    fn incremental_focus_steps_match_exact_loaded_and_meshed_sets() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        for hysteresis in [0, 1] {
            let mut streamer = WorldStreamer::new(generator, m1_config(16, hysteresis));
            let steps = [
                ChunkCoord::new(0, 0, 0),
                ChunkCoord::new(1, 0, 0),
                ChunkCoord::new(2, 0, -1),
                ChunkCoord::new(2, 1, -2),
                ChunkCoord::new(1, 0, -1),
            ];
            let mut active_meshes = HashSet::new();
            for center in steps {
                streamer.update_focus(center, 1);
                for ev in drive_with_timeout(&mut streamer, Duration::from_secs(5)) {
                    match ev {
                        WorldEvent::MeshReady { coord, .. } => {
                            active_meshes.insert(coord.coord);
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            active_meshes.remove(&coord.coord);
                        }
                        WorldEvent::MeshSwap(batch) => {
                            for (coord, _) in batch.install {
                                active_meshes.insert(coord.coord);
                            }
                            for coord in batch.unload {
                                active_meshes.remove(&coord.coord);
                            }
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
            }

            let last = *steps.last().unwrap();
            let unload_r = 1 + hysteresis;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let coord = last.offset(dx, dy, dz).unwrap();
                        assert!(active_meshes.contains(&coord));
                        assert!(streamer.chunk(coord).is_some());
                    }
                }
            }
            assert!(
                active_meshes
                    .iter()
                    .all(|&c| within_radius(last, unload_r, c))
            );
            assert!(
                streamer
                    .chunks()
                    .keys()
                    .all(|&c| within_radius(last, unload_r, c))
            );
            if hysteresis == 0 {
                assert_eq!(active_meshes.len(), 27);
                assert_eq!(streamer.stats().loaded_chunks, 27);
            }
        }
    }

    #[test]
    fn cascaded_focus_shift_performs_atomic_parent_child_swaps_with_no_overlap_or_holes() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 2,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        streamer.update_focus_with_projection(
            ChunkCoord::new(0, 0, 0),
            2,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            90.0,
        );
        let mut live: HashSet<LodCoord> = HashSet::new();
        let mut live_non_empty_l0: HashSet<ChunkCoord> = HashSet::new();

        let apply_events =
            |events: Vec<WorldEvent>,
             live: &mut HashSet<LodCoord>,
             live_non_empty_l0: &mut HashSet<ChunkCoord>| {
                for ev in events {
                    match ev {
                        WorldEvent::MeshReady { coord, geometry } => {
                            live.insert(coord);
                            if coord.level == 0 {
                                if geometry.is_empty() {
                                    live_non_empty_l0.remove(&coord.coord);
                                } else {
                                    live_non_empty_l0.insert(coord.coord);
                                }
                            }
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            assert!(live.remove(&coord), "不能重复卸载不存在的 {coord:?}");
                            if coord.level == 0 {
                                live_non_empty_l0.remove(&coord.coord);
                            }
                        }
                        WorldEvent::MeshSwap(batch) => {
                            for (coord, geometry) in batch.install {
                                live.insert(coord);
                                if coord.level == 0 {
                                    if geometry.is_empty() {
                                        live_non_empty_l0.remove(&coord.coord);
                                    } else {
                                        live_non_empty_l0.insert(coord.coord);
                                    }
                                }
                            }
                            for coord in batch.unload {
                                assert!(live.remove(&coord), "不能重复卸载不存在的 {coord:?}");
                                if coord.level == 0 {
                                    live_non_empty_l0.remove(&coord.coord);
                                }
                            }
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
                // 每帧轮询后都不得同时存在覆盖相同空间的已交付父子对。
                for &node in live.iter() {
                    let mut p = node;
                    while p.level < MAX_LOD_LEVEL {
                        p = p.parent();
                        assert!(
                            !live.contains(&p),
                            "帧内出现父子双层重叠: child={node:?}, parent={p:?}"
                        );
                    }
                }
            };

        let mut ev = Vec::new();
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let init_stats = streamer.stats();
        assert!(init_stats.lod_chunks[0] > 0 && init_stats.lod_chunks[4] > 0);
        assert_eq!(init_stats.loaded_chunks, init_stats.lod_chunks[0]);

        // 连续步骤触发同级、细化、粗化与跨级跳转，全程校验任意时刻无父子双层重叠，并在共通 L3 盒内校验零空洞。
        let verify_no_holes = |live: &HashSet<LodCoord>, min: [i64; 3], max: [i64; 3]| {
            let mut counts: HashMap<ChunkCoord, usize> = HashMap::new();
            for &lod in live {
                let factor = 1_i64 << lod.level;
                for dz in 0..factor {
                    for dy in 0..factor {
                        for dx in 0..factor {
                            let c = ChunkCoord::new(
                                lod.coord.x * factor + dx,
                                lod.coord.y * factor + dy,
                                lod.coord.z * factor + dz,
                            );
                            if c.x >= min[0]
                                && c.x <= max[0]
                                && c.y >= min[1]
                                && c.y <= max[1]
                                && c.z >= min[2]
                                && c.z <= max[2]
                            {
                                *counts.entry(c).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            for z in min[2]..=max[2] {
                for y in min[1]..=max[1] {
                    for x in min[0]..=max[0] {
                        let c = ChunkCoord::new(x, y, z);
                        assert_eq!(
                            counts.get(&c).copied(),
                            Some(1),
                            "中间帧出现空洞或重叠 {c:?}"
                        );
                    }
                }
            }
        };

        let common_min = [-8, -8, -8];
        let common_max = [15, 15, 15];
        streamer.update_focus_with_projection(
            ChunkCoord::new(2, 0, 0),
            2,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            90.0,
        );
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
            verify_no_holes(&live, common_min, common_max);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        for next_focus in [ChunkCoord::new(4, 0, -2), ChunkCoord::new(40, 0, 0)] {
            streamer.update_focus_with_projection(
                next_focus,
                2,
                crate::lod_tree::DEFAULT_FOV_Y_RAD,
                90.0,
            );
            while !streamer.is_idle() {
                ev.clear();
                streamer.poll(&mut ev);
                apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
                if !streamer.is_idle() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            let stats = streamer.stats();
            assert_eq!(stats.pending_gen, 0);
            assert_eq!(stats.in_flight_gen, 0);
            assert_eq!(stats.pending_mesh, 0);
            assert_eq!(stats.in_flight_mesh, 0);
            assert!(streamer.staged_meshes.is_empty());
            assert!(streamer.stale_delivered.is_empty());
            assert_eq!(live.len(), stats.lod_chunks.iter().sum::<usize>());
            assert_eq!(stats.loaded_chunks, stats.lod_chunks[0]);
            assert_eq!(streamer.collider().len(), live_non_empty_l0.len());
            assert!(
                live_non_empty_l0
                    .iter()
                    .all(|&c| streamer.collider().contains(c))
            );
            assert_eq!(streamer.collider().built_bvh_count(), 0);
        }
    }

    #[test]
    fn direct_cow_edits_update_shared_collider_and_raycast_immediately() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, m1_config(64, 1));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let _ = drive_with_timeout(&mut streamer, Duration::from_secs(5));
        assert!(streamer.collider().len() > 1);
        assert_eq!(streamer.collider().built_bvh_count(), 0);

        // 1. 从空中垂直向下拾取自然地表，得到紧邻地表的放置体素。
        let first_hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .expect("应击中初始自然地形");
        assert!(!first_hit.is_block);
        let after_first_ray = streamer.collider().built_bvh_count();
        assert!(after_first_ray > 0 && after_first_ray < streamer.collider().len());

        // 放置单格硬砖后立即被 raycast 命中且 is_block == true，拆除后完全恢复原地形高度。
        let target = first_hit.place_voxel;
        let ray_x = target[0] as f32 * 0.5 + 0.25;
        let ray_z = target[2] as f32 * 0.5 + 0.25;
        let before_place = streamer
            .collider()
            .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
            .expect("目标列下方应存在自然地表");

        let brick = crate::ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let place_out = streamer.edit_block(target, brick);
        assert_eq!(place_out.modified_voxels, 1);
        assert!(!place_out.updated_meshes.is_empty());

        let block_hit = streamer
            .collider()
            .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
            .expect("放置后应立即命中硬砖");
        assert!(block_hit.is_block);
        assert_eq!(block_hit.hit_voxel, target);
        assert!(block_hit.distance < before_place.distance);

        let remove_out = streamer.edit_block(target, edit::BLOCK_AIR);
        assert_eq!(remove_out.modified_voxels, 1);
        let after_remove = streamer
            .collider()
            .raycast([ray_x, 24.0, ray_z], [0.0, -1.0, 0.0], 32.0)
            .expect("拆除硬砖后应恢复命中下方自然地表");
        assert!(!after_remove.is_block);
        assert!((after_remove.distance - before_place.distance).abs() < 1e-4);

        // 2. 平滑球形挖坑后射线命中深度明显加深，且编辑更新仅通过 outcome.updated_meshes 单通道交付（poll 不重复发射 MeshReady）。
        let mut pre_drain = Vec::new();
        streamer.poll(&mut pre_drain);

        let carve_center = [
            first_hit.point_m[0],
            first_hit.point_m[1] - 0.5,
            first_hit.point_m[2],
        ];
        let carve_out = streamer.edit_natural_sphere(carve_center, 1.5, 255, NaturalId(0));
        assert!(carve_out.modified_voxels > 0);
        assert!(!carve_out.updated_meshes.is_empty());

        let carved_hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .expect("球形挖坑后应命中坑底");
        assert!(!carved_hit.is_block);
        assert!(carved_hit.distance > first_hit.distance + 1.0);

        let mut drained = Vec::new();
        streamer.poll(&mut drained);
        assert!(
            !drained.iter().any(|ev| matches!(
                ev,
                WorldEvent::MeshReady { coord, .. }
                    if carve_out.updated_meshes.iter().any(|(c, _)| c == coord)
            )),
            "即时本地编辑网格只能通过 outcome.updated_meshes 单通道交付，poll() 不得重复发射 MeshReady"
        );
    }

    #[test]
    fn immediate_edit_completing_refinement_delivers_single_channel_without_duplicate_mesh_ready() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 1)).with_content(Arc::clone(&content));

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
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        assert!(streamer.is_delivered(anc));

        let fine_view = LodViewParams {
            camera_pos: [40.0, 16.0, 8.0],
            viewport_height_px: 1440.0,
            ..coarse_view
        };
        streamer.update_view(fine_view);
        // 预先准备子块数据并暂存 7 个子块，留出 (2,0,0) 由即时编辑完成最后一块细化。
        let target_c0 = ChunkCoord::new(2, 0, 0);
        let target_lod = LodCoord::l0(target_c0);
        streamer.clear_pending_gen();
        streamer.in_flight_gen.clear();
        streamer.needs_mesh.clear();
        streamer.ready_mesh.clear();
        streamer.l0_mesh_closures.clear();
        streamer.supply_refcounts.clear();
        streamer.l0_supply_chunks.clear();
        streamer.in_flight_mesh.clear();
        for child in anc.children() {
            let chunk = Arc::new(streamer.generator().generate_chunk(child.coord));
            streamer.insert_chunk(child.coord, chunk);
        }
        for child in anc.children() {
            if child != target_lod {
                let empty = Arc::clone(&streamer.empty_geometry);
                let stamp = streamer.authoritative_complete_stamp(child.coord).unwrap();
                streamer.install_complete_l0_slot(child.coord, &empty, stamp, true, false);
                streamer.staged_meshes.insert(child, empty);
            }
        }
        ev.clear();
        while !streamer.pending_lod.is_empty() || !streamer.in_flight_lod.is_empty() {
            streamer.poll(&mut ev);
            std::thread::sleep(Duration::from_millis(1));
        }
        streamer.poll(&mut ev);
        assert!(streamer.find_delivered_ancestor(target_lod) == Some(anc));

        let outcome = streamer.edit_block([2 * 32 + 4, 16, 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(coord, _)| *coord == target_lod),
            "编辑完成细化时仍应通过 outcome.updated_meshes 返回目标网格"
        );

        ev.clear();
        streamer.poll(&mut ev);
        assert!(
            ev.iter().any(|e| match e {
                WorldEvent::MeshSwap(batch) => batch.unload.contains(&anc),
                WorldEvent::MeshUnloaded(c) => *c == anc,
                _ => false,
            }),
            "细化释放应通过原子换挡批次通知卸载粗祖先"
        );
        assert!(
            !ev.iter()
                .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == target_lod)),
            "已完成即时交付的目标网格不得再通过 poll() 重复发射散装 MeshReady"
        );
    }

    #[test]
    fn thread_budget_scales_without_oversubscription_across_topologies() {
        for &cpus in &[1_usize, 2, 4, 6, 8, 12, 16, 24, 32, 64] {
            let b = compute_thread_budget(cpus);
            assert!(b.bevy_io >= 1 && b.bevy_io <= 2);
            assert!(b.bevy_async_compute >= 1 && b.bevy_async_compute <= 3);
            assert!(b.bevy_compute >= 1 && b.bevy_compute <= 8);
            assert!(b.world_workers >= 1 && b.world_workers <= MAX_WORLD_WORKER_THREADS);
            if cpus >= 6 {
                let active_cpu_threads =
                    2 + b.bevy_async_compute + b.bevy_compute + b.world_workers;
                assert!(
                    active_cpu_threads <= cpus,
                    "cpus={cpus} 时活跃计算线程({active_cpu_threads})不得超额订阅"
                );
            }
        }
        assert_eq!(
            resolve_worker_threads(None, 16),
            compute_thread_budget(16).world_workers
        );
        assert_eq!(resolve_worker_threads(Some("6"), 16), 6);
        assert_eq!(
            resolve_worker_threads(Some("0"), 16),
            compute_thread_budget(16).world_workers
        );
    }

    #[test]
    fn runtime_set_max_lod_transitions_cleanly_without_overlap_or_leaks() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 2,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        streamer.update_focus_with_projection(
            ChunkCoord::new(0, 0, 0),
            2,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            90.0,
        );
        let mut live: HashSet<LodCoord> = HashSet::new();
        let mut ev = Vec::new();

        let step_until_idle = |streamer: &mut WorldStreamer,
                               live: &mut HashSet<LodCoord>,
                               ev: &mut Vec<WorldEvent>| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !streamer.is_idle() {
                assert!(Instant::now() < deadline, "set_max_lod 流式切换未收敛");
                ev.clear();
                streamer.poll(ev);
                for event in ev.drain(..) {
                    match event {
                        WorldEvent::MeshReady { coord, .. } => {
                            live.insert(coord);
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            assert!(live.remove(&coord), "不得卸载未交付节点 {coord:?}");
                        }
                        WorldEvent::MeshSwap(batch) => {
                            for (coord, _) in batch.install {
                                live.insert(coord);
                            }
                            for coord in batch.unload {
                                assert!(live.remove(&coord), "不得卸载未交付节点 {coord:?}");
                            }
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
                for &node in live.iter() {
                    let mut p = node;
                    while p.level < MAX_LOD_LEVEL {
                        p = p.parent();
                        assert!(
                            !live.contains(&p),
                            "运行时切换 max_lod 期间出现父子重叠: child={node:?}, parent={p:?}"
                        );
                    }
                }
                if !streamer.is_idle() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        };

        step_until_idle(&mut streamer, &mut live, &mut ev);
        assert_eq!(streamer.max_lod(), 4);
        assert!(streamer.stats().lod_chunks[4] > 0);

        for target_lod in [1_u8, 4, 0, 3, 2] {
            streamer.set_max_lod(target_lod);
            assert_eq!(streamer.max_lod(), target_lod);
            step_until_idle(&mut streamer, &mut live, &mut ev);
            let stats = streamer.stats();
            assert!(streamer.staged_meshes.is_empty());
            assert!(streamer.stale_delivered.is_empty());
            assert_eq!(live.len(), stats.lod_chunks.iter().sum::<usize>());
            for lvl in ((target_lod as usize) + 1)..LOD_LEVEL_COUNT {
                assert_eq!(
                    stats.lod_chunks[lvl], 0,
                    "切换到 max_lod={target_lod} 后更高层级 L{lvl} 必须清空"
                );
            }
            if target_lod > 0 {
                assert!(
                    stats.lod_chunks[target_lod as usize] > 0,
                    "切换到 max_lod={target_lod} 后该层级应存在活跃网格"
                );
            }
        }
    }

    #[test]
    fn incremental_reconcile_ignores_360_rotation_and_matches_full_desired_on_move() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 2,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        let mut view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 2,
        };
        streamer.update_view(view);
        let mut live = HashSet::new();
        let mut ev = Vec::new();
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            for event in ev.drain(..) {
                match event {
                    WorldEvent::MeshReady { coord, .. } => {
                        live.insert(coord);
                    }
                    WorldEvent::MeshUnloaded(coord) => {
                        assert!(live.remove(&coord));
                    }
                    WorldEvent::MeshSwap(batch) => {
                        for (coord, _) in batch.install {
                            live.insert(coord);
                        }
                        for coord in batch.unload {
                            assert!(live.remove(&coord));
                        }
                    }
                    WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                }
            }
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        // 原地 360° 转动朝向不得产生任何流式任务或事件。
        for fwd in [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ] {
            view.camera_forward = fwd;
            streamer.update_view(view);
            assert!(streamer.is_idle());
        }

        // 连续位移增量协调，完成后已交付集合与 loaded L0 严格一致。
        for pos in [[32.0, 15.5, -24.0], [72.0, 22.0, -64.0], [16.0, 15.5, 8.0]] {
            view.camera_pos = pos;
            streamer.update_view(view);
            while !streamer.is_idle() {
                ev.clear();
                streamer.poll(&mut ev);
                for event in ev.drain(..) {
                    match event {
                        WorldEvent::MeshReady { coord, .. } => {
                            live.insert(coord);
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            assert!(live.remove(&coord));
                        }
                        WorldEvent::MeshSwap(batch) => {
                            for (coord, _) in batch.install {
                                live.insert(coord);
                            }
                            for coord in batch.unload {
                                assert!(live.remove(&coord));
                            }
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
                if !streamer.is_idle() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            assert_eq!(live, *streamer.lod_tree.desired());
            assert_eq!(
                streamer.chunks().keys().copied().collect::<HashSet<_>>(),
                *streamer.lod_tree.desired_l0()
            );
            assert!(streamer.staged_meshes.is_empty());
            assert!(streamer.stale_delivered.is_empty());
        }
    }

    #[test]
    fn placing_and_breaking_lantern_stone_updates_neighbor_light_tiles_without_remeshing_neighbor()
    {
        let content = ContentRegistry::builtin_core_arc();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(0, 0)).with_content(Arc::clone(&content));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 在 chunk (0, 1, 0) 靠近 +X 边界（vx=29，未触碰 +X 边界 31，仅光场跨块）放置灯笼石，
        // 应同帧产出邻块 (1, 1, 0) 的 RGB 光照切片更新，且不触发邻块几何重构网。
        let wall_pos = [32, 40, 16];
        let _ = streamer.edit_block(wall_pos, stone);
        let lantern_pos = [28, 40, 16];
        let place_out = streamer.edit_block(lantern_pos, lantern);
        let neighbor = ChunkCoord::new(1, 1, 0);

        assert!(
            !place_out
                .updated_meshes
                .iter()
                .any(|(lod, _)| *lod == LodCoord::l0(neighbor)),
            "纯光场跨块传播不得触发未改体素邻块的几何重构网"
        );
        assert!(
            place_out.updated_lights.iter().any(|t| t.coord == neighbor),
            "放置灯笼石应同帧产出邻块 (1, 1, 0) 的 GPU 光照切片更新"
        );
        assert!(
            streamer.light_sample_at(neighbor, [0, 4, 8]).unwrap()[0] > 0,
            "邻块 (1, 1, 0) 边界格点应获得非零暖光"
        );

        let (break_out, mined) = streamer.break_voxel(lantern_pos, &content);
        assert!(mined.is_some());
        assert!(
            break_out.updated_lights.iter().any(|t| t.coord == neighbor),
            "拆除灯笼石应同帧产出邻块光照归零切片"
        );
        let neighbor_cell = streamer.light_sample_at(neighbor, [0, 4, 8]).unwrap();
        assert_eq!(
            [neighbor_cell[0], neighbor_cell[1], neighbor_cell[2]],
            [0, 0, 0]
        );
    }

    #[test]
    fn interactive_poll_respects_time_budget_and_emits_initial_light_tiles() {
        let content = ContentRegistry::builtin_core_arc();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
        for i in 0..20_i64 {
            let coord = ChunkCoord::new(i, 4, 0);
            let air = Arc::new(ChunkData::uniform(voxel::VoxelSample::AIR));
            let summary = ChunkLightSummary::extract(&air, &content);
            streamer.insert_chunk(coord, air);
            if streamer.light.upsert_summary(coord, summary) {
                streamer.pending_light_dirty.push(coord);
            }
        }
        assert_eq!(streamer.pending_light_dirty.len(), 20);
        assert_eq!(streamer.light.unpushed_tile_count(), 20);

        // 传入 0ns 墙钟预算：严格保证至少推进 1 微批（2 颗种子），且停止后剩余种子留待下帧。
        let mut ev = Vec::new();
        streamer.poll_with_budget(&mut ev, Some(Duration::ZERO));
        assert_eq!(
            streamer.pending_light_dirty.len(),
            20 - LIGHT_MICRO_BATCH_SEEDS
        );
        assert!(streamer.light.unpushed_tile_count() <= 20 - LIGHT_MICRO_BATCH_SEEDS);
        assert!(
            ev.iter()
                .filter(|e| matches!(e, WorldEvent::LightUpdated(_)))
                .count()
                >= LIGHT_MICRO_BATCH_SEEDS
        );
        assert!(!streamer.is_idle());

        // wait_until_idle 必须全量排空并清零待推送光照切片计数。
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.pending_light_dirty.is_empty());
        assert!(!streamer.light.has_unpushed_tiles());
        assert!(streamer.is_idle());
    }

    #[test]
    fn decoupled_mesh_runs_without_waiting_for_light_and_uniform_empty_short_circuits() {
        let content = ContentRegistry::builtin_core_arc();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
        let origin = ChunkCoord::new(0, 8, 0);
        streamer.set_in_flight_limits(8, 0);
        streamer.update_focus(origin, 0);
        streamer.clear_pending_gen();
        streamer.in_flight_gen.clear();

        let air = Arc::new(ChunkData::uniform(voxel::VoxelSample::AIR));
        let summary = ChunkLightSummary::extract(&air, &content);
        streamer.insert_chunk(origin, air);
        assert!(streamer.light.upsert_summary(origin, summary));
        streamer.pending_light_dirty.push(origin);
        streamer.schedule_l0_mesh(origin, false);

        // 光照与几何已解耦：未算光时即可直接进入 ready_mesh，且全均匀空气块主线程 O(1) 短路不进 Rayon。
        assert!(streamer.ready_mesh.contains(&origin));
        streamer.set_in_flight_limits(8, 8);
        let mut ev = Vec::new();
        let _ = streamer.dispatch_pending(&mut ev);
        assert!(
            streamer.in_flight_mesh.is_empty(),
            "全均匀空块不得派发到 Rayon 线程池"
        );
        assert!(streamer.is_delivered(LodCoord::l0(origin)));
        assert!(
            ev.iter()
                .any(|e| matches!(e, WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(origin) && geometry.is_empty()))
        );
    }

    #[test]
    fn dirty_neighbor_during_in_flight_mesh_requeues_instead_of_dropping() {
        let content = ContentRegistry::builtin_core_arc();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
        let origin = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(origin, 0);
        streamer.clear_pending_gen();
        streamer.in_flight_gen.clear();
        streamer.cancel_l0_mesh(origin);

        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let nb = ChunkCoord::new(dx, dy, dz);
                    let chunk = Arc::new(generator.generate_chunk(nb));
                    if nb == origin {
                        let summary = ChunkLightSummary::extract(&chunk, &content);
                        streamer.insert_chunk(nb, chunk);
                        let _ = streamer.light.upsert_summary(nb, summary);
                        let _ = streamer.light.relight_dirty(&[nb]);
                    } else {
                        streamer.l0_supply_chunks.insert(nb, chunk);
                    }
                }
            }
        }

        // 模拟 origin 正在后台构网（携带旧输入版本），期间输入版本推进。
        let old_rev = streamer.surface_input_rev(origin);
        streamer.in_flight_mesh.insert(
            origin,
            InFlightL0Mesh {
                ticket: 42,
                input_rev: old_rev,
                fault_degraded: false,
                physics_producer: false,
            },
        );
        streamer.bump_surface_input_revs([origin]);

        // 过期构建完成包到达时必须由统一输入印记自动识别失效：丢弃旧几何并重新排入 ready_mesh。
        let mut ev = Vec::new();
        let _ = streamer.handle_done(
            WorkerDone::Mesh {
                coord: origin,
                ticket: 42,
                input_rev: old_rev,
                fault_degraded: false,
                geometry: None,
            },
            &mut ev,
        );
        assert!(ev.is_empty(), "过期印记的在途构网结果不得交付给渲染层");
        assert!(streamer.ready_mesh.contains(&origin));
    }

    #[test]
    fn boundary_pacing_reuses_mesh_lru_with_zero_inflation_and_invalidates_on_edit() {
        let content = ContentRegistry::builtin_core_arc();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(1, 0)).with_content(Arc::clone(&content));
        let make_view = |x: f32| LodViewParams {
            camera_pos: [x, 12.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 2,
        };

        let mut ev = Vec::new();
        streamer.update_view(make_view(8.0));
        streamer.wait_until_idle(&mut ev);
        let baseline_l0 = streamer.delivered[0].clone();
        let baseline_l1 = streamer.delivered[1].clone();
        let mut live_arcs: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
        for e in ev.drain(..) {
            match e {
                WorldEvent::MeshReady { coord, geometry } => {
                    live_arcs.insert(coord, geometry);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    live_arcs.remove(&coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in batch.install {
                        live_arcs.insert(coord, geometry);
                    }
                    for coord in batch.unload {
                        live_arcs.remove(&coord);
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
        let baseline_arcs = live_arcs.clone();

        // 向 +X 走出 24m 使边缘 L0 合并为 L1，再退回原点：应直接命中 MeshLruCache 并复现原 Arc（0 膨胀）。
        streamer.update_view(make_view(32.0));
        streamer.wait_until_idle(&mut ev);
        ev.clear();
        let hits_before_return = streamer.mesh_cache.hits();
        streamer.update_view(make_view(8.0));
        streamer.wait_until_idle(&mut ev);

        assert_eq!(streamer.delivered[0], baseline_l0, "返回原点后 L0 不得膨胀");
        assert_eq!(streamer.delivered[1], baseline_l1, "返回原点后 L1 不得膨胀");
        assert!(
            streamer.mesh_cache.hits() > hits_before_return,
            "边界折返必须命中 CPU MeshLruCache"
        );
        let mut ptr_reused = 0_usize;
        for e in ev.drain(..) {
            match e {
                WorldEvent::MeshReady { coord, geometry } => {
                    if let Some(orig) = baseline_arcs.get(&coord)
                        && !orig.is_empty()
                        && Arc::ptr_eq(orig, &geometry)
                    {
                        ptr_reused += 1;
                    }
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in batch.install {
                        if let Some(orig) = baseline_arcs.get(&coord)
                            && !orig.is_empty()
                            && Arc::ptr_eq(orig, &geometry)
                        {
                            ptr_reused += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(
            ptr_reused > 0,
            "折返恢复的网格必须复用原 Arc<SurfaceGeometry> 以触发客户端 GPU 零上传恢复"
        );

        // 编辑原点区块后，缓存必须精确失效；走远再返回不得复现旧网格。
        let edit_coord = ChunkCoord::new(0, 0, 0);
        let pre_edit_arc = baseline_arcs
            .get(&LodCoord::l0(edit_coord))
            .cloned()
            .expect("原点 L0 应已交付");
        let edit_out = streamer.edit_block([4, 16, 4], stone);
        let expected_stamp = streamer.authoritative_complete_stamp(edit_coord).unwrap();
        assert!(
            streamer
                .mesh_cache
                .get_l0(edit_coord, expected_stamp)
                .is_none(),
            "编辑后受影响 L0 的缓存条目必须立刻失效"
        );
        let post_edit_arc = edit_out
            .updated_meshes
            .iter()
            .find(|(lod, _)| *lod == LodCoord::l0(edit_coord))
            .map(|(_, geom)| Arc::clone(geom))
            .expect("编辑后原点 L0 应有新几何");
        assert!(!Arc::ptr_eq(&pre_edit_arc, &post_edit_arc));
    }

    #[test]
    fn shutdown_discard_stops_storage_writer_before_waiting_for_in_flight_tasks() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_streamer_discard_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 0,
            },
            Arc::clone(&storage),
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let stone = ContentRegistry::builtin_core()
            .block_id_by_name("core:stone")
            .unwrap();
        let held_done_tx = streamer.done_tx.clone();
        let out = streamer.edit_block([4, 16, 4], stone);
        assert_eq!(out.modified_voxels, 1);

        let handle = std::thread::spawn(move || streamer.shutdown_discard());

        // While `held_done_tx` keeps `teardown_channels_and_take_storage()` waiting on
        // in-flight Rayon tasks, `shutdown_discard` must have already stopped the storage
        // writer and discarded pending dirty chunks.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut writer_stopped = false;
        while std::time::Instant::now() < deadline {
            if storage.pending_dirty_count() == 0
                && storage
                    .flush()
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe)
            {
                writer_stopped = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            writer_stopped,
            "storage writer must stop before in-flight tasks drain"
        );
        assert!(
            !handle.is_finished(),
            "shutdown_discard should still be waiting on held_done_tx"
        );

        drop(held_done_tx);
        handle.join().unwrap();
        drop(storage);

        let reopened = WorldStorage::open_existing(&dir.0).unwrap();
        assert_eq!(reopened.saved_chunk_count(), 0);
        reopened.flush_and_shutdown().unwrap();
    }

    #[test]
    fn faulted_chunk_does_not_fallback_to_procedural_and_blocks_edits_without_overwrite() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_streamer_fault_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let bad_coord = ChunkCoord::new(1, 0, 0);
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let rock = ContentRegistry::builtin_core()
            .natural_id_by_name("core:rock")
            .unwrap();

        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            let c = Arc::new(generator.generate_chunk(bad_coord));
            storage.mark_dirty(bad_coord, c);
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(
            &dir.0,
            bad_coord,
            b"VDCK_CORRUPT_IN_STREAMER",
        );

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage);
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_chunk_faulted(bad_coord));
        assert!(
            streamer.chunk(bad_coord).is_none(),
            "故障块严禁回退插入程序化地形"
        );
        assert!(
            streamer
                .faulted_chunks()
                .iter()
                .any(|(c, _)| *c == bad_coord)
        );
        // 邻块必须继续正常加载构网，不能因故障邻块而死锁。
        assert!(streamer.chunk(ChunkCoord::new(0, 0, 0)).is_some());

        // 任何针对故障块或其交叉事务的编辑都必须干净失败且绝不覆写存储记录。
        let bad_origin = bad_coord.origin_voxel().unwrap();
        let bad_vox = [bad_origin[0] + 4, bad_origin[1] + 10, bad_origin[2] + 4];
        assert_eq!(streamer.edit_block(bad_vox, brick).modified_voxels, 0);
        assert_eq!(
            streamer.place_natural_voxel(bad_vox, rock).modified_voxels,
            0
        );
        let boundary_sphere_center = [
            bad_origin[0] as f32 * crate::VOXEL_SIZE_METERS,
            (bad_origin[1] + 10) as f32 * crate::VOXEL_SIZE_METERS,
            (bad_origin[2] + 10) as f32 * crate::VOXEL_SIZE_METERS,
        ];
        assert_eq!(
            streamer
                .edit_natural_sphere(boundary_sphere_center, 2.0, 255, NaturalId(0))
                .modified_voxels,
            0
        );

        streamer.shutdown().unwrap();

        let inspection = crate::storage::inspect_world_storage(&dir.0).unwrap();
        assert_eq!(inspection.corrupt_chunks.len(), 1);
        assert_eq!(inspection.corrupt_chunks[0].coord, bad_coord);
    }

    #[test]
    fn cold_chunk_eviction_releases_resident_payload_and_reloads_from_redb() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_cold_evict_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 32,
                max_in_flight_mesh: 32,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            Arc::clone(&storage),
        );

        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .unwrap();
        let target = hit.place_voxel;
        let target_cc = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
        let target_lp = LocalPos::from_world_voxel(target[0], target[1], target[2]);
        assert_eq!(streamer.edit_block(target, brick).modified_voxels, 1);
        assert!(streamer.lod_overlay.cached_chunk_count() > 0);

        // 刷盘确认落盘，随后移出 L0 范围并触发远景 L1/L2 构网，验证冷块载荷从热内存彻底释放。
        streamer.flush_storage().unwrap();
        assert_eq!(storage.pending_dirty_count(), 0);
        streamer.update_focus(ChunkCoord::new(10, 0, 0), 1);
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.chunk(target_cc).is_none());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert_eq!(
            streamer.lod_overlay.cached_chunk_count(),
            0,
            "已落盘且卸载的冷块载荷必须从 LodOverlay 缓存释放"
        );
        assert!(storage.dirty_coords().contains(&target_cc));

        // 再移远使所有 L0 与之无关后返回原焦点，确认从 world.redb 无损重载。
        streamer.update_focus(ChunkCoord::new(80, 0, 0), 1);
        streamer.wait_until_idle(&mut ev);
        assert_eq!(streamer.lod_overlay.cached_chunk_count(), 0);

        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        streamer.wait_until_idle(&mut ev);
        let reloaded = streamer.chunk(target_cc).expect("返回原区域应从 redb 重载");
        assert_eq!(reloaded.get(target_lp.index()).block, brick);
    }

    #[test]
    fn distant_lod_fault_propagates_to_l0_approach_without_stalling_neighbors() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_lod_fault_l0_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let bad_coord = ChunkCoord::new(1, 0, 0);
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(bad_coord, Arc::new(generator.generate_chunk(bad_coord)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(
            &dir.0,
            bad_coord,
            b"VDCK_DISTANT_LOD_FAULT",
        );

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            storage,
        );

        // 1. 先停留在远景（bad_coord 在 L1/L2 覆盖内、不在 L0 内）：LodOverlay 访问坏块，绝不伪造程序化远景进 mesh_cache。
        let mut ev = Vec::new();
        streamer.update_focus(ChunkCoord::new(11, 0, 0), 2);
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.lod_tree.contains_l0(bad_coord));
        assert!(streamer.is_chunk_faulted(bad_coord));
        let affected_l1 = LodCoord::l0(bad_coord).parent();
        assert!(
            streamer
                .mesh_cache
                .get(affected_l1, streamer.lod_tree.transition_spec(affected_l1))
                .is_none(),
            "含故障块的 LOD 节点不得把程序化假网格写入 mesh_cache"
        );

        // 2. 走近进入 L0 范围：邻块必须正常构网收敛（不卡在 needs_mesh），坏块不回退也不允许编辑覆写。
        ev.clear();
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.chunk(bad_coord).is_none());
        assert!(streamer.chunk(ChunkCoord::new(0, 0, 0)).is_some());
        assert!(streamer.is_delivered(LodCoord::l0(ChunkCoord::new(0, 0, 0))));
        assert!(streamer.needs_mesh.is_empty());

        let bad_origin = bad_coord.origin_voxel().unwrap();
        assert_eq!(
            streamer
                .edit_block(
                    [bad_origin[0] + 2, bad_origin[1] + 8, bad_origin[2] + 2],
                    brick
                )
                .modified_voxels,
            0
        );
        streamer.shutdown().unwrap();
    }

    #[test]
    fn sync_edit_preempting_in_flight_fault_chunk_wakes_waiting_neighbors_and_converges() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_sync_preempt_fault_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let good_coord = ChunkCoord::new(0, 0, 0);
        let bad_coord = ChunkCoord::new(1, 0, 0);
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(bad_coord, Arc::new(generator.generate_chunk(bad_coord)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(
            &dir.0,
            bad_coord,
            b"VDCK_SYNC_PREEMPT_FAULT",
        );

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer = WorldStreamer::with_storage(generator, m1_config(1, 0), storage);
        streamer.update_focus(good_coord, 1);
        streamer.clear_pending_gen();
        streamer.in_flight_gen.clear();
        for c in streamer.l0_mesh_closures.clone() {
            streamer.cancel_l0_mesh(c);
        }

        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let nb = ChunkCoord::new(dx, dy, dz);
                    if nb == bad_coord {
                        continue;
                    }
                    streamer.insert_chunk(nb, Arc::new(generator.generate_chunk(nb)));
                }
            }
        }
        // 模拟 bad_coord 正在后台加载、邻块 good_coord 因等待它而停留在 needs_mesh。
        streamer.in_flight_gen.insert(bad_coord, 999);
        streamer.schedule_l0_mesh(good_coord, false);
        assert!(streamer.needs_mesh.contains(&good_coord));
        assert!(!streamer.ready_mesh.contains(&good_coord));

        // 同步编辑抢占坏块：ensure_l0_chunk 必须通知等待邻块立刻重算就绪并进入 ready_mesh。
        let bad_origin = bad_coord.origin_voxel().unwrap();
        let outcome = streamer.edit_block(
            [bad_origin[0] + 2, bad_origin[1] + 8, bad_origin[2] + 2],
            brick,
        );
        assert_eq!(outcome.modified_voxels, 0);
        assert!(streamer.is_chunk_faulted(bad_coord));
        assert!(!streamer.in_flight_gen.contains_key(&bad_coord));
        assert!(!streamer.needs_mesh.contains(&good_coord));
        assert!(streamer.ready_mesh.contains(&good_coord));

        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.needs_mesh.is_empty());
        assert!(streamer.is_delivered(LodCoord::l0(good_coord)));
        streamer.shutdown().unwrap();
    }

    #[test]
    fn local_collision_readiness_ignores_distant_backlog_and_blocks_on_local_remesh_or_fault() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        let view = LodViewParams {
            camera_pos: [8.0, 12.0, 8.0],
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let local_min = [7.0, 1.0, 7.0];
        let local_max = [9.0, 4.0, 9.0];
        assert!(streamer.is_aabb_collision_ready(local_min, local_max));

        // 1. 远处积压大量在途与待流式任务时，局部碰撞就绪判定必须立即放行（零全局阻塞）。
        for i in 10..260_i64 {
            let far = ChunkCoord::new(i, 0, i);
            streamer
                .pending_gen
                .push((false, 1_000_000 + i128::from(i), far));
            streamer.pending_gen_set.insert(far);
            streamer.in_flight_gen.insert(far, 10_000 + i as u64);
            streamer
                .pending_lod
                .push((1_000_000, LodCoord::new(2, ChunkCoord::new(i, 0, 0))));
        }
        assert!(!streamer.is_idle());
        assert!(
            streamer.is_aabb_collision_ready(local_min, local_max),
            "远处存在大量流式积压时，局部碰撞就绪不得被阻塞"
        );

        // 2. 局部块进入构网/重算中时必须暂缓，完成后立即恢复就绪。
        let local_coord = ChunkCoord::new(0, 0, 0);
        let local_rev = streamer.surface_input_rev(local_coord);
        streamer.in_flight_mesh.insert(
            local_coord,
            InFlightL0Mesh {
                ticket: 99_999,
                input_rev: local_rev,
                fault_degraded: false,
                physics_producer: false,
            },
        );
        assert!(
            !streamer.is_aabb_collision_ready(local_min, local_max),
            "局部块在途重构网期间必须暂缓"
        );
        streamer.in_flight_mesh.remove(&local_coord);
        assert!(streamer.is_aabb_collision_ready(local_min, local_max));

        // 3. 局部块发生故障时，绝不能当作安全空空气通行。
        streamer
            .faulted_chunks
            .insert(local_coord, "injected read fault".to_owned());
        assert!(
            !streamer.is_aabb_collision_ready(local_min, local_max),
            "局部故障块不得被误判为可安全通行的碰撞空气"
        );
    }

    #[test]
    fn open_air_above_terrain_band_is_ready_once_covering_sky_node_is_delivered() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        let view = LodViewParams {
            camera_pos: [8.0, 300.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(
            streamer.is_aabb_collision_ready([7.4, 297.0, 7.4], [8.6, 301.8, 8.6]),
            "高空纯空气区域在对应粗节点交付且无脏块/故障后应判定就绪，允许正常下落"
        );
    }

    #[test]
    fn high_plateau_above_default_terrain_band_never_false_positives_as_open_sky() {
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 600,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        assert!(
            !generator.is_chunk_uniform_sky(ChunkCoord::new(0, 18, 0)),
            "base_height=600 (300m) 实心高地不得被生成器误判为纯空天"
        );
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        // 1. 相机位于高空 y=600m 俯瞰 300m 高地：高地仍处于粗节点覆盖下，绝不得误判为空域放行穿地。
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 600.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !streamer.is_aabb_collision_ready([7.4, 298.0, 7.4], [8.6, 301.8, 8.6]),
            "base_height=600 (300m) 实心高地处于粗节点时绝不得误判为空域放行穿地"
        );

        // 2. 移除 O1 硬编码海拔带后，相机落到 300m 高地表面时必须正常细化为 L0 并构建真实碰撞几何，
        //    而远处仍由粗节点覆盖的高地区域依旧严格返回未就绪（不误判为空域）。
        ev.clear();
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 300.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        });
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.collider().contains(ChunkCoord::new(0, 18, 0)),
            "300m 高地表面应正常细化为 L0 并生成真实碰撞体"
        );
        assert!(
            !streamer.is_aabb_collision_ready([399.4, 298.0, 7.4], [400.6, 301.8, 8.6]),
            "远处粗节点覆盖的 300m 高地仍绝不得误判为空域放行穿地"
        );
    }

    #[test]
    fn streamer_o1_sky_island_at_4000m_and_deep_mine_at_minus_1000m() {
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());

        // 1. 浮空岛 y = +4,000m (cy = 250): 垂直根栈不得向 0m 地表膨胀，且可直接就地建造并生成碰撞体。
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
        let (sky_ry_min, sky_ry_max) = streamer.lod_tree.root_y_span().unwrap();
        assert!(
            sky_ry_max - sky_ry_min < 2,
            "+4000m 浮空岛垂直根栈应仅 1-2 层，实得 {sky_ry_min}..={sky_ry_max}"
        );
        let sky_chunk = ChunkCoord::new(0, 250, 0);
        let sky_origin = sky_chunk.origin_voxel().unwrap();
        let sky_edit = streamer.edit_block(
            [sky_origin[0] + 4, sky_origin[1] + 4, sky_origin[2] + 4],
            brick,
        );
        assert_eq!(sky_edit.modified_voxels, 1);
        assert!(streamer.collider().contains(sky_chunk));

        // 2. 深地矿洞 y = -1,000m (cy = -63): 同样可直接就地建造/挖掘并保持紧凑垂直根栈。
        let deep_view = LodViewParams {
            camera_pos: [8.0, -1_000.0, 8.0],
            root_radius: 2,
            ..sky_view
        };
        ev.clear();
        streamer.update_view(deep_view);
        streamer.wait_until_idle(&mut ev);
        let (deep_ry_min, deep_ry_max) = streamer.lod_tree.root_y_span().unwrap();
        assert!(
            deep_ry_max - deep_ry_min < 2,
            "-1000m 深地垂直根栈应仅 1-2 层，实得 {deep_ry_min}..={deep_ry_max}"
        );
        let deep_chunk = ChunkCoord::new(0, -63, 0);
        let deep_origin = deep_chunk.origin_voxel().unwrap();
        let deep_edit = streamer.edit_block(
            [deep_origin[0] + 4, deep_origin[1] + 4, deep_origin[2] + 4],
            brick,
        );
        assert_eq!(deep_edit.modified_voxels, 1);
        assert!(streamer.collider().contains(deep_chunk));
    }

    #[test]
    fn sync_edit_clears_in_flight_mesh_without_permanent_stall() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 2,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let coord = ChunkCoord::new(0, 0, 0);
        let stale_rev = streamer.surface_input_rev(coord);
        streamer.in_flight_mesh.insert(
            coord,
            InFlightL0Mesh {
                ticket: 77_777,
                input_rev: stale_rev,
                fault_degraded: false,
                physics_producer: false,
            },
        );
        assert!(!streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));

        let origin = coord.origin_voxel().unwrap();
        let out = streamer.edit_block([origin[0] + 8, origin[1] + 8, origin[2] + 8], BlockId(1));
        assert!(out.modified_voxels > 0);
        assert!(
            !streamer.in_flight_mesh.contains_key(&coord),
            "同步编辑必须取消旧在途构网任务"
        );
        assert!(
            streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
            "同步编辑完成后局部碰撞必须立刻恢复就绪"
        );

        // 模拟失效票据的旧后台构网包延迟返回：不得重新阻塞就绪状态。
        let _ = streamer.handle_done(
            WorkerDone::Mesh {
                coord,
                ticket: 77_777,
                input_rev: stale_rev,
                fault_degraded: false,
                geometry: None,
            },
            &mut ev,
        );
        assert!(streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));
    }

    #[test]
    fn staged_l0_refinement_shares_collider_immediately_without_premature_render_swap() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 64,
                max_in_flight_mesh: 64,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        // 1. 先停在远景让粗祖先 L4(0, 0, 0) [0..256m] 交付（d=1144m => SSE≈6.07 < 7.0 保持 L4）。
        streamer.update_view(LodViewParams {
            camera_pos: [1400.0, 16.0, 8.0],
            camera_forward: [-1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 8,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let l4_anc = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
        assert!(streamer.is_delivered(l4_anc));

        // 2. 切回 [8, 16, 8] 触发 L4 -> L0 细化，但限制只推进近处少数块且让远处兄弟块仍未生成。
        streamer.set_in_flight_limits(16, 16);
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 6,
        });

        let local_coord = ChunkCoord::new(0, 0, 0);
        let local_l0 = LodCoord::l0(local_coord);
        let mut staged_events = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !streamer.staged_meshes.contains_key(&local_l0) && !streamer.is_delivered(local_l0) {
            assert!(Instant::now() < deadline, "近处 L0 未能完成构网");
            streamer.poll(&mut staged_events);
            std::thread::sleep(Duration::from_millis(1));
        }

        // 若祖先仍在等待远处子孙未释放，局部 L0 应停留在 staged_meshes 而非 delivered[0]，
        // 但碰撞器与局部碰撞就绪判定必须已经生效。
        assert!(
            !streamer.pending_gen.is_empty() || !streamer.in_flight_gen.is_empty(),
            "测试场景需保持远处子孙未全部就绪以观察暂存态"
        );
        assert!(streamer.staged_meshes.contains_key(&local_l0));
        assert!(streamer.is_delivered(l4_anc));
        assert!(!streamer.is_delivered(local_l0));
        assert!(
            !staged_events
                .iter()
                .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == local_l0)),
            "渲染层不得在祖先释放前提前派发 L0 MeshReady 造成父子重叠"
        );
        assert!(
            streamer.collider().contains(local_coord),
            "暂存态 L0 必须立即共享 Arc<SurfaceGeometry> 给碰撞器"
        );
        assert!(
            streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
            "脚下 L0 已构网暂存时局部碰撞必须立即就绪"
        );

        // 3. 若暂存态 L0 在祖先释放前被移出期望集卸载，必须同步清理对应碰撞体。
        streamer.update_view(LodViewParams {
            camera_pos: [1400.0, 16.0, 8.0],
            camera_forward: [-1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 8,
        });
        assert!(!streamer.staged_meshes.contains_key(&local_l0));
        assert!(!streamer.collider().contains(local_coord));
    }

    #[test]
    fn high_speed_fall_slope_slide_intercepts_faulted_neighbor_via_sweep_aabb() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        streamer.update_view(LodViewParams {
            camera_pos: [15.2, 6.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 2,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 将邻块 (1, 0, 0) 标记为故障块前，(0, 0, 0) 完整健康就绪；
        // 邻块故障后 (0, 0, 0) 因无法获取完整 27 邻域必须显式暴露为 Faulted，绝不伪装正常 Loading。
        assert!(streamer.is_chunk_collision_ready(ChunkCoord::new(0, 0, 0)));
        let fault_nb = ChunkCoord::new(1, 0, 0);
        streamer
            .faulted_chunks
            .insert(fault_nb, "fault neighbor".to_owned());
        assert_eq!(
            streamer.chunk_collision_readiness(ChunkCoord::new(0, 0, 0)),
            AabbCollisionReadiness::Faulted
        );

        // 角色位于 x=15.2m，以 45 m/s 纯垂直下落（dt=0.05），若命中法线 (0.8, 0.6, 0) 陡坡可切向滑入邻块 x>16.0m；
        // character_sweep_aabb 必须严格包络故障邻块并由 is_aabb_collision_ready 拦截移动。
        let state = crate::character::CharacterState {
            feet_pos: [15.2, 6.0, 8.0],
            velocity: [0.0, -45.0, 0.0],
            grounded: false,
            ground_normal: [0.0, 1.0, 0.0],
        };
        let (smin, smax) = crate::character::character_sweep_aabb(
            &state,
            crate::character::CharacterInput::default(),
            0.05,
        );
        assert!(smax[0] > 16.0);
        assert_eq!(
            streamer.aabb_collision_readiness(smin, smax),
            AabbCollisionReadiness::Faulted,
            "高速下落可能切向侧滑进入故障邻块时，局部碰撞就绪必须立即报告 Faulted"
        );
        assert!(
            !streamer.is_aabb_collision_ready(smin, smax),
            "高速下落可能切向侧滑进入故障邻块时，局部碰撞就绪必须拦截移动"
        );
    }

    #[test]
    fn aabb_collision_readiness_distinguishes_ready_loading_and_faulted_with_fault_precedence() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        let cross_min = [15.0, 4.0, 7.5];
        let cross_max = [17.0, 6.0, 8.5];
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Loading,
            "首次 update_view 前必须处于 Loading"
        );

        streamer.update_view(LodViewParams {
            camera_pos: [16.0, 8.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 2,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let left = ChunkCoord::new(0, 0, 0);
        let right = ChunkCoord::new(1, 0, 0);
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Ready
        );
        assert!(streamer.is_aabb_collision_ready(cross_min, cross_max));

        // 仅左块处于构网中：报告 Loading。
        let left_rev = streamer.surface_input_rev(left);
        streamer.in_flight_mesh.insert(
            left,
            InFlightL0Mesh {
                ticket: 11,
                input_rev: left_rev,
                fault_degraded: false,
                physics_producer: false,
            },
        );
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Loading
        );
        assert!(!streamer.is_aabb_collision_ready(cross_min, cross_max));

        // 左块仍在 Loading 且右块为 Faulted：故障优先级高于正常加载，绝不被提前的 Loading 掩盖。
        streamer
            .faulted_chunks
            .insert(right, "corrupt right chunk".to_owned());
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Faulted
        );
        assert!(!streamer.is_aabb_collision_ready(cross_min, cross_max));

        // 反转顺序（左块 Faulted、右块 Loading）：同样返回 Faulted。
        streamer.faulted_chunks.remove(&right);
        streamer.in_flight_mesh.remove(&left);
        let right_rev = streamer.surface_input_rev(right);
        streamer.in_flight_mesh.insert(
            right,
            InFlightL0Mesh {
                ticket: 12,
                input_rev: right_rev,
                fault_degraded: false,
                physics_producer: false,
            },
        );
        streamer
            .faulted_chunks
            .insert(left, "corrupt left chunk".to_owned());
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Faulted
        );
    }

    #[test]
    fn aabb_collision_readiness_reports_storage_fault_before_view_and_over_loading() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_aabb_fault_readiness_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let bad_coord = ChunkCoord::new(1, 0, 0);
        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            let c = Arc::new(generator.generate_chunk(bad_coord));
            storage.mark_dirty(bad_coord, c);
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(
            &dir.0,
            bad_coord,
            b"VDCK_CORRUPT_AABB_PRE_VIEW",
        );

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        assert!(
            storage.load_chunk(bad_coord).is_err(),
            "损坏区块记录读取必须失败并登记为存储故障块"
        );
        assert!(storage.is_chunk_faulted(bad_coord));

        let mut streamer =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), storage);
        assert!(streamer.view.is_none());

        // 非有限坐标维持 Loading，不越界扫描。
        assert_eq!(
            streamer.aabb_collision_readiness([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]),
            AabbCollisionReadiness::Loading
        );
        assert_eq!(
            streamer.aabb_collision_readiness([0.0, 0.0, 0.0], [f32::INFINITY, 1.0, 1.0]),
            AabbCollisionReadiness::Loading
        );

        // view.is_none() 时，仅覆盖健康块的有限包围盒返回 Loading；覆盖已故障块的包围盒必须与单块查询一致返回 Faulted。
        // 选择与 bad_coord=(1,0,0) 无邻接的 (-1,0,0) 作为完整健康对比区；(0,0,0) 因邻接故障块而邻域不完整。
        let clean_min = [-12.0, 4.0, 7.5];
        let clean_max = [-10.0, 6.0, 8.5];
        let adjacent_min = [4.0, 4.0, 7.5];
        let adjacent_max = [6.0, 6.0, 8.5];
        let cross_min = [15.0, 4.0, 7.5];
        let cross_max = [17.0, 6.0, 8.5];
        assert_eq!(
            streamer.aabb_collision_readiness(clean_min, clean_max),
            AabbCollisionReadiness::Loading
        );
        assert_eq!(
            streamer.chunk_collision_readiness(bad_coord),
            AabbCollisionReadiness::Faulted
        );
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Faulted,
            "view.is_none() 不得掩盖存储层已标记的故障块"
        );

        // 建立视锥但尚未就绪（左块处于正常 Loading）：跨界包围盒仍以 Faulted 优先。
        streamer.set_in_flight_limits(1, 0);
        streamer.update_view(LodViewParams {
            camera_pos: [-8.0, 8.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 3,
        });
        assert_eq!(
            streamer.aabb_collision_readiness(clean_min, clean_max),
            AabbCollisionReadiness::Loading
        );
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Faulted
        );

        // 待流式器稳定后：邻域完整的健康区 (-1,0,0) Ready，紧邻故障块的 (0,0,0) 因邻域不完整不得报 Ready，
        // 涉及故障块的跨界包围盒仍恒定 Faulted。
        streamer.set_in_flight_limits(64, 64);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            streamer.aabb_collision_readiness(clean_min, clean_max),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(
            streamer.aabb_collision_readiness(adjacent_min, adjacent_max),
            AabbCollisionReadiness::Faulted,
            "紧邻故障块的区块因依赖故障邻居不可获取完整 27 邻域，必须显式暴露 Faulted 而非伪装正常 Loading"
        );
        assert_eq!(
            streamer.aabb_collision_readiness(cross_min, cross_max),
            AabbCollisionReadiness::Faulted
        );

        // 显式释放流式器与存储句柄后再清理临时目录。
        drop(streamer);
    }

    #[test]
    fn mc_transvoxel_works_seamlessly_with_world_collider() {
        use mesher::{TransitionSpec, extract_mc_transvoxel_into};
        use std::num::NonZeroU16;
        use voxel::{BlockId, NaturalId, NaturalSample, VoxelSample};

        let make_chunk = |cx: i32| {
            ChunkData::from_fn(|idx| {
                let [lx, ly, lz] = idx.coords().map(i32::from);
                let wx = cx * 32 + lx;
                let h = 14.0 + 0.12 * wx as f32;
                let dist = (ly as f32 + 0.5) - h;
                let d = NaturalSample::encode_distance(f64::from(dist));
                let natural = NaturalSample::from_density(d, NonZeroU16::new(1).unwrap());
                let block = if cx == 0
                    && (10..14).contains(&lx)
                    && (12..18).contains(&ly)
                    && (12..16).contains(&lz)
                {
                    BlockId(2)
                } else {
                    BlockId(0)
                };
                VoxelSample {
                    natural,
                    block,
                    ..VoxelSample::AIR
                }
            })
        };
        let rock = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(NaturalId(1)),
            ..VoxelSample::AIR
        });
        let air = ChunkData::uniform(VoxelSample::AIR);
        let c_neg = make_chunk(-1);
        let c0 = make_chunk(0);
        let c1 = make_chunk(1);
        let c2 = make_chunk(2);

        fn build_nb<'a>(
            center: &'a ChunkData,
            left: &'a ChunkData,
            right: &'a ChunkData,
            rock: &'a ChunkData,
            air: &'a ChunkData,
        ) -> ChunkNeighborhood<'a> {
            let mut nb = ChunkNeighborhood::new(center);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    nb.set_neighbor(dx, -1, dz, rock);
                    nb.set_neighbor(dx, 1, dz, air);
                    let src = match dx {
                        -1 => left,
                        0 => center,
                        _ => right,
                    };
                    if dx != 0 || dz != 0 {
                        nb.set_neighbor(dx, 0, dz, src);
                    }
                }
            }
            nb
        }

        let mut scratch = SurfaceScratch::default();
        let mut collider = WorldCollider::new();
        for (cx, nb) in [
            (0, build_nb(&c0, &c_neg, &c1, &rock, &air)),
            (1, build_nb(&c1, &c0, &c2, &rock, &air)),
        ] {
            let mut g = SurfaceGeometry::default();
            extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
            collider.upsert(ChunkCoord::new(cx, 0, 0), Arc::new(g));
        }

        // 1. 射线命中自然斜坡接缝附近 (x=16.0m, z=8.0m) 且命中硬方块 (11,17,13 -> x=5.75m, z=6.75m)。
        let nat_hit = collider
            .raycast([16.0, 14.0, 8.0], [0.0, -1.0, 0.0], 10.0)
            .expect("接缝处射线必须命中自然地形");
        assert!(!nat_hit.is_block);
        assert!(nat_hit.normal[1] > 0.8);

        let blk_hit = collider
            .raycast([5.75, 14.0, 6.75], [0.0, -1.0, 0.0], 10.0)
            .expect("射线必须命中接触硬方块顶面");
        assert!(blk_hit.is_block);

        // 2. 胶囊贴近接缝 (x=16.0m) 水平横穿应顺畅通过（无接缝卡阻），向下扫掠应可靠阻挡。
        let horiz =
            collider.sweep_capsule([15.0, 10.5, 4.0], [15.0, 11.5, 4.0], 0.35, [2.0, 0.0, 0.0]);
        assert!(horiz.is_none(), "跨越块接缝水平移动不应产生接缝卡阻");
        let down =
            collider.sweep_capsule([16.0, 10.5, 4.0], [16.0, 11.5, 4.0], 0.35, [0.0, -3.0, 0.0]);
        assert!(down.is_some(), "接缝处向下扫掠必须命中支撑面");
        let (push, _) = collider.resolve_capsule_overlaps([16.0, 8.8, 4.0], [16.0, 9.8, 4.0], 0.35);
        assert!(push[1] > 0.0, "接缝处胶囊嵌入应沿法向推出");
    }

    #[test]
    fn character_walks_smoothly_across_1_2_lod_seam_without_snag_or_drop() {
        use crate::character::{CharacterInput, CharacterState, step_character};
        use mesher::{
            FIELD_EDGE, FIELD_EDGE2, HALO, TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS,
            TransitionFace, TransitionSpec, extract_mc_transvoxel_into, transition_slab_index,
        };
        use std::collections::BTreeMap;
        use std::num::NonZeroU16;
        use voxel::{NaturalId, NaturalSample, VoxelSample};

        // 构造跨越 x = 0.25m（1:2 粗细接缝）的 30° 倾斜自然地形：
        // x < 0.25m 为 L1 粗块 [-64, 0, 0]（PosX 激活 Transvoxel 过渡），x >= 0.25m 为 L0 细块 [0, 0, 0]。
        let slope_sdf = |wx: f32, wy: f32| -> (f32, NaturalId) {
            let h = 16.0 + 0.5 * wx;
            ((wy - h) * 0.894, NaturalId(1))
        };

        let mut scratch = SurfaceScratch::default();
        {
            let (d, m) = scratch.halo_buffers_mut();
            for fz in 0..FIELD_EDGE {
                for fy in 0..FIELD_EDGE {
                    let wy = ((fy as i32 - HALO as i32) * 2) as f32 + 0.5;
                    let row = FIELD_EDGE * fy + FIELD_EDGE2 * fz;
                    for fx in 0..FIELD_EDGE {
                        let wx = (-64 + (fx as i32 - HALO as i32) * 2) as f32 + 0.5;
                        let (dist, mat) = slope_sdf(wx, wy);
                        let enc = NaturalSample::encode_distance(f64::from(dist / 2.0));
                        let s = NaturalSample::from_density(
                            enc,
                            NonZeroU16::new(mat.0.max(1)).unwrap(),
                        );
                        d[row + fx] = s.density();
                        m[row + fx] = s.material();
                    }
                }
            }
            let (sd, sm) = scratch.transition_slab_mut(TransitionFace::PosX);
            for w in 0..TRANSITION_SLAB_W_LAYERS {
                let wx = -(w as i32 - 1) as f32 + 0.5;
                for v in 0..TRANSITION_SLAB_UV_EDGE {
                    let wy = (v as i32 - 2) as f32 + 0.5;
                    for u in 0..TRANSITION_SLAB_UV_EDGE {
                        let (dist, mat) = slope_sdf(wx, wy);
                        let enc = NaturalSample::encode_distance(f64::from(dist));
                        let s = NaturalSample::from_density(
                            enc,
                            NonZeroU16::new(mat.0.max(1)).unwrap(),
                        );
                        let idx = transition_slab_index(u, v, w);
                        sd[idx] = s.density();
                        sm[idx] = s.material();
                    }
                }
            }
        }
        let mut l1_geom = SurfaceGeometry::default();
        scratch.extract_mc_transvoxel_decoded(
            1,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut l1_geom,
        );
        let l1_right_half = SurfaceGeometry {
            vertices: l1_geom
                .vertices
                .iter()
                .map(|v| {
                    let mut nv = *v;
                    nv.position = [
                        v.position[0] * 2.0 - 32.0,
                        v.position[1] * 2.0,
                        v.position[2] * 2.0,
                    ];
                    nv
                })
                .collect(),
            indices: l1_geom.indices,
            ..Default::default()
        };

        let make_l0 = |origin: [i32; 3]| {
            ChunkData::from_fn(|idx| {
                let [lx, ly, lz] = idx.coords().map(i32::from);
                let (dist, mat) =
                    slope_sdf((origin[0] + lx) as f32 + 0.5, (origin[1] + ly) as f32 + 0.5);
                let enc = NaturalSample::encode_distance(f64::from(dist));
                let _ = lz;
                VoxelSample {
                    natural: NaturalSample::from_density(
                        enc,
                        NonZeroU16::new(mat.0.max(1)).unwrap(),
                    ),
                    ..VoxelSample::AIR
                }
            })
        };
        let mut grid_l0: BTreeMap<[i32; 3], ChunkData> = BTreeMap::new();
        for cz in -1..=1 {
            for cy in -1..=1 {
                for cx in -1..=1 {
                    grid_l0.insert([cx, cy, cz], make_l0([cx * 32, cy * 32, cz * 32]));
                }
            }
        }
        let center_l0 = &grid_l0[&[0, 0, 0]];
        let mut nb_l0 = ChunkNeighborhood::new(center_l0);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx != 0 || dy != 0 || dz != 0 {
                        nb_l0.set_neighbor(
                            dx,
                            dy,
                            dz,
                            &grid_l0[&[i32::from(dx), i32::from(dy), i32::from(dz)]],
                        );
                    }
                }
            }
        }
        let mut l0_geom = SurfaceGeometry::default();
        extract_mc_transvoxel_into(&nb_l0, &mut scratch, 0, TransitionSpec::NONE, &mut l0_geom);

        let mut collider = WorldCollider::new();
        collider.upsert(ChunkCoord::new(-1, 0, 0), Arc::new(l1_right_half));
        collider.upsert(ChunkCoord::new(0, 0, 0), Arc::new(l0_geom));

        let mut state = CharacterState::new([-3.0, 7.0, 8.0]);
        let input_idle = CharacterInput::default();
        for _ in 0..45 {
            step_character(&mut state, input_idle, 1.0 / 60.0, &collider);
        }
        assert!(
            state.grounded,
            "角色在 L1 粗坡面必须稳定接地: feet={:?}, vel={:?}",
            state.feet_pos, state.velocity
        );

        let walk_fwd = CharacterInput {
            move_xz: [1.0, 0.0],
            sprint: false,
            jump: false,
        };
        for _ in 0..90 {
            let prev_x = state.feet_pos[0];
            step_character(&mut state, walk_fwd, 1.0 / 60.0, &collider);
            assert!(
                state.feet_pos[0] > prev_x + 0.02,
                "跨 1:2 LOD 接缝行走时不得卡住: prev={prev_x}, cur={}",
                state.feet_pos[0]
            );
            assert!(state.grounded, "跨 1:2 LOD 接缝行走过程中必须始终保持贴地");
            assert!(state.feet_pos[1] > 6.5, "不得从接缝漏掉");
        }
        assert!(
            state.feet_pos[0] > 3.0,
            "角色应顺利穿过 x=0.25m 接缝进入 L0 区域，实际 x={}",
            state.feet_pos[0]
        );
    }

    #[test]
    fn dynamic_transition_face_mask_remeshes_boundary_coarse_chunks_and_isolates_cache() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        let make_view = |cam_x: f32| LodViewParams {
            camera_pos: [cam_x, 8.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 2,
            quality: LodQuality::Medium,
            root_radius: 2,
        };

        streamer.update_view(make_view(8.0));
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 找出留在 Cut 中且在镜头移动后会发生 TransitionSpec 变化的粗地表块（L1, y=0）
        let initial_specs = streamer.delivered_lod_specs.clone();
        let mut target_lod = None;
        for step_x in [24.0_f32, 40.0, 56.0, 72.0] {
            streamer.update_view(make_view(step_x));
            let mut step_ev = Vec::new();
            streamer.wait_until_idle(&mut step_ev);
            for (&lod, &old_spec) in &initial_specs {
                if lod.level == 1
                    && lod.coord.y == 0
                    && streamer.is_desired(lod)
                    && let Some(&new_spec) = streamer.delivered_lod_specs.get(&lod)
                    && new_spec != old_spec
                {
                    let updated = step_ev.iter().any(|e| match e {
                        WorldEvent::MeshReady { coord, .. } => *coord == lod,
                        WorldEvent::MeshSwap(batch) => {
                            batch.install.iter().any(|(coord, _)| *coord == lod)
                        }
                        _ => false,
                    });
                    if updated {
                        target_lod = Some((lod, old_spec, new_spec));
                        break;
                    }
                }
            }
            if target_lod.is_some() {
                break;
            }
        }

        let (lod, old_spec, new_spec) =
            target_lod.expect("移动视角必须触发至少一个粗边界块的 TransitionSpec 动态重构");
        assert_ne!(old_spec, new_spec);

        // 验证 MeshLruCache 按 TransitionSpec 隔离：即使新掩码已写入缓存，查询其他掩码不得误命中。
        let cached_new = streamer.mesh_cache.get(lod, new_spec);
        assert!(cached_new.is_some(), "新 TransitionSpec 粗网格应已入缓存");
        let diff_spec = TransitionSpec::uniform(old_spec.faces ^ 0b0011_1111);
        assert!(
            streamer.mesh_cache.get(lod, diff_spec).is_none(),
            "不同 TransitionSpec 不得命中错误掩码的缓存粗网格"
        );
    }

    #[test]
    fn atomic_swap_fence_prevents_refinement_and_coarsening_seams_in_both_arrival_orders() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let make_view = |cam_x: f32| LodViewParams {
            camera_pos: [cam_x, 8.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 2,
            quality: LodQuality::Medium,
            root_radius: 2,
        };

        // 先探测一对相变步（step_a -> step_b）中存在：
        // - `anc` (`L1`, step_a 整块 -> step_b 细化为 L0 子块)
        // - 邻接粗块 `nb` (`L1`, 全程留在 Cut 内，faces 从 `old_nb_spec` 变为 `new_nb_spec`)
        let mut probe = WorldStreamer::new(generator, StreamerConfig::default());
        probe.update_view(make_view(8.0));
        let mut ev = Vec::new();
        probe.wait_until_idle(&mut ev);

        let mut scenario = None;
        let mut prev_pos = 8.0_f32;
        for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
            let prev_cut = probe.lod_tree.desired().clone();
            let prev_specs = probe.delivered_lod_specs.clone();
            probe.update_view(make_view(next_pos));
            ev.clear();
            probe.wait_until_idle(&mut ev);
            'find_pair: for &anc in &prev_cut {
                if anc.level != 1 || prev_cut.contains(&anc) && probe.is_desired(anc) {
                    continue;
                }
                for (face, dir) in TRANSITION_FACE_DIRS {
                    let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                        continue;
                    };
                    let nb = LodCoord::new(1, nb_c);
                    let opp = opposite_face(face);
                    if prev_cut.contains(&nb)
                        && probe.is_desired(nb)
                        && let Some(&old_s) = prev_specs.get(&nb)
                        && let Some(&new_s) = probe.delivered_lod_specs.get(&nb)
                        && (old_s.faces & opp.bit()) == 0
                        && (new_s.faces & opp.bit()) != 0
                        && anc.children().into_iter().all(|c| probe.is_desired(c))
                    {
                        scenario = Some((prev_pos, next_pos, anc, nb, old_s, new_s));
                        break 'find_pair;
                    }
                }
            }
            if scenario.is_some() {
                break;
            }
            prev_pos = next_pos;
        }
        let (pose_coarse, pose_fine, anc, nb, old_nb_spec, new_nb_spec) =
            scenario.expect("必须能找到 L1->L0 细化且邻接 L1 粗块掩码 0->face 的确定性场景");
        assert_ne!(old_nb_spec, new_nb_spec);

        // 先采集 pose_fine 下 anc 的 8 个 L0 子块完整几何（用于预热目标 LRU 缓存），
        // 再切回 pose_coarse 获取 anc 在 pose_coarse 的精确 TransitionSpec 与网格。
        let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = anc
            .children()
            .into_iter()
            .map(|c| {
                let geom = Arc::clone(
                    probe
                        .shared_l0_geometry(c.coord)
                        .expect("G->D 闭包下 probe L0 子块必具备完整有效共享几何"),
                );
                (c, geom)
            })
            .collect();

        probe.update_view(make_view(pose_coarse));
        ev.clear();
        probe.wait_until_idle(&mut ev);
        let anc_spec = probe.lod_tree.transition_spec(anc);

        let nb_new_geom = probe
            .mesh_cache
            .get(nb, new_nb_spec)
            .expect("probe nb new_spec 必在缓存");
        let nb_old_geom = probe
            .mesh_cache
            .get(nb, old_nb_spec)
            .expect("probe nb old_spec 必在缓存");
        let anc_geom = probe
            .mesh_cache
            .get(anc, anc_spec)
            .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));

        let verify_step_atomic = |mut streamer: WorldStreamer,
                                  next_pose: f32,
                                  is_refine: bool,
                                  cache_nb_new: bool,
                                  cache_side_other: bool| {
            let mut live: HashSet<LodCoord> = streamer
                .delivered
                .iter()
                .enumerate()
                .flat_map(|(lvl, set)| set.iter().map(move |&c| LodCoord::new(lvl as u8, c)))
                .collect();
            streamer.mesh_cache.clear();
            if cache_nb_new {
                let target_spec = if is_refine { new_nb_spec } else { old_nb_spec };
                let target_geom = if is_refine {
                    Arc::clone(&nb_new_geom)
                } else {
                    Arc::clone(&nb_old_geom)
                };
                streamer.mesh_cache.insert(nb, target_spec, target_geom);
            }
            if cache_side_other {
                if is_refine {
                    for (c, g) in &anc_l0_geoms {
                        let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
                        streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
                    }
                } else {
                    streamer
                        .mesh_cache
                        .insert(anc, anc_spec, Arc::clone(&anc_geom));
                }
            }

            streamer.update_view(make_view(next_pose));
            // 刚执行 update_view（且已缓存一侧）时，若另一侧尚未完成，pending_events 不得提前泄漏单边切换。
            if !(cache_nb_new && cache_side_other) {
                assert!(
                    streamer.staged_meshes.contains_key(&nb)
                        || anc
                            .children()
                            .into_iter()
                            .any(|c| streamer.staged_meshes.contains_key(&c))
                        || streamer.staged_meshes.contains_key(&anc),
                    "先到达的一侧必须留在 staged_meshes 等待栅栏"
                );
                let expected_nb_spec = if is_refine { old_nb_spec } else { new_nb_spec };
                assert_eq!(
                    streamer.delivered_lod_specs.get(&nb),
                    Some(&expected_nb_spec),
                    "另一侧未就绪前 nb 不得提前切至新 TransitionSpec"
                );
            }

            let mut poll_ev = Vec::new();
            let mut saw_transition_frame = false;
            loop {
                poll_ev.clear();
                streamer.poll(&mut poll_ev);
                let mut emitted_nb = false;
                let mut emitted_anc_swap = false;
                for event in &poll_ev {
                    match event {
                        WorldEvent::MeshReady { coord, .. } => {
                            live.insert(*coord);
                            if *coord == nb {
                                emitted_nb = true;
                            } else if !is_refine && *coord == anc {
                                emitted_anc_swap = true;
                            }
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            live.remove(coord);
                            if is_refine && *coord == anc {
                                emitted_anc_swap = true;
                            }
                        }
                        WorldEvent::MeshSwap(batch) => {
                            let mut batch_has_nb = false;
                            let mut batch_has_anc = false;
                            for (coord, _) in &batch.install {
                                live.insert(*coord);
                                if *coord == nb {
                                    batch_has_nb = true;
                                } else if !is_refine && *coord == anc {
                                    batch_has_anc = true;
                                }
                            }
                            for coord in &batch.unload {
                                live.remove(coord);
                                if is_refine && *coord == anc {
                                    batch_has_anc = true;
                                }
                            }
                            assert_eq!(
                                batch_has_nb, batch_has_anc,
                                "anc 与邻接粗块 nb 必须封装在同一 MeshSwapBatch 内原子交接 (is_refine={is_refine})"
                            );
                            emitted_nb |= batch_has_nb;
                            emitted_anc_swap |= batch_has_anc;
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
                assert_eq!(
                    emitted_nb, emitted_anc_swap,
                    "anc 与邻接粗块 nb 必须在同一 poll 批次中原子同步发布 (is_refine={is_refine})"
                );
                if emitted_nb {
                    saw_transition_frame = true;
                }
                let anc_live = live.contains(&anc);
                let l0s_live = anc
                    .children()
                    .into_iter()
                    .filter(|c| live.contains(c))
                    .count();
                assert!(
                    (anc_live && l0s_live == 0) || (!anc_live && l0s_live == 8),
                    "任意 poll 帧内不得出现父子双层重叠或部分细化/粗化: anc_live={anc_live}, l0s_live={l0s_live}"
                );
                let expected_nb_spec = match (is_refine, anc_live) {
                    (true, true) | (false, true) => old_nb_spec,
                    (true, false) | (false, false) => new_nb_spec,
                };
                assert_eq!(
                    streamer.delivered_lod_specs.get(&nb),
                    Some(&expected_nb_spec),
                    "每帧 poll 后 nb 的已交付 TransitionSpec 必须与 anc 实时拓扑严格一致"
                );
                if streamer.is_idle() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(saw_transition_frame, "必须观测到一次原子协同切换帧");
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        };

        // 情形 1 & 2（细化 L1 -> L0）：nb 先就绪 vs L0 子块先就绪
        for (cache_nb, cache_l0) in [(true, false), (false, true)] {
            let mut s = WorldStreamer::new(generator, StreamerConfig::default());
            s.update_view(make_view(pose_coarse));
            let mut ev = Vec::new();
            s.wait_until_idle(&mut ev);
            verify_step_atomic(s, pose_fine, true, cache_nb, cache_l0);
        }

        // 情形 3 & 4（粗化 L0 -> L1）：nb 先就绪 vs parent(anc) 先就绪
        for (cache_nb, cache_parent) in [(true, false), (false, true)] {
            let mut s = WorldStreamer::new(generator, StreamerConfig::default());
            s.update_view(make_view(pose_fine));
            let mut ev = Vec::new();
            s.wait_until_idle(&mut ev);
            verify_step_atomic(s, pose_coarse, false, cache_nb, cache_parent);
        }
    }

    #[test]
    fn simultaneous_refinement_and_coarsening_wave_converges_without_deadlock_or_seam() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 12,
                max_in_flight_mesh: 12,
                unload_hysteresis: 0,
                max_lod: 2,
            },
        );
        let make_view = |cam_x: f32, cam_z: f32| LodViewParams {
            camera_pos: [cam_x, 8.0, cam_z],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 220.0,
            max_lod: 2,
            quality: LodQuality::Medium,
            root_radius: 3,
        };

        let mut live: HashSet<LodCoord> = HashSet::new();
        let mut frame_ev = Vec::new();
        let check_wave = |s: &mut WorldStreamer,
                          live: &mut HashSet<LodCoord>,
                          frame_ev: &mut Vec<WorldEvent>| {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                assert!(Instant::now() < deadline, "并发细化/粗化波不得死锁或超时");
                frame_ev.clear();
                s.poll(frame_ev);
                for event in frame_ev.iter() {
                    match event {
                        WorldEvent::MeshReady { coord, .. } => {
                            live.insert(*coord);
                        }
                        WorldEvent::MeshUnloaded(coord) => {
                            live.remove(coord);
                        }
                        WorldEvent::MeshSwap(batch) => {
                            for (coord, _) in &batch.install {
                                live.insert(*coord);
                            }
                            for coord in &batch.unload {
                                live.remove(coord);
                            }
                        }
                        WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                    }
                }
                // 每个 poll 帧：已交付集合无父子重叠，且任意已交付粗块与其当前期望边界一致时不出现过时单边掩码。
                for &node in live.iter() {
                    if node.level == 0 {
                        continue;
                    }
                    let mut anc = node;
                    while anc.level < 2 {
                        anc = anc.parent();
                        assert!(
                            !live.contains(&anc),
                            "帧内出现父子重叠: {node:?} vs {anc:?}"
                        );
                    }
                    if s.is_desired(node)
                        && let Some(&spec) = s.delivered_lod_specs.get(&node)
                    {
                        for (face, dir) in TRANSITION_FACE_DIRS {
                            let Some(nb_c) = node.coord.offset(dir[0], dir[1], dir[2]) else {
                                continue;
                            };
                            let nb_same = LodCoord::new(node.level, nb_c);
                            if (spec.faces & face.bit()) != 0 {
                                assert!(
                                    !live.contains(&nb_same),
                                    "帧内出现单边过渡接缝：{node:?} 已激活面 {face:?}，但同级粗邻块 {nb_same:?} 尚未细化卸载"
                                );
                            }
                        }
                    }
                }
                if s.is_idle() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(s.staged_meshes.is_empty());
            assert!(s.stale_delivered.is_empty());
        };

        streamer.update_view(make_view(8.0, 8.0));
        check_wave(&mut streamer, &mut live, &mut frame_ev);

        // 大步平移 + 折返，同时在前缘触发细化、中带触发 TransitionSpec 翻转、后缘触发粗化。
        for &(cx, cz) in &[(40.0_f32, 24.0), (88.0, 8.0), (24.0, -8.0), (8.0, 8.0)] {
            streamer.update_view(make_view(cx, cz));
            check_wave(&mut streamer, &mut live, &mut frame_ev);
        }
    }

    #[test]
    fn blocked_cluster_memoization_prevents_quadratic_flush_and_preserves_independent_releases() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 1,
                max_in_flight_mesh: 1,
                unload_hysteresis: 0,
                max_lod: 3,
            },
        );

        let coarse_view = LodViewParams {
            camera_pos: [8.0, 8.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 1.0,
            max_lod: 3,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        // 直接把粗视距 Cut 标为已交付，省去测试内昂贵的后台生成。
        let content = streamer.generator.content_bounds();
        let _ = streamer
            .lod_tree
            .update(coarse_view, content, |_, min_m, max_m| {
                streamer.generator.classify_region(min_m, max_m)
            });
        streamer.view = Some(coarse_view);
        let coarse_desired: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
        for lod in coarse_desired {
            streamer.insert_delivered(lod);
            if lod.level > 0 {
                let spec = streamer.lod_tree.transition_spec(lod);
                streamer.delivered_lod_specs.insert(lod, spec);
                streamer.delivered_non_empty_lod.insert(lod);
            }
        }

        // 切入细化视图，产生数百个新期望后代与待更新 TransitionSpec 邻块。
        let fine_view = LodViewParams {
            viewport_height_px: 720.0,
            quality: LodQuality::Medium,
            ..coarse_view
        };
        let diff = streamer
            .lod_tree
            .update(fine_view, content, |_, min_m, max_m| {
                streamer.generator.classify_region(min_m, max_m)
            });
        streamer.view = Some(fine_view);
        for lod in diff.removed {
            if streamer.is_delivered(lod) {
                streamer.stale_delivered.insert(lod);
            }
        }

        // 选一个 L0 新叶作为故意未就绪的末端阻塞块，其余所有新期望节点与待改面粗块全部就绪进入 staged_meshes。
        let all_desired: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
        let held_back = all_desired
            .iter()
            .copied()
            .find(|&lod| lod.level == 0 && !streamer.is_delivered(lod))
            .expect("细化视图必须包含待交付 L0 叶节点");

        for &lod in &all_desired {
            if lod == held_back {
                continue;
            }
            if !streamer.is_delivered(lod) || streamer.needs_delivered_spec_update(lod) {
                let empty = Arc::clone(&streamer.empty_geometry);
                if lod.level == 0 {
                    let stamp = streamer.authoritative_complete_stamp(lod.coord).unwrap();
                    streamer.cancel_l0_mesh(lod.coord);
                    streamer.in_flight_mesh.remove(&lod.coord);
                    streamer.install_complete_l0_slot(lod.coord, &empty, stamp, true, false);
                } else {
                    streamer
                        .staged_lod_specs
                        .insert(lod, streamer.lod_tree.transition_spec(lod));
                }
                streamer.staged_meshes.insert(lod, empty);
            }
        }
        let initial_staged = streamer.staged_meshes.len();
        assert!(
            initial_staged > 100,
            "回归场景应具备足够规模的待释放网格，实得 {initial_staged}"
        );

        let mut events = Vec::new();
        // 首次 flush：不依赖 held_back 的独立节点必须照常释放，依赖 held_back 的巨团必须保持原子拦截。
        streamer.flush_ready_transitions(&mut events);
        assert!(
            !streamer.staged_meshes.is_empty(),
            "held_back 未就绪时，依赖它的换挡簇不得提前释放"
        );
        assert!(
            streamer.staged_meshes.len() < initial_staged,
            "与 held_back 无关的独立就绪节点不得被失败记忆化误杀"
        );
        let blocked_remaining = streamer.staged_meshes.len();

        // 连续 20 帧未就绪轮询：单帧线性记忆化应无 O(N²) 退化，且未释放节点数保持不变。
        let t0 = Instant::now();
        for _ in 0..20 {
            events.clear();
            streamer.flush_ready_transitions(&mut events);
            assert!(events.is_empty());
            assert_eq!(streamer.staged_meshes.len(), blocked_remaining);
        }
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "20 次阻塞 flush 耗时过长 ({elapsed:?})，疑似退化回 O(N²)"
        );

        // 最后 1 块 held_back 就绪后，整个阻塞簇必须一次性原子清空。
        let empty = Arc::clone(&streamer.empty_geometry);
        if held_back.level == 0 {
            let stamp = streamer
                .authoritative_complete_stamp(held_back.coord)
                .unwrap();
            streamer.cancel_l0_mesh(held_back.coord);
            streamer.in_flight_mesh.remove(&held_back.coord);
            streamer.install_complete_l0_slot(held_back.coord, &empty, stamp, true, false);
        }
        streamer.staged_meshes.insert(held_back, empty);
        events.clear();
        streamer.flush_ready_transitions(&mut events);
        assert!(streamer.staged_meshes.is_empty());
        assert!(streamer.stale_delivered.is_empty());
        assert!(streamer.is_delivered(held_back));
    }

    #[test]
    fn dirty_chunk_at_4096m_keeps_halo_affected_l4_root_ry15_when_camera_rises_to_4196m() {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_in_flight_gen: 1,
                max_in_flight_mesh: 1,
                unload_hysteresis: 0,
                max_lod: 4,
            },
        );

        // 先将相机置于 y=4100m 使 L0(0,256,0) 进入 desired_l0，再编辑该 L4(0,16,0) 底层自然块
        // cy=256 (y∈[4096, 4112)m，最底体素 wy=256*32)：
        // 该脏块落入相邻下层粗根 L4(0,15,0) (y∈[3840, 4096)m) 的 +1 块正侧构网 Halo 中。
        let edit_view = LodViewParams {
            camera_pos: [8.0, 4_100.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(edit_view);
        let outcome = streamer.place_natural_voxel([16, 256 * 32, 16], NaturalId(1));
        assert_eq!(outcome.modified_voxels, 1);
        let affected_root = LodCoord::new(4, ChunkCoord::new(0, 15, 0));
        assert!(
            streamer.lod_overlay.has_dirty_in_node(affected_root),
            "前置条件：cy=256 脏块必须命中下层粗根 L4(0,15,0) 的正侧 Halo"
        );

        // 相机升至 y=4196m（camera_root_y_m=[4132, 4260] 仅落在 ry=16 内，默认地表带远在视窗外），
        // 含 Halo 余量的 dirty_axis_bounds_in_range_m 必须将 cy=256 扩展至 [4080, 4144) 从而保留 ry=15 粗根。
        let view = LodViewParams {
            camera_pos: [8.0, 4_196.0, 8.0],
            ..edit_view
        };
        streamer.update_view(view);

        assert_eq!(
            streamer.lod_tree.root_y_span(),
            Some((15, 16)),
            "y=4196m (r=4) 下必须保留受 cy=256 构网 Halo 影响的 ry=15 粗根，不得仅剩 ry=16"
        );
        assert!(
            streamer
                .lod_tree
                .desired()
                .iter()
                .any(|&n| n.has_ancestor(affected_root)),
            "L4(0,15,0) 及其细化后代必须存在于 Render Cut 中以承载 cy=256 的正侧 Halo 表面"
        );
    }

    #[test]
    fn vdb_directory_dynamic_emissive_rules_and_uniform_summaries() {
        let ocean_gen = TerrainGenerator::new(TerrainConfig {
            seed: 23,
            base_height: -80,
            relief: 8.0,
            sea_level: 80,
            caves: false,
        });
        let mut streamer = WorldStreamer::new(ocean_gen, m1_config(4, 0));
        let builtin = ContentRegistry::builtin_core();
        assert_eq!(streamer.vdb().emissive_rules(), &builtin.emissive_rules());

        // 1. 均匀纯空 / 均匀纯水 / 均匀实心岩在 RegionSummary 上严格区分语义。
        let sky = streamer.query_chunk_summary(ChunkCoord::new(0, 4, 0));
        assert!(sky.is_uniform_air() && sky.is_uniform_non_solid() && !sky.is_uniform_solid());
        assert!(!sky.flags.is_fluid_active() && !sky.flags.is_emissive());

        let water = streamer.query_chunk_summary(ChunkCoord::new(0, 0, 0));
        assert!(
            water.is_uniform_fluid_only()
                && water.is_uniform_non_solid()
                && !water.is_uniform_solid(),
            "均匀纯水摘要必须与均匀实心岩严格区分: {water:?}"
        );
        assert!(water.flags.is_fluid_active() && !water.flags.is_emissive());

        let rock = streamer.query_chunk_summary(ChunkCoord::new(0, -6, 0));
        assert!(
            rock.is_uniform_solid()
                && !rock.is_uniform_fluid_only()
                && !rock.is_uniform_non_solid(),
            "均匀深岩摘要必须识别为实心固体: {rock:?}"
        );
        assert!(!rock.flags.is_fluid_active() && !rock.flags.is_emissive());

        // 2. 通过 VDB 目录写入自发光与普通硬方块，验证 EMISSIVE 活跃位随 ContentRegistry 动态重刷。
        let glow_id = builtin
            .block_id_by_name("core:lantern_stone")
            .expect("builtin core:lantern_stone");
        let brick_id = builtin
            .block_id_by_name("core:brick")
            .expect("builtin core:brick");
        let sky_chunk = ChunkCoord::new(1, 4, 0);
        let sky_origin = sky_chunk.origin_voxel().unwrap();
        let (_, _undo_glow) = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(sky_origin[0] + 2, sky_origin[1] + 2, sky_origin[2] + 2),
                VoxelSample {
                    block: glow_id,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        let glow_sum = streamer.query_chunk_summary(sky_chunk);
        assert_eq!(glow_sum.state, RegionState::Mixed);
        assert!(glow_sum.flags.is_emissive());

        let brick_chunk = ChunkCoord::new(2, 4, 0);
        let brick_origin = brick_chunk.origin_voxel().unwrap();
        let (_, _undo_brick) = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(
                    brick_origin[0] + 2,
                    brick_origin[1] + 2,
                    brick_origin[2] + 2,
                ),
                VoxelSample {
                    block: brick_id,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        assert!(
            !streamer
                .query_chunk_summary(brick_chunk)
                .flags
                .is_emissive()
        );

        // 通过自定义内容包把 core:brick 标记为自发光，with_content 必须就地重刷 VdbVolume 摘要。
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "verdantor_vdb_emissive_rebind_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("pack.toml"),
            include_str!("../../../packs/core/pack.toml"),
        )
        .unwrap();
        let custom_materials = include_str!("../../../packs/core/materials.toml").replace(
            "id = \"core:brick\"\n",
            "id = \"core:brick\"\nemissive_light = [12, 8, 4]\n",
        );
        std::fs::write(dir.join("materials.toml"), custom_materials).unwrap();
        let custom_registry = Arc::new(ContentRegistry::load_from_dir(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);

        let streamer = streamer.with_content(custom_registry);
        assert!(
            streamer
                .query_chunk_summary(brick_chunk)
                .flags
                .is_emissive(),
            "with_content 注入新自发光规则后必须自动重刷 VdbVolume EMISSIVE 摘要"
        );
        assert!(streamer.vdb_memory_breakdown().emissive_rules_bytes > 0);
    }

    #[test]
    fn vdb_commit_and_apply_undo_enforces_conflict_detection_and_zero_mutation() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, m1_config(8, 0));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let wood = ContentRegistry::builtin_core()
            .block_id_by_name("core:wood")
            .unwrap();

        let v1 = WorldVoxel::new(4, 40, 4);
        let v2 = WorldVoxel::new(5, 40, 4);
        let before1 = streamer.sample_voxel([v1.x, v1.y, v1.z]).unwrap();
        let before2 = streamer.sample_voxel([v2.x, v2.y, v2.z]).unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };

        // 1. 批量提交与跨卷 VolumeMismatch 拒绝。
        let (outcome, undo_conflict_test) = streamer
            .commit_vdb_edits(&[(v1, brick_sample), (v2, brick_sample)])
            .unwrap();
        assert_eq!(outcome.modified_voxels, 2);
        assert_eq!(
            streamer.sample_voxel([v1.x, v1.y, v1.z]),
            Some(brick_sample)
        );
        assert_eq!(
            streamer.sample_voxel([v2.x, v2.y, v2.z]),
            Some(brick_sample)
        );

        let mut other = WorldStreamer::new(generator, m1_config(4, 0));
        let (_, foreign_undo) = other.commit_vdb_edits(&[(v1, brick_sample)]).unwrap();
        assert!(matches!(
            streamer.apply_vdb_undo(foreign_undo),
            Err(VdbUndoError::Conflict(UndoConflict::VolumeMismatch { .. }))
        ));
        assert_eq!(
            streamer.sample_voxel([v1.x, v1.y, v1.z]),
            Some(brick_sample)
        );

        // 2. 交错常规 edit_block 修改 v1 后，旧 EditUndo 必须整批拒绝（v2 也不得被部分回滚）。
        assert_eq!(
            streamer
                .edit_block([v1.x, v1.y, v1.z], wood)
                .modified_voxels,
            1
        );
        let conflict = streamer.apply_vdb_undo(undo_conflict_test);
        assert!(
            matches!(
                conflict,
                Err(VdbUndoError::Conflict(UndoConflict::VoxelModified { world, .. }))
                    if world == v1
            ),
            "被后续编辑覆写的体素必须触发 VdbUndoError::Conflict(VoxelModified): {conflict:?}"
        );
        assert_eq!(
            streamer.sample_voxel([v1.x, v1.y, v1.z]).unwrap().block,
            wood
        );
        assert_eq!(
            streamer.sample_voxel([v2.x, v2.y, v2.z]).unwrap().block,
            brick,
            "撤销冲突拒绝后整批必须保持零修改"
        );

        // 3. 无冲突 EditUndo 原子恢复。
        let (_, undo_clean) = streamer
            .commit_vdb_edits(&[(v1, before1), (v2, before2)])
            .unwrap();
        assert_eq!(streamer.sample_voxel([v1.x, v1.y, v1.z]), Some(before1));
        assert_eq!(streamer.sample_voxel([v2.x, v2.y, v2.z]), Some(before2));
        let undone = streamer
            .apply_vdb_undo(undo_clean)
            .expect("无冲突撤销必须成功");
        assert_eq!(undone.modified_voxels, 2);
        assert_eq!(
            streamer.sample_voxel([v1.x, v1.y, v1.z]).unwrap().block,
            wood
        );
        assert_eq!(
            streamer.sample_voxel([v2.x, v2.y, v2.z]).unwrap().block,
            brick
        );
    }

    #[test]
    fn reverted_air_and_baseline_chunks_fold_summaries_and_overlay_while_keeping_persisted_index() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_vdb_fold_dirty_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 31,
            base_height: 16,
            relief: 12.0,
            sea_level: -16,
            caves: false,
        });
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            Arc::clone(&storage),
        );

        let glow = ContentRegistry::builtin_core()
            .block_id_by_name("core:lantern_stone")
            .unwrap();

        // A. 纯空天块：写入发光方块 -> 活跃脏覆盖 + EMISSIVE -> 恢复纯空气 -> 摘要与远景覆盖折叠，历史持久化脏索引保留。
        let sky_cc = ChunkCoord::new(0, 4, 0);
        let sky_l0 = LodCoord::l0(sky_cc);
        let sky_l1 = sky_l0.parent();
        let [sx, sy, sz] = sky_cc.origin_voxel().unwrap();
        let (_, sky_undo) = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(sx + 3, sy + 3, sz + 3),
                VoxelSample {
                    block: glow,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        assert!(streamer.has_persisted_dirty(sky_cc));
        assert!(streamer.has_active_dirty_in_node(sky_l0));
        assert!(streamer.has_active_dirty_in_node(sky_l1));
        assert!(streamer.query_chunk_summary(sky_cc).flags.is_emissive());

        streamer
            .apply_vdb_undo(sky_undo)
            .expect("恢复空天块回纯空气不得冲突");
        assert!(
            streamer.has_persisted_dirty(sky_cc),
            "恢复纯空气后持久化历史脏索引仍需保留（已排入落盘覆写旧记录）"
        );
        assert!(
            !streamer.has_active_dirty_in_node(sky_l0)
                && !streamer.has_active_dirty_in_node(sky_l1),
            "空天块恢复为纯空气后必须从活跃脏覆盖与远景节点中折叠清除"
        );
        assert_eq!(streamer.query_chunk_summary(sky_cc), RegionSummary::EMPTY);

        // B. 深岩块：整块挖空为纯空气时因偏离深岩基线必须保留活跃覆盖且权威读返回 AIR；恢复为均匀深岩后一致折叠。
        let rock_cc = ChunkCoord::new(0, -6, 0);
        let rock_l0 = LodCoord::l0(rock_cc);
        let [rx, ry, rz] = rock_cc.origin_voxel().unwrap();
        let mut excavate = Vec::with_capacity(CHUNK_VOLUME);
        for dz in 0..i64::from(CHUNK_EDGE) {
            for dy in 0..i64::from(CHUNK_EDGE) {
                for dx in 0..i64::from(CHUNK_EDGE) {
                    excavate.push((WorldVoxel::new(rx + dx, ry + dy, rz + dz), VoxelSample::AIR));
                }
            }
        }
        let (_, rock_undo) = streamer.commit_vdb_edits(&excavate).unwrap();
        assert!(
            streamer.has_active_dirty_in_node(rock_l0),
            "深岩块挖空为纯空气偏离基线深岩，远景与边界仍存在表面，不得提前折叠"
        );
        assert_eq!(
            streamer.sample_voxel([rx + 4, ry + 4, rz + 4]),
            Some(VoxelSample::AIR)
        );
        assert_eq!(streamer.query_chunk_summary(rock_cc), RegionSummary::EMPTY);

        streamer
            .apply_vdb_undo(rock_undo)
            .expect("深岩块恢复为均匀深岩基线不得冲突");
        assert!(
            !streamer.has_active_dirty_in_node(rock_l0),
            "深岩块恢复为与程序化基线一致的均匀深岩后必须从活跃覆盖中折叠"
        );
        assert!(streamer.query_chunk_summary(rock_cc).is_uniform_solid());
        assert_eq!(streamer.vdb_memory_breakdown().mixed_pages, 0);

        // C. 落盘并重开世界：storage.dirty_coords() 仍含历史记录，但重开后两块均折叠为无活跃未折叠表面。
        streamer.shutdown().unwrap();
        let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let stored = reopened_storage.dirty_coords();
        assert!(stored.contains(&sky_cc) && stored.contains(&rock_cc));

        let reopened = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            reopened_storage,
        );
        assert!(reopened.has_persisted_dirty(sky_cc) && reopened.has_persisted_dirty(rock_cc));
        assert!(!reopened.has_active_dirty_in_node(sky_l0));
        assert!(!reopened.has_active_dirty_in_node(sky_l1));
        assert!(!reopened.has_active_dirty_in_node(rock_l0));
        assert_eq!(reopened.query_chunk_summary(sky_cc), RegionSummary::EMPTY);
        assert!(reopened.query_chunk_summary(rock_cc).is_uniform_solid());
        reopened.shutdown().unwrap();
    }

    #[test]
    fn authoritative_read_and_pick_voxel_work_without_l0_residency_and_block_faulted_chunks() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_auth_read_pick_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();

        // 1. 零视觉 L0 驻留（view=None）时，权威只读与射线选格可直接命中程序化自然地表。
        let cold_streamer = WorldStreamer::new(generator, m1_config(4, 0));
        assert!(cold_streamer.chunks().is_empty());
        let mut surface_y = None;
        for wy in -32..=64_i64 {
            let cur = cold_streamer.sample_voxel([8, wy, 8]).unwrap();
            let above = cold_streamer.sample_voxel([8, wy + 1, 8]).unwrap();
            if cur.natural.is_inside() && !above.natural.is_inside() {
                surface_y = Some(wy);
                break;
            }
        }
        let sy = surface_y.expect("默认地形在 (8, *, 8) 必须存在地表");
        let hit_m = [
            (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
            (sy as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
            (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        ];
        let nat_pick = cold_streamer
            .pick_voxel(hit_m, [0.0, 1.0, 0.0], false)
            .expect("零 L0 驻留时自然选格必须经权威只读路径成功");
        assert_eq!(nat_pick.break_coord, [8, sy, 8]);
        assert!(!nat_pick.is_block);

        // 2. 持久化冷块（离开视觉 L0 驻留表并刷盘释压后）：权威只读与硬方块选格仍精确命中落盘方块。
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            Arc::clone(&storage),
        );
        let brick_vox = [8_i64, sy + 2, 8];
        let brick_cc = ChunkCoord::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
        let (_, _) = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(brick_vox[0], brick_vox[1], brick_vox[2]),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        streamer.flush_storage().unwrap();
        streamer.update_focus(ChunkCoord::new(60, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.chunk(brick_cc).is_none(),
            "移远后 brick_cc 必须离开视觉 L0 驻留表"
        );
        assert_eq!(
            streamer.sample_voxel(brick_vox).map(|s| s.block),
            Some(brick)
        );
        let brick_top_m = [
            (brick_vox[0] as f32 + 0.5) * crate::VOXEL_SIZE_METERS,
            (brick_vox[1] as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
            (brick_vox[2] as f32 + 0.5) * crate::VOXEL_SIZE_METERS,
        ];
        let picked_block = streamer
            .pick_voxel(brick_top_m, [0.0, 1.0, 0.0], true)
            .expect("冷持久化硬方块在无 L0 驻留时也必须能被 pick_voxel 命中");
        assert_eq!(picked_block.break_coord, brick_vox);
        assert_eq!(
            picked_block.place_coord,
            [brick_vox[0], brick_vox[1] + 1, brick_vox[2]]
        );
        assert!(picked_block.is_block);

        let fake_hit = crate::collision::RaycastHit {
            distance: 2.0,
            point_m: brick_top_m,
            normal: [0.0, 1.0, 0.0],
            is_block: true,
            hit_voxel: brick_vox,
            place_voxel: [brick_vox[0], brick_vox[1] + 1, brick_vox[2]],
        };
        let picked_from_hit = streamer
            .pick_voxel_from_hit(fake_hit)
            .expect("pick_voxel_from_hit 必须经权威只读路径命中冷持久化方块");
        assert_eq!(picked_from_hit.break_coord, brick_vox);
        streamer.shutdown().unwrap();

        // 3. 故障块绝不回退程序化地形：sample_voxel / read_voxel_box / pick_voxel 均拒绝伪造。
        crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, brick_cc, b"VDCK_AUTH_FAULT");
        let bad_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let bad_streamer = WorldStreamer::with_storage(generator, m1_config(4, 0), bad_storage);
        assert!(bad_streamer.sample_voxel(brick_vox).is_none());
        let mut box_buf = Vec::new();
        assert!(!bad_streamer.read_voxel_box(brick_vox, [2, 2, 2], &mut box_buf));
        assert!(box_buf.is_empty());
        assert!(
            bad_streamer
                .pick_voxel(brick_top_m, [0.0, 1.0, 0.0], true)
                .is_none()
        );
        bad_streamer.shutdown().unwrap();
    }

    #[test]
    fn in_flight_gen_never_overwrites_vdb_edit_or_undo() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let target_cc = ChunkCoord::new(0, 4, 0);
        let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
        let target_v = WorldVoxel::new(ox + 4, oy + 4, oz + 4);
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };

        // 1. 无存储下 update_focus 派发在途生成任务，poll 前执行 commit_vdb_edits：
        //    旧基线生成回传绝不得覆写 VDB 权威写入，也不得误折叠活跃脏索引。
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.update_focus(target_cc, 0);
        assert!(
            streamer.in_flight_gen.contains_key(&target_cc)
                || streamer.pending_gen_set.contains(&target_cc)
        );
        // 若尚未派发则模拟在途票据，覆盖“已发出但尚未回传”的精确竞态窗口。
        if !streamer.in_flight_gen.contains_key(&target_cc) {
            streamer.pending_gen.retain(|&(_, _, c)| c != target_cc);
            streamer.pending_gen_set.remove(&target_cc);
            streamer.next_ticket += 1;
            let ticket = streamer.next_ticket;
            streamer.in_flight_gen.insert(target_cc, ticket);
            let stale_chunk = Arc::new(ChunkData::uniform(VoxelSample::AIR));
            let stale_summary = ChunkLightSummary::extract(&stale_chunk, &streamer.content);
            let _ = streamer.done_tx.send(WorkerDone::Gen {
                coord: target_cc,
                ticket,
                data: stale_chunk,
                summary: Some(stale_summary),
            });
        }
        let (_, undo) = streamer
            .commit_vdb_edits(&[(target_v, brick_sample)])
            .expect("无故障提交必须成功");
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert_eq!(
            streamer.sample_voxel([target_v.x, target_v.y, target_v.z]),
            Some(brick_sample),
            "在途旧基线生成回传绝不得覆写已提交的 VDB 编辑"
        );
        let lp = LocalPos::from_world_voxel(target_v.x, target_v.y, target_v.z);
        assert_eq!(
            streamer
                .chunk(target_cc)
                .expect("目标 L0 块必须正常收敛驻留")
                .get(lp.index()),
            brick_sample
        );
        assert!(streamer.has_active_dirty_in_node(LodCoord::l0(target_cc)));

        // 2. 再次模拟带旧编辑载荷的在途票据后执行 apply_vdb_undo：撤销回纯空必须保持生效。
        let _ = streamer.remove_chunk(target_cc);
        streamer.next_ticket += 1;
        let stale_ticket = streamer.next_ticket;
        streamer.in_flight_gen.insert(target_cc, stale_ticket);
        let stale_edited = Arc::new(streamer.vdb.get_chunk32(target_cc));
        let stale_summary = ChunkLightSummary::extract(&stale_edited, &streamer.content);
        let _ = streamer.done_tx.send(WorkerDone::Gen {
            coord: target_cc,
            ticket: stale_ticket,
            data: stale_edited,
            summary: Some(stale_summary),
        });
        streamer.apply_vdb_undo(undo).expect("无冲突撤销必须成功");
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            streamer.sample_voxel([target_v.x, target_v.y, target_v.z]),
            Some(VoxelSample::AIR),
            "在途旧生成结果绝不得覆写已生效的 VDB 撤销"
        );
        assert!(!streamer.has_active_dirty_in_node(LodCoord::l0(target_cc)));
    }

    #[test]
    fn query_box_summary_matches_between_hot_and_cold_on_flat_rock_and_i64_max() {
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: 3,
            relief: 0.0,
            sea_level: 0,
            caves: false,
        });
        let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
        let expected_rock =
            RegionSummary::from_uniform(generator.rock_sample(), streamer.vdb().emissive_rules());

        // 1. 全冷态查询跨块 2 格饱和岩：不得因保守 classify_region 误报 Mixed 或 FLUID_ACTIVE。
        let cold_summary = streamer.query_box_summary([31, -1, 0], [2, 1, 1]);
        assert_eq!(
            cold_summary, expected_rock,
            "全冷态跨块 2 格饱和岩必须精确返回均匀实心岩且无 FLUID_ACTIVE 误报"
        );

        // 2. 半热半冷态（仅左块热加载）：摘要必须与全冷态完全一致。
        let c0 = ChunkCoord::new(0, -1, 0);
        let c1 = ChunkCoord::new(1, -1, 0);
        streamer.insert_chunk(c0, Arc::new(generator.generate_chunk(c0)));
        assert_eq!(
            streamer.query_box_summary([31, -1, 0], [2, 1, 1]),
            expected_rock,
            "半热半冷态跨块摘要必须与全冷态完全一致"
        );

        // 3. 全热态：摘要必须与冷态/半热态逐位一致。
        streamer.insert_chunk(c1, Arc::new(generator.generate_chunk(c1)));
        assert_eq!(
            streamer.query_box_summary([31, -1, 0], [2, 1, 1]),
            expected_rock
        );

        // 4. i64::MAX 边界冷盒读不得发生 origin + 32 整数溢出。
        let mut buf = Vec::new();
        assert!(streamer.read_voxel_box([i64::MAX, 0, 0], [1, 1, 1], &mut buf));
        assert_eq!(buf.len(), 1);
        assert_eq!(buf[0], generator.sample_l0_voxel(i64::MAX, 0, 0));

        assert!(streamer.read_voxel_box([i64::MAX, 0, 0], [2, 1, 1], &mut buf));
        assert_eq!(buf.len(), 2);
        assert_eq!(buf[0], generator.sample_l0_voxel(i64::MAX, 0, 0));
        assert_eq!(buf[1], VoxelSample::AIR);
    }

    #[test]
    fn reopen_folding_matches_runtime_for_boundary_band_uniform_rock_chunk() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_reopen_fold_rock_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: 3,
            relief: 0.0,
            sea_level: 0,
            caves: false,
        });
        let cc = ChunkCoord::new(0, -1, 0);
        // 前置核实：该块因含 Halo/normalizer 保守边界不被 classify_chunk_uniform 命中，但实生成整块为均匀岩。
        assert!(generator.classify_chunk_uniform(cc).is_none());
        assert_eq!(
            generator.generate_chunk(cc).uniform_value(),
            Some(generator.rock_sample())
        );

        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            Arc::clone(&storage),
        );
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let (_, undo) = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(4, -4, 4),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        assert!(streamer.has_active_dirty_in_node(LodCoord::l0(cc)));
        streamer.apply_vdb_undo(undo).unwrap();
        assert!(
            !streamer.has_active_dirty_in_node(LodCoord::l0(cc)),
            "运行时撤销回均匀基线岩块后必须折叠"
        );
        streamer.shutdown().unwrap();

        // 重开世界（零视觉加载）：必须与运行时保持一致折叠，不得重新污染远景覆盖。
        let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        assert!(reopened_storage.dirty_coords().contains(&cc));
        let reopened = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 2,
            },
            reopened_storage,
        );
        assert!(reopened.has_persisted_dirty(cc));
        assert!(
            !reopened.has_active_dirty_in_node(LodCoord::l0(cc))
                && !reopened.has_active_dirty_in_node(LodCoord::l0(cc).parent()),
            "重开世界对边界带均匀基线块必须与运行时一致折叠"
        );
        reopened.shutdown().unwrap();
    }

    #[test]
    fn cold_edit_and_revert_recompute_stationary_camera_render_cut() {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_in_flight_gen: 8,
                max_in_flight_mesh: 8,
                unload_hysteresis: 0,
                max_lod: 4,
            },
        );
        let view = LodViewParams {
            camera_pos: [8.0, 4_196.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        // 1. 先在静止高空视图建立 Cut：此时无任何脏块，ry=15 被裁剪掉，仅剩 ry=16。
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(streamer.lod_tree.root_y_span(), Some((16, 16)));
        let affected_root = LodCoord::new(4, ChunkCoord::new(0, 15, 0));

        // 2. 静止相机下直接对原被裁掉的高空层 cy=256 执行冷编辑：必须立即重算 Cut 纳入 ry=15 并产出网格。
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let (outcome, undo) = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(16, 256 * 32, 16),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        assert_eq!(
            streamer.lod_tree.root_y_span(),
            Some((15, 16)),
            "静止相机下冷编辑扩展脏覆盖区间必须立即重算视图 Cut 纳入 ry=15"
        );
        assert!(
            streamer
                .lod_tree
                .desired()
                .iter()
                .any(|&n| n.has_ancestor(affected_root))
        );
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        let has_non_empty_immediate = outcome.updated_meshes.iter().any(|(_, g)| !g.is_empty());
        let has_non_empty_async = ev.iter().any(|e| match e {
            WorldEvent::MeshReady { geometry, .. } => !geometry.is_empty(),
            WorldEvent::MeshSwap(b) => b.install.iter().any(|(_, g)| !g.is_empty()),
            _ => false,
        });
        assert!(
            has_non_empty_immediate || has_non_empty_async,
            "静止相机下冷写入高空建筑后必须交付非空远景/局部网格"
        );

        // 3. 静止相机下反向撤销回纯空：必须重算 Cut 重新剪除 ry=15。
        streamer.apply_vdb_undo(undo).unwrap();
        assert_eq!(
            streamer.lod_tree.root_y_span(),
            Some((16, 16)),
            "静止相机下清空高空脏块后必须立即重算 Cut 剪除 ry=15"
        );
    }

    #[test]
    fn downgrade_fold_then_upgrade_invalidates_stale_high_lod_cache() {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 4,
            },
        );
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let sky_cc = ChunkCoord::new(0, 256, 0);
        let [ox, oy, oz] = sky_cc.origin_voxel().unwrap();
        let mut edits = Vec::new();
        for dz in 0..16_i64 {
            for dy in 0..16_i64 {
                for dx in 0..16_i64 {
                    edits.push((
                        WorldVoxel::new(ox + dx, oy + dy, oz + dz),
                        VoxelSample {
                            block: brick,
                            ..VoxelSample::AIR
                        },
                    ));
                }
            }
        }
        let (_, undo) = streamer.commit_vdb_edits(&edits).unwrap();

        // 1. max_lod=4 远景观察使高层 LOD（>= L2）将非空脏建筑写入 mesh_cache（高空无地形节点，避免 LRU 驱逐）。
        let far_view = LodViewParams {
            camera_pos: [450.0, 4_150.0, 450.0],
            camera_forward: [-1.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Low,
            root_radius: 3,
        };
        streamer.update_view(far_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let cached_high_lod = streamer
            .lod_tree
            .desired()
            .iter()
            .copied()
            .find(|&n| n.level >= 2 && LodCoord::l0(sky_cc).has_ancestor(n))
            .expect("远景视图下应存在包含 sky_cc 的 L2+ 节点");
        let high_spec = streamer.lod_tree.transition_spec(cached_high_lod);
        assert!(
            streamer
                .mesh_cache
                .get(cached_high_lod, high_spec)
                .is_some_and(|g| !g.is_empty()),
            "前置条件：降档前高层节点非空网格必须已进入 mesh_cache"
        );

        // 2. 降档到 max_lod=1 后撤销折叠 sky_cc 回纯空：高层缓存必须同步失效。
        streamer.set_max_lod(1);
        streamer.apply_vdb_undo(undo).unwrap();
        assert!(
            streamer
                .mesh_cache
                .get(cached_high_lod, high_spec)
                .is_none(),
            "降档期间撤销折叠必须连带失效高层 mesh_cache，不得在后续升档时复用"
        );

        // 3. 重新升档回 max_lod=4 并收敛：不得再次交付旧建筑网格。
        streamer.set_max_lod(4);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.delivered_non_empty_lod.contains(&cached_high_lod));
    }

    #[test]
    fn cold_authoritative_preview_and_sculpt_decoupled_from_l0_write_boundary() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
        let reg = ContentRegistry::builtin_core();
        assert!(streamer.chunks().is_empty());

        let mut surface_y = None;
        for wy in -32..=64_i64 {
            let cur = streamer.sample_voxel([8, wy, 8]).unwrap();
            let above = streamer.sample_voxel([8, wy + 1, 8]).unwrap();
            if cur.natural.is_inside() && !above.natural.is_inside() {
                surface_y = Some(wy);
                break;
            }
        }
        let sy = surface_y.expect("默认地形在 (8, *, 8) 必须存在地表");
        let hit_m = [
            (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
            (sy as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
            (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        ];

        // 1. crate 顶层导出的 pick_voxel 与 sample_placement_candidates / preview_sdf_sculpt 均走唯一权威只读路径。
        let picked = crate::pick_voxel(&streamer, hit_m, [0.0, 1.0, 0.0], false)
            .expect("顶层 pick_voxel 必须支持零 L0 驻留冷取样");
        assert_eq!(picked.break_coord, [8, sy, 8]);

        let req = crate::PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: picked.place_coord,
            place_normal: [0.0, 1.0, 0.0],
            context: crate::PlacementContext::default(),
        };
        let candidates = crate::sample_placement_candidates(&streamer, None, reg, &req);
        assert_eq!(
            candidates.cost, 1,
            "冷块空域上的 sample_placement_candidates 必须经权威只读路径返回有效候选"
        );
        let sculpt_candidates = crate::preview_sdf_sculpt(
            &streamer,
            picked.break_coord,
            crate::SculptMode::Smooth,
            1,
            0.6,
        );
        assert!(
            !sculpt_candidates.is_empty(),
            "冷块地表上的 preview_sdf_sculpt 必须经权威只读路径产出有效塑形候选"
        );

        // 2. ISQ-101 解除编辑对 L0 渲染切分的绑定后，冷块上 preview_placement / execute_placement_transaction /
        //    execute_sdf_sculpt 均可直接写入权威 VdbVolume，且不强行拉入视觉 L0 驻留表。
        let preview = crate::preview_placement(&streamer, None, reg, &req);
        assert_eq!(preview.cost, 1);
        assert_eq!(preview.effective_voxels, vec![picked.place_coord]);
        let mut inv = crate::SpatialInventory::default();
        let tx = crate::execute_placement_transaction(
            &mut inv,
            crate::PlayMode::Creative,
            &mut streamer,
            None,
            reg,
            &req,
            None,
        );
        match tx {
            crate::PlacementOutcome::Placed {
                voxels_placed,
                consumed,
                edit_outcome,
            } => {
                assert_eq!(voxels_placed, 1);
                assert_eq!(consumed, 0);
                assert_eq!(edit_outcome.modified_voxels, 1);
            }
            other => panic!("冷块创造模式建造事务必须成功写入权威目录: {other:?}"),
        }
        let brick = reg.block_id_by_name("core:brick").unwrap();
        assert_eq!(
            streamer.sample_voxel(picked.place_coord).unwrap().block,
            brick
        );
        assert!(
            streamer.chunks().is_empty(),
            "无视图冷块建造不得强行拉入视觉 L0 chunks"
        );
        let sculpt_out = crate::execute_sdf_sculpt(
            &mut streamer,
            picked.break_coord,
            crate::SculptMode::Smooth,
            1,
            0.6,
        );
        assert!(
            sculpt_out.modified_voxels > 0,
            "冷块地表上的 execute_sdf_sculpt 必须直接写入权威 VdbVolume"
        );
        assert!(
            streamer.chunks().is_empty(),
            "无视图冷块 SDF 塑形不得强行拉入视觉 L0 chunks"
        );
    }

    #[test]
    fn vdb_commit_and_undo_return_explicit_chunk_fault_errors_without_fabrication() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_vdb_fault_err_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let target_cc = ChunkCoord::new(0, 4, 0);
        let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
        let target_v = WorldVoxel::new(ox + 2, oy + 2, oz + 2);
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };

        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(generator, m1_config(8, 0), storage);
        let (_, undo) = streamer
            .commit_vdb_edits(&[(target_v, brick_sample)])
            .unwrap();
        streamer.flush_storage().unwrap();
        // 令该块成为已落盘冷块并从内存 VDB 驱逐，随后模拟底层故障块。
        streamer.evict_persisted_cold_vdb();
        assert!(!streamer.vdb_present.contains(&target_cc));
        streamer
            .faulted_chunks
            .insert(target_cc, "simulated disk crc failure".to_owned());

        // 1. commit_vdb_edits 遇故障块必须返回显式 ChunkFaultError，严禁静默返回 Ok(空提交)。
        let commit_err = streamer
            .commit_vdb_edits(&[(target_v, VoxelSample::AIR)])
            .expect_err("故障块提交不得静默伪装为空提交");
        assert_eq!(commit_err.coord, target_cc);
        assert!(commit_err.reason.contains("simulated disk crc failure"));

        // 2. apply_vdb_undo 遇故障块必须返回 VdbUndoError::ChunkFaulted，严禁编造 VoxelModified。
        let undo_err = streamer
            .apply_vdb_undo(undo)
            .expect_err("故障块撤销不得伪造体素值冲突");
        assert!(
            matches!(
                undo_err,
                VdbUndoError::ChunkFaulted(ChunkFaultError { coord, ref reason })
                    if coord == target_cc && reason.contains("simulated disk crc failure")
            ),
            "故障块撤销必须返回显式 VdbUndoError::ChunkFaulted: {undo_err:?}"
        );
        streamer.shutdown().unwrap();
    }

    #[test]
    fn undo_triggered_cut_shrink_does_not_cache_stale_l0_mesh_in_lru() {
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 41,
            base_height: -64,
            relief: 0.0,
            sea_level: -64,
            caves: false,
        });
        let mut streamer = WorldStreamer::new(generator, m1_config(4, 1));
        let brick = ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };

        // 1. 视角置于 [8, 4167, 8]（max_lod=1, root_radius=2, 45° / 720p Medium，距 L1 盒 39m），
        // 纯空天写入 [16, 8208, 16] 处 1 块砖并收敛：脏覆盖细化至 L0 并交付砖块网格与碰撞体。
        let far_view = LodViewParams {
            camera_pos: [8.0, 4167.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: crate::DEFAULT_FOV_Y_RAD,
            viewport_height_px: crate::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 2,
        };
        streamer.update_view(far_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let target_v = WorldVoxel::new(16, 8208, 16);
        let target_cc = ChunkCoord::from_world_voxel(16, 8208, 16);
        assert_eq!(target_cc, ChunkCoord::new(0, 256, 0));
        let (_, undo) = streamer
            .commit_vdb_edits(&[(target_v, brick_sample)])
            .unwrap();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.delivered[0].contains(&target_cc),
            "脏块覆盖应在 39m 处细化并交付 L0"
        );
        assert!(
            streamer
                .shared_l0_geometry(target_cc)
                .is_some_and(|g| !g.is_empty()),
            "写砖后目标 L0 必须包含非空渲染网格"
        );
        assert!(
            streamer.collider().get(target_cc).is_some(),
            "写砖后目标 L0 必须具备有效碰撞体"
        );

        // 2. 原地撤销并收敛：折叠触发 Cut 收缩，退出 L0 的旧砖块几何绝不可回流至 mesh_cache LRU。
        streamer.apply_vdb_undo(undo).unwrap();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !streamer.delivered[0].contains(&target_cc),
            "原地撤销折叠后 Cut 应收缩并卸载目标 L0"
        );
        assert!(
            !streamer.mesh_cache.contains_l0(target_cc),
            "撤销触发 Cut 收缩时旧砖块 L0 几何绝不能写回 mesh_cache LRU"
        );
        assert!(
            streamer.collider().get(target_cc).is_none(),
            "卸载后碰撞体必须已同步清空"
        );

        // 3. 靠近至 [8, 4104, 8]：移除相机强制 L0 球后纯空高空应保持零多余 L0 块；
        //    再在同父 L1 兄弟块 (1, 256, 0) 放砖将 target_cc 重新拉回 L0 切面，验证绝不从 LRU 复活旧砖网格或碰撞体。
        let near_view = LodViewParams {
            camera_pos: [8.0, 4104.0, 8.0],
            ..far_view
        };
        streamer.update_view(near_view);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !streamer.delivered[0].contains(&target_cc),
            "移除相机强制 L0 球后，纯空高空靠近至 [8, 4104, 8] 不应强拆多余 L0 块"
        );
        let sibling_v = WorldVoxel::new(32 + 16, 8208, 16);
        let _ = streamer
            .commit_vdb_edits(&[(sibling_v, brick_sample)])
            .unwrap();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            streamer.delivered[0].contains(&target_cc),
            "同父 L1 兄弟块放砖后目标块应重新进入 L0 交付集合"
        );
        assert!(
            streamer
                .shared_l0_geometry(target_cc)
                .is_some_and(|g| g.is_empty()),
            "靠近撤销区域后绝不可复活旧砖块渲染网格"
        );
        assert!(
            !ev.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry, .. }
                    if *coord == LodCoord::l0(target_cc) && !geometry.is_empty()
            )),
            "靠近撤销区域后事件流中不得出现非空旧砖块 MeshReady"
        );
        assert!(
            streamer.collider().get(target_cc).is_none(),
            "靠近撤销区域后绝不可复活旧砖块碰撞体"
        );
        let ray_hit = streamer
            .collider()
            .raycast([8.25, 4106.0, 8.25], [0.0, -1.0, 0.0], 8.0);
        assert!(ray_hit.is_none(), "撤销位置射线检测必须完全落空");
    }

    #[test]
    fn cross_hot_cold_slab_preview_and_transaction_keep_strict_one_to_one_cost() {
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 43,
            base_height: -64,
            relief: 0.0,
            sea_level: -64,
            caves: false,
        });
        let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
        let reg = ContentRegistry::builtin_core();
        let hot_cc = ChunkCoord::new(0, 4, 0);
        let cold_cc = ChunkCoord::new(1, 4, 0);

        // 纯空天仅驻留热块 (0, 4, 0)，相邻块 (1, 4, 0) 保持未驻留冷态。
        streamer.update_focus(hot_cc, 0);
        streamer.wait_until_idle(&mut Vec::new());
        assert!(streamer.chunks().contains_key(&hot_cc));
        assert!(!streamer.chunks().contains_key(&cold_cc));

        let req = crate::PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: [31, 132, 8],
            place_normal: [0.0, 1.0, 0.0],
            context: crate::PlacementContext {
                shape: crate::PlacementShape::Slab,
                size: 2,
                rotation: 0,
                surface: crate::MaterialForm::Block,
                natural_mode: crate::NaturalPlacementMode::Adaptive,
            },
        };

        // 1. 权威只读候选采样与可执行预览解除视觉 L0 边界限制：完整看到跨冷热块 2×2 共 4 格可放空气。
        let candidates = crate::sample_placement_candidates(&streamer, None, reg, &req);
        assert_eq!(candidates.cost, 4);
        assert_eq!(candidates.effective_voxels.len(), 4);

        let preview = crate::preview_placement(&streamer, None, reg, &req);
        assert_eq!(preview.cost, 4);
        assert_eq!(preview.effective_voxels, candidates.effective_voxels);

        // 2. 背包仅 3 砖时，预览与提交一致判定缺料（needed == 4, available == 3），零改世界、零扣料。
        let mut short_inv = crate::SpatialInventory::default();
        assert_eq!(short_inv.add_item("core:brick", 3, reg), 0);
        assert!(preview.cost > short_inv.total_count("core:brick"));
        let denied = crate::execute_placement_transaction(
            &mut short_inv,
            crate::PlayMode::Survival,
            &mut streamer,
            None,
            reg,
            &req,
            None,
        );
        assert!(matches!(
            denied,
            crate::PlacementOutcome::InsufficientResources {
                needed: 4,
                available: 3
            }
        ));
        assert_eq!(short_inv.total_count("core:brick"), 3);

        // 3. 背包恰好 4 砖时，预览不报缺料，事务跨热块与冷块原子落 4 格并扣 4 砖，且不强行把冷块拉入视觉 L0 chunks。
        let mut inv = crate::SpatialInventory::default();
        assert_eq!(inv.add_item("core:brick", 4, reg), 0);
        assert!(
            preview.cost <= inv.total_count("core:brick"),
            "背包 4 砖时预览成本应为 4 且不报缺料"
        );
        let outcome = crate::execute_placement_transaction(
            &mut inv,
            crate::PlayMode::Survival,
            &mut streamer,
            None,
            reg,
            &req,
            None,
        );
        match outcome {
            crate::PlacementOutcome::Placed {
                voxels_placed,
                consumed,
                edit_outcome,
            } => {
                assert_eq!(voxels_placed, preview.cost);
                assert_eq!(consumed, preview.cost);
                assert_eq!(edit_outcome.modified_voxels, preview.effective_voxels.len());
            }
            other => panic!("跨冷热块 4 砖事务应严格按预览 4 格成功落块: {other:?}"),
        }
        assert_eq!(inv.total_count("core:brick"), 0);
        assert!(
            !streamer.chunks().contains_key(&cold_cc),
            "写入冷块侧不得强行将视距外冷块拉入视觉 L0 chunks"
        );

        let brick = reg.block_id_by_name("core:brick").unwrap();
        for &v in &preview.effective_voxels {
            assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);
        }
    }

    #[test]
    fn l0_edit_reentry_invalidates_self_and_border_neighbor_in_lru_while_keeping_untouched_reusable()
     {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

        let center = ChunkCoord::new(0, 0, 0);
        let pos_x = ChunkCoord::new(1, 0, 0);
        let neg_x = ChunkCoord::new(-1, 0, 0);

        // root_radius = 2 使 center / pos_x / neg_x 均处于内部，具备完整 3×3×3 邻域。
        streamer.update_focus(center, 2);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let center_before = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
        let pos_x_before = Arc::clone(streamer.shared_l0_geometry(pos_x).unwrap());
        let neg_x_before = Arc::clone(streamer.shared_l0_geometry(neg_x).unwrap());
        assert!(!center_before.is_empty());
        assert!(!neg_x_before.is_empty());

        // 远移卸载：完整邻域的三块均进入 MeshLruCache。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 1);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.mesh_cache.contains_l0(center));
        assert!(streamer.mesh_cache.contains_l0(pos_x));
        assert!(streamer.mesh_cache.contains_l0(neg_x));

        // 缓存驻留期间编辑 center 的 +X 边界体素 (x = 31)：影响 center 与 pos_x，不影响 neg_x。
        let border_v = WorldVoxel::new(31, 28, 16);
        let (_, _undo) = streamer
            .commit_vdb_edits(&[(
                border_v,
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();

        // 重入原焦点：center 与 pos_x 必须失效重建，neg_x 必须直接复用原 Arc。
        streamer.update_focus(center, 2);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        let center_after = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
        let pos_x_after = Arc::clone(streamer.shared_l0_geometry(pos_x).unwrap());
        let neg_x_after = Arc::clone(streamer.shared_l0_geometry(neg_x).unwrap());

        assert!(
            !Arc::ptr_eq(&center_before, &center_after),
            "编辑自身后重入不得复用旧网格"
        );
        assert!(
            !Arc::ptr_eq(&pos_x_before, &pos_x_after),
            "编辑跨块边界后受影响邻块重入不得复用旧网格"
        );
        assert!(
            Arc::ptr_eq(&neg_x_before, &neg_x_after),
            "未受边界编辑影响的邻块重入应直接复用 LRU 原 Arc"
        );
        let hit = streamer
            .collider()
            .raycast([15.75, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
            .expect("重入后碰撞体必须命中新落下的边界砖块");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, [31, 28, 16]);
    }

    #[test]
    fn hysteresis_and_stale_delivered_foldback_rebuilds_after_edit_and_reuses_unchanged() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());

        // 1. max_lod=0 滞回区：未编辑折返零构网直接复用；滞回期间编辑后折返自动识别并保持 render/collider 同源。
        let mut hyst =
            WorldStreamer::new(generator, m1_config(32, 2)).with_content(Arc::clone(&content));
        let center = ChunkCoord::new(0, 0, 0);
        hyst.update_focus(center, 1);
        let mut ev = Vec::new();
        hyst.wait_until_idle(&mut ev);
        let arc_init = Arc::clone(hyst.shared_l0_geometry(center).unwrap());
        assert!(!arc_init.is_empty());

        // 移出 desired 但仍在 hysteresis_l0 内，再未编辑折返：零构网、零 MeshReady、Arc 指针完全不变。
        hyst.update_focus(ChunkCoord::new(-2, 0, 0), 1);
        assert!(hyst.hysteresis_l0.contains(&center));
        ev.clear();
        hyst.wait_until_idle(&mut ev);
        ev.clear();
        hyst.update_focus(center, 1);
        hyst.wait_until_idle(&mut ev);
        assert!(
            !ev.iter()
                .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == LodCoord::l0(center))),
            "滞回区未编辑折返不得重复构网并重发 MeshReady"
        );
        assert!(Arc::ptr_eq(
            hyst.shared_l0_geometry(center).unwrap(),
            &arc_init
        ));

        // 再次退入滞回区，期间编辑 center 自身并折返：必须交付新几何且碰撞与渲染同源。
        hyst.update_focus(ChunkCoord::new(-2, 0, 0), 1);
        hyst.wait_until_idle(&mut ev);
        assert!(hyst.hysteresis_l0.contains(&center));
        let _ = hyst
            .commit_vdb_edits(&[(WorldVoxel::new(16, 28, 16), brick_sample)])
            .unwrap();
        ev.clear();
        hyst.update_focus(center, 1);
        hyst.wait_until_idle(&mut ev);
        let arc_edited = Arc::clone(hyst.shared_l0_geometry(center).unwrap());
        assert!(!Arc::ptr_eq(&arc_init, &arc_edited));
        assert!(Arc::ptr_eq(
            hyst.collider().get(center).unwrap().geometry(),
            &arc_edited
        ));
        let hit = hyst
            .collider()
            .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
            .expect("滞回区编辑折返后必须命中新砖块");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, [16, 28, 16]);

        // 2. max_lod=1 待粗化滞留区（stale_delivered）：chunk 已卸载但旧网格仍滞留时编辑并折返，
        // 必须立即判失效（不可报 Ready），折返后自动重载重建而非复用旧网格。
        let mut stale_s =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let near_view = LodViewParams {
            camera_pos: [8.0, 12.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 360.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        let far_view = LodViewParams {
            camera_pos: [72.0, 12.0, 8.0],
            ..near_view
        };
        stale_s.update_view(near_view);
        ev.clear();
        stale_s.wait_until_idle(&mut ev);

        // 冻结构网并切换至 far_view，挑选一个实际进入 stale_delivered 的完整非空 L0 块。
        stale_s.set_in_flight_limits(16, 0);
        stale_s.update_view(far_view);
        let candidate = stale_s
            .stale_delivered
            .iter()
            .copied()
            .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
            .find(|&c| {
                stale_s
                    .l0_geometries
                    .get(&c)
                    .is_some_and(|s| !s.geometry.is_empty())
            })
            .expect("切换至 far_view 后应存在进入 stale_delivered 的完整非空 L0 块");
        let stale_before = Arc::clone(stale_s.shared_l0_geometry(candidate).unwrap());
        assert!(!stale_s.chunks.contains_key(&candidate));

        // 滞留期间经 VDB 编辑该块：统一印记立即判失效，碰撞就绪降级为 Loading 且 shared_l0_geometry 返回 None。
        let orig = candidate.origin_voxel().unwrap();
        let _ = stale_s
            .commit_vdb_edits(&[(
                WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16),
                brick_sample,
            )])
            .unwrap();
        assert_eq!(
            stale_s.chunk_collision_readiness(candidate),
            AabbCollisionReadiness::Loading,
            "滞留区编辑失效后不得继续以过期网格报告 Ready"
        );
        assert!(stale_s.shared_l0_geometry(candidate).is_none());

        // 恢复构网并立刻折返 near_view：必须自动重载重建，绝不复用编辑前旧 Arc，且同步补推光照切片。
        stale_s.set_in_flight_limits(16, 16);
        ev.clear();
        stale_s.update_view(near_view);
        stale_s.wait_until_idle(&mut ev);

        let stale_after = Arc::clone(stale_s.shared_l0_geometry(candidate).unwrap());
        assert!(
            !Arc::ptr_eq(&stale_before, &stale_after),
            "stale_delivered 期间编辑后折返必须自动重建新几何"
        );
        assert!(
            ev.iter()
                .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == candidate)),
            "stale_delivered 折返重载后必须推送光照切片"
        );
        assert_eq!(
            stale_s.chunk_collision_readiness(candidate),
            AabbCollisionReadiness::Ready
        );
    }

    #[test]
    fn l0_input_closure_builds_complete_edge_chunks_at_radius_1_and_allows_walking_across_border() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, m1_config(32, 0));

        let center = ChunkCoord::new(0, 0, 0);
        let edge = ChunkCoord::new(1, 0, 0);
        let outer_supply = ChunkCoord::new(2, 0, 0);

        // --radius 1 --lod-max 0：外侧非均匀邻居 outer_supply 无视觉需求，但 G->D 闭包自动供给数据，
        // 边缘目标块 edge 直接产出完整 27 邻域有效几何，绝不产残缺临时网格。
        streamer.update_focus(center, 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.chunks.contains_key(&edge));
        assert!(
            !streamer.chunks.contains_key(&outer_supply),
            "纯数据供给块不得进入视觉驻留 chunks"
        );
        assert!(
            !streamer.is_desired_l0(outer_supply),
            "纯数据供给块绝不得递归加入视觉需求"
        );
        assert!(
            !streamer.delivered[0].contains(&outer_supply),
            "纯数据供给块绝不得生成网格并交付视觉"
        );
        assert!(
            !streamer.collider().contains(outer_supply),
            "纯数据供给块绝不得生成碰撞体"
        );
        assert!(
            streamer.l0_supply_chunks.is_empty() && streamer.supply_refcounts.is_empty(),
            "收敛后纯数据供给缓存与引用计数必须全部归零回收"
        );

        let edge_at_r1 = Arc::clone(
            streamer
                .shared_l0_geometry(edge)
                .expect("radius=1 边缘块必须通过完整 27 邻域认证"),
        );
        assert!(!edge_at_r1.is_empty());
        assert_eq!(
            streamer.chunk_collision_readiness(edge),
            AabbCollisionReadiness::Ready
        );

        // 与直接把焦点放在 edge（视觉全覆盖其 27 邻域）构建的参考几何逐顶点/逐索引比对完全一致。
        let mut ref_streamer = WorldStreamer::new(generator, m1_config(32, 0));
        ref_streamer.update_focus(edge, 1);
        let mut ref_ev = Vec::new();
        ref_streamer.wait_until_idle(&mut ref_ev);
        let edge_ref = ref_streamer.shared_l0_geometry(edge).unwrap();
        assert_eq!(edge_at_r1.vertices, edge_ref.vertices);
        assert_eq!(edge_at_r1.indices, edge_ref.indices);

        // 角色在 x=15.8m（扫掠 AABB 跨越 center 与 edge 边界）必须报告 Ready 且步行跨界不冻结。
        let ground_y = streamer
            .collider()
            .raycast([15.8, 32.0, 8.0], [0.0, -1.0, 0.0], 48.0)
            .expect("x=15.8m 处必须命中有效地表")
            .point_m[1];
        let mut char_state = crate::CharacterState {
            feet_pos: [15.8, ground_y + 0.05, 8.0],
            velocity: [4.0, 0.0, 0.0],
            grounded: true,
            ground_normal: [0.0, 1.0, 0.0],
        };
        let input = crate::CharacterInput {
            move_xz: [1.0, 0.0],
            ..Default::default()
        };
        let (smin, smax) = crate::character_sweep_aabb(&char_state, input, 1.0 / 60.0);
        assert!(smin[0] < 16.0 && smax[0] > 16.0);
        assert_eq!(
            streamer.aabb_collision_readiness(smin, smax),
            AabbCollisionReadiness::Ready,
            "radius=1 lod_max=0 跨界扫掠 AABB 必须立即 Ready，不得冻结"
        );
        for _ in 0..15 {
            crate::step_character(&mut char_state, input, 1.0 / 60.0, streamer.collider());
        }
        assert!(
            char_state.feet_pos[0] > 16.05,
            "角色应顺利跨过 x=16.0m 区块边界而不冻结，实际 x={}",
            char_state.feet_pos[0]
        );

        // 远移卸载：完整边缘块与中心块均可正常回填 MeshLruCache，折返直接复用同一 Arc。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.mesh_cache.contains_l0(center));
        assert!(streamer.mesh_cache.contains_l0(edge));

        streamer.update_focus(center, 1);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(edge).unwrap(),
            &edge_at_r1
        ));
    }

    #[test]
    fn cross_consumer_physics_retention_shares_arc_across_visual_unload_and_invalidates_on_edit() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

        let target = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(target, 2);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let render_arc1 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(!render_arc1.is_empty());

        // 1. 物理消费者保活 target：与渲染直接共享同一 Arc，并触发一次射线以懒建 BVH。
        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Ready,
            "已完整就绪的健康块保活应立即返回 Ready 并共享几何"
        );
        let phys_arc1 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(&phys_arc1, &render_arc1));
        assert!(streamer.is_l0_collision_retained(target));
        assert!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .is_some()
        );
        let bvh_count_before_unload = streamer.collider().built_bvh_count();
        assert!(bvh_count_before_unload >= 1);

        // 2. 视觉卸载 target，同时主动清空 LRU 缓存以证明复用来自跨消费者共享槽位而非 LRU。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        streamer.mesh_cache.clear();

        assert!(!streamer.delivered[0].contains(&target));
        assert!(streamer.is_l0_collision_retained(target));
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
        assert!(streamer.collider().contains(target));
        assert_eq!(
            streamer.collider().built_bvh_count(),
            1,
            "视觉卸载期间物理仍持有，碰撞体与已懒建 BVH 必须保留"
        );

        // 3. 视觉重新进入 target：零构网直接复用物理持有的同一 Arc，BVH 不被重置。
        streamer.update_focus(target, 2);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        let delivered_arc = ev
            .iter()
            .find_map(|e| match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(target) => {
                    Some(Arc::clone(geometry))
                }
                WorldEvent::MeshSwap(batch) => batch
                    .install
                    .iter()
                    .find(|(c, _)| *c == LodCoord::l0(target))
                    .map(|(_, g)| Arc::clone(g)),
                _ => None,
            })
            .expect("视觉重入必须投递 target 的 MeshReady");
        assert!(
            Arc::ptr_eq(&delivered_arc, &phys_arc1),
            "视觉卸载但物理持有期间输入未变，视觉重入必须直接复用同一 Arc"
        );
        assert_eq!(streamer.collider().built_bvh_count(), 1);

        // 4. 再次视觉卸载，期间经 VDB 编辑 target：物理持有槽位自动失效并刷新碰撞体，
        // 随后视觉重入直接共享刷新后的新 Arc。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.delivered[0].contains(&target));

        let edit_v = WorldVoxel::new(16, 28, 16);
        let _ = streamer
            .commit_vdb_edits(&[(
                edit_v,
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        let phys_arc2 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(!Arc::ptr_eq(&phys_arc1, &phys_arc2));
        let post_edit_hit = streamer
            .collider()
            .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
            .expect("视觉卸载期编辑后物理碰撞体必须立即命中新砖块");
        assert!(post_edit_hit.is_block);
        assert_eq!(post_edit_hit.hit_voxel, [16, 28, 16]);

        streamer.update_focus(target, 2);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(target).unwrap(),
            &phys_arc2
        ));
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &phys_arc2
        ));

        // 5. 视觉卸载后释放物理保活：碰撞体回收，且完整有效的新网格自动回填至 LRU。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.mesh_cache.contains_l0(target));
        streamer.release_l0_collision(target);
        assert!(!streamer.is_l0_collision_retained(target));
        assert!(!streamer.collider().contains(target));
        assert!(
            streamer.mesh_cache.contains_l0(target),
            "最后一位消费者释放后，完整且有效的 L0 网格应回填至 MeshLruCache"
        );
    }

    #[test]
    fn light_tiles_push_consistently_across_cache_restore_and_hysteresis_foldback() {
        let content = ContentRegistry::builtin_core_arc();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

        // 1. 聚焦地表与深岩混合区，确保同时包含非空亮区 (0, 0, 0) 与深层纯暗实心块 (0, -3, 0)。
        let lit_chunk = ChunkCoord::new(0, 0, 0);
        let dark_chunk = ChunkCoord::new(0, -3, 0);
        streamer.update_focus(ChunkCoord::new(0, -1, 0), 2);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.shared_l0_geometry(lit_chunk).is_some());
        assert!(streamer.shared_l0_geometry(dark_chunk).is_some());

        // 在 lit_chunk 放置灯笼石产生明确 RGB 光照，再整体远移卸载使两者进入 LRU 并发出 LightUnloaded。
        let _ = streamer.edit_block([16, 26, 16], lantern);
        let lit_arc_before = Arc::clone(streamer.shared_l0_geometry(lit_chunk).unwrap());

        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.mesh_cache.contains_l0(lit_chunk));
        assert!(streamer.mesh_cache.contains_l0(dark_chunk));
        assert!(
            ev.iter()
                .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == lit_chunk))
        );
        assert!(
            ev.iter()
                .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == dark_chunk))
        );

        // 2. 折返触发 LRU 缓存恢复：几何零构网复用原 Arc，同时亮块与纯暗块均不得遗漏首次 LightUpdated 推送。
        streamer.update_focus(ChunkCoord::new(0, -1, 0), 2);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            Arc::ptr_eq(
                streamer.shared_l0_geometry(lit_chunk).unwrap(),
                &lit_arc_before
            ),
            "缓存恢复应零构网复用原 Arc"
        );
        assert!(
            ev.iter()
                .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == lit_chunk)),
            "缓存恢复后发光块必须重新推送光照切片"
        );
        assert!(
            ev.iter()
                .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == dark_chunk)),
            "缓存恢复后纯暗实心块同样必须推送首次光照切片以覆写环形槽位"
        );
        assert!(
            streamer.light_sample_at(lit_chunk, [8, 13, 8]).unwrap()[0] > 0,
            "缓存恢复后灯笼石 RGB 光照值必须保持一致"
        );
        assert!(!streamer.light.has_unpushed_tiles());
        assert!(streamer.is_idle());

        // 3. 真正 unload_hysteresis > 0 滞回区编辑折返光照切片推送回归：
        // 退入滞回区未编辑折返零冗余推送；滞回期间放置光源或挖通深层暗块后必须立即推送光照切片且折返保持一致。
        let mut hyst =
            WorldStreamer::new(generator, m1_config(32, 2)).with_content(Arc::clone(&content));
        hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
        ev.clear();
        hyst.wait_until_idle(&mut ev);
        assert!(hyst.chunks.contains_key(&lit_chunk));
        assert!(hyst.chunks.contains_key(&dark_chunk));

        // 移出 desired 但留在滞回区 (hysteresis_l0)：chunks 与光照仍在驻留，未编辑折返不重推。
        hyst.update_focus(ChunkCoord::new(-3, -1, 0), 2);
        ev.clear();
        hyst.wait_until_idle(&mut ev);
        assert!(hyst.hysteresis_l0.contains(&lit_chunk));
        assert!(hyst.hysteresis_l0.contains(&dark_chunk));

        ev.clear();
        hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
        hyst.wait_until_idle(&mut ev);
        assert!(
            !ev.iter()
                .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == lit_chunk || t.coord == dark_chunk)),
            "滞回区未编辑折返不得重复推送光照切片"
        );

        // 再次退入滞回区，期间同时在 lit_chunk 放灯笼石、在深层纯暗块 dark_chunk 挖出空气洞改变不透明掩码。
        hyst.update_focus(ChunkCoord::new(-3, -1, 0), 2);
        ev.clear();
        hyst.wait_until_idle(&mut ev);
        assert!(hyst.hysteresis_l0.contains(&lit_chunk));
        assert!(hyst.hysteresis_l0.contains(&dark_chunk));

        let dark_orig = dark_chunk.origin_voxel().unwrap();
        let (edit_outcome, _) = hyst
            .commit_vdb_edits(&[
                (
                    WorldVoxel::new(16, 26, 16),
                    VoxelSample {
                        block: lantern,
                        ..VoxelSample::AIR
                    },
                ),
                (
                    WorldVoxel::new(dark_orig[0] + 8, dark_orig[1] + 8, dark_orig[2] + 8),
                    VoxelSample::AIR,
                ),
            ])
            .unwrap();
        assert!(
            edit_outcome
                .updated_lights
                .iter()
                .any(|t| t.coord == lit_chunk),
            "滞回区放置灯笼石必须立即推送 lit_chunk 光照切片"
        );
        assert!(
            edit_outcome
                .updated_lights
                .iter()
                .any(|t| t.coord == dark_chunk),
            "滞回区深层暗块挖洞改变 opaque 掩码必须立即推送 dark_chunk 光照切片"
        );

        // 折返焦点并收敛：光源 RGB 光照保持一致，无未推送残留且达到 idle。
        ev.clear();
        hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
        hyst.wait_until_idle(&mut ev);
        assert!(
            hyst.light_sample_at(lit_chunk, [8, 13, 8]).unwrap()[0] > 0,
            "滞回区编辑折返后灯笼石 RGB 光照必须保持生效"
        );
        assert!(!hyst.light.has_unpushed_tiles());
        assert!(hyst.is_idle());
    }

    #[test]
    fn single_flight_l0_mesh_deduplicates_queued_running_and_pending_poll_with_exact_build_count_one()
     {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let target = ChunkCoord::new(0, 0, 0);
        let target_lod = LodCoord::l0(target);
        let collect_l0_mesh_events = |events: &[WorldEvent]| -> Vec<Arc<SurfaceGeometry>> {
            let mut out = Vec::new();
            for e in events {
                match e {
                    WorldEvent::MeshReady { coord, geometry } if *coord == target_lod => {
                        out.push(Arc::clone(geometry));
                    }
                    WorldEvent::MeshSwap(batch) => {
                        for (c, g) in &batch.install {
                            if *c == target_lod {
                                out.push(Arc::clone(g));
                            }
                        }
                    }
                    _ => {}
                }
            }
            out
        };
        let drive_until = |streamer: &mut WorldStreamer,
                           ev: &mut Vec<WorldEvent>,
                           pred: &dyn Fn(&WorldStreamer) -> bool| {
            streamer.poll(ev);
            while !pred(streamer) {
                let done = streamer
                    .done_rx
                    .recv()
                    .expect("等待后台任务推进时通道不得提前关闭");
                let mut flush = streamer.handle_done(done, ev);
                while let Ok(more) = streamer.done_rx.try_recv() {
                    flush |= streamer.handle_done(more, ev);
                }
                flush |= streamer.dispatch_pending(ev);
                if flush {
                    streamer.flush_ready_transitions(ev);
                }
            }
        };

        // 态 1：已排队（ready_mesh，物理保底槽已满且视觉背压）时物理申请 -> 合并等待并提升优先级，绝不另起同步构网，最终构建次数严格为 1。
        {
            let hook = L0MeshTestHook::new();
            let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
            streamer.set_mesh_test_hook(Arc::clone(&hook));
            streamer.set_in_flight_limits(16, 0);
            streamer.update_focus(target, 0);
            let mut ev = Vec::new();
            drive_until(&mut streamer, &mut ev, &|s| s.ready_mesh.contains(&target));
            assert_eq!(hook.build_count(target), 0);

            // 占满视觉背压下物理保底槽，验证 target 仍停留在 ready_mesh 合并等待且提升优先级。
            let blockers = [ChunkCoord::new(100, 0, 0), ChunkCoord::new(101, 0, 0)];
            for (idx, &b) in blockers.iter().enumerate() {
                streamer.physics_l0_demand.insert(b, PHYSICS_HOLD_MANUAL);
                streamer.in_flight_mesh.insert(
                    b,
                    InFlightL0Mesh {
                        ticket: 90_000 + idx as u64,
                        input_rev: 0,
                        fault_degraded: false,
                        physics_producer: true,
                    },
                );
            }

            assert_eq!(
                streamer.retain_l0_collision(target),
                AabbCollisionReadiness::Loading,
                "已排队状态下物理申请必须合并进入 single-flight，绝不另起同步构网"
            );
            assert_eq!(hook.build_count(target), 0);
            assert!(streamer.priority_l0_mesh.contains(&target));

            for b in blockers {
                streamer.physics_l0_demand.remove(&b);
                streamer.in_flight_mesh.remove(&b);
            }
            streamer.set_in_flight_limits(16, 16);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert_eq!(
                hook.build_count(target),
                1,
                "已排队态合并后实际构网次数必须严格为 1"
            );
            let delivered = collect_l0_mesh_events(&ev);
            assert_eq!(delivered.len(), 1);
            let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
            assert!(Arc::ptr_eq(&delivered[0], &shared));
            assert!(Arc::ptr_eq(
                streamer.collider().get(target).unwrap().geometry(),
                &shared
            ));
            assert_eq!(
                streamer.chunk_collision_readiness(target),
                AabbCollisionReadiness::Ready
            );
        }

        // 态 2：正在后台执行（worker 确定性暂停在 L0MeshPauseGate 内）时物理申请 -> 合并等待同一在途任务，零死锁、零二次构网。
        {
            let hook = L0MeshTestHook::new();
            let gate = hook.install_gate(target);
            let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
            streamer.set_mesh_test_hook(Arc::clone(&hook));
            streamer.update_focus(target, 0);
            let mut ev = Vec::new();
            drive_until(&mut streamer, &mut ev, &|s| {
                s.in_flight_mesh.contains_key(&target)
            });
            gate.wait_entered();
            assert_eq!(hook.build_count(target), 0);

            assert_eq!(
                streamer.retain_l0_collision(target),
                AabbCollisionReadiness::Loading,
                "正在执行态下物理申请必须合并等待同一在途任务，不得另起构网"
            );
            assert!(streamer.is_l0_collision_retained(target));
            assert_eq!(hook.build_count(target), 0);

            gate.release();
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert_eq!(
                hook.build_count(target),
                1,
                "正在执行态合并后实际构网次数必须严格为 1"
            );
            let delivered = collect_l0_mesh_events(&ev);
            assert_eq!(delivered.len(), 1);
            let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
            assert!(Arc::ptr_eq(&delivered[0], &shared));
            assert!(Arc::ptr_eq(
                streamer.collider().get(target).unwrap().geometry(),
                &shared
            ));
        }

        // 态 3：已完成待 poll 接收（worker 已 send 回包进通道，主线程尚未 poll）时物理申请 -> 直接收割复用，绝不启动新构网。
        {
            let hook = L0MeshTestHook::new();
            let gate = hook.install_gate(target);
            let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
            streamer.set_mesh_test_hook(Arc::clone(&hook));
            streamer.update_focus(target, 0);
            let mut ev = Vec::new();
            drive_until(&mut streamer, &mut ev, &|s| {
                s.in_flight_mesh.contains_key(&target)
            });
            gate.wait_entered();
            gate.release();
            gate.wait_sent();
            assert_eq!(hook.build_count(target), 1);

            assert_eq!(
                streamer.retain_l0_collision(target),
                AabbCollisionReadiness::Ready,
                "已完成待 poll 态下物理申请必须直接复用已就绪结果，绝不启动第二遍构网"
            );
            let shared_immediate = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
            assert!(Arc::ptr_eq(
                streamer.collider().get(target).unwrap().geometry(),
                &shared_immediate
            ));

            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert_eq!(
                hook.build_count(target),
                1,
                "已完成待 poll 态复用后实际构网次数必须严格保持为 1"
            );
            let delivered = collect_l0_mesh_events(&ev);
            assert_eq!(delivered.len(), 1);
            assert!(Arc::ptr_eq(&delivered[0], &shared_immediate));
        }
    }

    #[test]
    fn visual_unload_during_in_flight_l0_mesh_keeps_producer_alive_for_retained_physics() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let target = ChunkCoord::new(0, 0, 0);
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);

        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        streamer.poll(&mut ev);
        while !streamer.in_flight_mesh.contains_key(&target) {
            let done = streamer.done_rx.recv().unwrap();
            let mut flush = streamer.handle_done(done, &mut ev);
            while let Ok(more) = streamer.done_rx.try_recv() {
                flush |= streamer.handle_done(more, &mut ev);
            }
            flush |= streamer.dispatch_pending(&mut ev);
            if flush {
                streamer.flush_ready_transitions(&mut ev);
            }
        }
        gate.wait_entered();

        // 1. 后台构网执行期间，物理申请合并进同一个 single-flight 任务。
        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Loading
        );
        assert!(streamer.is_l0_collision_retained(target));

        // 2. 视觉在后台构网完成前远移卸载 target：任务必须继续为物理存活，绝不可被视觉卸载取消或丢弃回包。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        assert!(!streamer.is_desired_l0(target));
        assert!(
            streamer.in_flight_mesh.contains_key(&target),
            "视觉卸载但物理仍持有时，在途单飞构网任务必须继续存活"
        );

        // 3. 放行后台任务并收敛：物理最终收到完整有效结果（绝不永久 Loading），且不向已卸载视觉错发 MeshReady。
        gate.release();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_idle());
        assert_eq!(hook.build_count(target), 1);
        assert!(!streamer.delivered[0].contains(&target));
        assert!(
            !ev.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, .. } if *coord == LodCoord::l0(target)
            )),
            "视觉已卸载后不得再向视觉层错发 MeshReady"
        );
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready,
            "物理仍持有时最终必须收敛为 Ready，绝不可永久停在 Loading"
        );
        let phys_geom = Arc::clone(
            streamer
                .shared_l0_geometry(target)
                .expect("物理保活最终必须获得有效共享几何"),
        );
        assert!(!phys_geom.is_empty());
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &phys_geom
        ));
    }

    #[test]
    fn cold_edit_refreshes_retained_stale_delivered_and_invalidates_queued_lru_mesh_ready() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());

        // 1. stale_delivered（体素已卸、visual_held 仍在）先物理保活再冷编辑，随后粗化完成最终卸载视觉：
        // 冷编辑必须立即刷新共享几何与碰撞体；粗化卸载视觉不得移除仍保活的碰撞体。
        {
            let mut streamer =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            let near_view = LodViewParams {
                camera_pos: [8.0, 12.0, 8.0],
                camera_forward: [0.0, 0.0, -1.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 360.0,
                max_lod: 1,
                quality: LodQuality::Low,
                root_radius: 4,
            };
            let far_view = LodViewParams {
                camera_pos: [72.0, 12.0, 8.0],
                ..near_view
            };
            streamer.update_view(near_view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            streamer.set_in_flight_limits(16, 0);
            streamer.update_view(far_view);
            let candidate = streamer
                .stale_delivered
                .iter()
                .copied()
                .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
                .find(|&c| {
                    streamer
                        .l0_geometries
                        .get(&c)
                        .is_some_and(|s| !s.geometry.is_empty())
                })
                .expect("应存在进入 stale_delivered 的完整非空 L0 块");
            assert!(!streamer.chunks.contains_key(&candidate));

            assert_eq!(
                streamer.retain_l0_collision(candidate),
                AabbCollisionReadiness::Ready,
                "stale_delivered 健康完整块保活必立即 Ready"
            );
            let retained_before = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());
            assert!(streamer.l0_geometries[&candidate].visual_held);
            assert!(streamer.l0_geometries[&candidate].physics_held);

            let orig = candidate.origin_voxel().unwrap();
            let edit_v = WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16);
            let _ = streamer
                .commit_vdb_edits(&[(edit_v, brick_sample)])
                .unwrap();

            let retained_after = Arc::clone(
                streamer
                    .shared_l0_geometry(candidate)
                    .expect("保活中的 stale_delivered 块冷编辑后必须立即刷新为有效完整几何"),
            );
            assert!(!Arc::ptr_eq(&retained_before, &retained_after));
            assert_eq!(
                streamer.chunk_collision_readiness(candidate),
                AabbCollisionReadiness::Ready
            );
            let ray_origin = [
                (edit_v.x as f32 + 0.5) * 0.5,
                (edit_v.y as f32 + 4.0) * 0.5,
                (edit_v.z as f32 + 0.5) * 0.5,
            ];
            let hit = streamer
                .collider()
                .raycast(ray_origin, [0.0, -1.0, 0.0], 8.0)
                .expect("冷编辑后碰撞体必须立即命中新砖块而非旧面");
            assert!(hit.is_block);
            assert_eq!(hit.hit_voxel, [edit_v.x, edit_v.y, edit_v.z]);

            // 恢复构网并让粗化完成最终卸载视觉：视觉卸载且物理保活与新碰撞体完整保留。
            streamer.set_in_flight_limits(16, 16);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(
                !streamer.delivered[0].contains(&candidate),
                "粗化完成后 stale_delivered 视觉槽位必须正常卸载而不泄漏"
            );
            assert!(streamer.is_l0_collision_retained(candidate));
            assert!(Arc::ptr_eq(
                streamer.shared_l0_geometry(candidate).unwrap(),
                &retained_after
            ));
            let hit_after_unload = streamer
                .collider()
                .raycast(ray_origin, [0.0, -1.0, 0.0], 8.0)
                .expect("粗化最终卸载视觉后仍保活的碰撞体不得被移除");
            assert!(hit_after_unload.is_block);
            assert_eq!(hit_after_unload.hit_voxel, [edit_v.x, edit_v.y, edit_v.z]);
        }

        // 2. LRU 命中后首次 poll 前冷编辑：必须使 pending_events 中已排队的旧 MeshReady 失效，
        // 绝不在 poll() 时发出编辑前旧 Arc，并最终交付新几何。
        {
            let mut streamer =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            let target = ChunkCoord::new(0, 0, 0);
            let target_lod = LodCoord::l0(target);
            streamer.update_focus(target, 1);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);
            let arc_old = Arc::clone(streamer.shared_l0_geometry(target).unwrap());

            // 远移卸载进入 LRU。
            streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(streamer.mesh_cache.contains_l0(target));

            // 折返命中 LRU（旧 MeshReady 已排入 pending_events，但尚未 poll 且 chunks 无 target）。
            streamer.update_focus(target, 1);
            assert!(!streamer.chunks.contains_key(&target));
            assert!(streamer.pending_events.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
            )));

            // 首次 poll 前经 VDB 冷编辑 target（含编辑已激活脏块从而不触发 coverage_changed 的纯冷路径）：
            let edit_v = WorldVoxel::new(16, 28, 16);
            let _ = streamer
                .commit_vdb_edits(&[(edit_v, brick_sample)])
                .unwrap();
            assert!(
                !streamer.pending_events.iter().any(|e| matches!(
                    e,
                    WorldEvent::MeshReady { coord, geometry }
                        if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
                )),
                "冷编辑必须立即撤销 pending_events 中已排队的编辑前旧 MeshReady"
            );
            assert!(
                streamer
                    .collider()
                    .get(target)
                    .is_none_or(|c| !Arc::ptr_eq(c.geometry(), &arc_old)),
                "冷编辑后碰撞体绝不得残留编辑前旧 Arc"
            );

            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(
                !ev.iter().any(|e| matches!(
                    e,
                    WorldEvent::MeshReady { coord, geometry }
                        if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
                )),
                "LRU 命中后首次 poll 前冷编辑绝不得再发出编辑前旧 MeshReady"
            );
            let fresh_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
            assert!(!Arc::ptr_eq(&fresh_arc, &arc_old));
            let hit = streamer
                .collider()
                .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
                .expect("收敛后碰撞体必须命中新砖块");
            assert!(hit.is_block);
            assert_eq!(hit.hit_voxel, [16, 28, 16]);

            // 再验证一次：target 命中 LRU 后仍在后台生成（不在 chunks），首次 poll 前冷编辑其 +X 邻块边界
            // (x=32，跨界影响 target 但不把 target 自身装入 chunks)：旧待发 MeshReady 与旧碰撞体必须立即失效清空。
            let mut s2 =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            s2.update_focus(target, 1);
            ev.clear();
            s2.wait_until_idle(&mut ev);
            let arc_init = Arc::clone(s2.shared_l0_geometry(target).unwrap());

            s2.update_focus(ChunkCoord::new(100, 0, 0), 0);
            ev.clear();
            s2.wait_until_idle(&mut ev);
            assert!(s2.mesh_cache.contains_l0(target));

            s2.update_focus(target, 1);
            assert!(!s2.chunks.contains_key(&target));
            assert!(s2.pending_events.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
            )));

            // 在 +X 邻块 (1, 0, 0) 的 x=0 (world x=32) 放砖，跨界使 target 表面输入失效。
            let border_nb_v = WorldVoxel::new(32, 28, 16);
            let _ = s2.commit_vdb_edits(&[(border_nb_v, brick_sample)]).unwrap();
            assert!(!s2.chunks.contains_key(&target));
            assert!(s2.shared_l0_geometry(target).is_none());
            assert_eq!(
                s2.chunk_collision_readiness(target),
                AabbCollisionReadiness::Loading
            );
            assert!(!s2.collider().contains(target));
            assert!(
                !s2.pending_events.iter().any(|e| matches!(
                    e,
                    WorldEvent::MeshReady { coord, geometry }
                        if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
                )),
                "跨界冷编辑后必须立即清空 pending_events 中已排队的旧 MeshReady"
            );

            ev.clear();
            s2.wait_until_idle(&mut ev);
            assert!(
                !ev.iter().any(|e| matches!(
                    e,
                    WorldEvent::MeshReady { coord, geometry }
                        if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
                )),
                "后续 poll 绝不得发出编辑前旧 MeshReady"
            );
            let arc_rebuilt = Arc::clone(s2.shared_l0_geometry(target).unwrap());
            assert!(!Arc::ptr_eq(&arc_rebuilt, &arc_init));
            assert_eq!(
                s2.chunk_collision_readiness(target),
                AabbCollisionReadiness::Ready
            );
        }
    }

    #[test]
    fn persisted_evicted_cold_neighbor_matches_resident_geometry_and_culls_seam_brick_face() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());

        let center = ChunkCoord::new(0, 0, 0);
        let hot_a = ChunkCoord::new(1, 0, 0);
        let cold_b = ChunkCoord::new(2, 0, 0);

        // 统计 hot_a 局部体素 (31, 28, 16) 在 +X 边界（局部 x=32.0, y∈[28,29], z∈[16,17]）处朝 +X 的贴合面顶点数。
        // 注意：SurfaceGeometry 顶点坐标为局部体素单位 [0..=32]，绝非世界米。
        let count_pos_x_seam_brick_verts = |geom: &SurfaceGeometry| -> usize {
            geom.vertices
                .iter()
                .filter(|v| {
                    (v.position[0] - 32.0).abs() < 1e-4
                        && v.position[1] >= 28.0 - 1e-4
                        && v.position[1] <= 29.0 + 1e-4
                        && v.position[2] >= 16.0 - 1e-4
                        && v.position[2] <= 17.0 + 1e-4
                        && v.normal[0] > 0.5
                })
                .count()
        };

        // 1. 正对照（无邻砖）：仅在 A(x=31) 放砖时，边界 x=32.0 必须存在非零朝 +X 砖面顶点。
        {
            let mut ctrl =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            ctrl.update_focus(center, 1);
            let mut ev = Vec::new();
            ctrl.wait_until_idle(&mut ev);
            let _ = ctrl.edit_block([63, 28, 16], brick);
            let ctrl_geom = ctrl.shared_l0_geometry(hot_a).unwrap();
            assert!(
                count_pos_x_seam_brick_verts(ctrl_geom) >= 4,
                "无邻砖正对照在局部 x=32.0 处必须保留完整朝 +X 砖面（至少 4 顶点）"
            );
        }

        // 2. 常驻参考世界：A 与 B 同时驻留，B(x=0) 有邻砖、A(x=31) 有边界砖且随后编辑 A 内部体素 (48, 28, 16)。
        let resident_ref_geom = {
            let mut r =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            r.update_focus(hot_a, 1);
            let mut ev = Vec::new();
            r.wait_until_idle(&mut ev);
            assert!(r.chunks.contains_key(&hot_a));
            assert!(r.chunks.contains_key(&cold_b));
            let _ = r
                .commit_vdb_edits(&[
                    (WorldVoxel::new(64, 28, 16), brick_sample),
                    (WorldVoxel::new(63, 28, 16), brick_sample),
                    (WorldVoxel::new(48, 28, 16), brick_sample),
                ])
                .unwrap();
            Arc::clone(r.shared_l0_geometry(hot_a).unwrap())
        };
        assert_eq!(
            count_pos_x_seam_brick_verts(&resident_ref_geom),
            0,
            "常驻参考世界在 A(x=31) 与 B(x=0) 砖块贴合面处不得多出朝 +X 内侧面"
        );

        // 3. 持久化并淘汰冷盘编辑邻居 B，随后仅驻留 A 并编辑 A 内部：
        // 同步重构必须从冷盘读取权威 B，与 B 常驻时几何逐顶点/逐索引完全一致且贴合面精确剔除。
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_cold_neighbor_seam_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage)
            .with_content(Arc::clone(&content));

        // 写 B(x=0) 邻砖与 A(x=31) 边界砖并落盘。
        streamer.update_focus(hot_a, 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let _ = streamer
            .commit_vdb_edits(&[
                (WorldVoxel::new(64, 28, 16), brick_sample),
                (WorldVoxel::new(63, 28, 16), brick_sample),
            ])
            .unwrap();
        streamer.flush_storage().unwrap();

        // 切回焦点 center(radius=1)：hot_a 保持驻留，cold_b 被彻底淘汰出 chunks 与内存 vdb。
        streamer.update_focus(center, 1);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.chunks.contains_key(&hot_a));
        assert!(!streamer.chunks.contains_key(&cold_b));
        assert!(
            !streamer.vdb_present.contains(&cold_b),
            "已落盘邻居 B 必须已从内存 VDB 淘汰进入纯冷盘状态"
        );

        // 在冷盘邻居 B 缺席内存的状态下编辑热块 A 内部 (48, 28, 16)：
        let outcome = streamer.edit_block([48, 28, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        let rebuilt_with_cold_b = Arc::clone(
            streamer
                .shared_l0_geometry(hot_a)
                .expect("冷盘邻居重构后热块 A 必须仍为完整有效共享几何"),
        );
        assert_eq!(
            count_pos_x_seam_brick_verts(&rebuilt_with_cold_b),
            0,
            "淘汰冷盘编辑邻居 B 后再改热块 A 内部，贴合面仍必须精确剔除"
        );
        assert_eq!(
            rebuilt_with_cold_b.vertices, resident_ref_geom.vertices,
            "冷盘邻居重构后顶点数据必须与 B 常驻时逐顶点严格一致"
        );
        assert_eq!(
            rebuilt_with_cold_b.indices, resident_ref_geom.indices,
            "冷盘邻居重构后三角形索引必须与 B 常驻时严格一致"
        );

        // 4. 暂存放行校验：若 staged_meshes 中的 L0 槽位印记已因版本递增失效，
        // flush_ready_transitions 绝不得放行过期暂存网格。
        let stale_geom = Arc::clone(&rebuilt_with_cold_b);
        let edge_lod = LodCoord::l0(hot_a);
        streamer.delivered[0].remove(&hot_a);
        streamer
            .staged_meshes
            .insert(edge_lod, Arc::clone(&stale_geom));
        streamer.bump_surface_input_revs([hot_a]);
        ev.clear();
        streamer.flush_ready_transitions(&mut ev);
        assert!(
            !streamer.delivered[0].contains(&hot_a),
            "过期暂存 L0 网格绝不得被 flush_ready_transitions 放行交付"
        );
        assert!(
            !ev.iter()
                .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == edge_lod)),
            "过期暂存 L0 网格不得发出 MeshReady"
        );
        streamer.shutdown().unwrap();
    }

    #[test]
    fn neighbor_chunk_fault_isolates_degraded_visual_from_collider_lru_and_exposes_faulted() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let good = ChunkCoord::new(0, 0, 0);
        let bad = ChunkCoord::new(1, 0, 0);

        // 1. 先健康保活 good，随后邻块 bad 记录故障：
        // 故障降级视觉仍允许收敛不死锁，但绝不进入 l0_geometries、collider（裸 raycast 不可命中）或 LRU，
        // 且受影响邻块显式暴露 Faulted 而非永不结束的 Loading。
        {
            let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
            streamer.update_focus(good, 1);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            assert_eq!(
                streamer.retain_l0_collision(good),
                AabbCollisionReadiness::Ready,
                "健康邻域下 good 保活应立即 Ready"
            );
            assert!(streamer.has_valid_physics_l0(good));
            assert!(
                streamer
                    .collider()
                    .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                    .is_some(),
                "健康时裸 raycast 应命中 good 地表"
            );
            let rev_before = streamer.surface_input_rev(good);

            streamer
                .record_faulted_chunk_and_refresh_neighbors(bad, "neighbor io fault".to_owned());
            ev.clear();
            streamer.wait_until_idle(&mut ev);

            assert!(
                streamer.surface_input_rev(good) > rev_before,
                "记录故障块时必须推进受影响 3×3×3 邻域的表面输入版本"
            );
            assert!(
                streamer.is_delivered(LodCoord::l0(good)),
                "邻接故障块的降级视觉仍应正常收敛交付给渲染层"
            );
            assert!(
                !streamer.l0_geometries.contains_key(&good),
                "故障降级视觉绝不得写入 l0_geometries"
            );
            assert!(
                !streamer.collider().contains(good),
                "故障降级视觉绝不得进入 WorldCollider"
            );
            assert!(
                streamer
                    .collider()
                    .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                    .is_none(),
                "裸 collider().raycast() 绝不得打中故障降级假面"
            );
            assert!(!streamer.has_valid_physics_l0(good));
            assert!(!streamer.is_l0_collision_retained(good));
            assert!(streamer.shared_l0_geometry(good).is_none());
            assert_eq!(
                streamer.chunk_collision_readiness(good),
                AabbCollisionReadiness::Faulted,
                "依赖故障邻居的区块必须显式暴露 Faulted，绝不伪装正常 Loading"
            );
            assert_eq!(
                streamer.retain_l0_collision(good),
                AabbCollisionReadiness::Faulted,
                "存在故障邻居时 retain_l0_collision 必须显式返回 Faulted"
            );

            // 卸载后存在故障邻居的降级视觉绝不得入 LRU。
            streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(!streamer.mesh_cache.contains_l0(good));
        }

        // 2. 持久化冷损坏邻块 bad：物理保活 good 经异步单飞发现冷盘邻块损坏后，
        // 必须干净收敛、显式暴露 Faulted，且绝不入 collider 或 LRU。
        {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = TempDirGuard(std::env::temp_dir().join(format!(
                "verdantor_neighbor_fault_retain_{}_{nanos}",
                std::process::id()
            )));
            std::fs::create_dir_all(&dir.0).unwrap();

            {
                let storage = WorldStorage::create_new(
                    &dir.0,
                    crate::WorldMeta::with_seed(generator.config().seed),
                )
                .unwrap();
                storage.mark_dirty(bad, Arc::new(generator.generate_chunk(bad)));
                storage.flush_and_shutdown().unwrap();
            }
            crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, bad, b"VDCK_NB_FAULT");

            let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
            let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage);
            let initial = streamer.retain_l0_collision(good);
            assert_ne!(initial, AabbCollisionReadiness::Ready);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            assert!(streamer.is_chunk_faulted(bad));
            assert!(!streamer.is_l0_collision_retained(good));
            assert!(!streamer.has_valid_physics_l0(good));
            assert!(!streamer.collider().contains(good));
            assert_eq!(
                streamer.chunk_collision_readiness(good),
                AabbCollisionReadiness::Faulted,
                "冷损坏邻块暴露后 good 必须为 Faulted，绝不永久 Loading"
            );
            assert_eq!(
                streamer.retain_l0_collision(good),
                AabbCollisionReadiness::Faulted
            );
            assert!(!streamer.mesh_cache.contains_l0(good));
            streamer.shutdown().unwrap();
        }
    }

    #[test]
    fn stale_pending_mesh_swap_after_unload_and_cold_edit_never_revives_slot_or_collider() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

        let target = ChunkCoord::new(0, 0, 0);
        let target_lod = LodCoord::l0(target);
        streamer.update_focus(target, 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let old_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(!old_arc.is_empty());

        // 1. 模拟尚未 poll 消费的历史待发 MeshSwap 仍留在 pending_events 中，随后相机远移卸载 target（无物理保活）。
        streamer
            .pending_events
            .push(WorldEvent::MeshSwap(MeshSwapBatch {
                install: vec![(target_lod, Arc::clone(&old_arc))],
                unload: vec![target_lod.parent()],
            }));
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        assert!(!streamer.delivered[0].contains(&target));
        assert!(!streamer.is_l0_collision_retained(target));
        assert!(!streamer.l0_geometries.contains_key(&target));
        assert!(!streamer.collider().contains(target));

        // 2. 在历史 MeshSwap 尚未 poll 前对已卸载的 target 执行冷编辑：
        // 严禁复活无视觉/物理消费者的共享几何槽位与碰撞体，同时历史 MeshSwap 中不得残留过期旧 Arc。
        let _ = streamer
            .commit_vdb_edits(&[(WorldVoxel::new(16, 28, 16), brick_sample)])
            .unwrap();
        assert!(
            !streamer.l0_geometries.contains_key(&target),
            "历史待发 MeshSwap 遇卸载后冷编辑绝不得复活共享几何槽位"
        );
        assert!(
            !streamer.collider().contains(target),
            "历史待发 MeshSwap 遇卸载后冷编辑绝不得复活幽灵碰撞体"
        );
        assert!(streamer.shared_l0_geometry(target).is_none());
        assert!(
            !streamer.pending_events.iter().any(|e| matches!(
                e,
                WorldEvent::MeshSwap(batch)
                    if batch.install.iter().any(|(c, g)| *c == target_lod && Arc::ptr_eq(g, &old_arc))
            )),
            "历史待发 MeshSwap 中不得继续携带冷编辑前的过期旧 Arc"
        );

        // 3. 完整排空并收敛后，仍无任何共享槽与碰撞体泄漏。
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.l0_geometries.contains_key(&target));
        assert!(!streamer.collider().contains(target));
    }

    #[test]
    fn pure_liquid_edit_skips_l0_remesh_and_no_view_aabb_matches_chunk_readiness() {
        let content = ContentRegistry::builtin_core_arc();
        let generator = TerrainGenerator::new(TerrainConfig::default());

        // 1. 纯 liquid 编辑与撤销不推进表面版本、不重构 L0 几何、不替换 Arc，同时保留液体摘要语义。
        {
            let mut streamer =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            let center = ChunkCoord::new(0, 0, 0);
            streamer.update_focus(center, 1);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            let arc_before = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
            let rev_before = streamer.surface_input_rev(center);
            let _ = streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0);
            let bvh_before = streamer.collider().built_bvh_count();

            let air_voxel = WorldVoxel::new(16, 30, 16);
            let orig_sample = streamer.sample_voxel([16, 30, 16]).unwrap();
            let liquid_sample = VoxelSample {
                liquid: voxel::LiquidId(1),
                ..orig_sample
            };
            assert_ne!(orig_sample.liquid, liquid_sample.liquid);

            let (outcome, undo) = streamer
                .commit_vdb_edits(&[(air_voxel, liquid_sample)])
                .unwrap();
            assert_eq!(outcome.modified_voxels, 1);
            assert!(outcome.dirty_chunks.is_empty());
            assert!(outcome.updated_meshes.is_empty());
            assert_eq!(streamer.surface_input_rev(center), rev_before);
            assert!(
                Arc::ptr_eq(streamer.shared_l0_geometry(center).unwrap(), &arc_before),
                "纯液体编辑不得触发无关 L0 几何重建与 Arc 替换"
            );
            assert_eq!(streamer.collider().built_bvh_count(), bvh_before);
            assert_eq!(
                streamer.sample_voxel([16, 30, 16]).unwrap().liquid,
                voxel::LiquidId(1)
            );
            assert!(
                streamer
                    .query_box_summary([16, 30, 16], [1, 1, 1])
                    .flags
                    .contains(voxel::SummaryFlags::FLUID_ACTIVE)
            );

            let undo_outcome = streamer.apply_vdb_undo(undo).unwrap();
            assert!(undo_outcome.dirty_chunks.is_empty());
            assert!(undo_outcome.updated_meshes.is_empty());
            assert_eq!(streamer.surface_input_rev(center), rev_before);
            assert!(Arc::ptr_eq(
                streamer.shared_l0_geometry(center).unwrap(),
                &arc_before
            ));
            assert_eq!(
                streamer.sample_voxel([16, 30, 16]).unwrap().liquid,
                orig_sample.liquid
            );
        }

        // 2. view == None 时单块 chunk_collision_readiness 与 aabb_collision_readiness 口径严格统一。
        {
            let mut streamer =
                WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
            assert!(streamer.view.is_none());
            let target = ChunkCoord::new(0, 0, 0);
            let inner_min = [7.0, 7.0, 7.0];
            let inner_max = [8.0, 8.0, 8.0];
            assert_eq!(
                streamer.chunk_collision_readiness(target),
                AabbCollisionReadiness::Loading
            );
            assert_eq!(
                streamer.aabb_collision_readiness(inner_min, inner_max),
                AabbCollisionReadiness::Loading
            );

            let _ = streamer.retain_l0_collision(target);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);
            assert_eq!(
                streamer.chunk_collision_readiness(target),
                AabbCollisionReadiness::Ready
            );
            assert_eq!(
                streamer.aabb_collision_readiness(inner_min, inner_max),
                AabbCollisionReadiness::Ready,
                "view=None 且包围盒完全落在已保活块内时，AABB 就绪必须与单块一致返回 Ready"
            );
            assert_eq!(
                streamer.aabb_collision_readiness([15.5, 7.0, 7.0], [16.5, 8.0, 8.0]),
                AabbCollisionReadiness::Loading,
                "view=None 且包围盒跨入未保活邻块时仍必须返回 Loading"
            );
        }
    }

    #[test]
    fn sync_edit_with_coverage_change_builds_new_version_strictly_once() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let cfg = StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 1,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        // WorldStreamer::new 会把初始 max_in_flight_mesh 钳位到 >= 1，须通过 set_in_flight_limits 真正冻结构网。
        streamer.set_in_flight_limits(16, 0);

        let view = LodViewParams {
            camera_pos: [8.0, 12.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 360.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        let target = ChunkCoord::new(0, 0, 0);
        let target_lod = LodCoord::l0(target);
        streamer.update_view(view);
        let mut ev = Vec::new();
        while !streamer.pending_gen.is_empty() || !streamer.in_flight_gen.is_empty() {
            ev.clear();
            streamer.poll(&mut ev);
            if !streamer.in_flight_gen.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(streamer.chunks.contains_key(&target));
        assert!(
            streamer.ready_mesh.contains(&target),
            "max_mesh=0 且全部 27 邻块生成完毕后，target 必须滞留在 ready_mesh 待派发"
        );
        assert!(
            !streamer.active_dirty_l0.contains(&target),
            "首次编辑前 target 尚未进入 active_dirty_l0"
        );
        // 占满视觉背压下的物理保底槽，使 retain_l0_collision(target) 在编辑前保持滞留 ready_mesh，
        // 从而精确验证随后放开并发后 edit_block 期间 reconcile_view 不会抢先派发同版本异步构网。
        let phys_blockers = [ChunkCoord::new(100, 0, 0), ChunkCoord::new(101, 0, 0)];
        for (idx, &b) in phys_blockers.iter().enumerate() {
            streamer.physics_l0_demand.insert(b, PHYSICS_HOLD_MANUAL);
            streamer.in_flight_mesh.insert(
                b,
                InFlightL0Mesh {
                    ticket: 91_000 + idx as u64,
                    input_rev: 0,
                    fault_degraded: false,
                    physics_producer: true,
                },
            );
        }
        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Loading,
            "物理保底槽已满时物理保活 target 应保持 Loading 并维持 ready_mesh 就绪状态"
        );
        assert!(streamer.ready_mesh.contains(&target));
        assert!(streamer.is_l0_collision_retained(target));
        assert!(!streamer.in_flight_mesh.contains_key(&target));

        // 安装构网钩子与门控，随后释放占位并放开构网并发但不调用 poll：
        // 若 edit_block 期间 reconcile_view 抢先向后台派发同版本异步任务，
        // 后台 worker 将触发 gate.on_spawned / on_enter_and_wait，并在放行后造成新版本构网计数变为 2。
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        for b in phys_blockers {
            streamer.physics_l0_demand.remove(&b);
            streamer.in_flight_mesh.remove(&b);
        }
        streamer.set_in_flight_limits(16, 16);

        // 1. 立即首次编辑 target 触发 active_dirty_l0 新增（coverage_changed = true）：
        // 同步热路径必须独占构建新版本严格 1 次，且不向后台并发派发同版本构网。
        let outcome = streamer.edit_block([16, 28, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            streamer.active_dirty_l0.contains(&target),
            "首次编辑后应写入 active_dirty_l0 并触发 coverage_changed"
        );
        assert!(
            !streamer.in_flight_mesh.contains_key(&target),
            "同步编辑已完成新版本构建，严禁并发在后台启动同版本异步构网"
        );
        let shared_after_place = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &shared_after_place))
        );
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared_after_place
        ));

        // 放行并显式等待所有曾被 spawn 的后台 worker（含可能被删票的孤儿任务）真正结束，
        // 随后再驱动主状态机收敛，确保新版本构网计数严格为 1。
        gate.release();
        gate.wait_all_sent();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        gate.wait_all_sent();
        assert_eq!(
            gate.spawned_count(),
            0,
            "同步编辑与覆盖变更期间绝不可向后台派发同一新版本的异步构网任务"
        );
        assert_eq!(
            hook.build_count(target),
            1,
            "所有已派发后台任务实际结束后，新版本构网计数必须严格为 1"
        );

        // 2. 再次编辑回原空气块触发 active_dirty_l0 折叠（再次 coverage_changed = true）：
        // 新版本同样必须严格只构建 1 次。
        let outcome_clear = streamer.edit_block([16, 28, 16], VoxelSample::AIR.block);
        assert_eq!(outcome_clear.modified_voxels, 1);
        assert!(!streamer.in_flight_mesh.contains_key(&target));
        gate.wait_all_sent();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        gate.wait_all_sent();
        assert_eq!(gate.spawned_count(), 0);
        assert_eq!(hook.build_count(target), 2);
    }

    #[test]
    fn retained_stale_delivered_cold_edit_and_immediate_foldback_emits_fresh_visual_event() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

        let near_view = LodViewParams {
            camera_pos: [8.0, 12.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 360.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        let far_view = LodViewParams {
            camera_pos: [72.0, 12.0, 8.0],
            ..near_view
        };

        streamer.update_view(near_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 1. 冻结构网并切远，使非空冷 L0 块进入 stale_delivered（体素已卸、视觉仍在屏等待粗化）。
        streamer.set_in_flight_limits(16, 0);
        streamer.update_view(far_view);
        ev.clear();
        streamer.poll(&mut ev);

        let candidate = streamer
            .stale_delivered
            .iter()
            .copied()
            .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
            .find(|&c| {
                !streamer.chunks.contains_key(&c)
                    && streamer.delivered[0].contains(&c)
                    && streamer
                        .l0_geometries
                        .get(&c)
                        .is_some_and(|s| !s.geometry.is_empty())
            })
            .expect("应存在处于 stale_delivered 的非空冷 L0 块");
        let candidate_lod = LodCoord::l0(candidate);
        let old_geom = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());

        // 2. 物理保活后对该冷块执行冷编辑，随后立刻回折回 near_view 并放开构网。
        assert_eq!(
            streamer.retain_l0_collision(candidate),
            AabbCollisionReadiness::Ready
        );
        let orig = candidate.origin_voxel().unwrap();
        let edit_v = WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16);
        let _ = streamer
            .commit_vdb_edits(&[(edit_v, brick_sample)])
            .unwrap();
        let fresh_geom = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());
        assert!(!Arc::ptr_eq(&old_geom, &fresh_geom));

        streamer.update_view(near_view);
        streamer.set_in_flight_limits(16, 16);
        let mut foldback_events = Vec::new();
        streamer.wait_until_idle(&mut foldback_events);

        // 3. 核验前端实际收到的视觉事件流：必须收到 candidate 的最新几何事件，绝不可停留在编辑前旧网格。
        let mut last_visual_geom: Option<Arc<SurfaceGeometry>> = None;
        for event in &foldback_events {
            match event {
                WorldEvent::MeshReady { coord, geometry } if *coord == candidate_lod => {
                    last_visual_geom = Some(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in &batch.install {
                        if *coord == candidate_lod {
                            last_visual_geom = Some(Arc::clone(geometry));
                        }
                    }
                }
                _ => {}
            }
        }
        let emitted = last_visual_geom.expect(
            "物理保活的 stale_delivered 块冷编辑并立即回折后，必须向渲染层发出最新视觉更新事件",
        );
        assert!(
            Arc::ptr_eq(&emitted, &fresh_geom),
            "发出的视觉几何必须与冷编辑后的最新共享几何完全同源，而非旧几何"
        );
        assert!(!Arc::ptr_eq(&emitted, &old_geom));
        assert!(streamer.is_delivered(candidate_lod));
        assert!(streamer.is_idle());
    }

    #[test]
    fn readonly_cold_sample_fault_while_pending_gen_converges_closure_and_reports_faulted() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let center = ChunkCoord::new(0, 0, 0);
        let bad = ChunkCoord::new(1, 0, 0);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_readonly_fault_pending_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(bad, Arc::new(generator.generate_chunk(bad)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(&dir.0, bad, b"VDCK_READONLY_FAULT");

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let cfg = StreamerConfig {
            max_in_flight_gen: 1,
            max_in_flight_mesh: 4,
            unload_hysteresis: 0,
            max_lod: 0,
        };
        let mut streamer = WorldStreamer::with_storage(generator, cfg, storage);
        streamer.update_focus(center, 1);

        // max_gen=1 时 center(dist=0) 先占满唯一 Gen 槽，bad(dist=1) 必然仍在 pending_gen 排队。
        assert!(
            streamer.pending_gen_set.contains(&bad),
            "bad 应尚在 pending_gen 中等待加载"
        );
        assert!(
            !streamer.faulted_chunks.contains_key(&bad),
            "调用只读冷查询前 streamer 尚未感知 bad 损坏"
        );

        // 通过 &self 只读冷查询率先发现坏盘：storage 登记 faulted_chunks 并递增 faulted_seq。
        assert!(
            streamer.sample_chunk(bad).is_none(),
            "只读冷查询 bad 遇底层坏盘必须返回 None 并记录故障"
        );

        // 随后驱动收敛：不得因 pending_gen 静默跳过而导致闭包/needs_mesh 永久滞留或 wait_until_idle 卡死。
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(
            streamer.is_idle(),
            "只读发现坏盘后调度器必须干净收敛至 idle"
        );
        assert!(streamer.pending_gen.is_empty());
        assert!(streamer.pending_gen_set.is_empty());
        assert!(streamer.needs_mesh.is_empty());
        assert!(streamer.ready_mesh.is_empty());
        assert!(streamer.l0_mesh_closures.is_empty());
        assert!(streamer.supply_refcounts.is_empty());
        assert!(streamer.l0_supply_chunks.is_empty());
        assert!(streamer.faulted_chunks.contains_key(&bad));
        assert!(streamer.is_chunk_faulted(bad));
        assert_eq!(
            streamer.chunk_collision_readiness(bad),
            AabbCollisionReadiness::Faulted
        );
        assert_eq!(
            streamer.chunk_collision_readiness(center),
            AabbCollisionReadiness::Faulted,
            "受坏邻块影响的中心块必须显式报告 Faulted"
        );
        assert!(!streamer.collider().contains(bad));
        assert!(!streamer.collider().contains(center));
        assert!(!streamer.l0_geometries.contains_key(&center));
        assert!(
            streamer.is_delivered(LodCoord::l0(center)),
            "受坏邻块影响的中心块降级视觉应正常收敛交付"
        );
        streamer.shutdown().unwrap();
    }

    #[test]
    fn active_pending_mesh_swap_invalidated_by_cold_neighbor_edit_never_substitutes_empty_geometry()
    {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let make_view = |cam_x: f32| LodViewParams {
            camera_pos: [cam_x, 8.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 2,
            quality: LodQuality::Medium,
            root_radius: 2,
        };

        // 1. 探测 L1->L0 细化相变场景 (pose_coarse -> pose_fine, anc, nb)，确保 anc 下存在非空 L0 子块 A。
        let mut probe = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));
        probe.update_view(make_view(8.0));
        let mut ev = Vec::new();
        probe.wait_until_idle(&mut ev);

        let mut scenario = None;
        let mut prev_pos = 8.0_f32;
        for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
            let prev_cut = probe.lod_tree.desired().clone();
            let prev_specs = probe.delivered_lod_specs.clone();
            probe.update_view(make_view(next_pos));
            ev.clear();
            probe.wait_until_idle(&mut ev);
            'find_pair: for &anc in &prev_cut {
                if anc.level != 1 || probe.is_desired(anc) {
                    continue;
                }
                for (face, dir) in TRANSITION_FACE_DIRS {
                    let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                        continue;
                    };
                    let nb = LodCoord::new(1, nb_c);
                    let opp = opposite_face(face);
                    if prev_cut.contains(&nb)
                        && probe.is_desired(nb)
                        && let Some(&old_s) = prev_specs.get(&nb)
                        && let Some(&new_s) = probe.delivered_lod_specs.get(&nb)
                        && (old_s.faces & opp.bit()) == 0
                        && (new_s.faces & opp.bit()) != 0
                        && anc.children().into_iter().all(|c| probe.is_desired(c))
                        && anc.children().into_iter().any(|c| {
                            probe
                                .shared_l0_geometry(c.coord)
                                .is_some_and(|g| !g.is_empty())
                        })
                    {
                        scenario = Some((prev_pos, next_pos, anc, nb, new_s));
                        break 'find_pair;
                    }
                }
            }
            if scenario.is_some() {
                break;
            }
            prev_pos = next_pos;
        }
        let (pose_coarse, pose_fine, anc, nb, new_nb_spec) =
            scenario.expect("必须能找到含非空 L0 子块的 L1->L0 细化场景");

        let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = probe
            .lod_tree
            .desired()
            .iter()
            .copied()
            .filter(|lod| lod.level == 0)
            .filter_map(|c| {
                probe
                    .shared_l0_geometry(c.coord)
                    .map(|g| (c, Arc::clone(g)))
            })
            .collect();
        let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
            .delivered_lod_specs
            .iter()
            .map(|(&lod, &spec)| {
                let geom = probe
                    .mesh_cache
                    .get(lod, spec)
                    .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
                (lod, spec, geom)
            })
            .collect();

        // 2. 在新流式器收敛至 pose_coarse，预热 pose_fine 的 L0 与粗块缓存，
        //    冻结构网后切至 pose_fine（首次 poll 前）直接获得安装非空冷块 A 并卸载父块 anc 的待发 MeshSwap。
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));
        streamer.update_view(make_view(pose_coarse));
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        streamer.mesh_cache.clear();
        for (c, g) in &anc_l0_geoms {
            if !streamer.is_delivered(*c) {
                let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
                streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
            }
        }
        for (lod, spec, geom) in fine_lod_geoms {
            if !streamer.is_delivered(lod) || streamer.delivered_lod_specs.get(&lod) != Some(&spec)
            {
                streamer.mesh_cache.insert(lod, spec, geom);
            }
        }

        streamer.set_in_flight_limits(1, 0);
        streamer.update_view(make_view(pose_fine));

        let (target_a, parent_p, old_a_arc) = streamer
            .pending_events
            .iter()
            .find_map(|e| {
                let WorldEvent::MeshSwap(batch) = e else {
                    return None;
                };
                if !batch.unload.contains(&anc) {
                    return None;
                }
                batch.install.iter().find_map(|(lod, geom)| {
                    if lod.level == 0
                        && !geom.is_empty()
                        && !streamer.chunks.contains_key(&lod.coord)
                        && !streamer.is_l0_collision_retained(lod.coord)
                        && lod.parent() == anc
                    {
                        Some((lod.coord, anc, Arc::clone(geom)))
                    } else {
                        None
                    }
                })
            })
            .expect("缓存细化后首次 poll 前应存在安装非空冷 L0 块 A 且卸载父块 P 的待发 MeshSwap");
        let target_lod = LodCoord::l0(target_a);

        // 3. 维持原视图 pose_fine 与构网冻结，冷编辑 A 的相邻边界（+X 邻块 x=0 紧贴边界），使 A 失效且仍未驻留、无保活。
        let orig = target_a.origin_voxel().unwrap();
        let neighbor_border_voxel = WorldVoxel::new(orig[0] + 32, orig[1] + 28, orig[2] + 16);
        assert_ne!(
            ChunkCoord::from_world_voxel(
                neighbor_border_voxel.x,
                neighbor_border_voxel.y,
                neighbor_border_voxel.z
            ),
            target_a
        );
        let _ = streamer
            .commit_vdb_edits(&[(neighbor_border_voxel, brick_sample)])
            .unwrap();
        assert!(!streamer.chunks.contains_key(&target_a));
        assert!(!streamer.is_l0_collision_retained(target_a));

        // 4. 在构网仍冻结时 poll：绝不可发出把活跃块 A 冒充为 empty_geometry 并卸载父块 P 的 MeshSwap！
        let mut frozen_events = Vec::new();
        streamer.poll(&mut frozen_events);
        for event in frozen_events.iter().chain(streamer.pending_events.iter()) {
            if let WorldEvent::MeshSwap(batch) = event {
                let has_empty_a = batch
                    .install
                    .iter()
                    .any(|(lod, g)| *lod == target_lod && g.is_empty());
                assert!(
                    !has_empty_a,
                    "活跃切面中的未就绪块 A 绝不可被替换成 empty_geometry 随 MeshSwap 发出造成画面空洞"
                );
                let has_stale_a = batch
                    .install
                    .iter()
                    .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &old_a_arc));
                assert!(!has_stale_a, "失效待发 MeshSwap 中不得继续发送旧几何");
                assert!(
                    !batch.unload.contains(&parent_p),
                    "块 A 新几何未就绪前，粗父块 P 绝不得被提前卸载"
                );
            }
        }
        assert!(
            streamer.is_delivered(parent_p),
            "待发 MeshSwap 回退暂存后，粗父块 P 必须保持在屏覆盖无空洞"
        );
        assert!(
            !streamer.is_delivered(target_lod),
            "构网冻结期间未就绪块 A 不得提前标记为已交付"
        );

        // 5. 解除构网冻结并收敛：A 异步重算齐备后，必须原子换挡安装有效非空新 A 并卸载粗父块 P。
        streamer.set_in_flight_limits(16, 16);
        let mut final_events = Vec::new();
        streamer.wait_until_idle(&mut final_events);

        assert!(streamer.is_idle());
        assert!(streamer.is_delivered(target_lod));
        assert!(
            !streamer.is_delivered(parent_p),
            "新几何齐备完成原子换挡后，粗父块 P 必须正常卸载"
        );
        assert_eq!(
            streamer.delivered_lod_specs.get(&nb),
            Some(&new_nb_spec),
            "随批次一同回退的邻块 nb 在重新换挡后必须恢复至最新 TransitionSpec"
        );
        let final_shared = Arc::clone(
            streamer
                .shared_l0_geometry(target_a)
                .expect("收敛后 A 必须拥有完整有效共享几何"),
        );
        assert!(!final_shared.is_empty());
        assert!(Arc::ptr_eq(
            streamer.collider().get(target_a).unwrap().geometry(),
            &final_shared
        ));

        let saw_atomic_swap = final_events.iter().any(|e| match e {
            WorldEvent::MeshSwap(batch) => {
                batch.unload.contains(&parent_p)
                    && batch
                        .install
                        .iter()
                        .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &final_shared))
            }
            _ => false,
        });
        assert!(
            saw_atomic_swap,
            "异步结果齐备后必须重新发出安装最新非空 A 并卸载粗父块 P 的原子 MeshSwap"
        );
    }

    #[test]
    fn sync_vdb_edit_touching_unloaded_retained_corrupt_neighbor_faults_without_panic() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let focus = ChunkCoord::new(0, 0, 0);
        let healthy_b = ChunkCoord::new(1, 0, 0);
        let bad_a = ChunkCoord::new(2, 0, 0);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_sync_edit_center_fault_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(bad_a, Arc::new(generator.generate_chunk(bad_a)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(
            &dir.0,
            bad_a,
            b"VDCK_CENTER_FAULT_SYNC",
        );

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let cfg = StreamerConfig {
            max_in_flight_gen: 1,
            max_in_flight_mesh: 4,
            unload_hysteresis: 0,
            max_lod: 0,
        };
        let mut streamer =
            WorldStreamer::with_storage(generator, cfg, storage).with_content(Arc::clone(&content));
        streamer.update_focus(focus, 2);

        // 首次 poll 前唯一生成槽已被更近的 focus=(0,0,0) 占住，对视觉需求内的坏块 A 保活仍应为 Loading。
        assert!(streamer.is_desired_l0(bad_a));
        assert!(!streamer.chunks.contains_key(&bad_a));
        assert_eq!(
            streamer.retain_l0_collision(bad_a),
            AabbCollisionReadiness::Loading,
            "唯一生成槽被更近健康块占住时，首次 poll 前保活坏块 A 应处于 Loading"
        );
        assert!(!streamer.is_chunk_faulted(bad_a));

        // 立即对健康块 B=(1,0,0) 紧贴 A 的边界世界体素 (63,28,16) 经 VDB 放砖：
        // A 因保活且为边界脏块进入同步重建目标，首次读盘失败缺中心块时绝不可进入构网提取或 panic。
        let border_in_b = WorldVoxel::new(63, 28, 16);
        assert_eq!(
            ChunkCoord::from_world_voxel(border_in_b.x, border_in_b.y, border_in_b.z),
            healthy_b
        );
        let (outcome, _undo) = streamer
            .commit_vdb_edits(&[(border_in_b, brick_sample)])
            .expect("对健康块 B 写入不得报错");
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            streamer.is_chunk_faulted(bad_a),
            "同步重建首次读坏中心块 A 后必须立即登记为故障"
        );

        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_idle(), "故障后流式调度队列必须完整收敛至 idle");
        assert!(streamer.pending_gen.is_empty());
        assert!(streamer.pending_gen_set.is_empty());
        assert!(streamer.needs_mesh.is_empty());
        assert!(streamer.ready_mesh.is_empty());
        assert!(streamer.l0_mesh_closures.is_empty());
        assert!(streamer.supply_refcounts.is_empty());
        assert!(streamer.l0_supply_chunks.is_empty());
        assert_eq!(
            streamer.chunk_collision_readiness(bad_a),
            AabbCollisionReadiness::Faulted,
            "坏块 A 必须显式报告 Faulted"
        );
        assert_eq!(
            streamer.chunk_collision_readiness(healthy_b),
            AabbCollisionReadiness::Faulted,
            "邻接坏块 A 的健康块 B 必须显式报告 Faulted"
        );
        assert!(!streamer.collider().contains(bad_a));
        assert!(!streamer.collider().contains(healthy_b));
        assert!(!streamer.l0_geometries.contains_key(&bad_a));
        assert!(!streamer.l0_geometries.contains_key(&healthy_b));
        assert!(streamer.is_delivered(LodCoord::l0(bad_a)));
        assert!(streamer.is_delivered(LodCoord::l0(healthy_b)));
        streamer.shutdown().unwrap();
    }

    #[test]
    fn rollback_pending_mesh_swap_preserves_l1_neighbor_edit_refresh_geometry() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let make_view = |cam_x: f32| LodViewParams {
            camera_pos: [cam_x, 8.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 2,
            quality: LodQuality::Medium,
            root_radius: 2,
        };

        // 1. 探测 L1->L0 细化相变场景，并确定 anc 与切换 TransitionSpec 的 L1 邻块 nb 之间的接壤方向 dir。
        let mut probe = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));
        probe.update_view(make_view(8.0));
        let mut ev = Vec::new();
        probe.wait_until_idle(&mut ev);

        let mut scenario = None;
        let mut prev_pos = 8.0_f32;
        for next_pos in [24.0_f32, 40.0, 56.0, 72.0] {
            let prev_cut = probe.lod_tree.desired().clone();
            let prev_specs = probe.delivered_lod_specs.clone();
            probe.update_view(make_view(next_pos));
            ev.clear();
            probe.wait_until_idle(&mut ev);
            'find_pair: for &anc in &prev_cut {
                if anc.level != 1 || probe.is_desired(anc) {
                    continue;
                }
                for (face, dir) in TRANSITION_FACE_DIRS {
                    let Some(nb_c) = anc.coord.offset(dir[0], dir[1], dir[2]) else {
                        continue;
                    };
                    let nb = LodCoord::new(1, nb_c);
                    let opp = opposite_face(face);
                    let has_border_child = anc.children().into_iter().any(|c| {
                        let touches_nb = (dir[0] == 0 || (c.coord.x & 1) == i64::from(dir[0] > 0))
                            && (dir[1] == 0 || (c.coord.y & 1) == i64::from(dir[1] > 0))
                            && (dir[2] == 0 || (c.coord.z & 1) == i64::from(dir[2] > 0));
                        touches_nb
                            && probe.is_desired(c)
                            && probe
                                .shared_l0_geometry(c.coord)
                                .is_some_and(|g| !g.is_empty())
                    });
                    if prev_cut.contains(&nb)
                        && probe.is_desired(nb)
                        && let Some(&old_s) = prev_specs.get(&nb)
                        && let Some(&new_s) = probe.delivered_lod_specs.get(&nb)
                        && (old_s.faces & opp.bit()) == 0
                        && (new_s.faces & opp.bit()) != 0
                        && anc.children().into_iter().all(|c| probe.is_desired(c))
                        && has_border_child
                    {
                        scenario = Some((prev_pos, next_pos, anc, nb, dir, new_s));
                        break 'find_pair;
                    }
                }
            }
            if scenario.is_some() {
                break;
            }
            prev_pos = next_pos;
        }
        let (pose_coarse, pose_fine, anc, nb, dir, new_nb_spec) =
            scenario.expect("必须能找到含接壤冷 L0 子块的 L1->L0 细化场景");

        let anc_l0_geoms: Vec<(LodCoord, Arc<SurfaceGeometry>)> = probe
            .lod_tree
            .desired()
            .iter()
            .copied()
            .filter(|lod| lod.level == 0)
            .filter_map(|c| {
                probe
                    .shared_l0_geometry(c.coord)
                    .map(|g| (c, Arc::clone(g)))
            })
            .collect();
        let fine_lod_geoms: Vec<(LodCoord, TransitionSpec, Arc<SurfaceGeometry>)> = probe
            .delivered_lod_specs
            .iter()
            .map(|(&lod, &spec)| {
                let geom = probe
                    .mesh_cache
                    .get(lod, spec)
                    .unwrap_or_else(|| Arc::clone(&probe.empty_geometry));
                (lod, spec, geom)
            })
            .collect();

        // 2. 在新流式器预热缓存、冻结构网并切至 pose_fine，获得同时安装冷 L0 A 与 UpdateSpec(nb) 的待发 MeshSwap。
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));
        streamer.update_view(make_view(pose_coarse));
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        streamer.mesh_cache.clear();
        for (c, g) in &anc_l0_geoms {
            if !streamer.is_delivered(*c) {
                let stamp = streamer.authoritative_complete_stamp(c.coord).unwrap();
                streamer.mesh_cache.insert_l0(c.coord, stamp, Arc::clone(g));
            }
        }
        for (lod, spec, geom) in fine_lod_geoms {
            if !streamer.is_delivered(lod) || streamer.delivered_lod_specs.get(&lod) != Some(&spec)
            {
                streamer.mesh_cache.insert(lod, spec, geom);
            }
        }

        streamer.set_in_flight_limits(1, 0);
        streamer.update_view(make_view(pose_fine));

        let (target_a, old_nb_geom) = streamer
            .pending_events
            .iter()
            .find_map(|e| {
                let WorldEvent::MeshSwap(batch) = e else {
                    return None;
                };
                if !batch.unload.contains(&anc) {
                    return None;
                }
                let nb_geom = batch
                    .install
                    .iter()
                    .find_map(|(lod, g)| (*lod == nb).then(|| Arc::clone(g)))?;
                let child_a = batch.install.iter().find_map(|(lod, geom)| {
                    let touches_nb = (dir[0] == 0 || (lod.coord.x & 1) == i64::from(dir[0] > 0))
                        && (dir[1] == 0 || (lod.coord.y & 1) == i64::from(dir[1] > 0))
                        && (dir[2] == 0 || (lod.coord.z & 1) == i64::from(dir[2] > 0));
                    if lod.level == 0
                        && touches_nb
                        && !geom.is_empty()
                        && !streamer.chunks.contains_key(&lod.coord)
                        && !streamer.is_l0_collision_retained(lod.coord)
                        && lod.parent() == anc
                    {
                        Some(lod.coord)
                    } else {
                        None
                    }
                })?;
                Some((child_a, nb_geom))
            })
            .expect(
                "缓存细化后应存在同时包含接壤冷 L0 子块 A 与邻块 nb UpdateSpec 的待发 MeshSwap",
            );

        // 3. 保持 A 未就绪，在 nb 内紧贴 A 的边界放砖，并同批在 nb 内修改足以改变 nb 几何表面的体素。
        let a_orig = target_a.origin_voxel().unwrap();
        let axis_coord = |origin: i64, d: i64| -> i64 {
            if d > 0 {
                origin + 32
            } else if d < 0 {
                origin - 1
            } else {
                origin + 16
            }
        };
        let border_in_nb = WorldVoxel::new(
            axis_coord(a_orig[0], dir[0]),
            if dir[1] == 0 {
                a_orig[1] + 28
            } else {
                axis_coord(a_orig[1], dir[1])
            },
            axis_coord(a_orig[2], dir[2]),
        );
        let border_chunk =
            ChunkCoord::from_world_voxel(border_in_nb.x, border_in_nb.y, border_in_nb.z);
        assert_eq!(
            LodCoord::l0(border_chunk).parent(),
            nb,
            "边界编辑体素必须位于 L1 邻块 nb 内"
        );
        assert_ne!(border_chunk, target_a);

        // 同批再在 nb 中心附近放置一块 2×2×2 硬方块（L1 阈值为 1，必改变 nb 表面几何）。
        let nb_orig = nb.origin_voxel().unwrap();
        let mut edits = vec![(border_in_nb, brick_sample)];
        for dz in 0..2_i64 {
            for dy in 0..2_i64 {
                for dx in 0..2_i64 {
                    let v = WorldVoxel::new(
                        nb_orig[0] + 30 + dx,
                        nb_orig[1] + 54 + dy,
                        nb_orig[2] + 30 + dz,
                    );
                    assert_eq!(
                        LodCoord::l0(ChunkCoord::from_world_voxel(v.x, v.y, v.z)).parent(),
                        nb
                    );
                    edits.push((v, brick_sample));
                }
            }
        }
        let (outcome, _undo) = streamer.commit_vdb_edits(&edits).unwrap();
        assert!(outcome.modified_voxels >= 1);
        assert!(!streamer.chunks.contains_key(&target_a));
        assert!(!streamer.is_l0_collision_retained(target_a));

        // 验证回退换批栅栏生效，且绝未把编辑前旧 nb 复活回 staged_meshes。
        assert!(
            streamer.is_delivered(anc),
            "冷子块 A 未就绪时粗父块 anc 必须保持在屏覆盖"
        );
        assert!(
            streamer.lod_overlay.has_refresh(nb),
            "受本批编辑影响的粗邻块 nb 必须保持待刷新标记"
        );
        assert!(
            !streamer.staged_meshes.contains_key(&nb),
            "rollback_pending_mesh_swap 严禁把已需刷新的旧 nb 复活回 staged_meshes"
        );

        // 4. 解除构网冻结并收敛：验证最终交付给渲染层的 nb 几何与按新输入重建的预期几何完全一致。
        streamer.set_in_flight_limits(16, 16);
        let mut final_events = Vec::new();
        streamer.wait_until_idle(&mut final_events);

        assert!(streamer.is_idle());
        assert!(streamer.is_delivered(LodCoord::l0(target_a)));
        assert!(!streamer.is_delivered(anc));
        assert_eq!(
            streamer.delivered_lod_specs.get(&nb),
            Some(&new_nb_spec),
            "收敛后 nb 的 TransitionSpec 必须更新为最新值"
        );

        let mut delivered_nb_geom: Option<Arc<SurfaceGeometry>> = None;
        for event in &final_events {
            match event {
                WorldEvent::MeshReady { coord, geometry } if *coord == nb => {
                    delivered_nb_geom = Some(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in &batch.install {
                        if *coord == nb {
                            delivered_nb_geom = Some(Arc::clone(geometry));
                        }
                    }
                }
                _ => {}
            }
        }
        let delivered_nb =
            delivered_nb_geom.expect("收敛事件流中必须包含邻块 nb 经刷新后交付的最新表面几何");

        // 直接按最新输入与 new_nb_spec 重建预期 nb 几何，逐顶点、逐索引比对验证（不能只断言 spec）。
        let overlay_job = streamer
            .lod_overlay
            .prepare_lod_job(nb, streamer.storage.as_ref());
        assert!(
            overlay_job.is_some(),
            "nb 内存在最新编辑脏块，必须命中 LodOverlayJob"
        );
        let mut gs = WorldgenScratch::default();
        let mut ms = SurfaceScratch::default();
        let mut expected_nb = SurfaceGeometry::default();
        let faulted = LodOverlayJob::run_or_procedural(
            overlay_job,
            &generator,
            nb,
            &mut gs,
            &mut ms,
            new_nb_spec,
            &mut expected_nb,
        );
        assert!(faulted.is_empty());
        assert!(
            expected_nb.vertices != old_nb_geom.vertices
                || expected_nb.indices != old_nb_geom.indices,
            "测试前置校验：本批编辑必须确实改变 nb 的表面几何"
        );
        assert_eq!(
            delivered_nb.vertices, expected_nb.vertices,
            "最终交付的 nb 顶点数据必须与最新编辑输入重建结果逐顶点完全一致"
        );
        assert_eq!(
            delivered_nb.indices, expected_nb.indices,
            "最终交付的 nb 索引数据必须与最新编辑输入重建结果完全一致"
        );
        assert_eq!(
            delivered_nb.enclosed_underground,
            expected_nb.enclosed_underground
        );
    }

    #[test]
    fn pure_water_and_cleared_air_are_ready_without_freeze_while_solid_stays_distinct() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let ocean_gen = TerrainGenerator::new(TerrainConfig {
            seed: 19,
            base_height: -80,
            relief: 8.0,
            sea_level: 80,
            caves: false,
        });
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_m8_32_water_cleared_air_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(ocean_gen.config().seed))
                .unwrap(),
        );
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let mut streamer =
            WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), storage)
                .with_content(content);

        // 1. 无视觉视锥下，纯空气与均匀纯水均直接 Ready 且零保活，均匀实心岩仍保持区分（不归入无表面快路径）。
        let sky_cc = ChunkCoord::new(0, 4, 0);
        let water_cc = ChunkCoord::new(0, 0, 0);
        let solid_cc = ChunkCoord::new(0, -6, 0);
        assert_eq!(
            streamer.chunk_collision_readiness(sky_cc),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(
            streamer.chunk_collision_readiness(water_cc),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(
            streamer.chunk_collision_readiness(solid_cc),
            AabbCollisionReadiness::Loading,
            "均匀实心岩不得与纯水混淆归入无表面快路径"
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
            AabbCollisionReadiness::Ready,
            "均匀纯水区步行扫掠必须立即 Ready 绝不冻结"
        );
        assert_eq!(streamer.walk_collision_retained_count(), 0);
        let water_ray = streamer.raycast_aim([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
        assert_eq!(water_ray.readiness, AabbCollisionReadiness::Ready);
        assert!(water_ray.hit.is_none());
        assert_eq!(streamer.raycast_collision_retained_count(), 0);
        assert!(streamer.is_idle());

        // 2. 已清空空域：在空天块放置砖块产生脏表面时转为 Loading，清除回纯空气后即使保留持久化脏索引仍立即 Ready。
        let sky_orig = sky_cc.origin_voxel().unwrap();
        let brick_voxel = WorldVoxel::new(sky_orig[0] + 8, sky_orig[1] + 8, sky_orig[2] + 8);
        let (_, undo) = streamer
            .commit_vdb_edits(&[(
                brick_voxel,
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        assert!(streamer.has_persisted_dirty(sky_cc));
        assert_eq!(
            streamer.chunk_collision_readiness(sky_cc),
            AabbCollisionReadiness::Loading,
            "空天块存在未折叠脏表面时不得判为无表面 Ready"
        );

        let _ = streamer.apply_vdb_undo(undo).unwrap();
        assert!(
            streamer.has_persisted_dirty(sky_cc),
            "清空回纯空气后持久化脏索引仍保留"
        );
        assert_eq!(
            streamer.chunk_collision_readiness(sky_cc),
            AabbCollisionReadiness::Ready,
            "已清空回纯空气的空域不得因历史持久化脏索引而冻结"
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.0, 68.0, 7.0], [9.0, 71.0, 9.0]),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(streamer.walk_collision_retained_count(), 0);

        // 3. 故障最高优先级：邻域存在故障块时，即使本体处于纯水/纯空气也必须返回 Faulted。
        let water_nb = ChunkCoord::new(1, 0, 0);
        streamer
            .faulted_chunks
            .insert(water_nb, "injected water neighbor fault".to_owned());
        assert_eq!(
            streamer.chunk_collision_readiness(water_cc),
            AabbCollisionReadiness::Faulted
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
            AabbCollisionReadiness::Faulted
        );

        drop(streamer);
    }

    #[test]
    fn walk_on_demand_collision_under_coarse_visual_loads_shared_l0_without_lod_split_and_releases_on_leave()
     {
        let flat_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 8,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let mut streamer = WorldStreamer::new(
            flat_gen,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );

        // 视觉相机悬停在远方，确保目标地表块 (0, 0, 0) 严格处于粗视觉节点覆盖下（非 L0）。
        let target = ChunkCoord::new(0, 0, 0);
        let coarse_view = LodViewParams {
            camera_pos: [240.0, 120.0, 240.0],
            camera_forward: [-1.0, -0.5, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(coarse_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !streamer.is_desired_l0(target),
            "测试前置：目标地表块必须由粗视觉节点覆盖而非视觉 L0"
        );
        assert!(!streamer.collider().contains(target));
        let desired_before: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();

        // 1. 步行扫掠覆盖目标地表：用 L0MeshPauseGate 确定性冻结构建期，验证返回 Loading 防止穿透。
        let sweep_min = [7.4, 3.6, 7.4];
        let sweep_max = [8.6, 6.2, 8.6];
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        assert_eq!(
            streamer.prepare_walk_collision_aabb(sweep_min, sweep_max),
            AabbCollisionReadiness::Loading
        );
        assert!(streamer.is_l0_collision_retained(target));
        assert!(streamer.walk_collision_retained_count() >= 1);

        // 2. 放开后台构网收敛：必须写入碰撞器与共享槽，且全程不修改视觉 LodTree、不发出任何视觉网格换挡事件。
        ev.clear();
        gate.release();
        streamer.wait_until_idle(&mut ev);
        let visual_mesh_events = ev
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    WorldEvent::MeshReady { .. }
                        | WorldEvent::MeshSwap(_)
                        | WorldEvent::MeshUnloaded(_)
                )
            })
            .count();
        assert_eq!(
            visual_mesh_events, 0,
            "按需物理 L0 供给严禁触发任何视觉网格交付/换挡/卸载事件"
        );
        let desired_after: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
        assert_eq!(
            desired_after, desired_before,
            "按需物理 L0 供给严禁修改视觉 LodTree 或触发 2:1 平衡扩散"
        );
        assert!(!streamer.is_desired_l0(target));

        assert_eq!(
            streamer.prepare_walk_collision_aabb(sweep_min, sweep_max),
            AabbCollisionReadiness::Ready
        );
        assert!(streamer.collider().contains(target));
        let shared = streamer
            .shared_l0_geometry(target)
            .expect("就绪后应写入共享 L0 几何槽");
        assert!(!shared.is_empty());

        // 真实角色胶囊步进落在 y=4.0m 地表，绝不穿透。
        let mut ch = crate::CharacterState::new([8.0, 5.2, 8.0]);
        for _ in 0..90 {
            crate::step_character(
                &mut ch,
                crate::CharacterInput::default(),
                1.0 / 60.0,
                streamer.collider(),
            );
        }
        assert!(ch.grounded, "角色应稳定站立在按需供给的 L0 碰撞地表上");
        assert!(
            (ch.feet_pos[1] - 4.0).abs() < 0.08,
            "角色不得穿透地表，feet_y={}",
            ch.feet_pos[1]
        );

        // 3. 步行扫掠移入纯空气高空离开目标块：及时释放保活与碰撞体（不演变为常驻物理球）。
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.4, 80.0, 7.4], [8.6, 82.0, 8.6]),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(streamer.walk_collision_retained_count(), 0);
        assert!(!streamer.is_l0_collision_retained(target));
        assert!(
            !streamer.collider().contains(target),
            "离开查询范围且视觉未持有时必须及时释放碰撞体"
        );
    }

    #[test]
    fn raycast_aim_truncates_on_unready_or_faulted_near_wall_supplies_on_demand_and_skips_surface_free()
     {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let flat_gen = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            sea_level: -128,
            caves: false,
            ..TerrainConfig::default()
        });
        let mut streamer = WorldStreamer::new(
            flat_gen,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        )
        .with_content(content);

        // 在空天 y=48m 构造两堵平行的砖墙：
        // - 近墙位于 near=(0, 3, 0) 的 x=12m（voxel x=24）
        // - 后墙位于 far=(1, 3, 0) 的 x=18m（voxel x=36）
        // 射线起点 [9.0, 52.0, 8.0] 沿 +X 射程 12m（覆盖 x in [9, 21]）。
        let near = ChunkCoord::new(0, 3, 0);
        let far = ChunkCoord::new(1, 3, 0);
        let mut wall_edits = Vec::new();
        for vy in 100..=108_i64 {
            for vz in 12..=20_i64 {
                wall_edits.push((
                    WorldVoxel::new(24, vy, vz),
                    VoxelSample {
                        block: brick,
                        ..VoxelSample::AIR
                    },
                ));
                wall_edits.push((
                    WorldVoxel::new(36, vy, vz),
                    VoxelSample {
                        block: brick,
                        ..VoxelSample::AIR
                    },
                ));
            }
        }
        let _ = streamer.commit_vdb_edits(&wall_edits).unwrap();

        // 仅让后墙 far 就绪（手动保活），近墙 near 保持未加载且暂停构网。
        let _ = streamer.retain_l0_collision(far);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.collider().contains(far));
        assert!(!streamer.collider().contains(near));

        // 1. 射线遇到未就绪近墙：用 L0MeshPauseGate 确定性暂停近墙构网，验证截断拒绝采纳后墙命中并触发近墙按需供给。
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(near);
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        let origin = [9.0, 52.25, 8.25];
        let dir = [1.0, 0.0, 0.0];
        let blocked = streamer.raycast_aim(origin, dir, 12.0);
        assert_eq!(
            blocked.readiness,
            AabbCollisionReadiness::Loading,
            "近墙未就绪时必须返回 Loading"
        );
        assert!(
            blocked.hit.is_none(),
            "近墙未就绪时严禁穿透截断点误选已就绪后墙，实际 hit={:?}",
            blocked.hit
        );
        assert!(
            streamer.is_l0_collision_retained(near),
            "射线截断同时必须触发近墙按需 L0 碰撞供给"
        );

        // 2. 放开构网使近墙收敛：不改视觉树，再次射线准确命中近墙（x ≈ 12m）而非后墙（x ≈ 18m）。
        gate.release();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(ev.is_empty(), "射线按需供给不应产生视觉渲染事件");
        let hit_near = streamer.raycast_aim(origin, dir, 12.0);
        assert_eq!(hit_near.readiness, AabbCollisionReadiness::Ready);
        let h = hit_near.hit.expect("近墙就绪后射线应准确命中近墙");
        assert!(
            (h.point_m[0] - 12.0).abs() < 0.2,
            "应命中近墙 x≈12m 而非后墙，实际 point={:?}",
            h.point_m
        );

        // 3. 移开视线射向纯空气高空：直接跳过无表面块返回 Ready + None，并立即释放射线保活。
        let sky_miss = streamer.raycast_aim([8.0, 120.0, 8.0], [0.0, 1.0, 0.0], 12.0);
        assert_eq!(sky_miss.readiness, AabbCollisionReadiness::Ready);
        assert!(sky_miss.hit.is_none());
        assert_eq!(streamer.raycast_collision_retained_count(), 0);
        assert!(!streamer.is_l0_collision_retained(near));
        assert!(!streamer.collider().contains(near));

        // 4. 故障近墙：即使后墙已就绪，射线遇故障近墙也必须截断并返回 Faulted，拒绝误选后墙。
        streamer
            .faulted_chunks
            .insert(near, "injected near wall fault".to_owned());
        let faulted = streamer.raycast_aim(origin, dir, 12.0);
        assert_eq!(faulted.readiness, AabbCollisionReadiness::Faulted);
        assert!(
            faulted.hit.is_none(),
            "故障近墙同样必须截断射线、拒绝采纳后墙命中"
        );
    }

    #[test]
    fn visual_unload_preserves_walk_and_raycast_holds_independently_and_releases_when_both_clear() {
        let flat_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 8,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let mut streamer = WorldStreamer::new(
            flat_gen,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        let target = ChunkCoord::new(0, 0, 0);

        // 1. 视觉先加载目标 L0 地表块，记录共享 Arc 指针。
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 6.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 2,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired_l0(target));
        let visual_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());

        // 2. 步行与瞄准射线同时持有 target（零拷贝复用同一 Arc）。
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.4, 3.8, 7.4], [8.6, 5.8, 8.6]),
            AabbCollisionReadiness::Ready
        );
        let aim = streamer.raycast_aim([8.0, 7.0, 8.0], [0.0, -1.0, 0.0], 12.0);
        assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
        assert!(aim.hit.is_some());
        assert!(streamer.walk_collision_retained_count() >= 1);
        assert!(streamer.raycast_collision_retained_count() >= 1);
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(target).unwrap(),
            &visual_arc
        ));

        // 3. 视觉移至远处卸载 target：碰撞几何与共享 Arc 必须原位保留，不被回收。
        ev.clear();
        streamer.update_view(LodViewParams {
            camera_pos: [400.0, 120.0, 400.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 2,
        });
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.is_desired_l0(target));
        assert!(
            streamer.collider().contains(target),
            "视觉卸载时物理/交互仍在持有该块，绝不得回收碰撞几何"
        );
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(target).unwrap(),
            &visual_arc
        ));

        // 4. 释放射线需求不得误撤步行保活（ISQ-117）；再重取射线并释放步行，射线保活同样不受误撤。
        streamer.clear_raycast_collision_demand();
        assert_eq!(streamer.raycast_collision_retained_count(), 0);
        assert!(streamer.is_l0_collision_retained(target));
        assert!(streamer.collider().contains(target));
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(target).unwrap(),
            &visual_arc
        ));

        let aim_again = streamer.raycast_aim([8.0, 7.0, 8.0], [0.0, -1.0, 0.0], 12.0);
        assert_eq!(aim_again.readiness, AabbCollisionReadiness::Ready);
        assert!(aim_again.hit.is_some());
        streamer.clear_walk_collision_demand();
        assert_eq!(streamer.walk_collision_retained_count(), 0);
        assert!(streamer.is_l0_collision_retained(target));
        assert!(streamer.collider().contains(target));

        // 5. 全部物理/交互消费者均释放且视觉未持有时，立即回收碰撞几何。
        streamer.clear_raycast_collision_demand();
        assert!(!streamer.is_l0_collision_retained(target));
        assert!(
            !streamer.collider().contains(target),
            "所有消费者释放后必须及时回收碰撞体避免常驻膨胀"
        );
    }

    #[test]
    fn prepare_walk_collision_aabb_reports_faulted_when_dispatch_syncs_storage_fault() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_m8_32_walk_dispatch_fault_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let flat_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 8,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let target = ChunkCoord::new(0, 0, 0);
        let bad_nb = ChunkCoord::new(1, 0, 0);
        {
            let storage = WorldStorage::create_new(
                &dir.0,
                crate::WorldMeta::with_seed(flat_gen.config().seed),
            )
            .unwrap();
            let c = Arc::new(flat_gen.generate_chunk(bad_nb));
            storage.mark_dirty(bad_nb, c);
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(
            &dir.0,
            bad_nb,
            b"VDCK_CORRUPT_WALK_DISPATCH",
        );

        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer =
            WorldStreamer::with_storage(flat_gen, StreamerConfig::default(), Arc::clone(&storage));

        // 1. 模拟初检时尚未故障、在派发同步阶段发现坏块并清空唯一 walk_l0_demand 条目的边界路径：
        //    先通过一次单块扫掠让 target 进入 walk_l0_demand（此时 bad_nb 尚未在存储层触发读错）。
        let sweep_min = [7.4, 3.6, 7.4];
        let sweep_max = [8.6, 6.2, 8.6];
        let (min_c, max_c) = aabb_overhang_chunk_bounds(sweep_min, sweep_max);
        assert_eq!(min_c, [0, 0, 0]);
        assert_eq!(max_c, [0, 0, 0]);
        assert!(!storage.is_chunk_faulted(bad_nb));

        // 触发后台存储读错发布（storage 标记 bad_nb 故障，但 streamer 尚未同步）；
        // 随后 dispatch_pending 内部同步该故障并清理唯一 walk_l0_demand 项，最终重判绝不得因空集误报 Ready。
        streamer.walk_l0_demand.insert(target);
        streamer.add_physics_hold(target, PHYSICS_HOLD_WALK);
        assert!(storage.load_chunk(bad_nb).is_err());
        assert!(storage.is_chunk_faulted(bad_nb));
        let mut pending = Vec::new();
        let _ = streamer.dispatch_pending(&mut pending);
        assert!(
            streamer.walk_l0_demand.is_empty(),
            "派发同步故障后唯一 walk_l0_demand 条目已被清理"
        );
        assert_eq!(
            streamer.evaluate_aabb_chunks_readiness_and_cleanup_faults(min_c, max_c),
            AabbCollisionReadiness::Faulted,
            "即使 walk_l0_demand 被故障清理为空，也必须按完整原始扫掠范围返回 Faulted 绝不误报 Ready"
        );

        // 2. 端到端完整路径：重新打开未读过坏块的 storage，让 prepare_walk_collision_aabb 触发后台 gen 读取坏邻块；
        //    首次返回 Loading，待后台 gen 读错落盘标记后下一次调用立即返回 Faulted（绝不返回 Ready）。
        drop(streamer);
        drop(storage);
        let storage2 = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer2 =
            WorldStreamer::with_storage(flat_gen, StreamerConfig::default(), Arc::clone(&storage2));
        let first = streamer2.prepare_walk_collision_aabb(sweep_min, sweep_max);
        assert!(
            matches!(
                first,
                AabbCollisionReadiness::Loading | AabbCollisionReadiness::Faulted
            ),
            "首次遇到含坏邻块区域只允许 Loading 或 Faulted，绝不允许 Ready"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let state = streamer2.prepare_walk_collision_aabb(sweep_min, sweep_max);
            assert_ne!(
                state,
                AabbCollisionReadiness::Ready,
                "坏邻块派发读错全过程绝不可误报 Ready"
            );
            if state == AabbCollisionReadiness::Faulted {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "等待后台存储故障暴露超时"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(streamer2.walk_l0_demand.is_empty());
        assert!(!streamer2.collider().contains(target));

        drop(streamer2);
        drop(storage2);
    }

    #[test]
    fn visual_mesh_backpressure_allows_walk_and_raycast_on_demand_l0_without_visual_dispatch() {
        let flat_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 8,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let mut streamer = WorldStreamer::new(
            flat_gen,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        let walk_target = ChunkCoord::new(0, 0, 0);
        let ray_target = ChunkCoord::new(2, 0, 0);

        // 视觉相机悬停远处，确保 walk_target 与 ray_target 仅由粗视觉节点覆盖。
        streamer.update_view(LodViewParams {
            camera_pos: [240.0, 120.0, 240.0],
            camera_forward: [-1.0, -0.5, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.is_desired_l0(walk_target));
        assert!(!streamer.is_desired_l0(ray_target));

        // 持续施加视觉 GPU 打包/安装背压（max_mesh == 0），同时制造一笔待派发纯视觉移动队列，
        // 校验纯视觉构网被阻断，而 Walk 与瞄准射线按需 L0 仍在持续背压下正常推进就绪。
        streamer.set_in_flight_limits(16, 0);
        streamer.update_view(LodViewParams {
            camera_pos: [272.0, 20.0, 240.0],
            camera_forward: [-1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        });
        let desired_under_bp: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
        assert!(!streamer.is_desired_l0(walk_target));
        assert!(!streamer.is_desired_l0(ray_target));

        // 1. 持续视觉背压下：Walk 冷地表按需推进就绪。
        let walk_min = [7.4, 3.6, 7.4];
        let walk_max = [8.6, 6.2, 8.6];
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        ev.clear();
        loop {
            let state = streamer.prepare_walk_collision_aabb(walk_min, walk_max);
            streamer.poll(&mut ev);
            if state == AabbCollisionReadiness::Ready {
                break;
            }
            assert_eq!(state, AabbCollisionReadiness::Loading);
            assert!(
                std::time::Instant::now() < deadline,
                "持续视觉背压下 Walk 冷地表不得卡死"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(streamer.collider().contains(walk_target));

        // 2. 持续视觉背压下：12m 瞄准射线对另一处冷地表按需推进就绪并精准命中 y=4.0m。
        let ray_origin = [40.0, 8.0, 8.0];
        let ray_dir = [0.0, -1.0, 0.0];
        let hit = loop {
            let out = streamer.raycast_aim(ray_origin, ray_dir, 12.0);
            streamer.poll(&mut ev);
            if out.readiness == AabbCollisionReadiness::Ready {
                break out.hit.expect("持续视觉背压下瞄准射线就绪后应命中真实地表");
            }
            assert_eq!(out.readiness, AabbCollisionReadiness::Loading);
            assert!(
                std::time::Instant::now() < deadline,
                "持续视觉背压下瞄准射线不得卡死"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert!((hit.point_m[1] - 4.0).abs() < 0.1);
        assert!(streamer.collider().contains(ray_target));

        // 3. 验证全程未修改视觉 LodTree，且纯视觉构网确实仍处于背压暂停态（未突破 GPU 视觉背压）。
        let desired_after: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
        assert_eq!(desired_after, desired_under_bp);
        assert!(
            ev.iter().all(|e| !matches!(
                e,
                WorldEvent::MeshReady { coord, .. }
                    if *coord == LodCoord::l0(walk_target) || *coord == LodCoord::l0(ray_target)
            )),
            "冷地表物理按需构网不得向视觉层发出网格事件"
        );
        assert_eq!(
            streamer.in_flight_lod.len(),
            0,
            "视觉背压 max_mesh=0 下不得派发粗视觉 LOD 构网"
        );
        assert!(
            !streamer.pending_lod.is_empty() || !streamer.ready_mesh.is_empty(),
            "视觉背压期间纯视觉待构网队列应保持受限而非被物理槽突破"
        );
    }

    #[test]
    fn releasing_in_flight_physics_demand_preserves_single_flight_for_next_consumer() {
        let flat_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 8,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let target = ChunkCoord::new(0, 0, 0);
        let orphan = ChunkCoord::new(2, 0, 0);
        let hook = L0MeshTestHook::new();
        let target_gate = hook.install_gate(target);
        let orphan_gate = hook.install_gate(orphan);

        let mut streamer = WorldStreamer::new(
            flat_gen,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        streamer.set_mesh_test_hook(Arc::clone(&hook));

        let drive_until = |s: &mut WorldStreamer, pred: &dyn Fn(&WorldStreamer) -> bool| {
            let mut ev = Vec::new();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !pred(s) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "等待在途构网进入暂停门超时"
                );
                s.poll(&mut ev);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        // 1. 射线消费者触发 target 后台构网并停在 L0MeshPauseGate 内。
        let first_ray = streamer.raycast_aim([8.0, 8.0, 8.0], [0.0, -1.0, 0.0], 12.0);
        assert_eq!(first_ray.readiness, AabbCollisionReadiness::Loading);
        drive_until(&mut streamer, &|s| s.in_flight_mesh.contains_key(&target));
        target_gate.wait_entered();
        let orig_ticket = streamer.in_flight_mesh[&target].ticket;
        assert_eq!(hook.build_count(target), 0);

        // 2. 射线移开释放需求：消费者持有归零，但在途单飞票据保留不被撤销。
        streamer.clear_raycast_collision_demand();
        assert!(!streamer.is_l0_collision_retained(target));
        assert!(
            streamer.in_flight_mesh.contains_key(&target),
            "释放消费者需求时不得删除已在后台运行的同输入 in_flight_mesh 票据"
        );

        // 3. 步行消费者以相同输入接手：直接重挂同一在途票据，不另起第二遍构网。
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.4, 3.6, 7.4], [8.6, 6.2, 8.6]),
            AabbCollisionReadiness::Loading
        );
        assert!(streamer.is_l0_collision_retained(target));
        assert_eq!(
            streamer.in_flight_mesh[&target].ticket, orig_ticket,
            "接手同输入任务必须复用原在途票据"
        );

        // 4. 放行暂停门并收敛：严格仅构网一次，且共享槽与碰撞体共用同一 Arc。
        target_gate.release();
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "跨消费者交接同输入任务必须严格仅构建一次"
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.4, 3.6, 7.4], [8.6, 6.2, 8.6]),
            AabbCollisionReadiness::Ready
        );
        let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared
        ));

        // 5. 孤儿在途任务场景：释放后无人接手，放行后自然收敛回填 LRU，不安装碰撞体且后续复用零二次构网。
        assert_eq!(
            streamer.retain_l0_collision(orphan),
            AabbCollisionReadiness::Loading
        );
        drive_until(&mut streamer, &|s| s.in_flight_mesh.contains_key(&orphan));
        orphan_gate.wait_entered();
        streamer.release_l0_collision(orphan);
        assert!(streamer.in_flight_mesh.contains_key(&orphan));
        orphan_gate.release();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_idle());
        assert_eq!(hook.build_count(orphan), 1);
        assert!(!streamer.collider().contains(orphan));
        assert_eq!(
            streamer.retain_l0_collision(orphan),
            AabbCollisionReadiness::Ready,
            "孤儿在途回包顺带入 LRU 后，后续消费者应直接零拷贝复用"
        );
        assert_eq!(hook.build_count(orphan), 1);
    }

    #[test]
    fn clearing_liquid_in_deep_pure_water_stays_ready_without_meshing() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let ocean_gen = TerrainGenerator::new(TerrainConfig {
            seed: 19,
            base_height: -80,
            relief: 8.0,
            sea_level: 80,
            caves: false,
        });
        let hook = L0MeshTestHook::new();
        let mut streamer =
            WorldStreamer::new(ocean_gen, StreamerConfig::default()).with_content(content);
        streamer.set_mesh_test_hook(Arc::clone(&hook));

        let water_cc = ChunkCoord::new(0, 0, 0);
        let orig = water_cc.origin_voxel().unwrap();

        // 1. 深层纯水中心整块清空液体为纯空气（周边 26 邻块仍为均匀纯水）：
        //    natural 与 block 均无固体表面变化，仅 liquid 列偏离基线。
        let mut clear_edits = Vec::with_capacity(CHUNK_VOLUME);
        for dz in 0..i64::from(CHUNK_EDGE) {
            for dy in 0..i64::from(CHUNK_EDGE) {
                for dx in 0..i64::from(CHUNK_EDGE) {
                    clear_edits.push((
                        WorldVoxel::new(orig[0] + dx, orig[1] + dy, orig[2] + dz),
                        VoxelSample::AIR,
                    ));
                }
            }
        }
        let (outcome, _undo) = streamer.commit_vdb_edits(&clear_edits).unwrap();
        assert_eq!(outcome.modified_voxels, CHUNK_VOLUME);
        assert!(outcome.dirty_chunks.is_empty());
        assert!(
            streamer.active_dirty_l0.contains(&water_cc),
            "整块液体变化仍应保留在 active_dirty_l0 供流体/摘要追踪"
        );
        assert!(
            !streamer.active_surface_dirty_l0.contains(&water_cc),
            "纯液体清空不得污染固体表面脏集合 active_surface_dirty_l0"
        );

        // 禁用纯视觉构网且无视觉槽时，Walk 与瞄准射线均应直接 Ready 且零构网。
        streamer.set_in_flight_limits(16, 0);
        assert_eq!(
            streamer.chunk_collision_readiness(water_cc),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
            AabbCollisionReadiness::Ready,
            "纯水深处清空中心块液体后 Walk 必须立即 Ready 绝不冻结"
        );
        assert_eq!(streamer.walk_collision_retained_count(), 0);
        let aim = streamer.raycast_aim([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
        assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
        assert!(aim.hit.is_none());
        assert_eq!(streamer.raycast_collision_retained_count(), 0);
        assert_eq!(hook.build_count(water_cc), 0);
        assert!(streamer.is_idle());

        // 2. 若在已清空纯水块内真实放置一块硬砖，则立刻进入 active_surface_dirty_l0 并判为 Loading；
        //    破坏该砖块回到纯空气后再次立即恢复 Ready。
        let brick_voxel = WorldVoxel::new(orig[0] + 16, orig[1] + 16, orig[2] + 16);
        let (_, brick_undo) = streamer
            .commit_vdb_edits(&[(
                brick_voxel,
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        assert_eq!(
            streamer.chunk_collision_readiness(water_cc),
            AabbCollisionReadiness::Loading
        );
        let _ = streamer.apply_vdb_undo(brick_undo).unwrap();
        assert_eq!(
            streamer.chunk_collision_readiness(water_cc),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(hook.build_count(water_cc), 0);
    }

    #[test]
    fn reopen_with_liquid_only_mixed_neighbor_keeps_deep_water_walk_and_raycast_ready() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_m8_32_reopen_liquid_mixed_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let ocean_gen = TerrainGenerator::new(TerrainConfig {
            seed: 19,
            base_height: -80,
            relief: 8.0,
            sea_level: 80,
            caves: false,
        });
        let t_water = ChunkCoord::new(0, 0, 0);
        let n_mixed_liq = ChunkCoord::new(1, 0, 0);
        let t_cleared = ChunkCoord::new(2, 0, 0);

        // 1. 保存前：t_water 保持纯水，n_mixed_liq 仅清一格 liquid，t_cleared 整块清为空气；三者均无固体表面。
        {
            let storage = Arc::new(
                WorldStorage::create_new(
                    &dir.0,
                    crate::WorldMeta::with_seed(ocean_gen.config().seed),
                )
                .unwrap(),
            );
            let mut streamer = WorldStreamer::with_storage(
                ocean_gen,
                StreamerConfig::default(),
                Arc::clone(&storage),
            );
            let n_orig = n_mixed_liq.origin_voxel().unwrap();
            let _ = streamer
                .commit_vdb_edits(&[(
                    WorldVoxel::new(n_orig[0] + 4, n_orig[1] + 4, n_orig[2] + 4),
                    VoxelSample::AIR,
                )])
                .unwrap();

            let c_orig = t_cleared.origin_voxel().unwrap();
            let mut clear_all = Vec::with_capacity(CHUNK_VOLUME);
            for dz in 0..i64::from(CHUNK_EDGE) {
                for dy in 0..i64::from(CHUNK_EDGE) {
                    for dx in 0..i64::from(CHUNK_EDGE) {
                        clear_all.push((
                            WorldVoxel::new(c_orig[0] + dx, c_orig[1] + dy, c_orig[2] + dz),
                            VoxelSample::AIR,
                        ));
                    }
                }
            }
            let _ = streamer.commit_vdb_edits(&clear_all).unwrap();
            assert!(streamer.active_dirty_l0.contains(&n_mixed_liq));
            assert!(!streamer.active_surface_dirty_l0.contains(&n_mixed_liq));
            assert_eq!(
                streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
                AabbCollisionReadiness::Ready
            );
            streamer.shutdown().unwrap();
        }

        // 2. 冷重开后：无视觉槽且禁用构网，首次 Walk 与瞄准射线必须直接 Ready，不误判 Loading 或触发构网。
        let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let hook = L0MeshTestHook::new();
        let mut reopened =
            WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), reopened_storage);
        reopened.set_mesh_test_hook(Arc::clone(&hook));
        reopened.set_in_flight_limits(16, 0);

        assert!(reopened.active_dirty_l0.contains(&n_mixed_liq));
        assert!(
            !reopened.active_surface_dirty_l0.contains(&n_mixed_liq),
            "冷重开启动窥探必须保留仅液体混合块的固体单态事实，不得误入 active_surface_dirty_l0"
        );
        assert!(!reopened.active_surface_dirty_l0.contains(&t_cleared));
        assert_eq!(
            reopened.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
            AabbCollisionReadiness::Ready,
            "冷重开后紧邻仅液体混合邻块的深水块首次 Walk 必须立即 Ready"
        );
        assert_eq!(
            reopened.prepare_walk_collision_aabb([39.0, 6.0, 7.0], [41.0, 9.0, 9.0]),
            AabbCollisionReadiness::Ready,
            "冷重开后紧邻仅液体混合邻块的整块清空气深水块首次 Walk 必须立即 Ready"
        );
        let aim = reopened.raycast_aim([12.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
        assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
        assert!(aim.hit.is_none());
        assert_eq!(reopened.walk_collision_retained_count(), 0);
        assert_eq!(reopened.raycast_collision_retained_count(), 0);
        assert_eq!(hook.build_count(t_water), 0);
        assert_eq!(hook.build_count(n_mixed_liq), 0);
        assert_eq!(hook.build_count(t_cleared), 0);
        assert!(reopened.is_idle());

        // 3. 验证纯物理供给到包路径同样折叠 active_surface_dirty_l0（无须等待视觉安装）。
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let mut reopened = reopened.with_content(content);
        let t_orig = t_water.origin_voxel().unwrap();
        let _ = reopened
            .commit_vdb_edits(&[(
                WorldVoxel::new(t_orig[0] + 16, t_orig[1] + 16, t_orig[2] + 16),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            )])
            .unwrap();
        // 模拟 n_mixed_liq 曾被保守标入 active_surface_dirty_l0，通过 t_water 的纯物理供给加载 n_mixed_liq 到包后应自动折叠。
        reopened.active_surface_dirty_l0.insert(n_mixed_liq);
        let _ = reopened.retain_l0_collision(t_water);
        let mut ev = Vec::new();
        reopened.wait_until_idle(&mut ev);
        assert!(
            !reopened.active_surface_dirty_l0.contains(&n_mixed_liq),
            "纯物理供给 Gen 到包必须同步折叠固体匹配基线的仅液体混合块"
        );
        drop(reopened);
    }

    #[test]
    fn orphan_physics_producers_remain_bounded_under_visual_backpressure_and_reattach_single_flight()
     {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let sky_gen = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            sea_level: -128,
            caves: false,
            ..TerrainConfig::default()
        });
        let hook = L0MeshTestHook::new();
        let targets = [
            ChunkCoord::new(0, 3, 0),
            ChunkCoord::new(2, 3, 0),
            ChunkCoord::new(4, 3, 0),
            ChunkCoord::new(6, 3, 0),
        ];
        let gates: Vec<_> = targets.iter().map(|&c| hook.install_gate(c)).collect();

        let mut streamer =
            WorldStreamer::new(sky_gen, StreamerConfig::default()).with_content(content);
        streamer.set_mesh_test_hook(Arc::clone(&hook));

        // 四个互不重叠的独立砖块，其 26 邻域均为纯空气，数据闭包立即可构网。
        let mut edits = Vec::new();
        for &cc in &targets {
            let o = cc.origin_voxel().unwrap();
            edits.push((
                WorldVoxel::new(o[0] + 16, o[1] + 16, o[2] + 16),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            ));
        }
        let _ = streamer.commit_vdb_edits(&edits).unwrap();

        // 持续视觉背压（max_mesh == 0），验证孤儿在途物理生产者不提前返还配额，在途数严格 <= 2。
        streamer.set_in_flight_limits(16, 0);

        let aim_at = |s: &mut WorldStreamer, cc: ChunkCoord| -> AimRaycastOutcome {
            let cx = cc.x as f32 * crate::collision::CHUNK_SIZE_METERS + 8.25;
            let cy = cc.y as f32 * crate::collision::CHUNK_SIZE_METERS + 11.0;
            let cz = cc.z as f32 * crate::collision::CHUNK_SIZE_METERS + 8.25;
            s.raycast_aim([cx, cy, cz], [0.0, -1.0, 0.0], 12.0)
        };

        // 1. 瞄准 t0 与 t1 并逐一移开成孤儿：两者占满 MIN_PHYSICS_MESH_IN_FLIGHT = 2。
        assert_eq!(
            aim_at(&mut streamer, targets[0]).readiness,
            AabbCollisionReadiness::Loading
        );
        gates[0].wait_entered();
        let t0_ticket = streamer.in_flight_mesh[&targets[0]].ticket;
        streamer.clear_raycast_collision_demand();
        assert!(!streamer.is_l0_collision_retained(targets[0]));
        assert!(streamer.in_flight_mesh.contains_key(&targets[0]));

        assert_eq!(
            aim_at(&mut streamer, targets[1]).readiness,
            AabbCollisionReadiness::Loading
        );
        // 兼容 RAYON_NUM_THREADS=1：t0 已占住唯一工作线程时，仅断言 t1 已同步派发并登记在途票据，
        // 不等待第二个工作线程实际进入门控（多线程下 gates[1] 仍会拦住 t1 直到统一放行）。
        assert_eq!(gates[1].spawned_count(), 1);
        assert!(streamer.in_flight_mesh.contains_key(&targets[1]));
        streamer.clear_raycast_collision_demand();
        assert!(!streamer.is_l0_collision_retained(targets[1]));
        assert_eq!(streamer.in_flight_mesh.len(), 2);

        // 2. 持续切换瞄准 t2、t3：由于孤儿 t0/t1 仍在后台运行，不得越界继续派发。
        assert_eq!(
            aim_at(&mut streamer, targets[2]).readiness,
            AabbCollisionReadiness::Loading
        );
        streamer.clear_raycast_collision_demand();
        assert_eq!(
            aim_at(&mut streamer, targets[3]).readiness,
            AabbCollisionReadiness::Loading
        );
        assert_eq!(
            streamer.in_flight_mesh.len(),
            2,
            "孤儿在途物理任务未回包前绝不得返还保底配额导致无界派发"
        );
        assert_eq!(gates[2].spawned_count(), 0);
        assert_eq!(gates[3].spawned_count(), 0);
        assert!(!streamer.in_flight_mesh.contains_key(&targets[2]));
        assert!(!streamer.in_flight_mesh.contains_key(&targets[3]));
        assert!(streamer.ready_mesh.contains(&targets[3]));

        // 3. 步行重挂同目标 t0：复用原在途票据且仍不增派。
        let t0_min = [7.4, 55.5, 7.4];
        let t0_max = [8.6, 57.5, 8.6];
        assert_eq!(
            streamer.prepare_walk_collision_aabb(t0_min, t0_max),
            AabbCollisionReadiness::Loading
        );
        assert_eq!(streamer.in_flight_mesh[&targets[0]].ticket, t0_ticket);
        assert_eq!(streamer.in_flight_mesh.len(), 2);

        // 4. 放行全部暂停门并在持续 max_mesh == 0 下收敛：t0 仅构建一次、t1 孤儿干净收敛、t3 随后获槽就绪。
        for g in &gates {
            g.release();
        }
        let mut ev = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !streamer.is_idle() {
            assert!(
                std::time::Instant::now() < deadline,
                "持续 max_mesh == 0 下放行后最终应全部收敛"
            );
            streamer.poll(&mut ev);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        assert_eq!(
            hook.build_count(targets[0]),
            1,
            "同目标重挂必须严格只构建一次"
        );
        assert_eq!(hook.build_count(targets[1]), 1);
        assert_eq!(
            hook.build_count(targets[2]),
            0,
            "未派发且已放弃的 t2 不得浪费构建"
        );
        assert_eq!(
            hook.build_count(targets[3]),
            1,
            "释放槽位后仍活跃的 t3 必须获槽收敛"
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb(t0_min, t0_max),
            AabbCollisionReadiness::Ready
        );
        let t3_hit = aim_at(&mut streamer, targets[3]);
        assert_eq!(t3_hit.readiness, AabbCollisionReadiness::Ready);
        assert!(t3_hit.hit.is_some());
        assert!(!streamer.collider().contains(targets[1]));
    }

    #[test]
    fn arbitrary_coordinate_edits_work_without_view_and_persist_with_accurate_summaries() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_m8_33_arbitrary_persist_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let rock_nat = generator.palette().rock;

        let sky_v = [1200, 4096, -800];
        let sky_cc = ChunkCoord::from_world_voxel(sky_v[0], sky_v[1], sky_v[2]);
        let deep_v = [-900, -512, 640];
        let deep_cc = ChunkCoord::from_world_voxel(deep_v[0], deep_v[1], deep_v[2]);
        let nat_v = [2048, 3200, 2048];
        let sphere_center_m = [
            (2100.0 + 0.5) * crate::VOXEL_SIZE_METERS,
            (3200.0 + 0.5) * crate::VOXEL_SIZE_METERS,
            (2100.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        ];
        let sphere_v = [2100, 3200, 2100];

        // 1. 零视图（view.is_none()）下覆盖全部编辑入口：高空放发光块/拆块、深岩改块、自然单格放置、球形填充、建造事务与 SDF 塑形。
        {
            let storage = Arc::new(
                WorldStorage::create_new(
                    &dir.0,
                    crate::WorldMeta::with_seed(generator.config().seed),
                )
                .unwrap(),
            );
            let mut streamer = WorldStreamer::with_storage(
                generator,
                StreamerConfig::default(),
                Arc::clone(&storage),
            )
            .with_content(Arc::clone(&content));
            assert!(streamer.chunks().is_empty());

            // 高空放发光灯笼 -> 权威目录与摘要立刻反映 Mixed + EMISSIVE。
            let sky_out = streamer.edit_block(sky_v, lantern);
            assert_eq!(sky_out.modified_voxels, 1);
            let sky_sum = streamer.query_chunk_summary(sky_cc);
            assert_eq!(sky_sum.state, voxel::RegionState::Mixed);
            assert!(sky_sum.flags.contains(voxel::SummaryFlags::EMISSIVE));

            // 破坏并重放非发光砖块验证 break_voxel 与摘要同步清除 EMISSIVE。
            let (brk_out, mined) = streamer.break_voxel(sky_v, &content);
            assert_eq!(brk_out.modified_voxels, 1);
            assert_eq!(mined.and_then(|m| m.block_id), Some(lantern));
            assert_eq!(
                streamer.query_chunk_summary(sky_cc),
                voxel::RegionSummary::EMPTY
            );

            let _ = streamer.edit_block(sky_v, brick);
            let sky_brick_sum = streamer.query_chunk_summary(sky_cc);
            assert_eq!(sky_brick_sum.state, voxel::RegionState::Mixed);
            assert!(!sky_brick_sum.flags.contains(voxel::SummaryFlags::EMISSIVE));

            // 深岩块修改（AlwaysSolid 区域）无需任何 L0 切分。
            let deep_out = streamer.edit_block(deep_v, stone);
            assert_eq!(deep_out.modified_voxels, 1);
            assert_eq!(streamer.sample_voxel(deep_v).unwrap().block, stone);
            assert_eq!(
                streamer.query_chunk_summary(deep_cc).state,
                voxel::RegionState::Mixed
            );

            // 自然单格放置与球形填充 + SDF 塑形。
            let nat_out = streamer.place_natural_voxel(nat_v, rock_nat);
            assert_eq!(nat_out.modified_voxels, 1);
            assert!(streamer.sample_voxel(nat_v).unwrap().natural.is_inside());

            let sph_out = streamer.edit_natural_sphere(sphere_center_m, 1.5, -255, rock_nat);
            assert!(sph_out.modified_voxels > 0);
            assert!(streamer.sample_voxel(sphere_v).unwrap().natural.is_inside());
            let sculpt_out = crate::execute_sdf_sculpt(
                &mut streamer,
                sphere_v,
                crate::SculptMode::Smooth,
                2,
                0.5,
            );
            assert!(sculpt_out.modified_voxels > 0);

            // 建造预览与事务直接生效于高空冷块。
            let place_req = crate::PlacementRequest {
                item_id: "core:brick".to_owned(),
                anchor: [sky_v[0] + 4, sky_v[1], sky_v[2]],
                place_normal: [0.0, 1.0, 0.0],
                context: crate::PlacementContext {
                    shape: crate::PlacementShape::Slab,
                    size: 2,
                    rotation: 0,
                    surface: crate::MaterialForm::Block,
                    natural_mode: crate::NaturalPlacementMode::Standard,
                },
            };
            let preview = crate::preview_placement(&streamer, None, &content, &place_req);
            assert_eq!(preview.cost, 4);
            let mut inv = crate::SpatialInventory::default();
            let tx_guard = storage.begin_edit_tx();
            assert!(matches!(
                crate::execute_placement_transaction(
                    &mut inv,
                    crate::PlayMode::Creative,
                    &mut streamer,
                    None,
                    &content,
                    &place_req,
                    Some(&tx_guard),
                ),
                crate::PlacementOutcome::Placed {
                    voxels_placed: 4,
                    ..
                }
            ));
            tx_guard.commit(None, None).unwrap();

            assert!(
                streamer.chunks().is_empty(),
                "无视图任意坐标编辑绝不得强行填充视觉 L0 chunks"
            );
            streamer.shutdown().unwrap();
        }

        // 2. 冷重开持久化存档：全部任意坐标编辑与目录摘要精确留存。
        let reopened_storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let reopened = WorldStreamer::with_storage(
            generator,
            StreamerConfig::default(),
            Arc::clone(&reopened_storage),
        )
        .with_content(content);
        assert_eq!(reopened.sample_voxel(sky_v).unwrap().block, brick);
        assert_eq!(
            reopened
                .sample_voxel([sky_v[0] + 4, sky_v[1], sky_v[2]])
                .unwrap()
                .block,
            brick
        );
        assert_eq!(reopened.sample_voxel(deep_v).unwrap().block, stone);
        assert!(reopened.sample_voxel(nat_v).unwrap().natural.is_inside());
        assert!(reopened.sample_voxel(sphere_v).unwrap().natural.is_inside());
        assert_eq!(
            reopened.query_chunk_summary(sky_cc).state,
            voxel::RegionState::Mixed
        );
        reopened.shutdown().unwrap();
    }

    #[test]
    fn far_ln_edit_refreshes_coarse_mesh_without_l0_split_and_revert_folds_cleanly() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 23,
            base_height: 16,
            relief: 0.0,
            sea_level: 0,
            caves: false,
        });
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        )
        .with_content(content);

        let view = LodViewParams {
            camera_pos: [8.0, 20.0, 8.0],
            camera_forward: [0.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        // 选取一个已交付且完全在 L0 细化半径之外的远距 L2 粗节点（覆盖地表上方高空与地表）。
        let far_lod = streamer
            .lod_tree
            .desired()
            .iter()
            .copied()
            .find(|lod| {
                lod.level == 2
                    && streamer.is_delivered(*lod)
                    && lod.coord.y == 0
                    && lod.coord.x >= 4
            })
            .expect("Medium 视距下必须存在远距已交付 L2 粗节点");
        let far_l0 = ChunkCoord::new(
            far_lod.coord.x * 4,
            far_lod.coord.y * 4 + 2,
            far_lod.coord.z * 4,
        );
        assert!(
            !streamer.is_desired_l0(far_l0),
            "前置条件：目标块必须位于远距 L2 下而非 L0"
        );
        assert!(!streamer.chunks().contains_key(&far_l0));

        // 1. 在远距 L2 节点的空域子块内建造 4×4×4 硬砖团（L2 step=4 足以稳定可见）。
        let orig = far_l0.origin_voxel().unwrap();
        let mut placed = Vec::new();
        for dz in 8..12_i64 {
            for dy in 8..12_i64 {
                for dx in 8..12_i64 {
                    let v = [orig[0] + dx, orig[1] + dy, orig[2] + dz];
                    placed.push(v);
                    let out = streamer.edit_block(v, brick);
                    assert_eq!(out.modified_voxels, 1);
                }
            }
        }
        assert!(
            !streamer.is_desired_l0(far_l0),
            "远距 Ln 内编辑绝不得强行把粗节点拆为 L0"
        );
        assert!(
            !streamer.chunks().contains_key(&far_l0),
            "远距 Ln 内编辑绝不得把目标块强行拉入视觉 L0 chunks"
        );
        assert!(streamer.is_desired(far_lod));
        assert_eq!(streamer.sample_voxel(placed[0]).unwrap().block, brick);

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        let first_refresh = ev
            .iter()
            .rev()
            .find_map(|e| match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                    Some(Arc::clone(geometry))
                }
                _ => None,
            })
            .expect("远距 L2 节点必须收到刷新后的粗网格 MeshReady");
        assert!(!first_refresh.is_empty());

        // 2. 在同一已脏子块内二次追加第二簇 4×4×4 砖块（coverage_changed == false）：仍须立即派发刷新。
        let mut placed_second = Vec::new();
        for dz in 16..20_i64 {
            for dy in 8..12_i64 {
                for dx in 16..20_i64 {
                    let v = [orig[0] + dx, orig[1] + dy, orig[2] + dz];
                    placed_second.push(v);
                    let out = streamer.edit_block(v, brick);
                    assert_eq!(out.modified_voxels, 1);
                }
            }
        }
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        let second_refresh = ev
            .iter()
            .rev()
            .find_map(|e| match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                    Some(Arc::clone(geometry))
                }
                _ => None,
            })
            .expect("同块二次编辑也必须触发远距 L2 粗网格刷新");
        assert_ne!(
            second_refresh.indices.len(),
            first_refresh.indices.len(),
            "追加砖团后粗网格几何必须真实变化"
        );

        // 3. 将全部远距编辑回退为纯空气：脏块索引自动折叠，且远距 L2 粗网格刷新回无编辑基线。
        for v in placed.into_iter().chain(placed_second) {
            let out = streamer.edit_block(v, crate::BLOCK_AIR);
            assert_eq!(out.modified_voxels, 1);
        }
        assert!(
            !streamer.has_active_dirty_in_node(LodCoord::l0(far_l0)),
            "回退纯空气后活跃脏块必须干净折叠"
        );
        assert!(!streamer.vdb_cold_retained.contains(&far_l0));
        assert!(!streamer.is_desired_l0(far_l0));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        let reverted_refresh = ev
            .iter()
            .rev()
            .find_map(|e| match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == far_lod => {
                    Some(Arc::clone(geometry))
                }
                _ => None,
            })
            .expect("回退纯空气后远距 L2 粗节点必须再次刷新清除建筑几何");
        assert!(
            reverted_refresh.indices.len() < first_refresh.indices.len(),
            "回退后粗网格索引数应小于含砖团时: reverted={}, with_bricks={}",
            reverted_refresh.indices.len(),
            first_refresh.indices.len()
        );
    }

    #[test]
    fn cold_start_boundary_emissive_and_deep_rock_edits_push_complete_light_tiles() {
        let content = ContentRegistry::builtin_core_arc();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        let stone = content.block_id_by_name("core:stone").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 17,
            base_height: 10,
            relief: 0.0,
            sea_level: 0,
            caves: false,
        });
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        )
        .with_content(Arc::clone(&content));

        let view = LodViewParams::from_focus(
            ChunkCoord::new(0, 0, 0),
            2,
            std::f32::consts::FRAC_PI_4,
            720.0,
            MAX_LOD_LEVEL,
            LodQuality::Medium,
        );
        streamer.update_view(view);
        assert!(
            streamer.chunks().is_empty(),
            "冷启动首次编辑前 chunks 必须为空"
        );

        // 1. 边界发光块（x=28 毗邻 +X 邻块 (1,0,0)）：必须物化邻域并同帧推送 (0,0,0) 与 (1,0,0) 完整点光。
        let emit_out = streamer.edit_block([28, 20, 16], lantern);
        assert_eq!(emit_out.modified_voxels, 1);
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);
        assert!(
            emit_out.updated_lights.iter().any(|t| t.coord == c0),
            "编辑块自身光照切片必须推送"
        );
        let nb_tile = emit_out
            .updated_lights
            .iter()
            .find(|t| t.coord == c1)
            .expect("冷启动首次放置 x=28 发光块必须同步推送 +X 邻块点光切片");
        match &nb_tile.data {
            crate::LightTileData::Dense { rgba, .. } => {
                let idx = 16 * (10 + 16 * 8);
                let px = &rgba[idx * 4..idx * 4 + 4];
                assert!(
                    px[0] > 0 || px[1] > 0 || px[2] > 0,
                    "+X 邻块毗邻单元必须含非零点光: {px:?}"
                );
            }
            other => panic!("+X 邻块应为 Dense 点光切片: {other:?}"),
        }
        assert!(!streamer.light.has_unpushed_tiles());

        // 2. 深岩块 (0, -3, 0)（原 AlwaysSolid 未加载）首次替换石头块：必须立即推送全暗瓦片。
        let deep = ChunkCoord::new(0, -3, 0);
        let deep_orig = deep.origin_voxel().unwrap();
        let deep_out = streamer.edit_block(
            [deep_orig[0] + 10, deep_orig[1] + 10, deep_orig[2] + 10],
            stone,
        );
        assert_eq!(deep_out.modified_voxels, 1);
        let deep_tile = deep_out
            .updated_lights
            .iter()
            .find(|t| t.coord == deep)
            .expect("深岩块首次修改必须立即推送暗瓦片以覆盖环形槽位默认天光");
        assert!(!deep_tile.has_skylight);
        assert_eq!(
            deep_tile.data,
            crate::LightTileData::Uniform {
                rgba: [0, 0, 0, 0],
                valid: 0,
            }
        );

        // 3. 在深岩块 (0, -3, 0) 内再挖空一个 2×2×2 暗洞（顶部有地表块 (0,0,0) 遮挡天光）：
        //    必须产出全暗（sky == 0）且带有效掩码的 Dense 暗瓦片。
        let mut carve_edits = Vec::new();
        for dz in 14..16_i64 {
            for dy in 14..16_i64 {
                for dx in 14..16_i64 {
                    carve_edits.push((
                        WorldVoxel::new(deep_orig[0] + dx, deep_orig[1] + dy, deep_orig[2] + dz),
                        VoxelSample::AIR,
                    ));
                }
            }
        }
        let (cave_out, _) = streamer.commit_vdb_edits(&carve_edits).unwrap();
        let cave_tile = cave_out
            .updated_lights
            .iter()
            .find(|t| t.coord == deep)
            .expect("深岩挖洞必须立即推送暗洞瓦片");
        assert!(!cave_tile.has_skylight);
        match &cave_tile.data {
            crate::LightTileData::Dense { rgba, .. } => {
                assert!(
                    rgba.chunks_exact(4).all(|px| px[3] == 0),
                    "深岩暗洞在有地表封顶时绝不得漏入天光"
                );
            }
            other => panic!("深岩挖空 1m 单元应产出 Dense 暗洞切片: {other:?}"),
        }
        assert!(!streamer.light.has_unpushed_tiles());
    }

    #[test]
    fn cold_start_boundary_emissive_under_dy2_roof_pushes_point_light_without_sky_leak() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_m8_33_dy2_roof_emissive_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let content = ContentRegistry::builtin_core_arc();
        let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
        // base_height=70：y=0/y=1 为地下岩层，y=2（64..96）含 64..70 实心岩顶封盖，距编辑块 dy=+2。
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 17,
            base_height: 70,
            relief: 0.0,
            sea_level: 0,
            caves: false,
        });

        // 1. 预置贯通 (0,0,0)/(1,0,0)/(0,1,0)/(1,1,0) 的地下洞室（y=12..64 挖空，保留 y=64..70 完整地表封顶）。
        {
            let storage = Arc::new(
                WorldStorage::create_new(
                    &dir.0,
                    crate::WorldMeta::with_seed(generator.config().seed),
                )
                .unwrap(),
            );
            let mut setup = WorldStreamer::with_storage(
                generator,
                StreamerConfig::default(),
                Arc::clone(&storage),
            )
            .with_content(Arc::clone(&content));
            let mut carve = Vec::new();
            for z in 12..20_i64 {
                for y in 12..64_i64 {
                    for x in 26..38_i64 {
                        carve.push((WorldVoxel::new(x, y, z), VoxelSample::AIR));
                    }
                }
            }
            let (out, _) = setup.commit_vdb_edits(&carve).unwrap();
            assert!(out.modified_voxels > 0);
            setup.shutdown().unwrap();
        }

        // 2. 冷启动空视图：chunks 为空，(0,0,0)..(1,2,0) 均为期望 L0 目标，首次在边界 x=30 放自发光方块。
        let storage = Arc::new(WorldStorage::open_existing(&dir.0).unwrap());
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
            storage,
        )
        .with_content(content);

        let view = LodViewParams::from_focus(
            ChunkCoord::new(0, 1, 0),
            3,
            std::f32::consts::FRAC_PI_4,
            720.0,
            MAX_LOD_LEVEL,
            LodQuality::High,
        );
        streamer.update_view(view);
        assert!(
            streamer.chunks().is_empty(),
            "冷启动首次编辑前 chunks 必须为空"
        );
        let c0 = ChunkCoord::new(0, 0, 0);
        let c1 = ChunkCoord::new(1, 0, 0);
        let roof1 = ChunkCoord::new(1, 2, 0);
        assert!(streamer.is_visual_l0_target(c0));
        assert!(streamer.is_visual_l0_target(c1));
        assert!(streamer.is_visual_l0_target(ChunkCoord::new(1, 1, 0)));
        assert!(streamer.is_visual_l0_target(roof1));

        let emit_out = streamer.edit_block([30, 16, 16], lantern);
        assert_eq!(emit_out.modified_voxels, 1);
        assert!(
            streamer.chunks().contains_key(&roof1),
            "新物化的非不透明邻块列必须回填 sky_cols 并在结算前物化 dy=+2 地表封顶 (1,2,0)"
        );

        let c0_tile = emit_out
            .updated_lights
            .iter()
            .find(|t| t.coord == c0)
            .expect("编辑块 (0,0,0) 必须同步推送点光切片");
        assert!(
            !c0_tile.has_skylight,
            "地下洞室 (0,0,0) 有地表封顶，绝不得漏入天光"
        );
        match &c0_tile.data {
            crate::LightTileData::Dense { rgba, .. } => {
                assert!(
                    rgba.chunks_exact(4).all(|px| px[3] == 0),
                    "(0,0,0) 所有单元天光分量必须为 0"
                );
                // x=28, y=16, z=16 -> 光照格 (14, 8, 8)
                let idx = 14 + 16 * (8 + 16 * 8);
                let px = &rgba[idx * 4..idx * 4 + 4];
                assert!(
                    px[0] > 0 || px[1] > 0 || px[2] > 0,
                    "(0,0,0) 洞室内必须含非零点光: {px:?}"
                );
            }
            other => panic!("(0,0,0) 应为 Dense 点光切片: {other:?}"),
        }

        let c1_tile = emit_out
            .updated_lights
            .iter()
            .find(|t| t.coord == c1)
            .expect("+X 邻块 (1,0,0) 必须同步推送点光切片");
        assert!(
            !c1_tile.has_skylight,
            "地下洞室 +X 邻块 (1,0,0) 在 dy=+2 地表封顶下绝不得漏入天光"
        );
        match &c1_tile.data {
            crate::LightTileData::Dense { rgba, .. } => {
                assert!(
                    rgba.chunks_exact(4).all(|px| px[3] == 0),
                    "+X 邻块 (1,0,0) 所有单元天光分量必须为 0（防 dy>=2 封顶漏扫）"
                );
                // x=32, y=16, z=16 -> 光照格 (0, 8, 8)
                let idx = 16 * (8 + 16 * 8);
                let px = &rgba[idx * 4..idx * 4 + 4];
                assert!(
                    px[0] > 0 || px[1] > 0 || px[2] > 0,
                    "+X 邻块 (1,0,0) 毗邻洞室单元必须含非零点光: {px:?}"
                );
            }
            other => panic!("+X 邻块 (1,0,0) 应为 Dense 点光切片: {other:?}"),
        }
        assert!(!streamer.light.has_unpushed_tiles());
        streamer.shutdown().unwrap();
    }

    #[test]
    fn extreme_i64_coordinate_edits_and_worldgen_caves_never_overflow() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default()); // 默认 caves == true
        assert!(generator.config().caves);
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));

        let extreme_voxels = [
            [i64::MAX, 16, i64::MAX],
            [i64::MIN, 16, i64::MIN],
            [i64::MAX, i64::MAX, i64::MAX],
            [i64::MIN, i64::MIN, i64::MIN],
            [i64::MAX - 1, -16, i64::MIN + 1],
        ];
        for v in extreme_voxels {
            // 1. 程序化点查、区块生成与粗层分类在 caves=true 极值坐标下绝不溢出。
            let _ = generator.sample_l0_voxel(v[0], v[1], v[2]);
            let cc = ChunkCoord::from_world_voxel(v[0], v[1], v[2]);
            let _ = generator.classify_chunk_uniform(cc);
            let _ = generator.generate_chunk(cc);

            // 2. 编辑、读取、破坏与摘要查询全链路安全。
            let edit_out = streamer.edit_block(v, brick);
            assert_eq!(edit_out.modified_voxels, 1);
            assert_eq!(streamer.sample_voxel(v).unwrap().block, brick);
            let _ = streamer.query_box_summary(v, [4, 4, 4]);

            let (brk_out, mined) = streamer.break_voxel(v, &content);
            assert_eq!(brk_out.modified_voxels, 1);
            assert_eq!(mined.and_then(|m| m.block_id), Some(brick));

            // 3. 建造预览与 SDF 塑形预览在 i64 边界安全跳过越界格不 panic。
            let req = crate::PlacementRequest {
                item_id: "core:brick".to_owned(),
                anchor: v,
                place_normal: [1.0, 0.0, 0.0],
                context: crate::PlacementContext {
                    shape: crate::PlacementShape::Sphere,
                    size: 2,
                    rotation: 0,
                    surface: crate::MaterialForm::Block,
                    natural_mode: crate::NaturalPlacementMode::Adaptive,
                },
            };
            let _ = crate::preview_placement(&streamer, None, &content, &req);
            let _ = crate::preview_sdf_sculpt(&streamer, v, crate::SculptMode::Smooth, 2, 0.5);
        }

        // 4. 非有限/极大球形编辑参数安全返回空结果不溢出。
        assert_eq!(
            streamer
                .edit_natural_sphere([f32::MAX, 0.0, 0.0], 2.0, 255, NaturalId(0))
                .modified_voxels,
            0
        );
        assert_eq!(
            streamer
                .edit_natural_sphere([f32::NAN, 0.0, 0.0], 2.0, 255, NaturalId(0))
                .modified_voxels,
            0
        );

        // 5. 极值坐标的粗层 LOD halo 填充与区域分类（caves=true）安全无 panic。
        let mut gs = WorldgenScratch::default();
        let mut ms = SurfaceScratch::default();
        let max_l1 = LodCoord::new(1, ChunkCoord::new(i64::MAX >> 6, 0, i64::MAX >> 6));
        let min_l1 = LodCoord::new(1, ChunkCoord::new(i64::MIN >> 6, 0, i64::MIN >> 6));
        let _ = generator.fill_lod_halo(max_l1, &mut gs, &mut ms);
        let _ = generator.fill_lod_halo(min_l1, &mut gs, &mut ms);
        let _ = generator.classify_region([1e18, -32.0, 1e18], [1e18 + 64.0, 32.0, 1e18 + 64.0]);
    }

    #[test]
    fn empty_sky_4000m_and_deep_rock_idle_have_zero_l0_and_walk_raycast_stay_responsive() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));

        // 1. +4000m 纯空高空闲置与移动：零多余 L0 块，步行与瞄准立即 Ready 不冻结。
        let sky_view = LodViewParams {
            camera_pos: [8.0, 4_000.0, 8.0],
            camera_forward: [0.0, -1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        let mut ev = Vec::new();
        for pos in [
            [8.0, 4_000.0, 8.0],
            [28.0, 4_012.0, -12.0],
            [8.0, 4_000.0, 8.0],
        ] {
            streamer.update_view(LodViewParams {
                camera_pos: pos,
                ..sky_view
            });
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(
                streamer.lod_tree.desired_l0().is_empty(),
                "+4000m 纯空高空不得强拆多余 L0 块"
            );
            assert!(streamer.delivered[0].is_empty());
            assert!(streamer.chunks.is_empty());
        }
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.6, 3_999.0, 7.6], [8.4, 4_001.0, 8.4]),
            AabbCollisionReadiness::Ready
        );
        let sky_aim = streamer.raycast_aim([8.0, 4_000.0, 8.0], [0.0, -1.0, 0.0], 12.0);
        assert_eq!(sky_aim.readiness, AabbCollisionReadiness::Ready);
        assert!(sky_aim.hit.is_none());
        assert!(streamer.lod_tree.desired_l0().is_empty());

        // 2. +4000m 纯空首砖：当帧原子裂开至 L0、空 L4 祖先立即退场、不滞留 staged_meshes，且碰撞/射线立即可用不穿墙。
        let sky_chunk = ChunkCoord::new(0, 250, 0);
        let sky_lod = LodCoord::l0(sky_chunk);
        let sky_origin = sky_chunk.origin_voxel().unwrap();
        let sky_edit = streamer.edit_block(
            [sky_origin[0] + 4, sky_origin[1] + 4, sky_origin[2] + 4],
            brick,
        );
        assert_eq!(sky_edit.modified_voxels, 1);
        assert!(
            sky_edit
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == sky_lod && !g.is_empty()),
            "+4000m 纯空首砖必须在当帧经 updated_meshes 返回非空 L0 网格"
        );
        assert!(streamer.is_delivered(sky_lod));
        assert!(!streamer.staged_meshes.contains_key(&sky_lod));
        assert!(streamer.find_delivered_ancestor(sky_lod).is_none());
        assert!(streamer.stale_delivered.is_empty());
        assert!(streamer.collider().contains(sky_chunk));

        let hit_brick = streamer.raycast_aim([2.25, 4_006.0, 2.25], [0.0, -1.0, 0.0], 8.0);
        assert_eq!(hit_brick.readiness, AabbCollisionReadiness::Ready);
        assert!(
            hit_brick.hit.is_some(),
            "首砖放置后瞄准射线必须立刻命中不穿墙"
        );
        assert_eq!(
            streamer.prepare_walk_collision_aabb([2.0, 4_002.0, 2.0], [2.5, 4_003.5, 2.5]),
            AabbCollisionReadiness::Ready
        );
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());

        // 3. -1000m 深岩闲置与移动：零多余视觉 L0 块，步行/瞄准按需物理收敛且不冻结，首格编辑当帧交付。
        let deep_view = LodViewParams {
            camera_pos: [8.0, -1_000.0, 8.0],
            root_radius: 2,
            ..sky_view
        };
        for pos in [
            [8.0, -1_000.0, 8.0],
            [24.0, -1_004.0, 4.0],
            [8.0, -1_000.0, 8.0],
        ] {
            streamer.update_view(LodViewParams {
                camera_pos: pos,
                ..deep_view
            });
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(
                streamer.lod_tree.desired_l0().is_empty(),
                "-1000m 深岩闲置/移动不得强拆多余 L0 块"
            );
            assert!(streamer.delivered[0].is_empty());
        }
        let _ = streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.6, -1_001.0, 7.6], [8.4, -999.0, 8.4]),
            AabbCollisionReadiness::Ready
        );
        assert!(
            streamer.lod_tree.desired_l0().is_empty(),
            "深岩步行物理保活绝不得反向触发视觉 L0 细分"
        );
        streamer.clear_walk_collision_demand();
        streamer.clear_raycast_collision_demand();

        let deep_chunk = ChunkCoord::new(0, -63, 0);
        let deep_lod = LodCoord::l0(deep_chunk);
        let deep_origin = deep_chunk.origin_voxel().unwrap();
        let deep_edit = streamer.edit_block(
            [deep_origin[0] + 4, deep_origin[1] + 4, deep_origin[2] + 4],
            brick,
        );
        assert_eq!(deep_edit.modified_voxels, 1);
        assert!(
            deep_edit
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == deep_lod && !g.is_empty()),
            "-1000m 深岩首格编辑同样必须在当帧交付非空 L0 网格"
        );
        assert!(streamer.is_delivered(deep_lod));
        assert!(!streamer.staged_meshes.contains_key(&deep_lod));
        assert!(streamer.stale_delivered.is_empty());
    }

    #[test]
    fn cleared_high_altitude_many_dirty_chunks_first_brick_delivers_in_single_frame() {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_cleared_sky_many_dirty_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, crate::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );

        // 在 +4000m 高空批量制造 270 个（> MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH=256）历史脏块并全部清空落盘。
        let mut brick_chunk = ChunkData::uniform(VoxelSample::AIR);
        {
            let mut ed = brick_chunk.edit();
            ed.set_block(LocalPos::new(4, 4, 4).unwrap().index(), brick);
            brick_chunk = ed.finish_compacted();
        }
        let brick_arc = Arc::new(brick_chunk);
        let air_arc = Arc::new(ChunkData::uniform(VoxelSample::AIR));
        let mut coords = Vec::with_capacity(270);
        for cz in 0..5_i64 {
            for cy in 250..256_i64 {
                for cx in 0..9_i64 {
                    coords.push(ChunkCoord::new(cx, cy, cz));
                }
            }
        }
        assert_eq!(coords.len(), 270);
        let dirty_batch: Vec<_> = coords
            .iter()
            .map(|&c| (c, Arc::clone(&brick_arc)))
            .collect();
        storage.mark_dirty_batch(&dirty_batch);
        storage.flush().unwrap();
        let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
        storage.mark_dirty_batch(&clear_batch);
        storage.flush().unwrap();

        // 冷重开加载含 270 个已清空历史脏块的存档：高空应零多余 L0 块，且放首砖 1 帧同步交付无上限截断。
        let mut streamer =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
                .with_content(Arc::clone(&content));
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
        assert_eq!(streamer.persisted_dirty.len(), 270);
        assert!(streamer.active_dirty_l0.is_empty());
        assert!(streamer.lod_tree.desired_l0().is_empty());
        assert!(streamer.delivered[0].is_empty());

        let target_c0 = ChunkCoord::new(0, 250, 0);
        let target_lod = LodCoord::l0(target_c0);
        let orig = target_c0.origin_voxel().unwrap();
        let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty()),
            "已清空高空 270 历史脏块后放首砖必须当帧交付，不得滞留或被粗节点上限截断"
        );
        assert!(streamer.is_delivered(target_lod));
        assert!(!streamer.staged_meshes.contains_key(&target_lod));
        assert!(streamer.stale_delivered.is_empty());
        assert!(streamer.find_delivered_ancestor(target_lod).is_none());

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        streamer.shutdown_discard();
        drop(storage);
    }

    #[test]
    fn non_empty_face_and_edge_seam_and_non_empty_ancestor_defer_conservatively() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };

        // 子场景 A：新砖贴共享面，相邻 L1 粗节点共享面采样带存在权威砖块（即使该粗节点被模拟为粗采样空网格，
        // 也严禁拿粗采样空网格代替精细无表面判定），空祖先禁止退场，保守走异步原子换挡等待。
        {
            let mut streamer =
                WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
            let view = LodViewParams {
                camera_pos: [-16.0, 8_008.0, 8.0],
                camera_forward: [1.0, 0.0, 0.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 180.0,
                max_lod: 1,
                quality: LodQuality::Medium,
                root_radius: 4,
            };
            streamer.update_view(view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            // anc = L1(0, 250, 0) 距相机 16m (SSE≈13.6>7.0)，nb_face = L1(1, 250, 0) 距相机 48m (SSE≈4.53<=7.0)。
            // 编辑前两者均作为空 L1 交付；在 anc 紧贴共享面 x=63 放砖（落入 nb_face 的 NegX 采样带 [59, 72)），
            // 即使 nb_face 在屏网格为空，边界判定也必须依据权威体素而非屏幕空网格拒绝免锁。
            let nb_face = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
            let anc = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
            assert!(streamer.is_desired(nb_face) && streamer.is_delivered(nb_face));
            assert!(streamer.is_desired(anc) && streamer.is_delivered(anc));
            assert!(!streamer.delivered_non_empty_lod.contains(&anc));
            assert!(!streamer.delivered_non_empty_lod.contains(&nb_face));

            // 在 anc 内紧贴共享面 (x=63) 放砖，触发 anc 裂开且 nb_face 的 NegX 过渡面激活。
            let target_c0 = ChunkCoord::new(1, 500, 0);
            let target_lod = LodCoord::l0(target_c0);
            let outcome = streamer.edit_block([63, 500 * 32 + 4, 4], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
                "贴共享面采样带首砖不得抢先交付，必须保守等待原子换挡"
            );
            assert!(
                streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc),
                "共享面权威非无表面时，空祖先 anc 严禁提前退场"
            );
            assert!(
                streamer.needs_delivered_spec_update(nb_face),
                "共享面存在权威表面时，nb_face 不得误晋升 spec"
            );
            assert!(streamer.staged_meshes.contains_key(&target_lod));

            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(
                ev.iter().any(|e| match e {
                    WorldEvent::MeshSwap(b) => {
                        b.unload.contains(&anc)
                            && b.install.iter().any(|(c, _)| *c == target_lod)
                            && b.install.iter().any(|(c, _)| *c == nb_face)
                    }
                    _ => false,
                }),
                "保守等待收敛时必须经同一原子 MeshSwap 同步卸载 anc、安装 target_lod 并更新 nb_face"
            );
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        }

        // 子场景 B：仅共享棱角（neighbor_faces 变化）的非空接缝，空祖先禁止退场并保守走原子换挡。
        {
            let mut streamer =
                WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
            let view = LodViewParams {
                camera_pos: [-16.0, 8_008.0, 32.0],
                camera_forward: [1.0, 0.0, 0.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 180.0,
                max_lod: 1,
                quality: LodQuality::Medium,
                root_radius: 4,
            };
            streamer.update_view(view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            // 预裂 L1(0, 250, 1)（在远离棱角的 (8, y, 120) 放砖，避免提前沾染 anc）使 nb_diag = L1(1, 250, 1) 激活 NegX 面。
            let anc = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
            let nb_x = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
            let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));
            let _ = streamer.edit_block([8, 500 * 32 + 4, 120], brick);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(streamer.is_desired(anc) && streamer.is_delivered(anc));
            assert!(!streamer.delivered_non_empty_lod.contains(&anc));
            assert!(streamer.is_desired(nb_x) && streamer.is_delivered(nb_x));
            assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
            let diag_spec_before = streamer.delivered_lod_specs[&nb_diag];
            assert_ne!(diag_spec_before.faces & TransitionFace::NegX.bit(), 0);
            assert_eq!(
                diag_spec_before.neighbor_faces[TransitionFace::NegZ.index()],
                0
            );

            // 即使 nb_diag 当前在屏网格为空，在 anc 紧贴 (PosX, PosZ) 共享棱角 (63, y, 63) 放砖，
            // 触发 anc 裂开 -> nb_x 激活 NegX -> nb_diag.neighbor_faces[NegZ] 激活 NegX，棱角采样带命中权威砖块。
            let target_c0 = ChunkCoord::new(1, 500, 1);
            let target_lod = LodCoord::l0(target_c0);
            let outcome = streamer.edit_block([63, 500 * 32 + 4, 63], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                !streamer.is_delivered_spec_update_boundary_free(nb_diag),
                "共享棱角存在权威砖块时，nb_diag 的 neighbor_faces 变化绝不可免锁"
            );
            assert!(
                !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
                "棱角非空接缝依赖下，首砖不得抢先交付"
            );
            assert!(
                streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc),
                "棱角接缝非无表面时，空祖先 anc 禁止退场"
            );
            assert!(streamer.staged_meshes.contains_key(&target_lod));

            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert_ne!(
                streamer.delivered_lod_specs[&nb_diag].neighbor_faces[TransitionFace::NegZ.index()]
                    & TransitionFace::NegX.bit(),
                0,
                "原子换挡收敛后 nb_diag 必须更新共享棱角 neighbor_faces"
            );
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        }

        // 子场景 C：旧非空粗祖先内直接编辑，严禁提前退场，保守走异步原子换挡等待。
        {
            let mut streamer =
                WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
            let far_view = LodViewParams {
                camera_pos: [-16.0, 8_008.0, 8.0],
                camera_forward: [1.0, 0.0, 0.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 180.0,
                max_lod: 1,
                quality: LodQuality::Medium,
                root_radius: 4,
            };
            streamer.update_view(far_view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            // 先在远距 L1(1, 250, 0) 内写入一簇砖使其成为在屏非空粗祖先。
            let anc = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
            for dz in 4..8_i64 {
                for dy in 4..8_i64 {
                    for dx in 4..8_i64 {
                        let _ = streamer.edit_block([64 + dx, 500 * 32 + dy, dz], brick);
                    }
                }
            }
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(
                streamer.delivered_non_empty_lod.contains(&anc),
                "前置条件：anc 必须是在屏非空粗祖先"
            );

            // 移近使 anc 进入 L0 细化区（暂停派发后台任务以确定性观察编辑当帧状态），在 anc 内直接编辑。
            streamer.set_in_flight_limits(1, 1);
            let near_view = LodViewParams {
                camera_pos: [40.0, 8_008.0, 8.0],
                ..far_view
            };
            streamer.reconcile_view_inner(near_view, true, false);
            assert!(streamer.stale_delivered.contains(&anc) && streamer.is_delivered(anc));

            let target_c0 = ChunkCoord::new(2, 500, 0);
            let target_lod = LodCoord::l0(target_c0);
            let outcome = streamer.edit_block([64 + 12, 500 * 32 + 12, 12], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                !outcome.updated_meshes.iter().any(|(c, _)| *c == target_lod),
                "旧非空粗祖先内直接编辑不得抢先单块交付，避免父子重叠"
            );
            assert!(
                streamer.is_delivered(anc) && streamer.stale_delivered.contains(&anc),
                "旧非空粗祖先绝不可提前退场造成画面空洞"
            );
            assert!(streamer.staged_meshes.contains_key(&target_lod));

            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(streamer.is_delivered(target_lod) && !streamer.is_delivered(anc));
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        }
    }

    #[test]
    fn back_to_back_edits_preserve_coarse_refresh_across_spec_promotion() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let view = LodViewParams {
            camera_pos: [-16.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(!streamer.delivered_non_empty_lod.contains(&nb_b));

        // 第一笔编辑落入粗节点 B 内部且远离 NegX 边界，触发 B 派发刷新任务（暂不 poll）。
        let outcome1 = streamer.edit_block([100, 16_016, 16], brick);
        assert_eq!(outcome1.modified_voxels, 1);
        assert!(
            streamer.in_flight_lod.contains_key(&nb_b),
            "前置条件：第一笔编辑后 B 必须已派发进入 in_flight_lod"
        );
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "派发后台刷新任务后，未交付前不得提前消费粗节点 B 的内容刷新义务"
        );

        // 不调用 poll，连续在左邻空祖先 A 内远离共享面处放首砖：
        // A 裂开并应 1 帧交付首砖，同时 B 的 NegX 边界虽全空，但因 B 尚有未交付内容刷新义务，
        // 严禁零拷贝晋升 B 并删除其刷新任务。
        let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
        let outcome2 = streamer.edit_block([12, 16_016, 16], brick);
        assert_eq!(outcome2.modified_voxels, 1);
        assert!(
            outcome2
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
            "A 的空域首砖仍应 1 帧原子上屏"
        );
        assert!(!streamer.is_delivered(anc_a));
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "第二笔编辑触发 spec 变化后，B 的第一笔内容刷新义务仍必须保留"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_b),
            "含未交付内容刷新义务的 B 严禁被零拷贝晋升抹除 spec 更新"
        );

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.lod_overlay.has_refresh(nb_b));
        assert_ne!(
            streamer.delivered_lod_specs[&nb_b].faces & TransitionFace::NegX.bit(),
            0,
            "收敛后 B 必须完成 NegX 过渡面更新"
        );
        assert!(
            streamer.delivered_non_empty_lod.contains(&nb_b),
            "收敛后 B 必须交付包含第一笔编辑的非空网格，严禁丢刷新变空"
        );
        let mut last_b_non_empty = false;
        for e in &ev {
            match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                    last_b_non_empty = !geometry.is_empty();
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in &batch.install {
                        if *coord == nb_b {
                            last_b_non_empty = !geometry.is_empty();
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(
            last_b_non_empty,
            "流式事件流中 B 最终交付给渲染层的网格必须非空"
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    #[test]
    fn clearing_non_empty_cross_boundary_seam_under_single_slot_swaps_atomically() {
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let mut streamer = WorldStreamer::new(generator, cfg);
        let view = LodViewParams {
            camera_pos: [-16.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        let seam_l0 = LodCoord::l0(ChunkCoord::new(1, 500, 0));

        // 在 B 紧贴共享面 x=64..68 批量填实自然体并等稳：A 裂开（seam_l0 绘出左半边曲面），B 激活 NegX 且非空。
        let natural_solid = VoxelSample {
            natural: NaturalSample::saturated(NaturalId(1)),
            ..VoxelSample::AIR
        };
        let mut fill_edits = Vec::new();
        for z in 16..24_i64 {
            for y in 16_016..16_024_i64 {
                for x in 64..68_i64 {
                    fill_edits.push((WorldVoxel::new(x, y, z), natural_solid));
                }
            }
        }
        let (_out, undo) = streamer.commit_vdb_edits(&fill_edits).unwrap();
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_desired(seam_l0) && streamer.is_delivered(seam_l0));
        assert!(!streamer.is_delivered(anc_a));
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(
            streamer.delivered_non_empty_lod.contains(&nb_b),
            "前置条件：B 必须在屏非空"
        );
        assert_ne!(
            streamer.delivered_lod_specs[&nb_b].faces & TransitionFace::NegX.bit(),
            0,
            "前置条件：B 必须已激活 NegX 过渡面"
        );

        // 切到单构网槽，整批撤销清空该自然体接缝：
        // B 严禁按编辑后全空抢先零拷贝晋升，必须与 A 的粗化换挡在同一原子 MeshSwap 中同步退场。
        streamer.set_in_flight_limits(1, 1);
        let undo_out = streamer.apply_vdb_undo(undo).unwrap();
        assert_eq!(undo_out.modified_voxels, fill_edits.len());
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "撤销清空旧非空接缝后，B 必须保留未交付刷新义务"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_b),
            "B 在旧非空过渡网格仍停在屏上时严禁原地改标 spec，避免将 A 粗化与 B 清空拆批"
        );

        ev.clear();
        streamer.wait_until_idle(&mut ev);

        let mut saw_atomic_joint_swap = false;
        let mut saw_split_a_or_b = false;
        for e in &ev {
            match e {
                WorldEvent::MeshSwap(batch) => {
                    let unloads_seam_l0 = batch.unload.contains(&seam_l0);
                    let installs_a = batch.install.iter().any(|(c, _)| *c == anc_a);
                    let installs_b_empty = batch
                        .install
                        .iter()
                        .any(|(c, g)| *c == nb_b && g.is_empty());
                    if unloads_seam_l0 || installs_a || installs_b_empty {
                        if unloads_seam_l0 && installs_a && installs_b_empty {
                            saw_atomic_joint_swap = true;
                        } else {
                            saw_split_a_or_b = true;
                        }
                    }
                }
                WorldEvent::MeshReady { coord, .. } if *coord == anc_a || *coord == nb_b => {
                    saw_split_a_or_b = true;
                }
                WorldEvent::MeshUnloaded(coord) if *coord == seam_l0 => {
                    saw_split_a_or_b = true;
                }
                _ => {}
            }
        }
        assert!(
            saw_atomic_joint_swap,
            "A 粗化卸载旧 L0 残面与 B 刷新清空旧过渡面必须落在同一个原子 MeshSwap 批次"
        );
        assert!(
            !saw_split_a_or_b,
            "单构网槽下清空旧非空接缝严禁把 A 粗化与 B 刷新拆成两批产生半边残面"
        );
        assert!(streamer.is_delivered(anc_a) && !streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(streamer.is_delivered(nb_b) && !streamer.delivered_non_empty_lod.contains(&nb_b));
        assert_eq!(streamer.delivered_lod_specs[&nb_b], TransitionSpec::NONE);
        assert!(!streamer.lod_overlay.has_refresh(nb_b));
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    #[test]
    fn diagonal_neighbor_unrelated_face_spec_update_does_not_block_empty_ancestor_first_brick() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let initial_view = LodViewParams {
            camera_pos: [-48.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        streamer.update_view(initial_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let far_front = LodCoord::new(1, ChunkCoord::new(0, 250, 1));
        let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));

        // 远端 (63, 16016, 120) 位于 L1(0, 250, 1) 内，贴近 nb_diag 的 NegX 面远端（远离共享棱 z=64）。
        let _ = streamer.edit_block([63, 16_016, 120], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(streamer.is_desired(far_front) && streamer.is_delivered(far_front));
        assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
        assert_eq!(streamer.delivered_lod_specs[&nb_diag], TransitionSpec::NONE);

        // 暂停视觉异步派发，把相机移至 (-1, 8008, 8)：far_front 裂开使 nb_diag 的无关 NegX 面进入待更新 spec 状态，
        // 而 A 与 nb_diag 仅共 (NegX, NegZ) 棱且该棱带完全为空。
        streamer.set_in_flight_limits(0, 0);
        let moved_view = LodViewParams {
            camera_pos: [-1.0, 8_008.0, 8.0],
            ..initial_view
        };
        streamer.update_view(moved_view);

        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.is_desired(far_front));
        assert!(streamer.needs_delivered_spec_update(nb_diag));
        assert!(
            !streamer.is_delivered_spec_update_boundary_free(nb_diag),
            "前置条件：nb_diag 的 NegX 远端面因 (63,16016,120) 砖块整体非无表面"
        );

        // 在 A 内远离任何共享面与棱角的 (12, 16016, 16) 放首砖：
        // A 与 nb_diag 的共享棱带全空，A 必须顺利退场且首砖当帧同步交付，不得被 nb_diag 无关 NegX 面误拦。
        let target_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
        let outcome = streamer.edit_block([12, 16_016, 16], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty()),
            "对角邻居无关面的待更新 spec 不得误拦全空共棱的空祖先首砖 1 帧上屏"
        );
        assert!(streamer.is_delivered(target_lod));
        assert!(!streamer.staged_meshes.contains_key(&target_lod));
        assert!(!streamer.is_delivered(anc_a));

        // 恢复派发并等待其余远端更新收敛，验证最终零滞留且 nb_diag 完整更新 NegX 面与共享棱位。
        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        let final_diag_spec = streamer.delivered_lod_specs[&nb_diag];
        assert_ne!(final_diag_spec.faces & TransitionFace::NegX.bit(), 0);
        assert_ne!(
            final_diag_spec.neighbor_faces[TransitionFace::NegZ.index()]
                & TransitionFace::NegX.bit(),
            0
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    #[test]
    fn non_seam_whole_node_refresh_does_not_block_first_brick_delivery() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let view = LodViewParams {
            camera_pos: [24.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 45.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));
        let target_lod = LodCoord::l0(ChunkCoord::new(1, 500, 0));

        // 子场景 A：稳态下 B 远端 (100,16016,16) 非空，直接于距相机 2m 的 (44,16016,16) 放首砖，
        // 虽与 B 块级邻接但旧新 B.NegX 带 x=[59,72) 全空，A 必须退场且首砖当帧同步交付。
        {
            let mut streamer =
                WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
            streamer.update_view(view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            let _ = streamer.edit_block([100, 16_016, 16], brick);
            ev.clear();
            streamer.wait_until_idle(&mut ev);

            assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
            assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
            assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
            assert!(streamer.delivered_non_empty_lod.contains(&nb_b));

            let outcome = streamer.edit_block([44, 16_016, 16], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                outcome
                    .updated_meshes
                    .iter()
                    .any(|(c, g)| *c == target_lod && !g.is_empty()),
                "旧新 B.NegX 采样带全空时，与 B 无关的首砖 (44,16016,16) 必须当帧同步交付，不得被块级粗刷误拦"
            );
            assert!(streamer.is_delivered(target_lod));
            assert!(!streamer.staged_meshes.contains_key(&target_lod));
            assert!(!streamer.is_delivered(anc_a));

            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        }

        // 子场景 B：即便非空 B 自身确有未交付的远端内部刷新义务 (108,16016,16)，只要该刷新未触及 B.NegX，
        // 在 (44,16016,16) 放首砖仍应 1 帧上屏，且 B 自身仍保留内部刷新义务直至收敛交付第二块砖。
        {
            let mut streamer =
                WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
            streamer.update_view(view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            let _ = streamer.edit_block([100, 16_016, 16], brick);
            ev.clear();
            streamer.wait_until_idle(&mut ev);

            streamer.set_in_flight_limits(1, 0);
            let _ = streamer.edit_block([108, 16_016, 16], brick);
            assert!(
                streamer.lod_overlay.has_refresh(nb_b),
                "前置条件：B 远端内部编辑必须建立内容刷新义务"
            );
            assert!(
                !streamer
                    .lod_overlay
                    .has_refresh_on_face(nb_b, TransitionFace::NegX.bit()),
                "远端内部编辑 (108,16016,16) 不得污染 B.NegX 接缝脏掩码"
            );

            let outcome = streamer.edit_block([44, 16_016, 16], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                outcome
                    .updated_meshes
                    .iter()
                    .any(|(c, g)| *c == target_lod && !g.is_empty()),
                "B 仅存在未触及共享面的内部刷新义务时，首砖 (44,16016,16) 仍必须 1 帧上屏"
            );
            assert!(!streamer.is_delivered(anc_a));
            assert!(
                streamer.lod_overlay.has_refresh(nb_b),
                "首砖上屏不得误消 B 自身的内部内容刷新义务"
            );

            streamer.set_in_flight_limits(8, 8);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(!streamer.lod_overlay.has_refresh(nb_b));
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
        }
    }

    #[test]
    fn stale_delivered_coarse_node_returning_to_desired_preserves_refresh_with_second_brick() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let base_view = LodViewParams {
            camera_pos: [24.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 45.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        streamer.update_view(base_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));

        // 1. 稳态：仅放第一块砖 (100,16016,16)，记录单砖时 B 在屏几何基线。
        let _ = streamer.edit_block([100, 16_016, 16], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(streamer.delivered_non_empty_lod.contains(&nb_b));

        let mut single_brick_geom: Option<Arc<SurfaceGeometry>> = None;
        for e in &ev {
            match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                    single_brick_geom = Some(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in &batch.install {
                        if *coord == nb_b {
                            single_brick_geom = Some(Arc::clone(geometry));
                        }
                    }
                }
                _ => {}
            }
        }
        let single_brick_geom = single_brick_geom.expect("第一块砖稳态必须交付 B 网格");
        let single_max_x = single_brick_geom
            .vertices
            .iter()
            .map(|v| v.position[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            single_max_x < 20.0,
            "单砖基线 (100,16016,16) 在 B 局部粗坐标 X 应位于 [18,19]，实测 max_x={single_max_x}"
        );

        // 2. 暂停视觉派发，在 (108,16016,16) 加第二块砖，再移相机 x=32 使 B 裂分离开 desired 但仍在屏。
        streamer.set_in_flight_limits(1, 0);
        let outcome_second = streamer.edit_block([108, 16_016, 16], brick);
        assert_eq!(outcome_second.modified_voxels, 1);
        assert!(streamer.lod_overlay.has_refresh(nb_b));

        let split_b_view = LodViewParams {
            camera_pos: [32.0, 8_008.0, 8.0],
            ..base_view
        };
        streamer.update_view(split_b_view);
        assert!(!streamer.is_desired(nb_b));
        assert!(
            streamer.is_delivered(nb_b) && streamer.stale_delivered.contains(&nb_b),
            "前置条件：派发暂停时 B 离开 desired 但仍停留在屏上"
        );
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "仍在屏（stale_delivered）的旧 B 严禁因离开 desired 而丢失未交付内容刷新义务"
        );

        // 3. 未 poll 在 (12,16016,16) 编辑使 A 裂开并安全退场，再折回 x=24 让 B 重回 desired（新增 NegX 面）。
        let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
        let outcome_a = streamer.edit_block([12, 16_016, 16], brick);
        assert_eq!(outcome_a.modified_voxels, 1);
        assert!(
            outcome_a
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
            "A 应裂开并当帧交付首砖"
        );
        assert!(!streamer.is_delivered(anc_a));
        assert!(streamer.lod_overlay.has_refresh(nb_b));

        streamer.update_view(base_view);
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "B 折返重入 desired 后必须完整保留第二块砖的未交付刷新义务"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_b),
            "含未交付内容刷新义务的 B 折返后严禁被空带零拷贝晋升撤销补算"
        );

        // 4. 恢复派发并收敛：严格核实最终交付的 B 几何包含第二块砖 (108,16016,16) 且与权威参考构网一致。
        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        let final_b_spec = streamer.delivered_lod_specs[&nb_b];
        assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
        assert!(!streamer.lod_overlay.has_refresh(nb_b));

        let mut final_b_geom: Option<Arc<SurfaceGeometry>> = None;
        for e in &ev {
            match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                    final_b_geom = Some(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in &batch.install {
                        if *coord == nb_b {
                            final_b_geom = Some(Arc::clone(geometry));
                        }
                    }
                }
                _ => {}
            }
        }
        let final_b_geom = final_b_geom.expect("收敛阶段必须实际交付刷新后的 B 网格");

        // 核对最终 B 网格严格匹配权威数据现算参考网格，且实际包含第二块砖 (108,16016,16) 的局部粗坐标 X∈[22,23]。
        let ref_job = streamer
            .lod_overlay
            .prepare_lod_job(nb_b, streamer.storage.as_ref());
        let mut expected_b_geom = SurfaceGeometry::default();
        let mut gs = WorldgenScratch::default();
        let mut ms = SurfaceScratch::default();
        let faulted = LodOverlayJob::run_or_procedural(
            ref_job,
            &streamer.generator,
            nb_b,
            &mut gs,
            &mut ms,
            final_b_spec,
            &mut expected_b_geom,
        );
        assert!(faulted.is_empty());
        assert_eq!(
            final_b_geom.vertices.len(),
            expected_b_geom.vertices.len(),
            "最终交付 B 的顶点数必须与包含两块砖的权威参考网格一致"
        );
        assert_eq!(
            final_b_geom.indices, expected_b_geom.indices,
            "最终交付 B 的索引必须与包含两块砖的权威参考网格一致"
        );
        assert!(
            final_b_geom.vertices.len() > single_brick_geom.vertices.len(),
            "最终交付 B 必须包含第二块砖，顶点数应显著大于单砖基线 ({} vs {})",
            final_b_geom.vertices.len(),
            single_brick_geom.vertices.len()
        );
        let final_max_x = final_b_geom
            .vertices
            .iter()
            .map(|v| v.position[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            final_max_x >= 22.0,
            "最终交付 B 几何必须实际包含第二块砖 (108,16016,16)（局部粗坐标 X>=22），实测 max_x={final_max_x}"
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    #[test]
    fn downscaled_max_lod_preserves_refresh_for_still_delivered_coarse_node() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
        let view = LodViewParams {
            camera_pos: [24.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 45.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        streamer.update_view(view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_b = LodCoord::new(1, ChunkCoord::new(1, 250, 0));

        // 1. 单砖稳态：B 在 (100,16016,16) 非空交付，A 为空。
        let _ = streamer.edit_block([100, 16_016, 16], brick);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
        assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(streamer.delivered_non_empty_lod.contains(&nb_b));

        // 2. 暂停视觉派发并临时降档 set_max_lod(0)，使旧非空 B 离开 desired 但仍停留在屏上。
        streamer.set_in_flight_limits(1, 0);
        streamer.set_max_lod(0);
        assert!(!streamer.is_desired(nb_b));
        assert!(
            streamer.is_delivered(nb_b) && streamer.stale_delivered.contains(&nb_b),
            "前置条件：临时降档且暂停派发时旧非空 B 必须仍停留在屏上"
        );

        // 3. 在降档期间先给 B 加第二块砖 (108,16016,16)，再在 A 的 (44,16016,16) 放砖。
        let out_b2 = streamer.edit_block([108, 16_016, 16], brick);
        assert_eq!(out_b2.modified_voxels, 1);
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "临时降档 set_max_lod(0) 期间编辑，仍在屏的高层已交付粗块 B 必须正确登记刷新义务"
        );
        let out_a = streamer.edit_block([44, 16_016, 16], brick);
        assert_eq!(out_a.modified_voxels, 1);
        assert!(streamer.lod_overlay.has_refresh(nb_b));

        // 4. 不 poll 就升回 set_max_lod(1) 并恢复派发：B 重入 desired（新增 NegX 面）不得被空带零拷贝晋升撤销补算。
        streamer.set_max_lod(1);
        assert!(streamer.is_desired(nb_b) && streamer.is_delivered(nb_b));
        assert!(
            streamer.lod_overlay.has_refresh(nb_b),
            "切回 max_lod=1 后 B 必须继续保有第二块砖的未交付刷新义务"
        );
        assert!(
            streamer.needs_delivered_spec_update(nb_b),
            "切回 max_lod=1 后含未交付内容刷新义务的 B 严禁被空带零拷贝晋升"
        );

        streamer.set_in_flight_limits(8, 8);
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        let final_b_spec = streamer.delivered_lod_specs[&nb_b];
        assert_ne!(final_b_spec.faces & TransitionFace::NegX.bit(), 0);
        assert!(!streamer.lod_overlay.has_refresh(nb_b));

        let mut final_b_geom: Option<Arc<SurfaceGeometry>> = None;
        for e in &ev {
            match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == nb_b => {
                    final_b_geom = Some(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in &batch.install {
                        if *coord == nb_b {
                            final_b_geom = Some(Arc::clone(geometry));
                        }
                    }
                }
                _ => {}
            }
        }
        let final_b_geom = final_b_geom.expect("恢复派发收敛阶段必须交付刷新后的 B 网格");

        let ref_job = streamer
            .lod_overlay
            .prepare_lod_job(nb_b, streamer.storage.as_ref());
        let mut expected_b_geom = SurfaceGeometry::default();
        let mut gs = WorldgenScratch::default();
        let mut ms = SurfaceScratch::default();
        let faulted = LodOverlayJob::run_or_procedural(
            ref_job,
            &streamer.generator,
            nb_b,
            &mut gs,
            &mut ms,
            final_b_spec,
            &mut expected_b_geom,
        );
        assert!(faulted.is_empty());
        assert_eq!(final_b_geom.vertices.len(), expected_b_geom.vertices.len());
        assert_eq!(final_b_geom.indices, expected_b_geom.indices);
        let final_max_x = final_b_geom
            .vertices
            .iter()
            .map(|v| v.position[0])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            final_max_x >= 22.0,
            "最终交付 B 必须实际包含降档期间写入的第二块砖 (108,16016,16)（X>=22），实测 max_x={final_max_x}"
        );
        assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
    }

    #[test]
    fn batch_size_invariant_edge_impact_does_not_block_first_brick_delivery() {
        let content = ContentRegistry::builtin_core_arc();
        let brick = content.block_id_by_name("core:brick").unwrap();
        let brick_sample = VoxelSample {
            block: brick,
            ..VoxelSample::AIR
        };
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: -64,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let cfg = StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 1,
        };
        let view = LodViewParams {
            camera_pos: [-1.0, 8_008.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 180.0,
            max_lod: 1,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        let anc_a = LodCoord::new(1, ChunkCoord::new(0, 250, 0));
        let nb_diag = LodCoord::new(1, ChunkCoord::new(1, 250, 1));
        let target_a_lod = LodCoord::l0(ChunkCoord::new(0, 500, 0));
        let shared_edge_bit = transition_edge_bit(TransitionFace::NegX, TransitionFace::NegZ);

        // 两列共 34 格位于同一 L0 块，分别落入 B.NegX (x=68,z=88) 与 B.NegZ (x=88,z=68)，
        // 均不触及共享棱 (NegX,NegZ) 盒 x∈[59,72) ∧ z∈[59,72)。
        let col1: Vec<(WorldVoxel, VoxelSample)> = (16_010..=16_026_i64)
            .map(|y| (WorldVoxel::new(68, y, 88), brick_sample))
            .collect();
        let col2: Vec<(WorldVoxel, VoxelSample)> = (16_010..=16_026_i64)
            .map(|y| (WorldVoxel::new(88, y, 68), brick_sample))
            .collect();
        assert_eq!(col1.len(), 17);
        assert_eq!(col2.len(), 17);

        let run_case = |split_batches: bool| -> (u8, u16) {
            let mut streamer =
                WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
            streamer.update_view(view);
            let mut ev = Vec::new();
            streamer.wait_until_idle(&mut ev);

            // 预置对角块 B 远端非空并等稳。
            let _ = streamer.edit_block([100, 16_016, 100], brick);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(streamer.is_desired(anc_a) && streamer.is_delivered(anc_a));
            assert!(!streamer.delivered_non_empty_lod.contains(&anc_a));
            assert!(streamer.is_desired(nb_diag) && streamer.is_delivered(nb_diag));
            assert!(streamer.delivered_non_empty_lod.contains(&nb_diag));

            // 暂停视觉派发，以单批 34 格或分批 17+17 格提交完全相同的体素集合。
            streamer.set_in_flight_limits(1, 0);
            if split_batches {
                let (o1, _) = streamer.commit_vdb_edits(&col1).unwrap();
                let (o2, _) = streamer.commit_vdb_edits(&col2).unwrap();
                assert_eq!(o1.modified_voxels + o2.modified_voxels, 34);
            } else {
                let mut combined = Vec::with_capacity(34);
                combined.extend_from_slice(&col1);
                combined.extend_from_slice(&col2);
                let (o, _) = streamer.commit_vdb_edits(&combined).unwrap();
                assert_eq!(o.modified_voxels, 34);
            }

            let state = streamer
                .lod_overlay
                .refresh_state(nb_diag)
                .expect("B 必须登记未交付内容刷新义务");
            assert_eq!(
                state.dirty_edge_mask & shared_edge_bit,
                0,
                "34 格编辑均未触及 (NegX,NegZ) 共棱，严禁捏造共棱脏位 (split={split_batches})"
            );

            // 在 A 内 (12,16016,16) 放首砖：无论单批 34 格还是分批 17+17 格，A 均必须退场且首砖当帧同步交付。
            let outcome = streamer.edit_block([12, 16_016, 16], brick);
            assert_eq!(outcome.modified_voxels, 1);
            assert!(
                outcome
                    .updated_meshes
                    .iter()
                    .any(|(c, g)| *c == target_a_lod && !g.is_empty()),
                "单批 34 格与分批 17+17 格语义必须严格一致，首砖均须当帧同步交付 (split={split_batches})"
            );
            assert!(streamer.is_delivered(target_a_lod));
            assert!(!streamer.staged_meshes.contains_key(&target_a_lod));
            assert!(!streamer.is_delivered(anc_a));

            streamer.set_in_flight_limits(8, 8);
            ev.clear();
            streamer.wait_until_idle(&mut ev);
            assert!(streamer.staged_meshes.is_empty() && streamer.stale_delivered.is_empty());
            (state.dirty_face_mask, state.dirty_edge_mask)
        };

        let single_batch_masks = run_case(false);
        let split_batch_masks = run_case(true);
        assert_eq!(
            single_batch_masks, split_batch_masks,
            "一次性 34 格与分批 17+17 格产生的面/棱刷新掩码必须逐位完全一致"
        );
    }
}
