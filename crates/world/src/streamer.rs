use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{
        Arc, OnceLock,
        mpsc::{self, Receiver, Sender},
    },
};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch};
use rayon::prelude::*;
use voxel::{BlockId, CHUNK_VOLUME, ChunkCoord, ChunkData, LocalPos, NaturalId};

use crate::{
    collision::{ColliderSlot, WorldCollider},
    content::ContentRegistry,
    edit::{self, EditOutcome, MinedVoxel, PickedVoxel},
    lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL},
    lod_overlay::{LodOverlay, LodOverlayJob},
    storage::{StorageStats, WorldStorage},
    worldgen::{TerrainGenerator, WorldgenScratch},
};

const LOD_SKIRT_DEPTH: f32 = 0.75;

thread_local! {
    static GEN_SCRATCH: RefCell<WorldgenScratch> = RefCell::new(WorldgenScratch::default());
    static MESH_SCRATCH: RefCell<SurfaceScratch> = RefCell::new(SurfaceScratch::default());
}

/// 面向客户端/渲染层的增量世界事件。
#[derive(Debug, Clone)]
pub enum WorldEvent {
    MeshReady {
        coord: LodCoord,
        geometry: Arc<SurfaceGeometry>,
    },
    MeshUnloaded(LodCoord),
}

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
    pub lod_chunks: [usize; LOD_LEVEL_COUNT],
}

enum WorkerDone {
    Gen {
        coord: ChunkCoord,
        ticket: u64,
        data: Arc<ChunkData>,
    },
    Mesh {
        coord: ChunkCoord,
        ticket: u64,
        geometry: Option<Arc<SurfaceGeometry>>,
    },
    LodMesh {
        coord: LodCoord,
        ticket: u64,
        geometry: Option<Arc<SurfaceGeometry>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AxisBox {
    min: [i64; 3],
    max: [i64; 3],
}

impl AxisBox {
    #[inline]
    const fn around(center: ChunkCoord, radius: i64) -> Self {
        Self {
            min: [
                center.x.saturating_sub(radius),
                center.y.saturating_sub(radius),
                center.z.saturating_sub(radius),
            ],
            max: [
                center.x.saturating_add(radius),
                center.y.saturating_add(radius),
                center.z.saturating_add(radius),
            ],
        }
    }

    #[inline]
    const fn contains(self, c: ChunkCoord) -> bool {
        c.x >= self.min[0]
            && c.x <= self.max[0]
            && c.y >= self.min[1]
            && c.y <= self.max[1]
            && c.z >= self.min[2]
            && c.z <= self.max[2]
    }

    #[inline]
    const fn contains_box(self, inner: Self) -> bool {
        inner.min[0] >= self.min[0]
            && inner.max[0] <= self.max[0]
            && inner.min[1] >= self.min[1]
            && inner.max[1] <= self.max[1]
            && inner.min[2] >= self.min[2]
            && inner.max[2] <= self.max[2]
    }

    #[inline]
    const fn overlaps_box(self, other: Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }

    #[inline]
    const fn children_box(self) -> Self {
        Self {
            min: [self.min[0] * 2, self.min[1] * 2, self.min[2] * 2],
            max: [
                self.max[0] * 2 + 1,
                self.max[1] * 2 + 1,
                self.max[2] * 2 + 1,
            ],
        }
    }

    #[inline]
    fn for_each(self, mut f: impl FnMut(ChunkCoord)) {
        for z in self.min[2]..=self.max[2] {
            for y in self.min[1]..=self.max[1] {
                for x in self.min[0]..=self.max[0] {
                    f(ChunkCoord::new(x, y, z));
                }
            }
        }
    }

    #[inline]
    fn for_each_outside(self, skip: Self, mut f: impl FnMut(ChunkCoord)) {
        if !self.overlaps_box(skip) {
            self.for_each(f);
            return;
        }
        for z in self.min[2]..=self.max[2] {
            let z_in = z >= skip.min[2] && z <= skip.max[2];
            for y in self.min[1]..=self.max[1] {
                let zy_in = z_in && y >= skip.min[1] && y <= skip.max[1];
                if zy_in {
                    let left_end = skip.min[0].min(self.max[0].saturating_add(1));
                    for x in self.min[0]..left_end {
                        f(ChunkCoord::new(x, y, z));
                    }
                    let right_start = skip.max[0].saturating_add(1).max(self.min[0]);
                    for x in right_start..=self.max[0] {
                        f(ChunkCoord::new(x, y, z));
                    }
                } else {
                    for x in self.min[0]..=self.max[0] {
                        f(ChunkCoord::new(x, y, z));
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LevelBox {
    outer: AxisBox,
    hole: Option<AxisBox>,
}

impl LevelBox {
    #[inline]
    const fn contains(self, c: ChunkCoord) -> bool {
        self.outer.contains(c) && !matches!(self.hole, Some(h) if h.contains(c))
    }

    #[inline]
    fn for_each(self, mut f: impl FnMut(ChunkCoord)) {
        self.outer.for_each(|c| {
            if !matches!(self.hole, Some(h) if h.contains(c)) {
                f(c);
            }
        });
    }

    /// 仅遍历属于 `self` 但不属于 `other` 的差集坐标（与 `self` 全扫结果完全一致，避免共享内部无效遍历）。
    #[inline]
    fn for_each_diff(self, other: Self, mut f: impl FnMut(ChunkCoord)) {
        self.outer.for_each_outside(other.outer, |c| {
            if !matches!(self.hole, Some(h) if h.contains(c)) {
                f(c);
            }
        });
        if let Some(other_hole) = other.hole {
            let visit = |c| {
                if other.outer.contains(c) && self.contains(c) {
                    f(c);
                }
            };
            if let Some(self_hole) = self.hole {
                other_hole.for_each_outside(self_hole, visit);
            } else {
                other_hole.for_each(visit);
            }
        }
    }
}

/// 单一权威内存驻留与 Rayon 异步流式加载/构网调度器（L0–L3 同心分层 LOD）。
pub struct WorldStreamer {
    generator: TerrainGenerator,
    config: StreamerConfig,
    storage: Option<Arc<WorldStorage>>,
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    uniform_chunks: usize,
    mixed_chunks: usize,
    total_chunk_bytes: usize,
    focus: Option<(ChunkCoord, i64)>,
    anchors: [ChunkCoord; LOD_LEVEL_COUNT],
    desired_boxes: [Option<LevelBox>; LOD_LEVEL_COUNT],
    next_ticket: u64,
    pending_gen: Vec<(i128, ChunkCoord)>,
    in_flight_gen: HashMap<ChunkCoord, u64>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    in_flight_mesh: HashMap<ChunkCoord, u64>,
    pending_lod: Vec<(i128, LodCoord)>,
    in_flight_lod: HashMap<LodCoord, u64>,
    delivered: [HashSet<ChunkCoord>; LOD_LEVEL_COUNT],
    staged_meshes: HashMap<LodCoord, Arc<SurfaceGeometry>>,
    stale_delivered: HashSet<LodCoord>,
    priority_events: Vec<WorldEvent>,
    pending_events: Vec<WorldEvent>,
    collider: WorldCollider,
    dropped_colliders: Vec<ColliderSlot>,
    empty_geometry: Arc<SurfaceGeometry>,
    lod_overlay: LodOverlay,
    done_tx: Sender<WorkerDone>,
    done_rx: Receiver<WorkerDone>,
}

impl WorldStreamer {
    #[must_use]
    pub fn new(generator: TerrainGenerator, config: StreamerConfig) -> Self {
        let (done_tx, done_rx) = mpsc::channel();
        Self {
            generator,
            config: StreamerConfig {
                max_in_flight_gen: config.max_in_flight_gen.max(1),
                max_in_flight_mesh: config.max_in_flight_mesh.max(1),
                unload_hysteresis: config.unload_hysteresis.max(0),
                max_lod: config.max_lod.min(MAX_LOD_LEVEL),
            },
            storage: None,
            chunks: HashMap::new(),
            uniform_chunks: 0,
            mixed_chunks: 0,
            total_chunk_bytes: 0,
            focus: None,
            anchors: [ChunkCoord::default(); LOD_LEVEL_COUNT],
            desired_boxes: [None; LOD_LEVEL_COUNT],
            next_ticket: 0,
            pending_gen: Vec::new(),
            in_flight_gen: HashMap::new(),
            needs_mesh: HashSet::new(),
            ready_mesh: HashSet::new(),
            in_flight_mesh: HashMap::new(),
            pending_lod: Vec::new(),
            in_flight_lod: HashMap::new(),
            delivered: std::array::from_fn(|_| HashSet::new()),
            staged_meshes: HashMap::new(),
            stale_delivered: HashSet::new(),
            priority_events: Vec::new(),
            pending_events: Vec::new(),
            collider: WorldCollider::new(),
            dropped_colliders: Vec::new(),
            empty_geometry: Arc::new(SurfaceGeometry::default()),
            lod_overlay: LodOverlay::default(),
            done_tx,
            done_rx,
        }
    }

    #[must_use]
    pub fn with_storage(
        generator: TerrainGenerator,
        config: StreamerConfig,
        storage: Arc<WorldStorage>,
    ) -> Self {
        let mut streamer = Self::new(generator, config);
        streamer
            .lod_overlay
            .register_stored_coords(&storage.dirty_coords(), streamer.config.max_lod);
        streamer.storage = Some(storage);
        streamer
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
        self.storage.as_deref().map_or(Ok(()), WorldStorage::flush)
    }

    pub fn shutdown_storage(&self) -> std::io::Result<()> {
        self.storage
            .as_deref()
            .map_or(Ok(()), WorldStorage::flush_and_shutdown)
    }

    /// 清空调度队列、等待全部在途异步任务结束并刷盘关闭持久化存储，确保切世界零句柄/线程残留。
    pub fn shutdown(mut self) -> std::io::Result<()> {
        self.focus = None;
        self.pending_gen.clear();
        self.needs_mesh.clear();
        self.ready_mesh.clear();
        self.pending_lod.clear();
        self.staged_meshes.clear();
        self.stale_delivered.clear();
        self.priority_events.clear();
        self.pending_events.clear();

        let (dummy_tx, dummy_rx) = mpsc::channel();
        let done_tx = std::mem::replace(&mut self.done_tx, dummy_tx);
        let done_rx = std::mem::replace(&mut self.done_rx, dummy_rx);
        drop(done_tx);
        while done_rx.recv().is_ok() {}

        let storage = self.storage.take();
        drop(self);
        match storage {
            Some(s) => s.flush_and_shutdown(),
            None => Ok(()),
        }
    }

    #[must_use]
    pub fn collider(&self) -> &WorldCollider {
        &self.collider
    }

    pub fn collider_mut(&mut self) -> &mut WorldCollider {
        &mut self.collider
    }

    fn ensure_l0_chunk(&mut self, center: ChunkCoord) -> Option<&Arc<ChunkData>> {
        if !self.chunks.contains_key(&center)
            && self.desired_boxes[0].is_some_and(|b| b.outer.contains(center))
        {
            self.in_flight_gen.remove(&center);
            let loaded = load_or_generate_chunk(self.storage.as_deref(), &self.generator, center);
            self.insert_chunk(center, loaded);
        }
        self.chunks.get(&center)
    }

    fn commit_single_chunk_edit(
        &mut self,
        center: ChunkCoord,
        updated: Arc<ChunkData>,
        dirty_candidates: Vec<ChunkCoord>,
    ) -> EditOutcome {
        self.insert_chunk(center, Arc::clone(&updated));
        self.record_dirty_l0_chunks(&[(center, Arc::clone(&updated))]);
        if let Some(storage) = &self.storage {
            storage.mark_dirty(center, updated);
        }
        let dirty_chunks: Vec<ChunkCoord> = dirty_candidates
            .into_iter()
            .filter(|c| self.chunks.contains_key(c))
            .collect();
        let updated_meshes = self.rebuild_dirty_l0_chunks(&dirty_chunks);
        EditOutcome {
            modified_voxels: 1,
            dirty_chunks,
            updated_meshes,
        }
    }

    /// 精准定位射线命中点的破坏目标格与外侧空气放置格（委托给 `edit::pick_natural_break_and_place`）。
    #[must_use]
    pub fn pick_natural_break_and_place(
        &self,
        hit_point: [f32; 3],
        hit_normal: [f32; 3],
    ) -> Option<PickedVoxel> {
        edit::pick_natural_break_and_place(&self.chunks, hit_point, hit_normal)
    }

    /// 直接权威 COW 编辑单格硬方块，并立即同步重建受影响 L0 网格与共享碰撞 BVH。
    pub fn edit_block(&mut self, world_voxel: [i64; 3], block: BlockId) -> EditOutcome {
        let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let Some(chunk) = self.ensure_l0_chunk(center) else {
            return EditOutcome::default();
        };
        if chunk.get(local.index()).block == block {
            return EditOutcome::default();
        }
        let mut editor = chunk.edit();
        editor.set_block(local.index(), block);
        let updated = Arc::new(editor.finish());
        self.commit_single_chunk_edit(center, updated, edit::block_dirty_chunks(center, local))
    }

    /// 单格自然体素增量放置（仅在目标空气格且无硬方块时生效，绝不覆写原山坡实体）。
    pub fn place_natural_voxel(
        &mut self,
        world_voxel: [i64; 3],
        material: NaturalId,
    ) -> EditOutcome {
        let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let Some(chunk) = self.ensure_l0_chunk(center) else {
            return EditOutcome::default();
        };
        let Some(updated) = edit::apply_single_natural_place(chunk, local, material) else {
            return EditOutcome::default();
        };
        self.commit_single_chunk_edit(
            center,
            Arc::new(updated),
            edit::natural_dirty_chunks(center, local),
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
        let Some(chunk) = self.ensure_l0_chunk(center) else {
            return (EditOutcome::default(), None);
        };
        let Some((updated, mined, dirty)) = prepare(chunk, center, local) else {
            return (EditOutcome::default(), None);
        };
        let outcome = self.commit_single_chunk_edit(center, Arc::new(updated), dirty);
        (outcome, Some(mined))
    }

    /// 单格自然体素原子破坏（检查 `diggable`，推回空气并重建受影响脏块，返回 `MinedVoxel`）。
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

    /// 直接权威 COW 球形雕刻/填充自然地形（同步清理残余密度并更新触及 `HALO = 2` 邻域 L0 脏块）。
    pub fn edit_natural_sphere(
        &mut self,
        center_m: [f32; 3],
        radius_m: f32,
        delta_density: i16,
        material: NaturalId,
    ) -> EditOutcome {
        if !radius_m.is_finite() || radius_m <= 0.0 || delta_density == 0 {
            return EditOutcome::default();
        }
        let [(min_c, max_c)] = edit::sphere_candidate_chunks(center_m, radius_m);
        let mut modified_chunks = Vec::new();
        let mut dirty_set = HashSet::new();
        let mut modified_voxels = 0_usize;

        let default_material = self.generator.palette().rock;
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let Some(chunk) = self.chunks.get(&coord) else {
                        continue;
                    };
                    if let Some((updated, dmin, dmax, count)) = edit::apply_sphere_to_chunk(
                        chunk,
                        coord,
                        center_m,
                        radius_m,
                        delta_density,
                        material,
                        default_material,
                    ) {
                        modified_voxels += count;
                        modified_chunks.push((coord, Arc::new(updated)));
                        edit::insert_natural_dirty_neighbors(coord, dmin, dmax, &mut dirty_set);
                    }
                }
            }
        }

        self.commit_chunk_batch(modified_chunks, dirty_set, modified_voxels)
    }

    pub(crate) fn commit_chunk_batch(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
    ) -> EditOutcome {
        if modified_voxels == 0 || modified_chunks.is_empty() {
            return EditOutcome::default();
        }
        self.record_dirty_l0_chunks(&modified_chunks);
        for (coord, chunk) in modified_chunks {
            self.insert_chunk(coord, Arc::clone(&chunk));
            if let Some(storage) = &self.storage {
                storage.mark_dirty(coord, chunk);
            }
        }

        let dirty_chunks: Vec<ChunkCoord> = dirty_set
            .into_iter()
            .filter(|c| self.chunks.contains_key(c))
            .collect();
        let updated_meshes = self.rebuild_dirty_l0_chunks(&dirty_chunks);
        EditOutcome {
            modified_voxels,
            dirty_chunks,
            updated_meshes,
        }
    }

    fn rebuild_dirty_l0_chunks(
        &mut self,
        dirty_coords: &[ChunkCoord],
    ) -> Vec<(LodCoord, Arc<SurfaceGeometry>)> {
        let mut targets = Vec::with_capacity(dirty_coords.len());
        for &coord in dirty_coords {
            let lod = LodCoord::l0(coord);
            if !self.chunks.contains_key(&coord) {
                continue;
            }
            if self.focus.is_some() && !self.is_desired(lod) && !self.is_delivered(lod) {
                continue;
            }
            self.in_flight_mesh.remove(&coord);
            self.needs_mesh.remove(&coord);
            self.ready_mesh.remove(&coord);
            self.staged_meshes.remove(&lod);
            targets.push(coord);
        }
        if targets.is_empty() {
            return Vec::new();
        }

        let built: Vec<(ChunkCoord, Arc<SurfaceGeometry>)> = if targets.len() == 1 {
            let coord = targets[0];
            let slots = self.collect_neighborhood_arcs(coord);
            vec![build_l0_mesh(coord, &slots, &self.empty_geometry)]
        } else {
            let jobs: Vec<(ChunkCoord, [Option<Arc<ChunkData>>; 27])> = targets
                .iter()
                .map(|&coord| (coord, self.collect_neighborhood_arcs(coord)))
                .collect();
            let empty = &self.empty_geometry;
            streamer_pool().install(|| {
                jobs.into_par_iter()
                    .map(|(coord, slots)| build_l0_mesh(coord, &slots, empty))
                    .collect()
            })
        };

        let mut updated_meshes = Vec::with_capacity(built.len());
        for (coord, geom) in built {
            let lod = LodCoord::l0(coord);
            if let Some(anc) = self.find_delivered_ancestor(lod) {
                self.staged_meshes.insert(lod, Arc::clone(&geom));
                if self.are_desired_descendants_ready(anc) {
                    let mut priority = std::mem::take(&mut self.priority_events);
                    self.release_refinement(anc, &mut priority);
                    self.flush_ready_transitions(&mut priority);
                    self.priority_events = priority;
                }
            } else {
                self.stale_delivered.remove(&lod);
                self.insert_delivered(lod);
                if geom.is_empty() {
                    self.collider
                        .remove_deferred(coord, &mut self.dropped_colliders);
                } else {
                    self.collider.upsert_deferred(
                        coord,
                        Arc::clone(&geom),
                        &mut self.dropped_colliders,
                    );
                }
                self.priority_events.retain(
                    |ev| !matches!(ev, WorldEvent::MeshReady { coord: c, .. } if *c == lod),
                );
                self.pending_events.retain(
                    |ev| !matches!(ev, WorldEvent::MeshReady { coord: c, .. } if *c == lod),
                );
                self.priority_events.push(WorldEvent::MeshReady {
                    coord: lod,
                    geometry: Arc::clone(&geom),
                });
                let mut priority = std::mem::take(&mut self.priority_events);
                self.unload_stale_descendants(lod, &mut priority);
                self.priority_events = priority;
            }
            updated_meshes.push((lod, geom));
        }

        self.flush_dropped_colliders();
        updated_meshes
    }

    fn record_dirty_l0_chunks(&mut self, dirty: &[(ChunkCoord, Arc<ChunkData>)]) {
        let affected = self
            .lod_overlay
            .upsert_dirty_batch(dirty, self.config.max_lod);
        let Some((center, _)) = self.focus else {
            return;
        };
        let mut queued = 0_usize;
        for lod in affected {
            if !self.is_desired(lod) {
                continue;
            }
            let force_push = self.in_flight_lod.remove(&lod).is_some()
                || self.staged_meshes.remove(&lod).is_some()
                || self.is_delivered(lod)
                || !self.pending_lod.iter().any(|&(_, c)| c == lod);
            if self.lod_overlay.mark_refresh(lod) && force_push {
                self.pending_lod.push((world_distance_sq(center, lod), lod));
                queued += 1;
            }
        }
        if queued > 0 {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }
    }
    pub fn chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
        self.chunks.get(&coord)
    }

    #[must_use]
    pub fn chunks(&self) -> &HashMap<ChunkCoord, Arc<ChunkData>> {
        &self.chunks
    }

    /// 动态调整后台并发任务上限（冷加载高并发，移动态保留主线程/渲染核余量；`max_mesh = 0` 可暂停构网背压）。
    pub fn set_in_flight_limits(&mut self, max_gen: usize, max_mesh: usize) {
        self.config.max_in_flight_gen = max_gen.max(1);
        self.config.max_in_flight_mesh = max_mesh;
    }

    /// 返回当前生效的最大 LOD 层级。
    #[must_use]
    pub const fn max_lod(&self) -> u8 {
        self.config.max_lod
    }

    /// 运行时切换最大 LOD 层级，并立即按当前焦点重新协调各层活跃区与脏块叠加。
    pub fn set_max_lod(&mut self, max_lod: u8) {
        let clamped = max_lod.min(MAX_LOD_LEVEL);
        if self.config.max_lod == clamped {
            return;
        }
        if clamped > self.config.max_lod {
            self.lod_overlay.expand_max_lod(clamped);
        }
        self.config.max_lod = clamped;
        if let Some((center, load_radius)) = self.focus {
            self.reconcile_focus(center, load_radius, true);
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
            && self.priority_events.is_empty()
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
            lod_chunks: std::array::from_fn(|i| self.delivered[i].len()),
        }
    }

    /// 更新关注中心与基础半径（L0 块数），计算 2×2×2 对齐的多级分层活跃区并原子调度父子切换。
    pub fn update_focus(&mut self, center: ChunkCoord, load_radius: i64) {
        self.reconcile_focus(center, load_radius, false);
    }

    fn reconcile_focus(&mut self, center: ChunkCoord, load_radius: i64, lod_changed: bool) {
        let load_radius = load_radius.max(0);
        if !lod_changed && self.focus == Some((center, load_radius)) {
            return;
        }

        let prev_focus = self.focus;
        let prev_boxes = self.desired_boxes;
        let can_hysteresis = !lod_changed
            && prev_focus.is_some_and(|(prev_center, prev_radius)| {
                prev_radius == load_radius && max_axis_delta(prev_center, center) <= 4
            });

        let (anchors, new_boxes) = compute_level_boxes(
            center,
            load_radius,
            self.config.max_lod,
            prev_focus.map(|_| self.anchors),
            can_hysteresis,
        );
        self.focus = Some((center, load_radius));
        self.anchors = anchors;
        self.desired_boxes = new_boxes;

        let l0_box = new_boxes[0].expect("L0 盒体始终存在").outer;
        let l0_data_keep = if self.config.max_lod == 0 {
            AxisBox::around(
                center,
                load_radius.saturating_add(self.config.unload_hysteresis),
            )
        } else {
            l0_box
        };

        let can_incremental_l0 = !lod_changed
            && self.config.max_lod == 0
            && prev_focus.is_some_and(|(prev_center, prev_radius)| {
                prev_radius == load_radius && max_axis_delta(prev_center, center) <= 2
            });

        let mut dropped_chunks: Vec<Arc<ChunkData>> = Vec::new();
        if let Some((prev_center, _)) = prev_focus
            && can_incremental_l0
        {
            if prev_center != center {
                let unload_radius = load_radius.saturating_add(self.config.unload_hysteresis);
                let mut unload_coords = Vec::new();
                for_each_box_diff(prev_center, center, unload_radius, |coord| {
                    if self.chunks.contains_key(&coord) {
                        unload_coords.push(coord);
                    }
                });
                for coord in unload_coords {
                    if let Some(prev) = self.remove_chunk(coord) {
                        dropped_chunks.push(prev);
                    }
                    let lod = LodCoord::l0(coord);
                    self.in_flight_mesh.remove(&coord);
                    self.needs_mesh.remove(&coord);
                    self.ready_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    self.stale_delivered.remove(&lod);
                    if self.remove_delivered(lod) {
                        self.emit_mesh_unloaded_pending(lod);
                    }
                }
            }
        } else if let Some(prev_l0) = prev_boxes[0]
            .filter(|_| !lod_changed && self.config.max_lod > 0)
            .map(|b| b.outer)
        {
            if prev_l0 != l0_data_keep {
                let mut to_unload = Vec::new();
                prev_l0.for_each_outside(l0_data_keep, |coord| {
                    if self.chunks.contains_key(&coord) {
                        to_unload.push(coord);
                    }
                });
                dropped_chunks.reserve(to_unload.len());
                for coord in to_unload {
                    if let Some(prev) = self.remove_chunk(coord) {
                        dropped_chunks.push(prev);
                    }
                }
            }
        } else {
            let to_unload: Vec<ChunkCoord> = self
                .chunks
                .keys()
                .copied()
                .filter(|&coord| !l0_data_keep.contains(coord))
                .collect();
            dropped_chunks.reserve(to_unload.len());
            for coord in to_unload {
                if let Some(prev) = self.remove_chunk(coord) {
                    dropped_chunks.push(prev);
                }
            }
        }

        if !dropped_chunks.is_empty() {
            streamer_pool().spawn(move || drop(dropped_chunks));
        }

        // 清理已移出新目标区的多级队列与在途票据。
        let max_lod = self.config.max_lod;
        let desired_boxes = &self.desired_boxes;
        self.in_flight_gen
            .retain(|&coord, _| l0_data_keep.contains(coord));
        self.in_flight_mesh
            .retain(|&coord, _| l0_box.contains(coord));
        self.needs_mesh.retain(|&coord| l0_box.contains(coord));
        self.ready_mesh.retain(|&coord| l0_box.contains(coord));
        self.in_flight_lod
            .retain(|&lod, _| is_desired_in(desired_boxes, lod));
        self.staged_meshes
            .retain(|&lod, _| is_desired_in(desired_boxes, lod));

        // 审查不再属于目标区的已交付区块（按层只扫描离开前一次活跃盒的差集与既有 stale_delivered）：
        // - 若存在目标祖先（粗化）或与目标区重叠的粗块（细化），保留在 stale_delivered 中等待原位原子替换；
        // - M1 滞回圈内保留；
        // - 否则已完全离开视距，立即卸载。
        let mut immediate_unloads = Vec::new();
        if !self.stale_delivered.is_empty() {
            let mut drop_stale = Vec::new();
            for &lod in &self.stale_delivered {
                if !self.is_delivered(lod) || is_desired_in(&self.desired_boxes, lod) {
                    drop_stale.push(lod);
                    continue;
                }
                let has_replacement = find_desired_ancestor_in(&self.desired_boxes, max_lod, lod)
                    .is_some()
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
        for (lvl, &prev_opt) in prev_boxes.iter().enumerate() {
            if prev_opt == self.desired_boxes[lvl] {
                continue;
            }
            let level = lvl as u8;
            let desired_opt = self.desired_boxes[lvl];
            if max_lod > 0
                && let (Some(prev_box), Some(new_box)) = (prev_opt, desired_opt)
            {
                let mut exited = Vec::new();
                prev_box.for_each_diff(new_box, |coord| {
                    if self.delivered[lvl].contains(&coord) {
                        exited.push(coord);
                    }
                });
                for coord in exited {
                    let lod = LodCoord::new(level, coord);
                    let has_replacement =
                        find_desired_ancestor_in(&self.desired_boxes, max_lod, lod).is_some()
                            || (level > 0 && self.overlaps_desired_space(lod));
                    if has_replacement {
                        self.stale_delivered.insert(lod);
                    } else {
                        immediate_unloads.push(lod);
                    }
                }
            } else {
                for &coord in &self.delivered[lvl] {
                    if desired_opt.is_some_and(|b| b.contains(coord)) {
                        continue;
                    }
                    if max_lod == 0 && level == 0 && l0_data_keep.contains(coord) {
                        continue;
                    }
                    let lod = LodCoord::new(level, coord);
                    let has_replacement =
                        find_desired_ancestor_in(&self.desired_boxes, max_lod, lod).is_some()
                            || (level > 0 && self.overlaps_desired_space(lod));
                    if has_replacement {
                        self.stale_delivered.insert(lod);
                    } else {
                        immediate_unloads.push(lod);
                    }
                }
            }
        }
        for lod in immediate_unloads {
            self.stale_delivered.remove(&lod);
            if self.remove_delivered(lod) {
                self.emit_mesh_unloaded_pending(lod);
            }
        }

        // 刷新 L0 区域内待构网与待生成队列。
        self.sync_l0_queues(center, prev_boxes[0].map(|b| b.outer), l0_box);

        // 刷新 L1–L3 区域内待采样构网队列。
        let delivered = &self.delivered;
        let staged_meshes = &self.staged_meshes;
        let in_flight_lod = &self.in_flight_lod;
        let desired_boxes = &self.desired_boxes;
        let lod_overlay = &mut self.lod_overlay;
        self.pending_lod.retain_mut(|(dist2, lod)| {
            if is_desired_in(desired_boxes, *lod)
                && (!delivered[lod.level as usize].contains(&lod.coord)
                    || lod_overlay.has_refresh(*lod))
                && !staged_meshes.contains_key(lod)
                && !in_flight_lod.contains_key(lod)
            {
                *dist2 = world_distance_sq(center, *lod);
                true
            } else {
                lod_overlay.clear_refresh(*lod);
                false
            }
        });
        let any_lod_box_changed = (1..=self.config.max_lod).any(|lvl| {
            let i = lvl as usize;
            new_boxes[i].is_some() && prev_boxes[i] != new_boxes[i]
        });
        if any_lod_box_changed {
            let queued_lod: HashSet<LodCoord> = self.pending_lod.iter().map(|&(_, l)| l).collect();
            for level in 1..=self.config.max_lod {
                let Some(new_box) = new_boxes[level as usize] else {
                    continue;
                };
                let prev_opt = prev_boxes[level as usize];
                if prev_opt == Some(new_box) {
                    continue;
                }
                let visit_lod = |coord| {
                    let lod = LodCoord::new(level, coord);
                    if !self.is_delivered(lod)
                        && !self.staged_meshes.contains_key(&lod)
                        && !self.in_flight_lod.contains_key(&lod)
                        && !queued_lod.contains(&lod)
                    {
                        self.pending_lod.push((world_distance_sq(center, lod), lod));
                    }
                };
                if let Some(prev_box) = prev_opt {
                    new_box.for_each_diff(prev_box, visit_lod);
                } else {
                    new_box.for_each(visit_lod);
                }
            }
        }

        // 降序排列，使 pop() 始终弹出距焦点最近的区块。
        if !self.pending_gen.is_empty() {
            self.pending_gen
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }
        if !self.pending_lod.is_empty() {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }

        let mut flushed = std::mem::take(&mut self.pending_events);
        self.flush_ready_transitions(&mut flushed);
        self.pending_events = flushed;

        self.flush_dropped_colliders();
        self.dispatch_pending();
    }

    fn sync_l0_queues(&mut self, center: ChunkCoord, prev_l0: Option<AxisBox>, l0_box: AxisBox) {
        if prev_l0 == Some(l0_box) {
            return;
        }

        // 已就绪但因新增邻块而缺失边界的块回退到 needs_mesh；到达外缘的新块可立刻构网。
        let demote: Vec<ChunkCoord> = self
            .ready_mesh
            .iter()
            .copied()
            .filter(|&c| !self.is_ready_to_mesh(c, l0_box))
            .collect();
        for c in demote {
            self.ready_mesh.remove(&c);
            self.needs_mesh.insert(c);
        }
        let promote: Vec<ChunkCoord> = self
            .needs_mesh
            .iter()
            .copied()
            .filter(|&c| self.is_ready_to_mesh(c, l0_box))
            .collect();
        for c in promote {
            self.needs_mesh.remove(&c);
            self.ready_mesh.insert(c);
        }

        self.pending_gen.retain_mut(|(dist2, coord)| {
            if l0_box.contains(*coord)
                && !self.chunks.contains_key(coord)
                && !self.in_flight_gen.contains_key(coord)
            {
                *dist2 = distance_sq(center, *coord);
                true
            } else {
                false
            }
        });
        let queued_gen: HashSet<ChunkCoord> = self.pending_gen.iter().map(|&(_, c)| c).collect();

        let visit_l0 = |coord| {
            let lod = LodCoord::l0(coord);
            if self.chunks.contains_key(&coord) {
                if !self.is_delivered(lod)
                    && !self.staged_meshes.contains_key(&lod)
                    && !self.in_flight_mesh.contains_key(&coord)
                {
                    self.enqueue_mesh(coord, l0_box);
                }
            } else if !self.in_flight_gen.contains_key(&coord) && !queued_gen.contains(&coord) {
                self.pending_gen.push((distance_sq(center, coord), coord));
            }
        };
        if let Some(prev_box) = prev_l0 {
            l0_box.for_each_outside(prev_box, visit_l0);
        } else {
            l0_box.for_each(visit_l0);
        }
    }

    /// 非阻塞收集已完成区块与网格事件，并继续补齐后台在途任务。
    pub fn poll(&mut self, events: &mut Vec<WorldEvent>) {
        if !self.priority_events.is_empty() {
            events.append(&mut self.priority_events);
        }
        if !self.pending_events.is_empty() {
            events.append(&mut self.pending_events);
        }
        let mut need_transition_flush = false;
        while let Ok(done) = self.done_rx.try_recv() {
            need_transition_flush |= self.handle_done(done, events);
        }
        if need_transition_flush {
            self.flush_ready_transitions(events);
        }
        self.flush_dropped_colliders();
        self.dispatch_pending();
    }

    /// 阻塞等待所有待生成与待构网任务收敛到稳态（供基准与测试使用）。
    pub fn wait_until_idle(&mut self, events: &mut Vec<WorldEvent>) {
        self.poll(events);
        while !self.is_idle() {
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
            if need_transition_flush {
                self.flush_ready_transitions(events);
            }
            self.flush_dropped_colliders();
            self.dispatch_pending();
        }
    }

    fn handle_done(&mut self, done: WorkerDone, events: &mut Vec<WorldEvent>) -> bool {
        match done {
            WorkerDone::Gen {
                coord,
                ticket,
                data,
            } => {
                if self.in_flight_gen.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_gen.remove(&coord);
                let Some((center, load_radius)) = self.focus else {
                    return false;
                };
                let l0_box = self.desired_boxes[0].expect("L0 盒体存在").outer;
                let keep = if self.config.max_lod == 0 {
                    AxisBox::around(
                        center,
                        load_radius.saturating_add(self.config.unload_hysteresis),
                    )
                } else {
                    l0_box
                };
                if !keep.contains(coord) {
                    return false;
                }

                self.insert_chunk(coord, data);
                if l0_box.contains(coord) {
                    self.enqueue_mesh(coord, l0_box);
                }
                for dz in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let Some(nb) = coord.offset(dx, dy, dz) else {
                                continue;
                            };
                            if self.chunks.contains_key(&nb)
                                && l0_box.contains(nb)
                                && !self.ready_mesh.contains(&nb)
                            {
                                self.enqueue_mesh(nb, l0_box);
                            }
                        }
                    }
                }
                false
            }
            WorkerDone::Mesh {
                coord,
                ticket,
                geometry,
            } => {
                if self.in_flight_mesh.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_mesh.remove(&coord);
                let lod = LodCoord::l0(coord);
                if !self.chunks.contains_key(&coord) || !self.is_desired(lod) {
                    return false;
                }
                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                self.deliver_mesh(lod, geom, events)
            }
            WorkerDone::LodMesh {
                coord,
                ticket,
                geometry,
            } => {
                if self.in_flight_lod.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_lod.remove(&coord);
                if !self.is_desired(coord) {
                    return false;
                }
                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                self.deliver_mesh(coord, geom, events)
            }
        }
    }

    fn deliver_mesh(
        &mut self,
        lod: LodCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        if let Some(anc) = self.find_delivered_ancestor(lod) {
            self.staged_meshes.insert(lod, geom);
            if self.are_desired_descendants_ready(anc) {
                self.release_refinement(anc, events);
                return true;
            }
            false
        } else {
            self.staged_meshes.remove(&lod);
            self.stale_delivered.remove(&lod);
            self.insert_delivered(lod);
            self.push_mesh_ready_event(lod, geom, events);
            self.unload_stale_descendants(lod, events);
            false
        }
    }

    fn flush_ready_transitions(&mut self, events: &mut Vec<WorldEvent>) {
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            return;
        }
        loop {
            let mut progressed = false;

            if !self.staged_meshes.is_empty() {
                let ready_staged: Vec<LodCoord> = self
                    .staged_meshes
                    .keys()
                    .copied()
                    .filter(|&lod| self.find_delivered_ancestor(lod).is_none())
                    .collect();
                for lod in ready_staged {
                    if let Some(geom) = self.staged_meshes.remove(&lod) {
                        self.stale_delivered.remove(&lod);
                        self.insert_delivered(lod);
                        self.push_mesh_ready_event(lod, geom, events);
                        self.unload_stale_descendants(lod, events);
                        progressed = true;
                    }
                }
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
                                progressed = true;
                            }
                        }
                    } else if stale.level > 0 && self.overlaps_desired_space(stale) {
                        if self.are_desired_descendants_ready(stale) {
                            self.release_refinement(stale, events);
                            progressed = true;
                        }
                    } else {
                        self.stale_delivered.remove(&stale);
                        if self.remove_delivered(stale) {
                            self.push_mesh_unloaded_event(stale, events);
                            progressed = true;
                        }
                    }
                }
            }

            if !progressed {
                break;
            }
        }
    }

    fn release_refinement(&mut self, anc: LodCoord, events: &mut Vec<WorldEvent>) {
        self.release_staged_descendants(anc, events);
        self.stale_delivered.remove(&anc);
        if self.remove_delivered(anc) {
            self.push_mesh_unloaded_event(anc, events);
        }
    }

    fn release_staged_descendants(&mut self, lod: LodCoord, events: &mut Vec<WorldEvent>) {
        if self.is_desired(lod) {
            if let Some(geom) = self.staged_meshes.remove(&lod) {
                self.stale_delivered.remove(&lod);
                self.insert_delivered(lod);
                self.push_mesh_ready_event(lod, geom, events);
                self.unload_stale_descendants(lod, events);
            }
            return;
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return;
        }
        for child in lod.children() {
            self.release_staged_descendants(child, events);
        }
    }

    fn unload_stale_descendants(&mut self, anc: LodCoord, events: &mut Vec<WorldEvent>) {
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
            if self.remove_delivered(d) {
                self.push_mesh_unloaded_event(d, events);
            }
        }
    }

    fn push_mesh_ready_event(
        &mut self,
        lod: LodCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) {
        if lod.level == 0 {
            if geom.is_empty() {
                self.collider
                    .remove_deferred(lod.coord, &mut self.dropped_colliders);
            } else {
                self.collider.upsert_deferred(
                    lod.coord,
                    Arc::clone(&geom),
                    &mut self.dropped_colliders,
                );
            }
        }
        events.push(WorldEvent::MeshReady {
            coord: lod,
            geometry: geom,
        });
    }

    fn push_mesh_unloaded_event(&mut self, lod: LodCoord, events: &mut Vec<WorldEvent>) {
        if lod.level == 0 {
            self.collider
                .remove_deferred(lod.coord, &mut self.dropped_colliders);
        }
        events.push(WorldEvent::MeshUnloaded(lod));
    }

    fn emit_mesh_unloaded_pending(&mut self, lod: LodCoord) {
        if lod.level == 0 {
            self.collider
                .remove_deferred(lod.coord, &mut self.dropped_colliders);
        }
        self.pending_events.push(WorldEvent::MeshUnloaded(lod));
    }

    fn flush_dropped_colliders(&mut self) {
        if self.dropped_colliders.is_empty() {
            return;
        }
        if self.dropped_colliders.len() >= 4 {
            let batch = std::mem::take(&mut self.dropped_colliders);
            streamer_pool().spawn(move || drop(batch));
        } else {
            self.dropped_colliders.clear();
        }
    }

    fn are_desired_descendants_ready(&self, lod: LodCoord) -> bool {
        if self.is_desired(lod) {
            return self.is_delivered(lod) || self.staged_meshes.contains_key(&lod);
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
        let Some(top) = self.desired_boxes[self.config.max_lod as usize] else {
            return false;
        };
        let shift = self.config.max_lod.saturating_sub(lod.level);
        if lod.level > self.config.max_lod {
            let factor = 1_i64 << (lod.level - self.config.max_lod);
            let lod_at_max = AxisBox {
                min: [
                    lod.coord.x * factor,
                    lod.coord.y * factor,
                    lod.coord.z * factor,
                ],
                max: [
                    (lod.coord.x + 1) * factor - 1,
                    (lod.coord.y + 1) * factor - 1,
                    (lod.coord.z + 1) * factor - 1,
                ],
            };
            return top.outer.overlaps_box(lod_at_max);
        }
        let scale = 1_i64 << shift;
        let top_at_lod = AxisBox {
            min: [
                top.outer.min[0] * scale,
                top.outer.min[1] * scale,
                top.outer.min[2] * scale,
            ],
            max: [
                (top.outer.max[0] + 1) * scale - 1,
                (top.outer.max[1] + 1) * scale - 1,
                (top.outer.max[2] + 1) * scale - 1,
            ],
        };
        top_at_lod.contains(lod.coord)
    }

    fn dispatch_pending(&mut self) {
        let Some((center, _load_radius)) = self.focus else {
            return;
        };

        while self.in_flight_gen.len() < self.config.max_in_flight_gen {
            let Some((_, coord)) = self.pending_gen.pop() else {
                break;
            };
            if self.chunks.contains_key(&coord) || self.in_flight_gen.contains_key(&coord) {
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_gen.insert(coord, ticket);
            let generator = self.generator;
            let storage = self.storage.clone();
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let data = load_or_generate_chunk(storage.as_deref(), &generator, coord);
                let _ = tx.send(WorkerDone::Gen {
                    coord,
                    ticket,
                    data,
                });
            });
        }

        let total_mesh_in_flight = self.in_flight_mesh.len() + self.in_flight_lod.len();
        let mesh_slots = self
            .config
            .max_in_flight_mesh
            .saturating_sub(total_mesh_in_flight);
        if mesh_slots == 0 || (self.ready_mesh.is_empty() && self.pending_lod.is_empty()) {
            return;
        }

        // L0 优先占槽；若存在待粗化/远景 LOD 队列则为其保底 2 槽，避免大视距移动时远景粗化被 L0 饿死。
        let lod_reserve = if !self.pending_lod.is_empty() && mesh_slots >= 4 {
            2
        } else {
            0
        };
        let l0_budget = mesh_slots
            .saturating_sub(lod_reserve)
            .min(self.ready_mesh.len());
        if l0_budget > 0 {
            let mut ready: Vec<(i128, ChunkCoord)> = self
                .ready_mesh
                .iter()
                .copied()
                .map(|coord| (distance_sq(center, coord), coord))
                .collect();
            if ready.len() > l0_budget {
                let nth = l0_budget - 1;
                ready.select_nth_unstable_by_key(nth, |entry| entry.0);
                ready.truncate(l0_budget);
            }
            ready.sort_unstable_by_key(|entry| entry.0);

            for (_, coord) in ready {
                self.ready_mesh.remove(&coord);
                self.needs_mesh.remove(&coord);
                self.next_ticket += 1;
                let ticket = self.next_ticket;
                self.in_flight_mesh.insert(coord, ticket);
                let slots = self.collect_neighborhood_arcs(coord);
                let tx = self.done_tx.clone();
                let empty = Arc::clone(&self.empty_geometry);
                streamer_pool().spawn(move || {
                    let (_, geom) = build_l0_mesh(coord, &slots, &empty);
                    let geometry = if geom.is_empty() { None } else { Some(geom) };
                    let _ = tx.send(WorkerDone::Mesh {
                        coord,
                        ticket,
                        geometry,
                    });
                });
            }
        }

        let lod_slots = mesh_slots.saturating_sub(l0_budget);
        let mut dispatched_lod = 0_usize;
        while dispatched_lod < lod_slots {
            let Some((_, coord)) = self.pending_lod.pop() else {
                break;
            };
            let force_refresh = self.lod_overlay.take_refresh(coord);
            if !self.is_desired(coord)
                || (self.is_delivered(coord) && !force_refresh)
                || self.staged_meshes.contains_key(&coord)
                || self.in_flight_lod.contains_key(&coord)
            {
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_lod.insert(coord, ticket);
            dispatched_lod += 1;
            let generator = self.generator;
            let overlay_job = self
                .lod_overlay
                .prepare_lod_job(coord, self.storage.as_ref());
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let geometry = GEN_SCRATCH.with(|gen_cell| {
                    MESH_SCRATCH.with(|mesh_cell| {
                        let mut out = SurfaceGeometry::default();
                        let build = |gs: &mut WorldgenScratch, ms: &mut SurfaceScratch| {
                            LodOverlayJob::run_or_procedural(
                                overlay_job,
                                &generator,
                                coord,
                                gs,
                                ms,
                                LOD_SKIRT_DEPTH,
                                &mut out,
                            );
                        };
                        match (gen_cell.try_borrow_mut(), mesh_cell.try_borrow_mut()) {
                            (Ok(mut gs), Ok(mut ms)) => build(&mut gs, &mut ms),
                            _ => build(
                                &mut WorldgenScratch::default(),
                                &mut SurfaceScratch::default(),
                            ),
                        }
                        out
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
                    geometry: payload,
                });
            });
        }
    }

    #[inline]
    fn is_desired(&self, lod: LodCoord) -> bool {
        is_desired_in(&self.desired_boxes, lod)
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
        find_desired_ancestor_in(&self.desired_boxes, self.config.max_lod, lod)
    }

    fn insert_delivered(&mut self, lod: LodCoord) {
        self.delivered[lod.level as usize].insert(lod.coord);
    }

    fn remove_delivered(&mut self, lod: LodCoord) -> bool {
        self.delivered[lod.level as usize].remove(&lod.coord)
    }

    fn enqueue_mesh(&mut self, coord: ChunkCoord, l0_box: AxisBox) {
        if self.in_flight_mesh.contains_key(&coord) {
            return;
        }
        if self.is_ready_to_mesh(coord, l0_box) {
            self.needs_mesh.remove(&coord);
            self.ready_mesh.insert(coord);
        } else {
            self.needs_mesh.insert(coord);
        }
    }

    fn is_ready_to_mesh(&self, coord: ChunkCoord, l0_box: AxisBox) -> bool {
        if self.in_flight_mesh.contains_key(&coord)
            || !self.chunks.contains_key(&coord)
            || !l0_box.contains(coord)
        {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if l0_box.contains(nb) && !self.chunks.contains_key(&nb) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn collect_neighborhood_arcs(&self, coord: ChunkCoord) -> [Option<Arc<ChunkData>>; 27] {
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            coord
                .offset(dx, dy, dz)
                .and_then(|c| self.chunks.get(&c).cloned())
        })
    }

    fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
            self.sub_chunk_stats(&prev);
        }
        self.add_chunk_stats(&chunk);
    }

    fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        let prev = self.chunks.remove(&coord)?;
        self.sub_chunk_stats(&prev);
        Some(prev)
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
        let avail = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let env = std::env::var("RAYON_NUM_THREADS").ok();
        let threads = resolve_worker_threads(env.as_deref(), avail);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("verdantor-world-{i}"))
            .build()
            .expect("初始化世界流式工作线程池")
    })
}

#[inline]
fn resolve_worker_threads(env_val: Option<&str>, available_cpus: usize) -> usize {
    env_val
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| available_cpus.saturating_sub(2).max(2))
}

fn load_or_generate_chunk(
    storage: Option<&WorldStorage>,
    generator: &TerrainGenerator,
    coord: ChunkCoord,
) -> Arc<ChunkData> {
    if let Some(storage) = storage {
        match storage.load_chunk(coord) {
            Ok(Some(chunk)) => return chunk,
            Ok(None) => {}
            Err(err) => eprintln!("verdantor storage load failed for {coord:?}: {err}"),
        }
    }
    let data = GEN_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            generator.generate_chunk_with(coord, &mut scratch)
        } else {
            generator.generate_chunk(coord)
        }
    });
    Arc::new(data)
}

fn compute_level_boxes(
    center: ChunkCoord,
    load_radius: i64,
    max_lod: u8,
    prev_anchors: Option<[ChunkCoord; LOD_LEVEL_COUNT]>,
    can_hysteresis: bool,
) -> (
    [ChunkCoord; LOD_LEVEL_COUNT],
    [Option<LevelBox>; LOD_LEVEL_COUNT],
) {
    let r = load_radius.max(0);
    let mut anchors = [ChunkCoord::default(); LOD_LEVEL_COUNT];
    let mut boxes = [None; LOD_LEVEL_COUNT];
    anchors[0] = center;

    if max_lod == 0 {
        boxes[0] = Some(LevelBox {
            outer: AxisBox::around(center, r),
            hole: None,
        });
        return (anchors, boxes);
    }

    let max_idx = max_lod as usize;
    let mut level_centers = [ChunkCoord::default(); LOD_LEVEL_COUNT];
    for (lvl, slot) in level_centers.iter_mut().enumerate().take(max_idx + 1) {
        *slot = ChunkCoord::new(
            center.x.div_euclid(1_i64 << lvl),
            center.y.div_euclid(1_i64 << lvl),
            center.z.div_euclid(1_i64 << lvl),
        );
    }

    let use_deadband = can_hysteresis && r >= 6;
    for lvl in 1..=max_idx {
        if use_deadband && let Some(prev) = prev_anchors {
            let child = level_centers[lvl - 1];
            let p = prev[lvl];
            anchors[lvl] = ChunkCoord::new(
                hysteresis_anchor_axis(child.x, p.x),
                hysteresis_anchor_axis(child.y, p.y),
                hysteresis_anchor_axis(child.z, p.z),
            );
        } else {
            anchors[lvl] = level_centers[lvl];
        }
    }

    let mut covered = [AxisBox::around(ChunkCoord::default(), 0); LOD_LEVEL_COUNT];
    for lvl in 1..=max_idx {
        covered[lvl] = covered_box_for(level_centers[lvl - 1], anchors[lvl], r);
    }

    let mut outer = [AxisBox::around(ChunkCoord::default(), 0); LOD_LEVEL_COUNT];
    outer[max_idx] = AxisBox::around(level_centers[max_idx], r);
    for lvl in (0..max_idx).rev() {
        if !outer[lvl + 1].contains_box(covered[lvl + 1]) {
            anchors[lvl + 1] = level_centers[lvl + 1];
            covered[lvl + 1] = AxisBox::around(level_centers[lvl + 1], (r + 1) / 2);
        }
        debug_assert!(outer[lvl + 1].contains_box(covered[lvl + 1]));
        outer[lvl] = covered[lvl + 1].children_box();
    }

    boxes[0] = Some(LevelBox {
        outer: outer[0],
        hole: None,
    });
    for lvl in 1..=max_idx {
        boxes[lvl] = Some(LevelBox {
            outer: outer[lvl],
            hole: Some(covered[lvl]),
        });
    }
    (anchors, boxes)
}

#[inline]
const fn hysteresis_anchor_axis(child: i64, prev_anchor: i64) -> i64 {
    let low = prev_anchor * 2 - 1;
    let high = prev_anchor * 2 + 2;
    if child >= low && child <= high {
        prev_anchor
    } else {
        child.div_euclid(2)
    }
}

#[inline]
const fn covered_box_for(child_center: ChunkCoord, anchor: ChunkCoord, r: i64) -> AxisBox {
    if r >= 6 {
        AxisBox::around(anchor, (r + 1) / 2)
    } else {
        AxisBox {
            min: [
                (child_center.x - r).div_euclid(2),
                (child_center.y - r).div_euclid(2),
                (child_center.z - r).div_euclid(2),
            ],
            max: [
                (child_center.x + r).div_euclid(2),
                (child_center.y + r).div_euclid(2),
                (child_center.z + r).div_euclid(2),
            ],
        }
    }
}

#[inline]
const fn is_desired_in(boxes: &[Option<LevelBox>; LOD_LEVEL_COUNT], lod: LodCoord) -> bool {
    let idx = lod.level as usize;
    if idx >= LOD_LEVEL_COUNT {
        return false;
    }
    match boxes[idx] {
        Some(b) => b.contains(lod.coord),
        None => false,
    }
}

#[inline]
const fn find_desired_ancestor_in(
    boxes: &[Option<LevelBox>; LOD_LEVEL_COUNT],
    max_lod: u8,
    lod: LodCoord,
) -> Option<LodCoord> {
    let mut cur = lod;
    while cur.level < max_lod {
        cur = cur.parent();
        if is_desired_in(boxes, cur) {
            return Some(cur);
        }
    }
    None
}

fn extract_chunk_mesh(
    slots: &[Option<Arc<ChunkData>>; 27],
    scratch: &mut SurfaceScratch,
    out: &mut SurfaceGeometry,
) {
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| slots[i].as_deref());
    let mut nb = ChunkNeighborhood::from_grid(refs).expect("中心 Chunk 槽位在构网前已保证非空");
    if let Some(uniform) = nb.center().uniform_value() {
        nb = nb.with_missing_default(uniform.natural);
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
fn max_axis_delta(a: ChunkCoord, b: ChunkCoord) -> i128 {
    let dx = (i128::from(a.x) - i128::from(b.x)).abs();
    let dy = (i128::from(a.y) - i128::from(b.y)).abs();
    let dz = (i128::from(a.z) - i128::from(b.z)).abs();
    dx.max(dy).max(dz)
}

fn axis_split(
    r: i128,
    shift: i128,
) -> (
    [std::ops::RangeInclusive<i128>; 2],
    std::ops::RangeInclusive<i128>,
) {
    let low = (-r)..=(r.min(shift - r - 1));
    let high = ((-r).max(shift + r + 1))..=r;
    let inside = ((-r).max(shift - r))..=(r.min(shift + r));
    ([low, high], inside)
}

/// 仅遍历 `box(from_c, radius) \ box(avoid_c, radius)` 的精确边界壳体，避免每次跨块全表扫描。
fn for_each_box_diff(
    from_c: ChunkCoord,
    avoid_c: ChunkCoord,
    radius: i64,
    mut f: impl FnMut(ChunkCoord),
) {
    let r = i128::from(radius);
    let sx = i128::from(avoid_c.x) - i128::from(from_c.x);
    let sy = i128::from(avoid_c.y) - i128::from(from_c.y);
    let sz = i128::from(avoid_c.z) - i128::from(from_c.z);

    let (z_out, z_in) = axis_split(r, sz);
    let (y_out, y_in) = axis_split(r, sy);
    let (x_out, _) = axis_split(r, sx);

    let mut emit = |dx: i128, dy: i128, dz: i128| {
        if let (Ok(dx), Ok(dy), Ok(dz)) = (i64::try_from(dx), i64::try_from(dy), i64::try_from(dz))
            && let Some(coord) = from_c.offset(dx, dy, dz)
        {
            f(coord);
        }
    };

    for z_range in z_out {
        for dz in z_range {
            for dy in -r..=r {
                for dx in -r..=r {
                    emit(dx, dy, dz);
                }
            }
        }
    }
    for dz in z_in {
        for y_range in y_out.clone() {
            for dy in y_range {
                for dx in -r..=r {
                    emit(dx, dy, dz);
                }
            }
        }
        for dy in y_in.clone() {
            for x_range in x_out.clone() {
                for dx in x_range {
                    emit(dx, dy, dz);
                }
            }
        }
    }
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

    fn within_radius(center: ChunkCoord, radius: i64, coord: ChunkCoord) -> bool {
        let r = i128::from(radius);
        let dx = (i128::from(coord.x) - i128::from(center.x)).abs();
        let dy = (i128::from(coord.y) - i128::from(center.y)).abs();
        let dz = (i128::from(coord.z) - i128::from(center.z)).abs();
        dx.max(dy).max(dz) <= r
    }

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
        assert_eq!(stats.lod_chunks, [27, 0, 0, 0]);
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
    fn cascaded_lod_boxes_partition_space_without_gaps_or_overlaps() {
        // 数学校验所有半径（含默认 r=8）与移动滞回下每级外盒与子覆盖盒严格 2×2×2 对齐。
        let mut prev_anchors = None;
        for step in 0..10_i64 {
            let center = ChunkCoord::new(step, -step / 2, step * 2 - 5);
            let (anchors, boxes) =
                compute_level_boxes(center, 8, MAX_LOD_LEVEL, prev_anchors, step > 0);
            prev_anchors = Some(anchors);
            for lvl in 0..MAX_LOD_LEVEL as usize {
                let outer = boxes[lvl].unwrap().outer;
                let parent = boxes[lvl + 1].unwrap();
                let hole = parent.hole.unwrap();
                assert!(parent.outer.contains_box(hole));
                assert_eq!(outer, hole.children_box());
            }
        }

        // 穷举验证小半径完整 L0 网格覆盖无空洞、无双层重叠。
        for r in [1_i64, 2] {
            for center in [
                ChunkCoord::new(0, 0, 0),
                ChunkCoord::new(1, -1, 2),
                ChunkCoord::new(-3, 2, -5),
            ] {
                let (_, boxes) = compute_level_boxes(center, r, MAX_LOD_LEVEL, None, false);
                let top = boxes[MAX_LOD_LEVEL as usize].unwrap().outer;
                let top_span = 1_i64 << MAX_LOD_LEVEL;
                let mut cover_counts: HashMap<ChunkCoord, usize> = HashMap::new();

                for level in 0..=MAX_LOD_LEVEL {
                    let b = boxes[level as usize].unwrap();
                    let factor = 1_i64 << level;
                    b.for_each(|c| {
                        for dz in 0..factor {
                            for dy in 0..factor {
                                for dx in 0..factor {
                                    let l0 = ChunkCoord::new(
                                        c.x * factor + dx,
                                        c.y * factor + dy,
                                        c.z * factor + dz,
                                    );
                                    *cover_counts.entry(l0).or_insert(0) += 1;
                                }
                            }
                        }
                    });
                }

                let expected_l0 = AxisBox {
                    min: [
                        top.min[0] * top_span,
                        top.min[1] * top_span,
                        top.min[2] * top_span,
                    ],
                    max: [
                        (top.max[0] + 1) * top_span - 1,
                        (top.max[1] + 1) * top_span - 1,
                        (top.max[2] + 1) * top_span - 1,
                    ],
                };
                let expected_vol = (expected_l0.max[0] - expected_l0.min[0] + 1)
                    * (expected_l0.max[1] - expected_l0.min[1] + 1)
                    * (expected_l0.max[2] - expected_l0.min[2] + 1);
                assert_eq!(cover_counts.len() as i64, expected_vol);
                assert!(cover_counts.values().all(|&n| n == 1));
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
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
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
        assert_eq!(streamer.stats().lod_chunks, [216, 189, 189, 98]);

        // 连续步骤触发同级、细化、粗化与跨级跳转，全程校验任意时刻无父子双层重叠，并在同 L3 盒内校验零空洞。
        let verify_no_holes = |live: &HashSet<LodCoord>, box_l0: AxisBox| {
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
                            if box_l0.contains(c) {
                                *counts.entry(c).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            box_l0.for_each(|c| {
                assert_eq!(
                    counts.get(&c).copied(),
                    Some(1),
                    "中间帧出现空洞或重叠 {c:?}"
                );
            });
        };

        let same_l3_l0 = AxisBox {
            min: [-16, -16, -16],
            max: [23, 23, 23],
        };
        streamer.update_focus(ChunkCoord::new(2, 0, 0), 2);
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            apply_events(std::mem::take(&mut ev), &mut live, &mut live_non_empty_l0);
            verify_no_holes(&live, same_l3_l0);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        for next_focus in [ChunkCoord::new(4, 0, -2), ChunkCoord::new(40, 0, 0)] {
            streamer.update_focus(next_focus, 2);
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
            assert_eq!(stats.loaded_chunks, 216);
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

        // 2. 平滑球形挖坑后射线命中深度明显加深，且优先事件通道可直接拉取更新。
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
        assert!(!drained.is_empty(), "高优先级通道应即时产出编辑网格事件");
    }

    #[test]
    fn worker_thread_count_reserves_two_cores_unless_env_overrides() {
        assert_eq!(resolve_worker_threads(None, 16), 14);
        assert_eq!(resolve_worker_threads(None, 4), 2);
        assert_eq!(resolve_worker_threads(None, 2), 2);
        assert_eq!(resolve_worker_threads(Some("6"), 16), 6);
        assert_eq!(resolve_worker_threads(Some("0"), 16), 14);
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
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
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
        assert_eq!(streamer.max_lod(), 3);
        assert!(streamer.stats().lod_chunks[3] > 0);

        for target_lod in [1_u8, 3, 0, 2] {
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
}
