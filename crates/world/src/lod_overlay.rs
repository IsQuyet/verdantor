use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::{Arc, RwLock},
};

use mesher::{
    BLOCK_EDGE, BLOCK_EDGE2, BLOCK_HALO, FIELD_EDGE, HALO, SurfaceGeometry, SurfaceScratch,
    TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS, TransitionFace, TransitionSpec,
    transition_slab_index,
};
use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BRICKS_PER_AXIS, BlockId, BrickIndex, BrickView, ChunkCoord,
    ChunkData, ColumnKind, LocalPos, NaturalId, NaturalSample, VoxelSample,
};

use crate::{
    lod::{LodCoord, MAX_LOD_LEVEL},
    storage::WorldStorage,
    worldgen::{TerrainGenerator, WorldgenScratch, encode_distance_f32},
};

const BRICK_EDGE_USIZE: usize = BRICK_EDGE as usize;
const BRICK_EDGE2_USIZE: usize = BRICK_EDGE_USIZE * BRICK_EDGE_USIZE;
static EMPTY_BLOCK_CHUNK: ChunkData = ChunkData::uniform(VoxelSample::AIR);

/// 稀疏 L0 脏块到 L1–L4 远景粗块的按需叠加索引与共享数据缓存。
///
/// 未被任何脏 L0 块（含 1 格粗 halo 边界）触及的远景块保持 `O(1)` 零额外开销快路径。
#[derive(Default)]
pub(crate) struct LodOverlay {
    dirty_l0: HashSet<ChunkCoord>,
    dirty_y_coords: BTreeSet<i64>,
    lod_to_dirty: HashMap<LodCoord, Vec<ChunkCoord>>,
    chunk_cache: Arc<RwLock<HashMap<ChunkCoord, Arc<ChunkData>>>>,
    refresh_pending: HashSet<LodCoord>,
    max_registered_lod: u8,
}

/// 传给后台 Rayon 构网线程的只读叠加任务快照。
pub(crate) struct LodOverlayJob {
    coord: LodCoord,
    dirty_coords: Vec<ChunkCoord>,
    cached: Vec<Option<Arc<ChunkData>>>,
    cache: Arc<RwLock<HashMap<ChunkCoord, Arc<ChunkData>>>>,
    storage: Option<Arc<WorldStorage>>,
}

impl LodOverlay {
    /// 启动时从 `WorldStorage` 注册已有脏 L0 坐标集合（不立即读盘体素载荷）。
    pub(crate) fn register_stored_coords(&mut self, coords: &[ChunkCoord], max_lod: u8) {
        let target_lod = max_lod.min(MAX_LOD_LEVEL).max(self.max_registered_lod);
        self.max_registered_lod = target_lod;
        for &coord in coords {
            self.register_coord(coord, target_lod);
        }
    }

    /// 运行时提升最大 LOD 层级时，为既有的稀疏脏 L0 坐标补全高层级映射。
    pub(crate) fn expand_max_lod(&mut self, max_lod: u8) {
        let target_lod = max_lod.min(MAX_LOD_LEVEL);
        if target_lod <= self.max_registered_lod {
            return;
        }
        let start = self.max_registered_lod.saturating_add(1).max(1);
        for &coord in &self.dirty_l0 {
            for_each_affected_lod_range(coord, start, target_lod, |lod| {
                self.lod_to_dirty.entry(lod).or_default().push(coord);
            });
        }
        self.max_registered_lod = target_lod;
    }

    /// 批量记录在内存修改的 L0 脏块，返回受影响的去重 `LodCoord`（`1..=max_lod`）。
    pub(crate) fn upsert_dirty_batch(
        &mut self,
        dirty: &[(ChunkCoord, Arc<ChunkData>)],
        max_lod: u8,
    ) -> Vec<LodCoord> {
        let mut affected = Vec::new();
        let target_lod = max_lod.min(MAX_LOD_LEVEL).max(self.max_registered_lod);
        self.max_registered_lod = target_lod;
        if let Ok(mut guard) = self.chunk_cache.write() {
            for (coord, chunk) in dirty {
                guard.insert(*coord, Arc::clone(chunk));
            }
        }
        for (coord, _) in dirty {
            self.register_coord(*coord, target_lod);
            for_each_affected_lod(*coord, max_lod, |lod| {
                if !affected.contains(&lod) {
                    affected.push(lod);
                }
            });
        }
        affected
    }

    #[inline]
    pub(crate) fn mark_refresh(&mut self, lod: LodCoord) -> bool {
        self.refresh_pending.insert(lod)
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_refresh(&self, lod: LodCoord) -> bool {
        self.refresh_pending.contains(&lod)
    }

    #[inline]
    pub(crate) fn take_refresh(&mut self, lod: LodCoord) -> bool {
        self.refresh_pending.remove(&lod)
    }

    #[inline]
    pub(crate) fn clear_refresh(&mut self, lod: LodCoord) {
        self.refresh_pending.remove(&lod);
    }

    /// 释放已确认持久化且已离开热区块驻留集的冷区块载荷，仅保留轻量坐标索引。
    pub(crate) fn evict_persisted_cold(
        &self,
        hot_chunks: &HashMap<ChunkCoord, Arc<ChunkData>>,
        storage: &WorldStorage,
    ) {
        if let Ok(mut guard) = self.chunk_cache.write()
            && !guard.is_empty()
        {
            guard.retain(|coord, _| {
                hot_chunks.contains_key(coord) || !storage.is_chunk_persisted_clean(*coord)
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_chunk_count(&self) -> usize {
        self.chunk_cache.read().map_or(0, |g| g.len())
    }

    /// O(1) 查询指定 LOD 节点（或其 1 格构网边带）是否包含玩家脏 L0 块。
    #[inline]
    #[must_use]
    pub(crate) fn has_dirty_in_node(&self, coord: LodCoord) -> bool {
        if self.dirty_l0.is_empty() {
            return false;
        }
        if coord.level == 0 {
            self.dirty_l0.contains(&coord.coord)
        } else {
            self.lod_to_dirty.contains_key(&coord)
        }
    }

    /// 若 `lod` 与任何脏 L0 块相交则返回叠加任务；未命中时返回 `None`（零堆分配）。
    pub(crate) fn prepare_lod_job(
        &self,
        lod: LodCoord,
        storage: Option<&Arc<WorldStorage>>,
    ) -> Option<LodOverlayJob> {
        if self.lod_to_dirty.is_empty() {
            return None;
        }
        let dirty = self.lod_to_dirty.get(&lod)?;
        let cache_guard = self.chunk_cache.read().ok();
        let cached = dirty
            .iter()
            .map(|c| cache_guard.as_ref().and_then(|m| m.get(c).cloned()))
            .collect();
        Some(LodOverlayJob {
            coord: lod,
            dirty_coords: dirty.clone(),
            cached,
            cache: Arc::clone(&self.chunk_cache),
            storage: storage.cloned(),
        })
    }

    /// 查询落在世界垂直窗口 `[min_y_m, max_y_m]` 内的稀疏脏 L0 块垂直包围区间（米），
    /// 避免地面旧编辑与高空浮岛编辑跨数千米空域相互拉长垂直根栈。
    #[must_use]
    pub(crate) fn dirty_y_bounds_in_range_m(
        &self,
        min_y_m: f32,
        max_y_m: f32,
    ) -> Option<(f32, f32)> {
        if self.dirty_y_coords.is_empty() {
            return None;
        }
        let chunk_m = crate::collision::CHUNK_SIZE_METERS;
        let min_cy = (min_y_m / chunk_m).floor() as i64;
        let max_cy = (max_y_m / chunk_m).ceil() as i64;
        if min_cy > max_cy {
            return None;
        }
        let mut range = self.dirty_y_coords.range(min_cy..=max_cy);
        let first = *range.next()?;
        let last = range.next_back().copied().unwrap_or(first);
        Some((first as f32 * chunk_m, (last + 1) as f32 * chunk_m))
    }

    fn register_coord(&mut self, coord: ChunkCoord, max_lod: u8) {
        if !self.dirty_l0.insert(coord) {
            return;
        }
        self.dirty_y_coords.insert(coord.y);
        for_each_affected_lod(coord, max_lod, |lod| {
            self.lod_to_dirty.entry(lod).or_default().push(coord);
        });
    }
}

impl LodOverlayJob {
    /// 按可选叠加任务生成 LOD 网格；无叠加任务时直走纯程序化零开销快路径。
    /// 返回加载过程中遇到的故障区块坐标及原因（不返回错误静默伪造为程序化地形）。
    pub(crate) fn run_or_procedural(
        job: Option<Self>,
        generator: &TerrainGenerator,
        coord: LodCoord,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) -> Vec<(ChunkCoord, String)> {
        match job {
            Some(job) => job.generate_into(generator, gen_scratch, surf_scratch, spec, out),
            None => {
                generator.generate_lod_mesh_into(coord, gen_scratch, surf_scratch, spec, out);
                Vec::new()
            }
        }
    }

    /// 生成带稀疏脏块降采样覆写的 L1–L4 统一网格（含自然地形 + 硬方块 + 接触裁剪 + 1:2 Transvoxel 过渡）。
    pub(crate) fn generate_into(
        self,
        generator: &TerrainGenerator,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) -> Vec<(ChunkCoord, String)> {
        out.vertices.clear();
        out.indices.clear();
        out.enclosed_underground = false;
        let Some(lod_origin) = self.coord.origin_voxel() else {
            return Vec::new();
        };

        let mut resolved = Vec::with_capacity(self.dirty_coords.len());
        let mut faulted = Vec::new();
        for (coord, cached_opt) in self
            .dirty_coords
            .iter()
            .copied()
            .zip(self.cached.iter().cloned())
        {
            match self.resolve_dirty_chunk(coord, cached_opt) {
                Ok(Some(chunk)) => resolved.push((coord, chunk)),
                Ok(None) => {}
                Err(reason) => faulted.push((coord, reason)),
            }
        }
        if !faulted.is_empty() {
            return faulted;
        }
        if resolved.is_empty() {
            generator.generate_lod_mesh_into(self.coord, gen_scratch, surf_scratch, spec, out);
            return Vec::new();
        }

        generator.fill_lod_halo_full(self.coord, gen_scratch, surf_scratch);

        let any_blocks = resolved
            .iter()
            .any(|(_, chunk)| !chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block));
        let mut center_has_blocks = false;
        let mut halo_has_blocks = false;
        if any_blocks {
            let blocks = surf_scratch.block_halo_buffer_mut();
            blocks.fill(BlockId(0));
            for &(c_coord, ref chunk) in &resolved {
                if !chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block) {
                    apply_block_chunk(
                        self.coord,
                        lod_origin,
                        c_coord,
                        chunk,
                        blocks,
                        &mut center_has_blocks,
                        &mut halo_has_blocks,
                    );
                }
            }
        }

        {
            let (densities, materials) = surf_scratch.halo_buffers_mut();
            for &(c_coord, ref chunk) in &resolved {
                apply_natural_chunk(self.coord, lod_origin, c_coord, chunk, densities, materials);
            }
        }

        if self.coord.level > 0 && spec.faces != 0 {
            for face in TransitionFace::ALL {
                if (spec.faces & face.bit()) == 0 {
                    continue;
                }
                generator.fill_transition_slab_for_face(self.coord, face, surf_scratch);
                let (slab_d, slab_m) = surf_scratch.transition_slab_mut(face);
                for &(c_coord, ref chunk) in &resolved {
                    apply_natural_chunk_to_slab(
                        self.coord, lod_origin, face, c_coord, chunk, slab_d, slab_m,
                    );
                }
            }
        }

        let (coarse_has_surface, coarse_side_is_air) = {
            let densities = surf_scratch.halo_buffers_mut().0;
            let origin_d = densities[HALO + FIELD_EDGE * (HALO + FIELD_EDGE * HALO)];
            (
                halo_has_surface(densities),
                origin_d >= NaturalSample::SURFACE,
            )
        };
        if coarse_has_surface
            || (self.coord.level > 0
                && spec.faces != 0
                && surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air))
        {
            surf_scratch.extract_mc_transvoxel_decoded(self.coord.level, spec, out);
        }
        if halo_has_blocks {
            surf_scratch.apply_block_halo_to_surface(center_has_blocks, halo_has_blocks, out);
        }
        Vec::new()
    }

    fn resolve_dirty_chunk(
        &self,
        coord: ChunkCoord,
        cached_opt: Option<Arc<ChunkData>>,
    ) -> Result<Option<Arc<ChunkData>>, String> {
        if let Some(chunk) = cached_opt {
            return Ok(Some(chunk));
        }
        if let Ok(guard) = self.cache.read()
            && let Some(chunk) = guard.get(&coord)
        {
            return Ok(Some(Arc::clone(chunk)));
        }
        let Some(storage) = self.storage.as_deref() else {
            return Ok(None);
        };
        match storage.load_chunk(coord) {
            Ok(Some(chunk)) => Ok(Some(chunk)),
            Ok(None) => Ok(None),
            Err(err) => {
                eprintln!("verdantor lod_overlay load failed for {coord:?}: {err}");
                Err(err.to_string())
            }
        }
    }
}

/// 枚举 `36³`（自然）与 `34³`（方块）边带可能与指定 L0 块相交的全部 `1..=max_lod` 父级 `LodCoord`。
fn for_each_affected_lod(coord: ChunkCoord, max_lod: u8, f: impl FnMut(LodCoord)) {
    for_each_affected_lod_range(coord, 1, max_lod, f);
}

fn for_each_affected_lod_range(
    coord: ChunkCoord,
    min_lod: u8,
    max_lod: u8,
    mut f: impl FnMut(LodCoord),
) {
    let start = min_lod.max(1);
    let limit = max_lod.min(MAX_LOD_LEVEL);
    for level in start..=limit {
        let step = 1_i64 << level;
        let x0 = (coord.x - 1).div_euclid(step);
        let x1 = (coord.x + 1).div_euclid(step);
        let y0 = (coord.y - 1).div_euclid(step);
        let y1 = (coord.y + 1).div_euclid(step);
        let z0 = (coord.z - 1).div_euclid(step);
        let z1 = (coord.z + 1).div_euclid(step);
        for pz in z0..=z1 {
            for py in y0..=y1 {
                for px in x0..=x1 {
                    f(LodCoord::new(level, ChunkCoord::new(px, py, pz)));
                }
            }
        }
    }
}

#[inline]
fn halo_has_surface(densities: &[u8]) -> bool {
    let mut or_acc = 0_u8;
    let mut and_acc = u8::MAX;
    for &d in densities {
        or_acc |= d;
        and_acc &= d;
        if (and_acc & 0x80) == 0 && (or_acc & 0x80) != 0 {
            return true;
        }
    }
    false
}

#[inline]
const fn block_threshold_for_level(level: u8) -> u16 {
    match level {
        1 => 1,
        2 => 8,
        3 => 32,
        _ => 64,
    }
}

#[derive(Default)]
struct MaterialVoteCounter {
    inline: [(u16, u32); 16],
    inline_len: usize,
    overflow: Vec<(u16, u32)>,
}

impl MaterialVoteCounter {
    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    #[inline]
    fn add_weighted(&mut self, id: u16, weight: u32) {
        if id == 0 || weight == 0 {
            return;
        }
        for entry in &mut self.inline[..self.inline_len] {
            if entry.0 == id {
                entry.1 = entry.1.saturating_add(weight);
                return;
            }
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = (id, weight);
            self.inline_len += 1;
            return;
        }
        for entry in &mut self.overflow {
            if entry.0 == id {
                entry.1 = entry.1.saturating_add(weight);
                return;
            }
        }
        self.overflow.push((id, weight));
    }

    #[inline]
    fn add(&mut self, id: u16) {
        self.add_weighted(id, 1);
    }

    #[inline]
    fn majority_id(&self) -> u16 {
        let mut best_id = 0_u16;
        let mut best_cnt = 0_u32;
        for &(id, cnt) in self.inline[..self.inline_len]
            .iter()
            .chain(self.overflow.iter())
        {
            if cnt > best_cnt || (cnt == best_cnt && id < best_id) {
                best_id = id;
                best_cnt = cnt;
            }
        }
        best_id
    }
}

#[inline]
fn thin_natural_preservation(
    level: u8,
    step_f: f32,
    base_d: u8,
    min_d: u8,
    solid_count: u32,
) -> bool {
    if base_d < NaturalSample::SURFACE || solid_count == 0 {
        return false;
    }
    match level {
        1 => {
            let clearly_air = base_d >= encode_distance_f32(1.15 / step_f);
            clearly_air || min_d <= 64
        }
        2 => {
            let clearly_air = base_d >= encode_distance_f32(2.6 / step_f);
            solid_count >= 4 && (clearly_air || min_d <= 32)
        }
        _ => false,
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "共享 L1-L4 自然体素角点对齐下采样密度与材质写入助手"
)]
fn write_natural_lod_cell(
    level: u8,
    step_f: f32,
    n_voxels: u32,
    max_sat_solid: u8,
    min_sat_air: u8,
    corner_s: NaturalSample,
    sum_d: u32,
    min_d: u8,
    solid_count: u32,
    counts: &MaterialVoteCounter,
    dst: usize,
    densities: &mut [u8],
    materials: &mut [NaturalId],
) {
    if sum_d == 0 {
        if densities[dst] > max_sat_solid {
            densities[dst] = max_sat_solid;
            materials[dst] = NaturalId(counts.majority_id());
        }
    } else if sum_d == 255 * n_voxels {
        if densities[dst] < min_sat_air {
            densities[dst] = min_sat_air;
            materials[dst] = NaturalId(0);
        }
    } else if thin_natural_preservation(level, step_f, densities[dst], min_d, solid_count) {
        let min_d_l0 = (f32::from(min_d) - 128.0) / 64.0;
        let cd = encode_distance_f32(min_d_l0 / step_f).min(NaturalSample::SURFACE - 1);
        densities[dst] = cd;
        materials[dst] = NaturalId(counts.majority_id());
    } else {
        let cd_raw = corner_s.density();
        if cd_raw > 0 && cd_raw < u8::MAX {
            let cd = encode_distance_f32(((f32::from(cd_raw) - 128.0) / 64.0) / step_f);
            densities[dst] = cd;
            materials[dst] = if cd < NaturalSample::SURFACE {
                let m = corner_s.material();
                if m.0 != 0 {
                    m
                } else {
                    NaturalId(counts.majority_id())
                }
            } else {
                NaturalId(0)
            };
        } else if cd_raw == 0 {
            if densities[dst] > max_sat_solid {
                densities[dst] = max_sat_solid;
                materials[dst] = NaturalId(counts.majority_id());
            }
        } else if densities[dst] < min_sat_air {
            densities[dst] = min_sat_air;
            materials[dst] = NaturalId(0);
        }
    }
}

#[inline]
fn brick_cell_overlap(
    base_cell: i64,
    brick_axis: u8,
    cells_per_brick: usize,
    edge: usize,
) -> (i64, usize, usize) {
    let f0 = base_cell + i64::from(brick_axis) * (cells_per_brick as i64);
    let lo = (0_i64).max(-f0) as usize;
    let hi = (cells_per_brick as i64).min(edge as i64 - f0).max(0) as usize;
    (f0, lo, hi)
}

fn apply_natural_chunk(
    lod: LodCoord,
    lod_origin: [i64; 3],
    chunk_coord: ChunkCoord,
    chunk: &ChunkData,
    densities: &mut [u8],
    materials: &mut [NaturalId],
) {
    let Some(c_origin) = chunk_coord.origin_voxel() else {
        return;
    };
    let step = 1_usize << lod.level;
    let step_i = step as i64;
    let step_f = step as f32;
    let n_voxels = (step * step * step) as u32;
    let max_sat_solid = encode_distance_f32(-2.0 / step_f);
    let min_sat_air = encode_distance_f32((127.0 / 64.0) / step_f);

    let base_fx = (c_origin[0] - lod_origin[0]).div_euclid(step_i) + HALO as i64;
    let base_fy = (c_origin[1] - lod_origin[1]).div_euclid(step_i) + HALO as i64;
    let base_fz = (c_origin[2] - lod_origin[2]).div_euclid(step_i) + HALO as i64;

    let mut nat_buf = [NaturalSample::AIR; BRICK_VOLUME];
    let mut counts = MaterialVoteCounter::default();

    if step > BRICK_EDGE_USIZE {
        let cells_per_chunk = (voxel::CHUNK_EDGE_USIZE / step).max(1);
        let bricks_per_cell = (step / BRICK_EDGE_USIZE) as u8;
        for cz in 0..cells_per_chunk {
            let fz_i = base_fz + cz as i64;
            if !(0..FIELD_EDGE as i64).contains(&fz_i) {
                continue;
            }
            for cy in 0..cells_per_chunk {
                let fy_i = base_fy + cy as i64;
                if !(0..FIELD_EDGE as i64).contains(&fy_i) {
                    continue;
                }
                let row = FIELD_EDGE * (fy_i as usize + FIELD_EDGE * fz_i as usize);
                for cx in 0..cells_per_chunk {
                    let fx_i = base_fx + cx as i64;
                    if !(0..FIELD_EDGE as i64).contains(&fx_i) {
                        continue;
                    }
                    let dst = row + fx_i as usize;
                    let mut corner_s = NaturalSample::AIR;
                    let mut sum_d = 0_u32;
                    let mut min_d = u8::MAX;
                    let mut solid_count = 0_u32;
                    counts.clear();
                    for bz_off in 0..bricks_per_cell {
                        let bz = (cz as u8) * bricks_per_cell + bz_off;
                        for by_off in 0..bricks_per_cell {
                            let by = (cy as u8) * bricks_per_cell + by_off;
                            for bx_off in 0..bricks_per_cell {
                                let bx = (cx as u8) * bricks_per_cell + bx_off;
                                let is_corner_brick = bx_off == 0 && by_off == 0 && bz_off == 0;
                                let brick = BrickIndex::from_coords(bx, by, bz)
                                    .expect("Brick 坐标位于 0..4 合法范围内");
                                match chunk.natural_brick(brick) {
                                    BrickView::Uniform(s) => {
                                        if is_corner_brick {
                                            corner_s = s;
                                        }
                                        let d = s.density();
                                        sum_d += (BRICK_VOLUME as u32) * u32::from(d);
                                        min_d = min_d.min(d);
                                        if s.is_inside() {
                                            solid_count += BRICK_VOLUME as u32;
                                        }
                                        let m = s.material().0;
                                        if m != 0 {
                                            counts.add_weighted(m, BRICK_VOLUME as u32);
                                        }
                                    }
                                    BrickView::Mixed(mixed) => {
                                        mixed.decode_into(&mut nat_buf);
                                        if is_corner_brick {
                                            corner_s = nat_buf[0];
                                        }
                                        for &s in &nat_buf {
                                            let d = s.density();
                                            sum_d += u32::from(d);
                                            min_d = min_d.min(d);
                                            if s.is_inside() {
                                                solid_count += 1;
                                            }
                                            let m = s.material().0;
                                            if m != 0 {
                                                counts.add(m);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    write_natural_lod_cell(
                        lod.level,
                        step_f,
                        n_voxels,
                        max_sat_solid,
                        min_sat_air,
                        corner_s,
                        sum_d,
                        min_d,
                        solid_count,
                        &counts,
                        dst,
                        densities,
                        materials,
                    );
                }
            }
        }
        return;
    }

    let cells_per_brick = BRICK_EDGE_USIZE / step;

    for bz in 0..BRICKS_PER_AXIS {
        let (fz0, cz_lo, cz_hi) = brick_cell_overlap(base_fz, bz, cells_per_brick, FIELD_EDGE);
        if cz_lo >= cz_hi {
            continue;
        }
        for by in 0..BRICKS_PER_AXIS {
            let (fy0, cy_lo, cy_hi) = brick_cell_overlap(base_fy, by, cells_per_brick, FIELD_EDGE);
            if cy_lo >= cy_hi {
                continue;
            }
            for bx in 0..BRICKS_PER_AXIS {
                let (fx0, cx_lo, cx_hi) =
                    brick_cell_overlap(base_fx, bx, cells_per_brick, FIELD_EDGE);
                if cx_lo >= cx_hi {
                    continue;
                }
                let brick =
                    BrickIndex::from_coords(bx, by, bz).expect("Brick 坐标位于 0..4 合法范围内");

                match chunk.natural_brick(brick) {
                    BrickView::Uniform(sample) => {
                        let d = sample.density();
                        let mat = sample.material();
                        for cz in cz_lo..cz_hi {
                            let fz = (fz0 + cz as i64) as usize;
                            for cy in cy_lo..cy_hi {
                                let fy = (fy0 + cy as i64) as usize;
                                let row = FIELD_EDGE * (fy + FIELD_EDGE * fz);
                                for cx in cx_lo..cx_hi {
                                    let fx = (fx0 + cx as i64) as usize;
                                    let dst = row + fx;
                                    if d == 0 {
                                        if densities[dst] > max_sat_solid {
                                            densities[dst] = max_sat_solid;
                                            materials[dst] = mat;
                                        }
                                    } else if d == u8::MAX {
                                        if densities[dst] < min_sat_air {
                                            densities[dst] = min_sat_air;
                                            materials[dst] = NaturalId(0);
                                        }
                                    } else {
                                        let cd = encode_distance_f32(
                                            ((f32::from(d) - 128.0) / 64.0) / step_f,
                                        );
                                        densities[dst] = cd;
                                        materials[dst] = if cd < NaturalSample::SURFACE {
                                            mat
                                        } else {
                                            NaturalId(0)
                                        };
                                    }
                                }
                            }
                        }
                    }
                    BrickView::Mixed(mixed) => {
                        mixed.decode_into(&mut nat_buf);
                        for cz in cz_lo..cz_hi {
                            let fz = (fz0 + cz as i64) as usize;
                            let lz0 = cz * step;
                            for cy in cy_lo..cy_hi {
                                let fy = (fy0 + cy as i64) as usize;
                                let ly0 = cy * step;
                                let row = FIELD_EDGE * (fy + FIELD_EDGE * fz);
                                for cx in cx_lo..cx_hi {
                                    let fx = (fx0 + cx as i64) as usize;
                                    let lx0 = cx * step;
                                    let dst = row + fx;

                                    let corner_s = nat_buf
                                        [lx0 + BRICK_EDGE_USIZE * (ly0 + BRICK_EDGE_USIZE * lz0)];
                                    let mut sum_d = 0_u32;
                                    let mut min_d = u8::MAX;
                                    let mut solid_count = 0_u32;
                                    counts.clear();
                                    for sz in lz0..lz0 + step {
                                        let z_off = sz * BRICK_EDGE2_USIZE;
                                        for sy in ly0..ly0 + step {
                                            let s_row = z_off + sy * BRICK_EDGE_USIZE;
                                            for sx in lx0..lx0 + step {
                                                let s = nat_buf[s_row + sx];
                                                let d = s.density();
                                                sum_d += u32::from(d);
                                                min_d = min_d.min(d);
                                                if s.is_inside() {
                                                    solid_count += 1;
                                                }
                                                let m = s.material().0;
                                                if m != 0 {
                                                    counts.add(m);
                                                }
                                            }
                                        }
                                    }

                                    write_natural_lod_cell(
                                        lod.level,
                                        step_f,
                                        n_voxels,
                                        max_sat_solid,
                                        min_sat_air,
                                        corner_s,
                                        sum_d,
                                        min_d,
                                        solid_count,
                                        &counts,
                                        dst,
                                        densities,
                                        materials,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn slab_axis_overlap(
    slab_origin_axis: i64,
    dir_axis: i64,
    c_min: i64,
    c_max: i64,
    fine_step: i64,
    bias: i64,
    limit: usize,
) -> (usize, usize) {
    if dir_axis == 0 {
        if (c_min..=c_max).contains(&slab_origin_axis) {
            return (0, limit - 1);
        }
        return (1, 0);
    }
    let rel_lo = c_min - slab_origin_axis;
    let rel_hi = c_max - slab_origin_axis;
    let (num_lo, num_hi) = if dir_axis > 0 {
        (rel_lo, rel_hi)
    } else {
        (-rel_hi, -rel_lo)
    };
    let k_min = -num_lo.div_euclid(-fine_step);
    let k_max = num_hi.div_euclid(fine_step);
    let lo = (k_min + bias).max(0);
    let hi = (k_max + bias).min(limit as i64 - 1);
    if lo > hi {
        (1, 0)
    } else {
        (lo as usize, hi as usize)
    }
}

fn apply_natural_chunk_to_slab(
    lod: LodCoord,
    lod_origin: [i64; 3],
    face: TransitionFace,
    chunk_coord: ChunkCoord,
    chunk: &ChunkData,
    slab_d: &mut [u8],
    slab_m: &mut [NaturalId],
) {
    if lod.level == 0 {
        return;
    }
    let Some(c_origin) = chunk_coord.origin_voxel() else {
        return;
    };
    let fine_level = lod.level - 1;
    let fine_step = 1_i64 << fine_level;
    let fine_step_u = fine_step as usize;
    let fine_step_f = fine_step as f32;
    let n_voxels = (fine_step_u * fine_step_u * fine_step_u) as u32;
    let max_sat_solid = encode_distance_f32(-2.0 / fine_step_f);
    let min_sat_air = encode_distance_f32((127.0 / 64.0) / fine_step_f);

    let (origin_c, u_dir, v_dir, w_dir) = match face {
        TransitionFace::NegX => ([0_i64, 0, 0], [0_i64, 1, 0], [0_i64, 0, 1], [1_i64, 0, 0]),
        TransitionFace::PosX => ([64, 0, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0]),
        TransitionFace::NegY => ([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]),
        TransitionFace::PosY => ([0, 64, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0]),
        TransitionFace::NegZ => ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
        TransitionFace::PosZ => ([0, 0, 64], [0, 1, 0], [1, 0, 0], [0, 0, -1]),
    };
    let slab_o = [
        lod_origin[0] + origin_c[0] * fine_step,
        lod_origin[1] + origin_c[1] * fine_step,
        lod_origin[2] + origin_c[2] * fine_step,
    ];
    let c_max = [c_origin[0] + 31, c_origin[1] + 31, c_origin[2] + 31];

    let mut u_range = (0_usize, TRANSITION_SLAB_UV_EDGE - 1);
    let mut v_range = (0_usize, TRANSITION_SLAB_UV_EDGE - 1);
    let mut w_range = (0_usize, TRANSITION_SLAB_W_LAYERS - 1);
    for axis in 0..3 {
        let ur = slab_axis_overlap(
            slab_o[axis],
            u_dir[axis],
            c_origin[axis],
            c_max[axis],
            fine_step,
            2,
            TRANSITION_SLAB_UV_EDGE,
        );
        u_range = (u_range.0.max(ur.0), u_range.1.min(ur.1));
        let vr = slab_axis_overlap(
            slab_o[axis],
            v_dir[axis],
            c_origin[axis],
            c_max[axis],
            fine_step,
            2,
            TRANSITION_SLAB_UV_EDGE,
        );
        v_range = (v_range.0.max(vr.0), v_range.1.min(vr.1));
        let wr = slab_axis_overlap(
            slab_o[axis],
            w_dir[axis],
            c_origin[axis],
            c_max[axis],
            fine_step,
            1,
            TRANSITION_SLAB_W_LAYERS,
        );
        w_range = (w_range.0.max(wr.0), w_range.1.min(wr.1));
    }
    if u_range.0 > u_range.1 || v_range.0 > v_range.1 || w_range.0 > w_range.1 {
        return;
    }

    let mut counts = MaterialVoteCounter::default();
    for w in w_range.0..=w_range.1 {
        let dw = w as i64 - 1;
        for v in v_range.0..=v_range.1 {
            let dv = v as i64 - 2;
            for u in u_range.0..=u_range.1 {
                let du = u as i64 - 2;
                let wx = slab_o[0] + (du * u_dir[0] + dv * v_dir[0] + dw * w_dir[0]) * fine_step;
                let wy = slab_o[1] + (du * u_dir[1] + dv * v_dir[1] + dw * w_dir[1]) * fine_step;
                let wz = slab_o[2] + (du * u_dir[2] + dv * v_dir[2] + dw * w_dir[2]) * fine_step;
                let lx0 = (wx - c_origin[0]) as usize;
                let ly0 = (wy - c_origin[1]) as usize;
                let lz0 = (wz - c_origin[2]) as usize;
                let idx = transition_slab_index(u, v, w);

                if fine_step_u == 1 {
                    let s = chunk
                        .get(
                            LocalPos::new(lx0 as u8, ly0 as u8, lz0 as u8)
                                .expect("LocalPos 合法")
                                .index(),
                        )
                        .natural;
                    slab_d[idx] = s.density();
                    slab_m[idx] = s.material();
                } else {
                    let corner_s = chunk
                        .get(
                            LocalPos::new(lx0 as u8, ly0 as u8, lz0 as u8)
                                .expect("LocalPos 合法")
                                .index(),
                        )
                        .natural;
                    let mut sum_d = 0_u32;
                    let mut min_d = u8::MAX;
                    let mut solid_count = 0_u32;
                    counts.clear();
                    for sz in lz0..lz0 + fine_step_u {
                        for sy in ly0..ly0 + fine_step_u {
                            for sx in lx0..lx0 + fine_step_u {
                                let s = chunk
                                    .get(
                                        LocalPos::new(sx as u8, sy as u8, sz as u8)
                                            .expect("LocalPos 合法")
                                            .index(),
                                    )
                                    .natural;
                                let d = s.density();
                                sum_d += u32::from(d);
                                min_d = min_d.min(d);
                                if s.is_inside() {
                                    solid_count += 1;
                                }
                                let m = s.material().0;
                                if m != 0 {
                                    counts.add(m);
                                }
                            }
                        }
                    }
                    write_natural_lod_cell(
                        fine_level,
                        fine_step_f,
                        n_voxels,
                        max_sat_solid,
                        min_sat_air,
                        corner_s,
                        sum_d,
                        min_d,
                        solid_count,
                        &counts,
                        idx,
                        slab_d,
                        slab_m,
                    );
                }
            }
        }
    }
}

fn apply_block_chunk(
    lod: LodCoord,
    lod_origin: [i64; 3],
    chunk_coord: ChunkCoord,
    chunk: &ChunkData,
    blocks: &mut [BlockId],
    center_has_blocks: &mut bool,
    halo_has_blocks: &mut bool,
) {
    let Some(c_origin) = chunk_coord.origin_voxel() else {
        return;
    };
    let step = 1_usize << lod.level;
    let step_i = step as i64;
    let threshold = block_threshold_for_level(lod.level);

    let base_mx = (c_origin[0] - lod_origin[0]).div_euclid(step_i) + BLOCK_HALO as i64;
    let base_my = (c_origin[1] - lod_origin[1]).div_euclid(step_i) + BLOCK_HALO as i64;
    let base_mz = (c_origin[2] - lod_origin[2]).div_euclid(step_i) + BLOCK_HALO as i64;

    let mut blk_buf = [BlockId(0); BRICK_VOLUME];
    let mut counts = MaterialVoteCounter::default();

    if step > BRICK_EDGE_USIZE {
        let cells_per_chunk = (voxel::CHUNK_EDGE_USIZE / step).max(1);
        let bricks_per_cell = (step / BRICK_EDGE_USIZE) as u8;
        for cz in 0..cells_per_chunk {
            let mz_i = base_mz + cz as i64;
            if !(0..BLOCK_EDGE as i64).contains(&mz_i) {
                continue;
            }
            let mz = mz_i as usize;
            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
            for cy in 0..cells_per_chunk {
                let my_i = base_my + cy as i64;
                if !(0..BLOCK_EDGE as i64).contains(&my_i) {
                    continue;
                }
                let my = my_i as usize;
                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                for cx in 0..cells_per_chunk {
                    let mx_i = base_mx + cx as i64;
                    if !(0..BLOCK_EDGE as i64).contains(&mx_i) {
                        continue;
                    }
                    let mx = mx_i as usize;
                    let mut total = 0_u16;
                    counts.clear();
                    for bz_off in 0..bricks_per_cell {
                        let bz = (cz as u8) * bricks_per_cell + bz_off;
                        for by_off in 0..bricks_per_cell {
                            let by = (cy as u8) * bricks_per_cell + by_off;
                            for bx_off in 0..bricks_per_cell {
                                let bx = (cx as u8) * bricks_per_cell + bx_off;
                                let brick = BrickIndex::from_coords(bx, by, bz)
                                    .expect("Brick 坐标位于 0..4 合法范围内");
                                match chunk.block_brick(brick) {
                                    BrickView::Uniform(BlockId(0)) => {}
                                    BrickView::Uniform(block) => {
                                        total = total.saturating_add(BRICK_VOLUME as u16);
                                        counts.add_weighted(block.0, BRICK_VOLUME as u32);
                                    }
                                    BrickView::Mixed(mixed) => {
                                        if mixed.mask().is_empty() {
                                            continue;
                                        }
                                        mixed.decode_into(&mut blk_buf);
                                        for &b in &blk_buf {
                                            if b.0 != 0 {
                                                total = total.saturating_add(1);
                                                counts.add(b.0);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total >= threshold {
                        blocks[row + mx] = BlockId(counts.majority_id());
                        *halo_has_blocks = true;
                        if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                            *center_has_blocks = true;
                        }
                    }
                }
            }
        }
        return;
    }

    let cells_per_brick = BRICK_EDGE_USIZE / step;

    for bz in 0..BRICKS_PER_AXIS {
        let (mz0, cz_lo, cz_hi) = brick_cell_overlap(base_mz, bz, cells_per_brick, BLOCK_EDGE);
        if cz_lo >= cz_hi {
            continue;
        }
        for by in 0..BRICKS_PER_AXIS {
            let (my0, cy_lo, cy_hi) = brick_cell_overlap(base_my, by, cells_per_brick, BLOCK_EDGE);
            if cy_lo >= cy_hi {
                continue;
            }
            for bx in 0..BRICKS_PER_AXIS {
                let (mx0, cx_lo, cx_hi) =
                    brick_cell_overlap(base_mx, bx, cells_per_brick, BLOCK_EDGE);
                if cx_lo >= cx_hi {
                    continue;
                }
                let brick =
                    BrickIndex::from_coords(bx, by, bz).expect("Brick 坐标位于 0..4 合法范围内");

                match chunk.block_brick(brick) {
                    BrickView::Uniform(BlockId(0)) => {}
                    BrickView::Uniform(block) => {
                        *halo_has_blocks = true;
                        for cz in cz_lo..cz_hi {
                            let mz = (mz0 + cz as i64) as usize;
                            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
                            for cy in cy_lo..cy_hi {
                                let my = (my0 + cy as i64) as usize;
                                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                                for cx in cx_lo..cx_hi {
                                    let mx = (mx0 + cx as i64) as usize;
                                    blocks[row + mx] = block;
                                    if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                                        *center_has_blocks = true;
                                    }
                                }
                            }
                        }
                    }
                    BrickView::Mixed(mixed) => {
                        if mixed.mask().is_empty() {
                            continue;
                        }
                        mixed.decode_into(&mut blk_buf);
                        for cz in cz_lo..cz_hi {
                            let mz = (mz0 + cz as i64) as usize;
                            let lz0 = cz * step;
                            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
                            for cy in cy_lo..cy_hi {
                                let my = (my0 + cy as i64) as usize;
                                let ly0 = cy * step;
                                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                                for cx in cx_lo..cx_hi {
                                    let mx = (mx0 + cx as i64) as usize;
                                    let lx0 = cx * step;

                                    let mut total = 0_u16;
                                    counts.clear();
                                    for sz in lz0..lz0 + step {
                                        let z_off = sz * BRICK_EDGE2_USIZE;
                                        for sy in ly0..ly0 + step {
                                            let s_row = z_off + sy * BRICK_EDGE_USIZE;
                                            for sx in lx0..lx0 + step {
                                                let id = blk_buf[s_row + sx].0;
                                                if id != 0 {
                                                    total += 1;
                                                    counts.add(id);
                                                }
                                            }
                                        }
                                    }

                                    if total >= threshold {
                                        blocks[row + mx] = BlockId(counts.majority_id());
                                        *halo_has_blocks = true;
                                        if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                                            *center_has_blocks = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    use mesher::{decode_block_material, is_block_material};
    use voxel::CHUNK_EDGE;

    use super::*;
    use crate::{ContentRegistry, StreamerConfig, TerrainConfig, WorldEvent, WorldStreamer};

    fn core_brick() -> BlockId {
        ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .expect("core:brick")
    }

    fn core_rock() -> NaturalId {
        ContentRegistry::builtin_core()
            .natural_id_by_name("core:rock")
            .expect("core:rock")
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_lod_overlay_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn collect_meshes(events: Vec<WorldEvent>, out: &mut HashMap<LodCoord, Arc<SurfaceGeometry>>) {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    out.insert(coord, geometry);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    out.remove(&coord);
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
    }

    fn build_tower_and_pit(streamer: &mut WorldStreamer) -> (ChunkCoord, [i64; 3], [f32; 3]) {
        let hit = streamer
            .collider()
            .raycast([8.25, 28.0, 8.25], [0.0, -1.0, 0.0], 40.0)
            .expect("近景地表必命中");
        let base_v = hit.place_voxel;
        // 砌一座 4×8×4 硬砖塔（世界尺度 2m × 4m × 2m），确保在 L1 与 L2 均清晰显形。
        for dy in 0..8_i64 {
            for dz in 0..4_i64 {
                for dx in 0..4_i64 {
                    let outcome = streamer.edit_block(
                        [base_v[0] + dx, base_v[1] + dy, base_v[2] + dz],
                        core_brick(),
                    );
                    assert!(outcome.modified_voxels > 0);
                }
            }
        }

        // 在砖塔旁偏移 10m 处挖一个 r=4m 的大矿坑。
        let pit_hit = streamer
            .collider()
            .raycast([18.25, 28.0, 8.25], [0.0, -1.0, 0.0], 40.0)
            .expect("矿坑位置地表必命中");
        let pit_center = pit_hit.point_m;
        let sculpt = streamer.edit_natural_sphere(pit_center, 4.0, 255, NaturalId(0));
        assert!(sculpt.modified_voxels > 50, "大矿坑应雕刻大量体素");

        let tower_chunk = ChunkCoord::from_world_voxel(base_v[0], base_v[1], base_v[2]);
        (tower_chunk, base_v, pit_center)
    }

    fn assert_valid_geom(geom: &SurfaceGeometry) {
        assert!(geom.indices.len().is_multiple_of(3));
        for v in &geom.vertices {
            assert!(v.position.iter().all(|c| c.is_finite()));
            assert!(v.normal.iter().all(|n| n.is_finite()));
        }
    }

    fn check_tower_and_pit_in_coarse(
        level: u8,
        tower_lod: LodCoord,
        pit_lods: &[LodCoord],
        edited_map: &HashMap<LodCoord, Arc<SurfaceGeometry>>,
        generator: &TerrainGenerator,
        tower_base_v: [i64; 3],
        pit_center_m: [f32; 3],
    ) {
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        let edited_tower = edited_map
            .get(&tower_lod)
            .unwrap_or_else(|| panic!("L{level} 砖塔粗块 {tower_lod:?} 必须存在"));
        assert_valid_geom(edited_tower);
        let mut base_tower = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            tower_lod,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut base_tower,
        );
        assert_ne!(
            (edited_tower.vertices.len(), edited_tower.indices.len()),
            (base_tower.vertices.len(), base_tower.indices.len()),
            "L{level} 砖塔粗块网格必须与纯程序化基线产生几何差异"
        );

        let world_pos = |lod: LodCoord, local: [f32; 3]| -> [f32; 3] {
            let origin_v = lod.origin_voxel().unwrap();
            let scale_m = lod.step() as f32 * 0.5;
            [
                origin_v[0] as f32 * 0.5 + local[0] * scale_m,
                origin_v[1] as f32 * 0.5 + local[1] * scale_m,
                origin_v[2] as f32 * 0.5 + local[2] * scale_m,
            ]
        };

        // 1. 验证砖塔高处新增硬方块材质顶点。
        let tower_top_y_m = (tower_base_v[1] + 6) as f32 * 0.5;
        let tower_brick_verts = edited_tower
            .vertices
            .iter()
            .filter(|v| {
                decode_block_material(v.materials[0]) == Some(core_brick())
                    && world_pos(tower_lod, v.position)[1] >= tower_top_y_m - 1.5
            })
            .count();
        assert!(
            tower_brick_verts >= 4,
            "L{level} 粗块必须包含高处砖塔硬方块顶点 (found {tower_brick_verts})"
        );
        assert!(
            base_tower
                .vertices
                .iter()
                .all(|v| !is_block_material(v.materials[0])),
            "未修改基线不应包含硬方块材质"
        );

        // 2. 验证 r=4m 大坑范围内（限定地表坑底附近高度带，避开地下洞穴层）最低表面顶点明显下陷。
        let y_lo = pit_center_m[1] - 4.5;
        let y_hi = pit_center_m[1] + 4.0;
        let mut edited_pit_min = f32::INFINITY;
        let mut base_pit_min = f32::INFINITY;
        for &lod in pit_lods {
            if let Some(g) = edited_map.get(&lod) {
                assert_valid_geom(g);
                for v in g
                    .vertices
                    .iter()
                    .filter(|v| !is_block_material(v.materials[0]))
                {
                    let p = world_pos(lod, v.position);
                    let dx = p[0] - pit_center_m[0];
                    let dz = p[2] - pit_center_m[2];
                    if dx * dx + dz * dz <= 3.5 * 3.5 && (y_lo..=y_hi).contains(&p[1]) {
                        edited_pit_min = edited_pit_min.min(p[1]);
                    }
                }
            }
            let mut bg = SurfaceGeometry::default();
            generator.generate_lod_mesh_into(lod, &mut gs, &mut ss, TransitionSpec::NONE, &mut bg);
            for v in &bg.vertices {
                let p = world_pos(lod, v.position);
                let dx = p[0] - pit_center_m[0];
                let dz = p[2] - pit_center_m[2];
                if dx * dx + dz * dz <= 3.5 * 3.5 && (y_lo..=y_hi).contains(&p[1]) {
                    base_pit_min = base_pit_min.min(p[1]);
                }
            }
        }
        assert!(
            edited_pit_min < base_pit_min - 1.2,
            "L{level} 矿坑区域表面顶点必须明显下陷: edited={edited_pit_min}, base={base_pit_min}"
        );
    }

    #[test]
    fn unmodified_region_has_o1_miss_and_bit_exact_baseline() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut overlay = LodOverlay::default();
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        let untouched_l1 = LodCoord::new(1, ChunkCoord::new(3, 0, -2));
        assert!(!overlay.lod_to_dirty.contains_key(&untouched_l1));
        assert!(overlay.prepare_lod_job(untouched_l1, None).is_none());

        // 即使在别处存在脏块，未命中区域仍保持 O(1) 返回 None 且与纯程序化比特级一致。
        let far_dirty = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(core_rock()),
            block: core_brick(),
            liquid: voxel::LiquidId(0),
        });
        let affected =
            overlay.upsert_dirty_batch(&[(ChunkCoord::new(-20, 0, -20), Arc::new(far_dirty))], 3);
        assert!(!affected.is_empty());
        assert!(!overlay.lod_to_dirty.contains_key(&untouched_l1));
        assert!(overlay.prepare_lod_job(untouched_l1, None).is_none());

        let mut base = SurfaceGeometry::default();
        let mut fast = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            untouched_l1,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut base,
        );
        LodOverlayJob::run_or_procedural(
            overlay.prepare_lod_job(untouched_l1, None),
            &generator,
            untouched_l1,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut fast,
        );
        assert_eq!(base, fast);
    }

    #[test]
    fn brick_tower_and_pit_survive_l0_unload_and_cold_storage_restart() {
        let dir = TempDir::new("e2e");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let seed = generator.config().seed;
        let cfg = StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 1,
            max_lod: 3,
        };

        let (tower_chunk, tower_base_v, pit_center_m) = {
            let storage = Arc::new(WorldStorage::open(&dir.path, seed).expect("open storage"));
            let mut streamer = WorldStreamer::with_storage(generator, cfg, Arc::clone(&storage));
            let mut events = Vec::new();
            streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
            streamer.wait_until_idle(&mut events);

            let (tower_chunk, tower_base_v, pit_center_m) = build_tower_and_pit(&mut streamer);
            let pit_chunk = ChunkCoord::from_world_voxel(
                (pit_center_m[0] * 2.0).floor() as i64,
                (pit_center_m[1] * 2.0).floor() as i64,
                (pit_center_m[2] * 2.0).floor() as i64,
            );

            // 1. 飞远至 L1 视野（L0 完全卸载），验证内存中已卸载 L0 的改造仍在 L1 精确保留。
            events.clear();
            let l1_focus = tower_chunk.offset(10, 0, 0).unwrap();
            streamer.update_focus(l1_focus, 3);
            streamer.wait_until_idle(&mut events);
            assert!(
                streamer.chunk(tower_chunk).is_none() && streamer.chunk(pit_chunk).is_none(),
                "飞远后目标 L0 块必须已从内存卸载"
            );

            let mut meshes = HashMap::new();
            collect_meshes(events, &mut meshes);
            let l1_coord = LodCoord::l0(tower_chunk).parent();
            let l1_pit_col = [
                LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, 0, l1_coord.coord.z)),
                LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, -1, l1_coord.coord.z)),
            ];
            check_tower_and_pit_in_coarse(
                1,
                l1_coord,
                &l1_pit_col,
                &meshes,
                &generator,
                tower_base_v,
                pit_center_m,
            );

            // 验证邻近 halo 接缝粗块也可正确构网且无异常顶点。
            let neighbor_l1 = LodCoord::new(1, l1_coord.coord.offset(1, 0, 0).unwrap());
            if let Some(nb_geom) = meshes.get(&neighbor_l1) {
                assert_valid_geom(nb_geom);
            }

            // 2. 再飞远至 L2 视野（720p 下 L2 带 [248m, 496m] 内），验证 L2 同样清晰呈现砖塔与大矿坑。
            let mut l2_events = Vec::new();
            let l2_focus = tower_chunk.offset(20, 0, 0).unwrap();
            streamer.update_focus(l2_focus, 3);
            streamer.wait_until_idle(&mut l2_events);
            collect_meshes(l2_events, &mut meshes);
            let l2_coord = l1_coord.parent();
            let l2_pit_col = [
                LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, 0, l2_coord.coord.z)),
                LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, -1, l2_coord.coord.z)),
            ];
            check_tower_and_pit_in_coarse(
                2,
                l2_coord,
                &l2_pit_col,
                &meshes,
                &generator,
                tower_base_v,
                pit_center_m,
            );

            streamer.shutdown_storage().expect("flush storage");
            (tower_chunk, tower_base_v, pit_center_m)
        };

        // 3. 冷重启新建 WorldStorage & WorldStreamer，从未踏入 L0 范围直接加载远景 L1/L2。
        let storage2 = Arc::new(WorldStorage::open(&dir.path, seed).expect("reopen storage"));
        assert!(!storage2.dirty_coords().is_empty());
        let mut streamer2 = WorldStreamer::with_storage(generator, cfg, storage2);

        let mut cold_l1_events = Vec::new();
        streamer2.update_focus(tower_chunk.offset(10, 0, 0).unwrap(), 3);
        streamer2.wait_until_idle(&mut cold_l1_events);
        assert!(
            streamer2.chunk(tower_chunk).is_none(),
            "冷重启远距视角不应加载目标 L0"
        );
        let mut cold_meshes = HashMap::new();
        collect_meshes(cold_l1_events, &mut cold_meshes);
        let l1_coord = LodCoord::l0(tower_chunk).parent();
        let l1_pit_col = [
            LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, 0, l1_coord.coord.z)),
            LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, -1, l1_coord.coord.z)),
        ];
        check_tower_and_pit_in_coarse(
            1,
            l1_coord,
            &l1_pit_col,
            &cold_meshes,
            &generator,
            tower_base_v,
            pit_center_m,
        );

        let mut cold_l2_events = Vec::new();
        streamer2.update_focus(tower_chunk.offset(20, 0, 0).unwrap(), 3);
        streamer2.wait_until_idle(&mut cold_l2_events);
        collect_meshes(cold_l2_events, &mut cold_meshes);
        let l2_coord = l1_coord.parent();
        let l2_pit_col = [
            LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, 0, l2_coord.coord.z)),
            LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, -1, l2_coord.coord.z)),
        ];
        check_tower_and_pit_in_coarse(
            2,
            l2_coord,
            &l2_pit_col,
            &cold_meshes,
            &generator,
            tower_base_v,
            pit_center_m,
        );

        // 验证纯内存（无 storage）时 L0 卸载后依然在 L1 保留修改。
        let mut mem_only = WorldStreamer::new(generator, cfg);
        let mut mem_events = Vec::new();
        mem_only.update_focus(ChunkCoord::new(0, 0, 0), 2);
        mem_only.wait_until_idle(&mut mem_events);
        let (mem_tc, mem_bv, mem_pit) = build_tower_and_pit(&mut mem_only);
        mem_events.clear();
        mem_only.update_focus(mem_tc.offset(10, 0, 0).unwrap(), 3);
        mem_only.wait_until_idle(&mut mem_events);
        assert!(mem_only.chunk(mem_tc).is_none());
        let mut mem_meshes = HashMap::new();
        collect_meshes(mem_events, &mut mem_meshes);
        let mem_l1 = LodCoord::l0(mem_tc).parent();
        let mem_pit_col = [
            LodCoord::new(1, ChunkCoord::new(mem_l1.coord.x, 0, mem_l1.coord.z)),
            LodCoord::new(1, ChunkCoord::new(mem_l1.coord.x, -1, mem_l1.coord.z)),
        ];
        check_tower_and_pit_in_coarse(
            1,
            mem_l1,
            &mem_pit_col,
            &mem_meshes,
            &generator,
            mem_bv,
            mem_pit,
        );
    }

    #[test]
    fn live_edit_touching_active_l1_halo_triggers_async_refresh() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let cfg = StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 1,
            max_lod: 2,
        };
        let mut streamer = WorldStreamer::new(generator, cfg);
        let mut events = Vec::new();
        streamer.update_focus_with_projection(
            ChunkCoord::new(0, 0, 0),
            1,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            90.0,
        );
        streamer.wait_until_idle(&mut events);
        let mut meshes = HashMap::new();
        collect_meshes(events, &mut meshes);

        // 在 r=1 时，L0 覆盖 [-2..=1]，相邻 L1 块 (1, cy/2, 0) [x ∈ 32..64m] 已在 L1 活跃。
        // 在 L0 边缘 x=31.75m 处向下雕刻，影响 target_l1 的 36³ 自然边带并触发异步重生成。
        let edge_chunk = ChunkCoord::new(1, 0, 0);
        let origin = edge_chunk.origin_voxel().unwrap();
        let hit = streamer
            .collider()
            .raycast(
                [
                    (origin[0] + 31) as f32 * 0.5 + 0.25,
                    28.0,
                    (origin[2] + 8) as f32 * 0.5 + 0.25,
                ],
                [0.0, -1.0, 0.0],
                48.0,
            )
            .expect("边缘块地表必命中");
        let hit_chunk =
            ChunkCoord::from_world_voxel(hit.hit_voxel[0], hit.hit_voxel[1], hit.hit_voxel[2]);
        let target_l1 = LodCoord::new(1, ChunkCoord::new(1, hit_chunk.y.div_euclid(2), 0));
        let before_l1 = meshes
            .get(&target_l1)
            .cloned()
            .expect("目标 L1 块初始已交付");

        let outcome = streamer.edit_natural_sphere(hit.point_m, 2.0, 255, NaturalId(0));
        assert!(outcome.modified_voxels > 0);
        // 同步编辑只输出 L0，不阻塞做 L1 重构。
        assert!(outcome.updated_meshes.iter().all(|(c, _)| c.level == 0));

        let mut refresh_events = Vec::new();
        streamer.wait_until_idle(&mut refresh_events);
        assert!(
            refresh_events
                .iter()
                .any(|ev| matches!(ev, WorldEvent::MeshReady { coord, .. } if *coord == target_l1)),
            "L0 边界编辑必须触发受影响活跃 L1 粗块异步重生成"
        );
        collect_meshes(refresh_events, &mut meshes);
        let after_l1 = meshes.get(&target_l1).unwrap();
        assert_ne!(after_l1.as_ref(), before_l1.as_ref());
    }

    #[test]
    fn sky_tower_extends_above_procedural_sky_early_exit() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let cfg = StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 1,
            max_lod: 2,
        };
        let mut streamer = WorldStreamer::new(generator, cfg);
        let mut events = Vec::new();
        // 天空块 cy=2 (y >= 32m, 高于地形最大高度 ~28m)，纯程序化基线在 L1 必为空。
        let sky_chunk = ChunkCoord::new(0, 2, 0);
        streamer.update_focus(sky_chunk, 1);
        streamer.wait_until_idle(&mut events);
        let origin = sky_chunk.origin_voxel().unwrap();
        for dy in 0..4_i64 {
            for dz in 0..2_i64 {
                for dx in 0..2_i64 {
                    streamer.edit_block(
                        [origin[0] + dx, origin[1] + dy, origin[2] + dz],
                        core_brick(),
                    );
                }
            }
        }
        events.clear();
        streamer.update_focus(sky_chunk.offset(10, 0, 0).unwrap(), 3);
        streamer.wait_until_idle(&mut events);
        let mut meshes = HashMap::new();
        collect_meshes(events, &mut meshes);
        let sky_l1 = LodCoord::l0(sky_chunk).parent();
        let geom = meshes.get(&sky_l1).expect("天空区新建砖块必须在 L1 显形");
        assert!(!geom.is_empty());
        assert!(
            geom.vertices
                .iter()
                .any(|v| is_block_material(v.materials[0]))
        );
        let _ = CHUNK_EDGE;
    }

    #[test]
    fn expand_max_lod_backfills_higher_levels_without_duplicates() {
        let mut overlay = LodOverlay::default();
        let dirty_chunk = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::AIR,
            block: core_brick(),
            liquid: voxel::LiquidId(0),
        });
        let coord = ChunkCoord::new(0, 0, 0);
        let affected_l1 = overlay.upsert_dirty_batch(&[(coord, Arc::new(dirty_chunk))], 1);
        assert!(affected_l1.iter().all(|l| l.level == 1));
        let l2_coord = LodCoord::l0(coord).parent().parent();
        let l3_coord = l2_coord.parent();
        let l4_coord = l3_coord.parent();
        assert!(overlay.has_dirty_in_node(LodCoord::l0(coord)));
        assert!(!overlay.has_dirty_in_node(l2_coord));
        assert!(overlay.prepare_lod_job(l2_coord, None).is_none());
        assert!(overlay.prepare_lod_job(l3_coord, None).is_none());
        assert!(overlay.prepare_lod_job(l4_coord, None).is_none());

        overlay.expand_max_lod(4);
        assert!(overlay.has_dirty_in_node(l4_coord));
        let job_l2 = overlay
            .prepare_lod_job(l2_coord, None)
            .expect("expand_max_lod 必须补全 L2 脏块映射");
        let job_l3 = overlay
            .prepare_lod_job(l3_coord, None)
            .expect("expand_max_lod 必须补全 L3 脏块映射");
        let job_l4 = overlay
            .prepare_lod_job(l4_coord, None)
            .expect("expand_max_lod 必须补全 L4 脏块映射");
        assert_eq!(job_l2.dirty_coords, vec![coord]);
        assert_eq!(job_l3.dirty_coords, vec![coord]);
        assert_eq!(job_l4.dirty_coords, vec![coord]);

        overlay.expand_max_lod(4);
        assert_eq!(
            overlay
                .prepare_lod_job(l2_coord, None)
                .unwrap()
                .dirty_coords,
            vec![coord]
        );
    }

    #[test]
    fn thin_natural_trunk_survives_l1_without_bulging_untouched_hillside() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let rock = core_rock();

        // 1. 未改动的地表/洞穴混合块直接走 LodOverlay 时，与纯程序化 L1 顶点 Y 高度不得出现鼓包偏差。
        let hill_coord = ChunkCoord::new(0, 0, 0);
        let hill_chunk = Arc::new(generator.generate_chunk(hill_coord));
        let mut overlay_clean = LodOverlay::default();
        overlay_clean.upsert_dirty_batch(&[(hill_coord, hill_chunk)], 4);
        let l1_coord = LodCoord::l0(hill_coord).parent();

        let mut base_l1 = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            l1_coord,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut base_l1,
        );
        let mut dirty_clean_l1 = SurfaceGeometry::default();
        LodOverlayJob::run_or_procedural(
            overlay_clean.prepare_lod_job(l1_coord, None),
            &generator,
            l1_coord,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut dirty_clean_l1,
        );

        let max_y_for = |geom: &SurfaceGeometry| {
            geom.vertices
                .iter()
                .map(|v| v.position[1])
                .fold(f32::NEG_INFINITY, f32::max)
        };
        assert!(
            (max_y_for(&dirty_clean_l1) - max_y_for(&base_l1)).abs() < 0.75,
            "未改动基线山体走脏块聚合不得产生鼓包: overlay_max={}, base_max={}",
            max_y_for(&dirty_clean_l1),
            max_y_for(&base_l1)
        );

        // 2. 在远高出程序化基线的空中（y=20..28 voxel，在 L1 8 格细胞里仅占 1–2 格实体），手搓 1 格宽细自然树干。
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 64,
                max_in_flight_mesh: 64,
                unload_hysteresis: 1,
                max_lod: 2,
            },
        );
        let mut ev = Vec::new();
        let base_chunk = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(base_chunk, 1);
        streamer.wait_until_idle(&mut ev);

        // 在 (lx=8, lz=8) 连续放 1 格宽垂直自然柱（1×10×1 体素 = 0.5m×5m×0.5m），每 2×2×2 L1 细胞最多 2/8 实体。
        let hit = streamer
            .collider()
            .raycast([4.25, 28.0, 4.25], [0.0, -1.0, 0.0], 40.0)
            .expect("地表必命中");
        let picked = streamer
            .pick_voxel_from_hit(hit)
            .expect("拾取空位用于放置树干");
        let vx = picked.place_coord[0];
        let vy0 = picked.place_coord[1];
        let vz = picked.place_coord[2];
        for dy in 0..10_i64 {
            let out = streamer.place_natural_voxel([vx, vy0 + dy, vz], rock);
            assert!(out.modified_voxels > 0);
        }

        // 飞远到 L1 距离，确保 L0 已卸载并检查 L1 粗网格保留了细树干顶点。
        ev.clear();
        streamer.update_focus(base_chunk.offset(10, 0, 0).unwrap(), 3);
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.chunk(base_chunk).is_none());

        let mut meshes = HashMap::new();
        collect_meshes(ev, &mut meshes);
        let trunk_l1 = LodCoord::l0(ChunkCoord::from_world_voxel(vx, vy0 + 8, vz)).parent();
        let geom = meshes.get(&trunk_l1).expect("L1 树干所在块必须存在");
        let top_target_y_m = (vy0 + 8) as f32 * 0.5;
        let trunk_verts = geom
            .vertices
            .iter()
            .filter(|v| {
                let wy_m = trunk_l1.origin_voxel().unwrap()[1] as f32 * 0.5 + v.position[1] * 1.0;
                wy_m >= top_target_y_m - 1.0
            })
            .count();
        assert!(
            trunk_verts >= 4,
            "1 格宽细自然树干在 L1 不得被 1/8 平均消隐 (found {trunk_verts} high verts)"
        );
    }

    #[test]
    fn dirty_brick_tower_and_natural_edit_survive_at_l4_overlay() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let mut overlay = LodOverlay::default();

        // 在 chunk (1, 0, 1) 顶部建造 8×8×8 砖块方体（512 块 > L4 阈值 64），确保 L4 (step=16) 下采样路径正确聚合。
        let chunk_coord = ChunkCoord::new(1, 0, 1);
        let mut editor = generator.generate_chunk(chunk_coord).edit();
        for lz in 4..12_u8 {
            for ly in 20..28_u8 {
                for lx in 4..12_u8 {
                    let idx = voxel::LocalPos::new(lx, ly, lz)
                        .expect("LocalPos 合法")
                        .index();
                    editor.set_block(idx, core_brick());
                }
            }
        }
        let dirty = Arc::new(editor.finish());
        let affected = overlay.upsert_dirty_batch(&[(chunk_coord, dirty)], 4);
        let l4_coord = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
        assert!(affected.contains(&l4_coord));
        assert!(overlay.has_dirty_in_node(l4_coord));

        let mut l4_geom = SurfaceGeometry::default();
        LodOverlayJob::run_or_procedural(
            overlay.prepare_lod_job(l4_coord, None),
            &generator,
            l4_coord,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut l4_geom,
        );
        assert_valid_geom(&l4_geom);
        assert!(
            l4_geom
                .vertices
                .iter()
                .any(|v| decode_block_material(v.materials[0]) == Some(core_brick())),
            "L4 远景粗块必须保留跨 Brick 聚合后的大型硬方块结构"
        );
    }

    #[test]
    fn coarse_majority_election_supports_over_16_materials_and_is_order_independent() {
        // 1. 超过 16 种（28 种）不同材质时，第 25 种到达的多数材质不得被截断丢弃，且逆序遍历结果一致。
        let mut seq: Vec<u16> = (1..=27).collect();
        seq.extend(std::iter::repeat_n(28, 8));
        let mut fwd = MaterialVoteCounter::default();
        for &id in &seq {
            fwd.add(id);
        }
        let mut rev = MaterialVoteCounter::default();
        for &id in seq.iter().rev() {
            rev.add(id);
        }
        assert_eq!(fwd.majority_id(), 28);
        assert_eq!(rev.majority_id(), 28);

        // 平票时始终按最小材质 ID 确定性决胜，与到达顺序无关。
        let mut tie_a = MaterialVoteCounter::default();
        let mut tie_b = MaterialVoteCounter::default();
        for id in 10..=30_u16 {
            tie_a.add(id);
        }
        tie_a.add(25);
        tie_a.add(18);
        for id in (10..=30_u16).rev() {
            tie_b.add(id);
        }
        tie_b.add(18);
        tie_b.add(25);
        assert_eq!(tie_a.majority_id(), 18);
        assert_eq!(tie_b.majority_id(), 18);

        // 2. 通过真实 apply_natural_chunk / apply_block_chunk 验证 L2 (step=4, 64 体素) 超过 16 种材质时，
        //    第 20+ 种多数材质在正序与倒序空间布局下都能胜出。
        let build_and_eval = |reverse_layout: bool| -> (NaturalId, BlockId) {
            let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
            let mut nat_ids = Vec::with_capacity(64);
            let mut blk_ids = Vec::with_capacity(64);
            for i in 0..64_u16 {
                let nat_mat = if i >= 56 { 24_u16 } else { (i % 23) + 1 };
                let blk_mat = if i >= 56 { 30_u16 } else { (i % 23) + 1 };
                nat_ids.push(nat_mat);
                blk_ids.push(blk_mat);
            }
            if reverse_layout {
                nat_ids.reverse();
                blk_ids.reverse();
            }
            let mut cursor = 0_usize;
            for lz in 0..4_u8 {
                for ly in 0..4_u8 {
                    for lx in 0..4_u8 {
                        let idx = voxel::LocalPos::new(lx, ly, lz).unwrap().index();
                        let mat = std::num::NonZeroU16::new(nat_ids[cursor]).unwrap();
                        editor.set_natural(idx, NaturalSample::saturated(NaturalId(mat.get())));
                        editor.set_block(idx, BlockId(blk_ids[cursor]));
                        cursor += 1;
                    }
                }
            }
            let chunk = editor.finish();
            let lod = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
            let lod_origin = lod.origin_voxel().unwrap();
            let mut ss = SurfaceScratch::default();
            {
                let (densities, materials) = ss.halo_buffers_mut();
                densities.fill(u8::MAX);
                materials.fill(NaturalId(0));
                apply_natural_chunk(
                    lod,
                    lod_origin,
                    ChunkCoord::new(0, 0, 0),
                    &chunk,
                    densities,
                    materials,
                );
            }
            let nat_winner = {
                let (_, materials) = ss.halo_buffers_mut();
                materials[HALO * (1 + FIELD_EDGE + FIELD_EDGE * FIELD_EDGE)]
            };
            let blocks = ss.block_halo_buffer_mut();
            blocks.fill(BlockId(0));
            let mut c_blk = false;
            let mut h_blk = false;
            apply_block_chunk(
                lod,
                lod_origin,
                ChunkCoord::new(0, 0, 0),
                &chunk,
                blocks,
                &mut c_blk,
                &mut h_blk,
            );
            let blk_winner = blocks[BLOCK_HALO * (1 + BLOCK_EDGE + BLOCK_EDGE2)];
            (nat_winner, blk_winner)
        };

        let (nat_fwd, blk_fwd) = build_and_eval(false);
        let (nat_rev, blk_rev) = build_and_eval(true);
        assert_eq!(nat_fwd, NaturalId(24));
        assert_eq!(nat_rev, NaturalId(24));
        assert_eq!(blk_fwd, BlockId(30));
        assert_eq!(blk_rev, BlockId(30));
    }
}
