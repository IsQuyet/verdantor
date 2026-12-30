//! `VoxelWorld` 权威编辑、撤销、全量脏集回传与检查点脏集转移端口。

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io,
    sync::Arc,
};

use voxel::{
    BlockId, ChunkCoord, ChunkData, EditUndo, LocalPos, LodCoord, MAX_LOD_LEVEL, NaturalId,
    UndoConflict, VoxelSample, WorldVoxel,
};

use super::{VoxelWorld, WorldChange, WorldEditReport};
use crate::{VdbUndoError, edit, lod_overlay::edited_voxels_touch_lod_halo};

impl VoxelWorld {
    /// 权威 COW 编辑单格硬方块；冷读失败或只读态显式返回 `Err`，无修改时保持 `world_rev` 不变。
    pub fn edit_block(
        &mut self,
        world_voxel: [i64; 3],
        block: BlockId,
    ) -> io::Result<WorldEditReport> {
        if self.is_readonly() {
            return Err(self.readonly_error());
        }
        let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
        let chunk = self.sample_chunk(center)?;
        if chunk.get(local.index()).block == block {
            return Ok(self.empty_report());
        }
        let mut editor = chunk.edit();
        editor.set_block(local.index(), block);
        let updated = Arc::new(editor.finish_compacted());
        let dirty_set = edit::block_dirty_chunks(center, local)
            .into_iter()
            .collect();
        let edited_points = [world_voxel];
        self.commit_chunk_batch(vec![(center, updated)], dirty_set, 1, &edited_points)
    }

    /// 权威 COW 球形雕刻/填充自然地形；冷读失败或只读态显式返回 `Err`。
    pub fn edit_natural_sphere(
        &mut self,
        center_m: [f32; 3],
        radius_m: f32,
        delta_density: i16,
        material: NaturalId,
    ) -> io::Result<WorldEditReport> {
        if self.is_readonly() {
            return Err(self.readonly_error());
        }
        if delta_density == 0 {
            return Ok(self.empty_report());
        }
        let Some((min_c, max_c)) = edit::sphere_candidate_chunks(center_m, radius_m) else {
            return Ok(self.empty_report());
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
                    let chunk = self.sample_chunk(coord)?;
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

        self.commit_chunk_batch(modified_chunks, dirty_set, modified_voxels, &edited_points)
    }

    /// 原子提交一批 L0 区块写入，返回全量权威受影响脏块（绝不按视觉驻留过滤）。
    pub fn commit_chunk_batch(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_points: &[[i64; 3]],
    ) -> io::Result<WorldEditReport> {
        if self.is_readonly() {
            return Err(self.readonly_error());
        }
        if modified_voxels == 0 || modified_chunks.is_empty() {
            return Ok(self.empty_report());
        }
        Ok(self.finalize_edits(
            modified_chunks,
            dirty_set,
            modified_voxels,
            edited_points,
            true,
        ))
    }

    /// 经 `VdbVolume` 原子批量提交体素编辑并返回可冲突校验的 [`EditUndo`]；冷读失败或只读态整批零修改。
    pub fn commit_vdb_edits(
        &mut self,
        edits: &[(WorldVoxel, VoxelSample)],
    ) -> io::Result<(WorldEditReport, EditUndo)> {
        if self.is_readonly() {
            return Err(self.readonly_error());
        }
        if edits.is_empty() {
            let empty_undo = self.vdb.commit_edits(&[]);
            return Ok((self.empty_report(), empty_undo));
        }

        let mut target_chunks: Vec<ChunkCoord> = edits
            .iter()
            .map(|(w, _)| ChunkCoord::from_world_voxel(w.x, w.y, w.z))
            .collect();
        target_chunks.sort_unstable();
        target_chunks.dedup();

        let cold_bases = self.load_cold_bases(&target_chunks)?;
        let (undo, modified_chunks) = self.vdb.commit_edits_with_fallback(edits, |page| {
            let cc = ChunkCoord::new(page[0], page[1], page[2]);
            cold_bases.get(&cc).map(Arc::as_ref)
        });
        if undo.is_empty() {
            return Ok((self.empty_report(), undo));
        }

        let (_, dirty_set) = collect_undo_entry_impacts(undo.entries());
        let edited_points: Vec<[i64; 3]> = undo
            .entries()
            .iter()
            .map(|e| [e.world.x, e.world.y, e.world.z])
            .collect();
        let modified_voxels = undo.entries().len();
        let report = self.finalize_edits(
            modified_chunks,
            dirty_set,
            modified_voxels,
            &edited_points,
            false,
        );
        Ok((report, undo))
    }

    /// 原子校验并应用 [`EditUndo`]；区分版本冲突与只读/冷读错误，任一失败整批零修改。
    pub fn apply_vdb_undo(&mut self, undo: EditUndo) -> Result<WorldEditReport, VdbUndoError> {
        if self.is_readonly() {
            return Err(VdbUndoError::StorageFatal(
                self.readonly_reason()
                    .unwrap_or_else(|| "voxel world is readonly".to_owned()),
            ));
        }
        if undo.is_empty() {
            return Ok(self.empty_report());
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
        let cold_bases = self
            .load_cold_bases(&modified_coords)
            .map_err(|err| VdbUndoError::StorageFatal(err.to_string()))?;
        let modified_voxels = undo.entries().len();
        let modified_chunks = self
            .vdb
            .apply_undo_with_fallback(undo, |page| {
                let cc = ChunkCoord::new(page[0], page[1], page[2]);
                cold_bases.get(&cc).map(Arc::as_ref)
            })
            .map_err(VdbUndoError::Conflict)?;
        if modified_chunks.is_empty() {
            return Ok(self.empty_report());
        }

        Ok(self.finalize_edits(
            modified_chunks,
            dirty_set,
            modified_voxels,
            &edited_points,
            false,
        ))
    }

    /// 将当前待持久化 `dirty_chunks` 转移至 `flushing_chunks` 并返回排序去重后的快照载荷。
    ///
    /// 遵循单在途检查点契约：若上一批 `flushing_chunks` 尚未通过 [`Self::apply_checkpoint_result`] 确认，返回空列表。
    pub fn take_dirty_chunks_for_checkpoint(&mut self) -> Vec<(ChunkCoord, Arc<ChunkData>)> {
        if !self.flushing_chunks.is_empty() || self.dirty_chunks.is_empty() {
            return Vec::new();
        }
        let mut coords: Vec<ChunkCoord> = self.dirty_chunks.drain().collect();
        coords.sort_unstable();
        let mut payload = Vec::with_capacity(coords.len());
        for coord in coords {
            let chunk = if self.vdb_present.contains(&coord) {
                self.vdb.get_chunk_arc_or_uniform(coord)
            } else if let Some(cached) = self.lod_overlay.get_cached_chunk(coord) {
                cached
            } else {
                // `dirty_chunks` 在收到成功回执前严禁冷淘汰，该分支仅作防御性兜底。
                continue;
            };
            self.flushing_chunks.insert(coord);
            payload.push((coord, chunk));
        }
        payload
    }

    /// 应用外部检查点写入回执：
    /// - `succeeded = true`：清理 `flushing_chunks`，将 `failed_coords` 退回 `dirty_chunks`，并仅对已确认且未再变脏的冷块释放内存页；
    /// - `succeeded = false`：将全部 `flushing_chunks` 与 `failed_coords` 全量退回 `dirty_chunks` 供重试，零淘汰。
    pub fn apply_checkpoint_result(&mut self, succeeded: bool, failed_coords: &[ChunkCoord]) {
        if !succeeded {
            for coord in self.flushing_chunks.drain() {
                self.dirty_chunks.insert(coord);
            }
            for &coord in failed_coords {
                self.dirty_chunks.insert(coord);
            }
            return;
        }

        let completed: Vec<ChunkCoord> = self.flushing_chunks.drain().collect();
        for &coord in failed_coords {
            self.dirty_chunks.insert(coord);
        }

        if self.cold_source.is_none() || self.is_readonly() {
            return;
        }
        for coord in completed {
            if self.is_chunk_dirty_or_flushing(coord) {
                continue;
            }
            self.lod_overlay.remove_cached_chunk(coord);
            if self.vdb_present.remove(&coord) {
                self.vdb.set_chunk_arc(coord, Arc::clone(&self.air_chunk));
            }
            self.invalidate_active_chunk(coord);
        }
    }

    #[inline]
    fn empty_report(&self) -> WorldEditReport {
        WorldEditReport {
            world_rev: self.world_rev,
            ..Default::default()
        }
    }

    fn load_cold_bases(
        &self,
        coords: &[ChunkCoord],
    ) -> io::Result<HashMap<ChunkCoord, Arc<ChunkData>>> {
        let mut bases = HashMap::new();
        for &cc in coords {
            if !self.vdb_present.contains(&cc) {
                bases.insert(cc, self.sample_chunk(cc)?);
            }
        }
        Ok(bases)
    }

    fn finalize_edits(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_points: &[[i64; 3]],
        write_to_vdb: bool,
    ) -> WorldEditReport {
        let mut latest_by_coord: BTreeMap<ChunkCoord, Arc<ChunkData>> = BTreeMap::new();
        for (coord, chunk) in modified_chunks {
            if write_to_vdb {
                self.vdb.set_chunk_arc(coord, Arc::clone(&chunk));
            }
            self.vdb_present.insert(coord);
            self.invalidate_active_chunk(coord);
            latest_by_coord.insert(coord, chunk);
        }

        let deduped_modified: Vec<(ChunkCoord, Arc<ChunkData>)> =
            latest_by_coord.into_iter().collect();
        let modified_coords: Vec<ChunkCoord> = deduped_modified.iter().map(|(c, _)| *c).collect();

        let mut dirty_chunks: Vec<ChunkCoord> = dirty_set.into_iter().collect();
        dirty_chunks.sort_unstable();
        dirty_chunks.dedup();
        for &coord in &dirty_chunks {
            self.bump_surface_input_rev(coord);
        }

        let mut active_upsert: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::new();
        let mut affected_lods: Vec<LodCoord> = Vec::new();
        for (coord, chunk) in &deduped_modified {
            let solid_matches = chunk
                .solid_uniform_value()
                .is_some_and(|solid| self.solid_uniform_matches_baseline(*coord, solid));
            let full_matches = chunk
                .uniform_value()
                .is_some_and(|uni| self.uniform_matches_baseline(*coord, uni));
            self.sync_dirty_chunk_after_edit(
                *coord,
                solid_matches,
                full_matches,
                &mut affected_lods,
            );
            if !full_matches {
                active_upsert.push((*coord, Arc::clone(chunk)));
            }
        }
        if !active_upsert.is_empty() {
            for lod in self
                .lod_overlay
                .upsert_dirty_batch(&active_upsert, MAX_LOD_LEVEL)
            {
                affected_lods.push(lod);
            }
        }
        affected_lods.sort_unstable_by_key(|lod| (lod.level, lod.coord));
        affected_lods.dedup();
        // `LodOverlay` 仍按 L0 块粒度登记以支持 `has_dirty_in_node` / `dirty_coords_for_lod` 查表；
        // 对外报告的粗节点刷新义务按精确编辑坐标的 36³ 共享 Halo 带过滤，避免内部编辑波及无关邻块。
        affected_lods.retain(|&lod| edited_voxels_touch_lod_halo(lod, edited_points));

        self.world_rev = self.world_rev.wrapping_add(1).max(1);
        self.pending_changes.push(WorldChange {
            world_rev: self.world_rev,
            modified_coords,
            dirty_chunks: dirty_chunks.clone(),
            affected_lods: affected_lods.clone(),
            modified_voxels,
        });

        WorldEditReport {
            modified_voxels,
            modified_chunks: deduped_modified,
            dirty_chunks,
            affected_lods,
            world_rev: self.world_rev,
        }
    }

    fn sync_dirty_chunk_after_edit(
        &mut self,
        coord: ChunkCoord,
        solid_matches_baseline: bool,
        full_matches_baseline: bool,
        affected_lods: &mut Vec<LodCoord>,
    ) {
        if self.cold_source.is_some() {
            self.persisted_dirty.insert(coord);
            self.dirty_chunks.insert(coord);
        }
        if solid_matches_baseline {
            self.active_surface_dirty_l0.remove(&coord);
        } else {
            self.active_surface_dirty_l0.insert(coord);
        }
        if full_matches_baseline {
            self.active_dirty_l0.remove(&coord);
            affected_lods.extend(self.lod_overlay.remove_dirty_coord(coord, MAX_LOD_LEVEL));
            if self.cold_source.is_none() {
                self.dirty_chunks.remove(&coord);
            }
            if !self.is_chunk_dirty_or_flushing(coord) {
                self.vdb_present.remove(&coord);
                self.vdb.set_chunk_arc(coord, Arc::clone(&self.air_chunk));
                self.invalidate_active_chunk(coord);
            }
        } else {
            if self.cold_source.is_none() {
                self.dirty_chunks.insert(coord);
            }
            self.active_dirty_l0.insert(coord);
        }
    }

    #[inline]
    fn bump_surface_input_rev(&mut self, coord: ChunkCoord) {
        let rev = self.next_surface_input_rev;
        self.next_surface_input_rev = self.next_surface_input_rev.wrapping_add(1);
        if self.next_surface_input_rev == 0 {
            self.next_surface_input_rev = 1;
        }
        self.surface_input_revs.insert(coord, rev);
    }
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
        // 固体表面几何仅消费 natural 与 block 两列，纯 liquid 变更不递增表面版本号。
        if entry.before.natural != entry.after.natural {
            dirty_set.extend(edit::natural_dirty_chunks(cc, lp));
        }
    }
    modified_coords.sort_unstable();
    modified_coords.dedup();
    (modified_coords, dirty_set)
}
