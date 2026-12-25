//! 权威体素只读采样、区域摘要查询、VDB/COW 编辑提交与热刷新。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::{SurfaceGeometry, SurfaceScratch, TransitionSpec};
use rayon::prelude::*;
use voxel::{
    BlockId, CHUNK_EDGE, ChunkCoord, ChunkData, EditUndo, LocalPos, NaturalId, RegionState,
    RegionSummary, SummaryFlags, UndoConflict, VoxelSample, WorldVoxel,
};

use super::{
    ChunkFaultError, DirtyL0Refresh, EditedVoxels, GEN_SCRATCH, L0NeighborSlots, MESH_SCRATCH,
    ReadySyncL0Neighborhood, VdbUndoError, WorldEvent, WorldStreamer, build_l0_mesh,
    delivery_key::{DeliveryKey, EventSink, PendingEvent},
    is_guaranteed_empty_l0, load_or_generate_chunk, streamer_pool,
    transition::compute_lod_edit_impact,
};
use crate::{
    content::ContentRegistry,
    edit::{self, EditOutcome, MinedVoxel, PickedVoxel},
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    mesh_cache::L0GeometryStamp,
    worldgen::WorldgenScratch,
};

impl WorldStreamer {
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
            let min_v = [
                i128::from(min_voxel[0]),
                i128::from(min_voxel[1]),
                i128::from(min_voxel[2]),
            ];
            base_uniform = self
                .generator
                .uniform_sample_for_class(self.generator.classify_voxel_box(min_v, max_excl));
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

    pub(super) fn has_faulted_in_chunk_box(&self, cmin: ChunkCoord, cmax: ChunkCoord) -> bool {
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
    pub(super) fn is_visual_l0_target(&self, coord: ChunkCoord) -> bool {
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
                let mut emitted = Vec::new();
                let need_flush = self.install_loaded_l0_chunk(
                    coord,
                    data,
                    summary,
                    &mut EventSink::Pending(&mut emitted),
                );
                self.push_pending_events(&mut emitted);
                if need_flush {
                    self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
                    self.push_pending_events(&mut emitted);
                }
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

        // 先完成视图切面协调（含冷块首次变脏拆入 L0），再物化落入视觉 L0 的变更块及其必需发光邻域。
        let mut visual_modified: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::new();
        for (coord, chunk) in &modified_chunks {
            self.dirty_sky_col_blocked.remove(coord);
            if self.lod_tree.contains_l0(*coord) && self.is_l0_deep_interior_pruned(*coord) {
                let mut emitted = Vec::new();
                self.reconcile_single_l0_field_mode(*coord, &mut EventSink::Pending(&mut emitted));
                self.push_pending_events(&mut emitted);
                self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
                self.push_pending_events(&mut emitted);
                if self.light.has_column_below(*coord) {
                    self.pending_light_dirty.push(*coord);
                }
                continue;
            }
            if self.chunks.contains_key(coord) {
                visual_modified.push((*coord, Arc::clone(chunk)));
            } else if self.is_visual_l0_target(*coord) {
                self.insert_chunk(*coord, Arc::clone(chunk));
                self.wake_waiting_l0_meshes_for_data(*coord);
                visual_modified.push((*coord, Arc::clone(chunk)));
            } else if self.light.has_column_below(*coord) {
                // 非视觉 L0 远端编辑（如挖穿山顶或高空封顶）仍须刷新下方已驻留光照列的天光基线。
                self.pending_light_dirty.push(*coord);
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
            for (coord, summary) in summaries {
                let needs_rgb_neighbors =
                    summary.has_emitters() || self.light.chunk_has_rgb_or_emitters(coord);
                if self.light.upsert_summary(coord, summary) {
                    self.pending_light_dirty.push(coord);
                }
                if needs_rgb_neighbors {
                    emissive_centers.push(coord);
                }
            }

            // 仅当变更块涉及发光体或既有 RGB 光照时，提前物化其未加载期望 L0 3×3×3 邻域，
            // 确保冷启动边界发光块点光直达邻块；天光列顶遮挡已由真 3D 宏壳与 VDB 摘要权威解耦，
            // 彻底移除向上同步批量物化最多 +64 块的 `sky_cols` 补丁。
            for coord in emissive_centers {
                for dz in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            if let Some(nb) = coord.offset(dx, dy, dz) {
                                let _ = self.materialize_desired_l0_chunk_for_edit(nb);
                            }
                        }
                    }
                }
            }
        }

        let (dirty_chunks, updated_meshes) = self.finish_dirty_l0_geometry_refresh(
            &dirty_set,
            &swap_affected,
            dispatch_after_refresh,
        );

        // 在全部受影响 L0 区块与邻域均已物化就绪后一次性结算光照，通过宏壳 + VDB 权威列顶遮挡保证 0 漏光。
        let light_seeds = std::mem::take(&mut self.pending_light_dirty);
        let light_changed = self.relight_dirty_chunks(&light_seeds);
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
            let mut emitted = Vec::new();
            if self.dispatch_pending_into(&mut EventSink::Pending(&mut emitted)) {
                self.push_pending_events(&mut emitted);
                self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
            }
            self.push_pending_events(&mut emitted);
        }
        (dirty_chunks, refresh.updated_meshes)
    }

    fn invalidate_dirty_l0_pending_and_detached(
        &mut self,
        dirty_set: &HashSet<ChunkCoord>,
    ) -> HashSet<ChunkCoord> {
        let mut swap_affected = HashSet::new();
        if !self.pending_events.is_empty() {
            let (_, last_unload) =
                super::transition::pending_l0_lifecycle_state(&self.pending_events);
            let mut idx = 0usize;
            self.pending_events.retain(|ev| {
                let cur = idx;
                idx += 1;
                match ev {
                    PendingEvent::Other(WorldEvent::MeshReady { coord, .. })
                        if coord.level == 0
                            && dirty_set.contains(&coord.coord)
                            && last_unload.get(&coord.coord).is_none_or(|&u| cur > u) =>
                    {
                        false
                    }
                    PendingEvent::MeshSwap { batch, .. } => {
                        for (lod, _) in &batch.install {
                            if lod.level == 0 && dirty_set.contains(&lod.coord) {
                                swap_affected.insert(lod.coord);
                            }
                        }
                        for &u in &batch.unload {
                            if u.level > 0 {
                                for &coord in dirty_set {
                                    if super::transition::is_strict_descendant(
                                        LodCoord::l0(coord),
                                        u,
                                    ) {
                                        swap_affected.insert(coord);
                                    }
                                }
                            }
                        }
                        true
                    }
                    _ => true,
                }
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
            let physics_held = self.physics_l0_demand.contains_key(&coord);
            if !physics_held {
                self.l0_geometries.remove(&coord);
                let _ = self.collider.remove_geometry(coord);
            }
            if self.is_desired(lod) && !self.is_chunk_faulted(coord) {
                let target = self.desired_delivery_key(lod);
                if !physics_held && target.is_l0_pruned() {
                    continue;
                }
                requeued_gen |= self.enqueue_gen(coord, false);
                if !physics_held {
                    if target.is_l0_macro_shell() {
                        self.ready_mesh.insert(coord);
                    } else {
                        requeued_gen |= self.schedule_l0_mesh_deferred(coord, false);
                    }
                }
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        swap_affected
    }

    /// 即时编辑热路径的统一同步构建入口：对所有受影响且存在活跃消费者（驻留视觉 ∪ 物理保活）的 `L0` 区块，
    /// 按权威完整 `3×3×3` 邻域（含已淘汰冷盘邻块）同步构建一次并统一安装交付；不绕开有效性认证或故障隔离。
    fn rebuild_dirty_l0_targets(&mut self, dirty_set: &HashSet<ChunkCoord>) -> DirtyL0Refresh {
        let mut targets = Vec::with_capacity(dirty_set.len());
        let mut candidates = Vec::new();
        let mut fresh_visuals = HashMap::new();
        for &coord in dirty_set {
            if self.is_chunk_faulted(coord) {
                continue;
            }
            let lod = LodCoord::l0(coord);
            let physics_active = self.physics_l0_demand.contains_key(&coord);
            let target_key = self.desired_delivery_key(lod);
            // 编辑或撤销将区块折叠回干净基线后，无物理保活的期望 L0 必须严格遵循目标交付键
            // （深腹剪枝或 MacroShell），严禁撤掉 Shell 工作后误交付 Full 并残留旧 Full 碰撞槽。
            if !physics_active && self.is_desired(lod) && target_key.is_l0_pruned() {
                let mut emitted = Vec::new();
                self.reconcile_single_l0_field_mode(coord, &mut EventSink::Pending(&mut emitted));
                self.push_pending_events(&mut emitted);
                self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
                self.push_pending_events(&mut emitted);
                let empty = Arc::clone(&self.empty_geometry);
                fresh_visuals.insert(coord, (target_key, Arc::clone(&empty)));
                candidates.push((lod, empty));
                continue;
            }
            if !physics_active
                && self.is_desired(lod)
                && let DeliveryKey::L0MacroShell { field_mode } = target_key
            {
                let geom = if let Some(cached) = self.mesh_cache.get_l0_shell(coord, field_mode) {
                    cached
                } else {
                    let generator = self.generator;
                    let built = GEN_SCRATCH.with(|gen_cell| {
                        MESH_SCRATCH.with(|mesh_cell| {
                            let mut out = SurfaceGeometry::default();
                            let mut build = |gs: &mut WorldgenScratch, ms: &mut SurfaceScratch| {
                                generator.generate_lod_mesh_in_mode_into(
                                    lod,
                                    field_mode,
                                    gs,
                                    ms,
                                    TransitionSpec::NONE,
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
                    let geom = if built.is_empty() {
                        Arc::clone(&self.empty_geometry)
                    } else {
                        Arc::new(built)
                    };
                    self.mesh_cache
                        .insert_l0_shell(coord, field_mode, Arc::clone(&geom));
                    geom
                };
                self.cancel_l0_mesh(coord);
                self.in_flight_mesh.remove(&coord);
                self.staged_meshes.remove(&lod);
                self.release_visual_full_l0_slot(coord);
                let mut emitted = Vec::new();
                if self.deliver_l0_visual_event_with_key(
                    coord,
                    target_key,
                    Arc::clone(&geom),
                    &mut EventSink::Pending(&mut emitted),
                ) {
                    self.push_pending_events(&mut emitted);
                    self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
                }
                self.push_pending_events(&mut emitted);
                fresh_visuals.insert(coord, (target_key, Arc::clone(&geom)));
                candidates.push((lod, geom));
                continue;
            }
            let visual_resident_active = self.chunks.contains_key(&coord)
                && (self.view.is_none() || self.is_desired(lod) || self.is_delivered(lod));
            if !visual_resident_active && !physics_active {
                if self.chunks.contains_key(&coord) {
                    self.in_flight_mesh.remove(&coord);
                    self.cancel_l0_mesh(coord);
                    self.staged_meshes.remove(&lod);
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

        if !targets.is_empty() {
            let mut jobs: Vec<(ChunkCoord, L0NeighborSlots, bool)> =
                Vec::with_capacity(targets.len());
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
                    || self.is_delivered(lod);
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

            candidates.reserve(built.len());
            fresh_visuals.reserve(built.len());
            for (coord, geom, fault_degraded) in built {
                let lod = LodCoord::l0(coord);
                let now_faulted = fault_degraded || self.neighborhood_faulted_mask(coord) != 0;
                let visual_resident_active = self.chunks.contains_key(&coord)
                    && (self.view.is_none() || self.is_desired(lod) || self.is_delivered(lod));
                let visual_desired = self.is_desired(lod);
                let visual_delivered = self.is_delivered(lod);
                let visual_active = visual_resident_active || visual_desired || visual_delivered;
                let need_physics = self.physics_l0_demand.contains_key(&coord);

                if now_faulted {
                    self.cleanup_faulted_physics_demand(coord);
                    self.cancel_l0_mesh(coord);
                    if visual_active && !self.is_chunk_faulted(coord) {
                        let degraded_key = DeliveryKey::L0FaultDegraded {
                            input_rev: self.surface_input_rev(coord),
                        };
                        let mut emitted = Vec::new();
                        if self.deliver_l0_visual_event_with_key(
                            coord,
                            degraded_key,
                            Arc::clone(&geom),
                            &mut EventSink::Pending(&mut emitted),
                        ) {
                            self.push_pending_events(&mut emitted);
                            self.flush_ready_transitions_into(&mut EventSink::Pending(
                                &mut emitted,
                            ));
                        }
                        self.push_pending_events(&mut emitted);
                        fresh_visuals.insert(coord, (degraded_key, Arc::clone(&geom)));
                        if visual_resident_active {
                            candidates.push((lod, geom));
                        }
                    }
                    continue;
                }

                let input_rev = self.surface_input_rev(coord);
                let full_key = DeliveryKey::L0Full { input_rev };
                let stamp = L0GeometryStamp::new(input_rev);
                let visual_held = visual_active || self.staged_meshes.contains_key(&lod);
                self.install_complete_l0_slot(coord, &geom, stamp, visual_held, need_physics);

                if visual_active {
                    let mut emitted = Vec::new();
                    if self.deliver_l0_visual_event_with_key(
                        coord,
                        full_key,
                        Arc::clone(&geom),
                        &mut EventSink::Pending(&mut emitted),
                    ) {
                        self.push_pending_events(&mut emitted);
                        self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
                    }
                    self.push_pending_events(&mut emitted);
                    fresh_visuals.insert(coord, (full_key, Arc::clone(&geom)));
                    if visual_resident_active {
                        candidates.push((lod, geom));
                    }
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
                    PendingEvent::Other(WorldEvent::MeshReady { coord, .. })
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

    pub(super) fn uniform_matches_baseline(&self, coord: ChunkCoord, uni: VoxelSample) -> bool {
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

    pub(super) fn solid_uniform_matches_baseline(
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

    pub(super) fn maybe_fold_loaded_uniform_dirty(&mut self, coord: ChunkCoord, chunk: &ChunkData) {
        if self.active_surface_dirty_l0.contains(&coord)
            && self.chunk_solid_matches_baseline(coord, chunk)
        {
            self.active_surface_dirty_l0.remove(&coord);
            for &lod in &self.pending_spec_updates {
                self.transitions.mark_spec_promote_dirty(lod);
            }
        }
        if self.active_dirty_l0.contains(&coord)
            && self.chunk_matches_uniform_baseline(coord, chunk)
        {
            self.active_dirty_l0.remove(&coord);
            self.dirty_sky_col_blocked.remove(&coord);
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
        let delivered_max = (1..=MAX_LOD_LEVEL)
            .rev()
            .find(|&lvl| !self.delivered[lvl as usize].is_empty())
            .unwrap_or(0);
        delivered_max.max(self.highest_pending_swap_rollback_lod())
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

        let mut surface_dirty_removed = false;
        for (coord, chunk) in dirty {
            let coord = *coord;
            if self.storage.is_some() {
                self.persisted_dirty.insert(coord);
            }
            if self.chunk_solid_matches_baseline(coord, chunk) {
                surface_dirty_removed |= self.active_surface_dirty_l0.remove(&coord);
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
            self.staged_meshes.remove(&lod);
            let _ = self
                .lod_overlay
                .mark_refresh(lod, dirty_face_mask, dirty_edge_mask);
            self.wake_lod(lod);
        }
        if surface_dirty_removed {
            for &lod in &self.pending_spec_updates {
                self.transitions.mark_spec_promote_dirty(lod);
            }
        }
        if !self.stale_ancestor_counts.is_empty() && !impacted_lods.is_empty() {
            self.coarsening_priorities_dirty = true;
        }
        if coverage_changed {
            // 先更新切面与队列，暂缓后台异步派发，避免与随后的同步编辑构建并发重算同一新版本。
            self.reconcile_view_inner(view, true, false);
        }
        let center = self.focus_chunk;
        let mut queued = 0_usize;
        for lod in impacted_lods {
            if !self.is_desired(lod) {
                // 仍在屏（stale_delivered）或位于尚未发出待发 MeshSwap 回滚快照中的粗节点必须保留
                // 本次新编辑的未交付内容刷新义务，直至真正出屏或回滚/折返后完成刷新交付。
                if !self.is_delivered(lod) && !self.is_in_pending_swap_rollback(lod) {
                    self.lod_overlay.clear_refresh(lod);
                }
                continue;
            }
            if !self.in_flight_lod.contains_key(&lod) && !self.pending_lod.contains(lod) {
                self.enqueue_pending_lod(lod, center, false);
                queued += 1;
            }
        }
        if queued > 0 {
            if self.coarsening_priorities_dirty {
                self.reclassify_and_sort_pending_lod(center);
            } else {
                self.pending_lod.sort_all();
            }
        }
        coverage_changed || queued > 0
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
        // 当前 L0 表面几何提取仅消费 natural 与 block 两列，纯 liquid 变更不得触发无效几何重构。
        if entry.before.natural != entry.after.natural {
            dirty_set.extend(edit::natural_dirty_chunks(cc, lp));
        }
    }
    modified_coords.sort_unstable();
    modified_coords.dedup();
    (modified_coords, dirty_set)
}
