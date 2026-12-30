//! `VoxelWorld` 只读查询入口：单格、单块、体素盒、区域摘要与多尺度单态分类（严禁吞掉冷盘读错）。

use std::{io, sync::Arc};

use voxel::{
    CHUNK_EDGE, ChunkCoord, ChunkData, LocalPos, LodCoord, RegionClass, RegionState, RegionSummary,
    SummaryFlags, VoxelSample,
};

use super::{VOXEL_WORLD_GEN_SCRATCH, VoxelWorld};

impl VoxelWorld {
    /// 只读采样任意世界体素坐标（`VdbVolume` -> 活跃区驻留 -> 冷块源 -> 程序化基线）；冷读失败明确返回 `Err`。
    pub fn sample_voxel(&self, coord: [i64; 3]) -> io::Result<VoxelSample> {
        let mut cache = None;
        self.sample_voxel_cached(coord, &mut cache)
    }

    /// 带单块冷缓存的只读体素采样；优先命中内存 `VdbVolume` 与近身活跃区驻留，
    /// 锚点外单格采样保持轻量回退 `sample_l0_voxel`，冷读失败明确返回 `Err` 且不污染缓存。
    pub fn sample_voxel_cached(
        &self,
        coord: [i64; 3],
        cache: &mut Option<(ChunkCoord, Arc<ChunkData>)>,
    ) -> io::Result<VoxelSample> {
        let cc = ChunkCoord::from_world_voxel(coord[0], coord[1], coord[2]);
        if self.vdb_present.contains(&cc) {
            return Ok(self.vdb.get_voxel(coord[0], coord[1], coord[2]));
        }
        let lp = LocalPos::from_world_voxel(coord[0], coord[1], coord[2]);
        if let Some(resident) = self.get_active_chunk(cc) {
            let sample = resident.get(lp.index());
            if !cache.as_ref().is_some_and(|(cached_cc, cached)| {
                *cached_cc == cc && Arc::ptr_eq(cached, &resident)
            }) {
                *cache = Some((cc, resident));
            }
            return Ok(sample);
        }
        if self.is_in_active_anchor(cc) {
            let loaded = self.sample_chunk(cc)?;
            let sample = loaded.get(lp.index());
            *cache = Some((cc, loaded));
            return Ok(sample);
        }
        if let Some(cold_source) = self.cold_source.as_deref() {
            if let Some((cached_cc, cached_chunk)) = cache.as_ref()
                && *cached_cc == cc
            {
                return Ok(cached_chunk.get(lp.index()));
            }
            if let Some(loaded) = cold_source.load_chunk(cc)? {
                let sample = loaded.get(lp.index());
                let cached = self.insert_active_chunk_if_eligible(cc, loaded);
                *cache = Some((cc, cached));
                return Ok(sample);
            }
        }
        Ok(self.generator.sample_l0_voxel(coord[0], coord[1], coord[2]))
    }

    /// 只读获取单个 32³ L0 区块的不可变快照（`VdbVolume` -> 活跃区驻留 -> 冷块源 -> 程序化基线）；
    /// 冷读失败明确返回 `Err` 且不缓存错误、不回退程序化基线。
    pub fn sample_chunk(&self, coord: ChunkCoord) -> io::Result<Arc<ChunkData>> {
        if self.vdb_present.contains(&coord) {
            return Ok(self.vdb.get_chunk_arc_or_uniform(coord));
        }
        if let Some(resident) = self.get_active_chunk(coord) {
            return Ok(resident);
        }
        let chunk = if let Some(cold_source) = self.cold_source.as_deref()
            && let Some(loaded) = cold_source.load_chunk(coord)?
        {
            loaded
        } else {
            self.generate_chunk_arc(coord)
        };
        Ok(self.insert_active_chunk_if_eligible(coord, chunk))
    }

    /// 只读批量采样轴对齐体素盒 `[min_voxel, min_voxel + dims)`（Z 主序写入 `out`）。
    ///
    /// 若盒内任意重叠冷块读取失败，立即清空 `out` 并返回 `Err`。
    pub fn read_voxel_box(
        &self,
        min_voxel: [i64; 3],
        dims: [u32; 3],
        out: &mut Vec<VoxelSample>,
    ) -> io::Result<()> {
        let total = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|v| v.checked_mul(dims[2] as usize))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "体素盒尺寸溢出"))?;
        if total == 0 {
            out.clear();
            return Ok(());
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
        'scan: for cz in cmin.z..=cmax.z {
            for cy in cmin.y..=cmax.y {
                for cx in cmin.x..=cmax.x {
                    if !self.vdb_present.contains(&ChunkCoord::new(cx, cy, cz)) {
                        all_in_vdb = false;
                        break 'scan;
                    }
                }
            }
        }

        let dst_dims = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
        out.clear();
        out.resize(total, VoxelSample::AIR);
        if all_in_vdb {
            self.vdb.read_box(min_voxel, dst_dims, out);
            return Ok(());
        }

        let chunk_edge_i128 = i128::from(CHUNK_EDGE);
        for cz in cmin.z..=cmax.z {
            for cy in cmin.y..=cmax.y {
                for cx in cmin.x..=cmax.x {
                    let cc = ChunkCoord::new(cx, cy, cz);
                    let chunk = match self.sample_chunk(cc) {
                        Ok(chunk) => chunk,
                        Err(err) => {
                            out.clear();
                            return Err(err);
                        }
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
        Ok(())
    }

    /// 查询立方区域 `[min_voxel, min_voxel + edge_voxels)` 的权威单态与活跃位摘要；冷读失败返回 `Err`。
    pub fn query_region_summary(
        &self,
        min_voxel: [i64; 3],
        edge_voxels: u32,
    ) -> io::Result<RegionSummary> {
        self.query_box_summary(min_voxel, [edge_voxels; 3])
    }

    /// 查询单个 32³ L0 区块的权威单态与活跃位摘要；冷读失败返回 `Err`。
    pub fn query_chunk_summary(&self, coord: ChunkCoord) -> io::Result<RegionSummary> {
        let Some(origin) = coord.origin_voxel() else {
            return Ok(RegionSummary::EMPTY);
        };
        self.query_box_summary(origin, [u32::from(CHUNK_EDGE); 3])
    }

    /// 查询轴对齐体素盒 `[min_voxel, min_voxel + dims)` 的权威单态与活跃位摘要；冷读失败明确返回 `Err`。
    pub fn query_box_summary(
        &self,
        min_voxel: [i64; 3],
        dims: [u32; 3],
    ) -> io::Result<RegionSummary> {
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return Ok(RegionSummary::EMPTY);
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
            'scan: for cz in cmin.z..=cmax.z {
                for cy in cmin.y..=cmax.y {
                    for cx in cmin.x..=cmax.x {
                        if !self.vdb_present.contains(&ChunkCoord::new(cx, cy, cz)) {
                            all_present = false;
                            break 'scan;
                        }
                    }
                }
            }
            if all_present {
                return Ok(self.vdb.query_box_summary(min_voxel, dims));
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

        if let Some(base_sample) = base_uniform {
            let mut acc: Option<RegionSummary> = out_of_world_air.then_some(RegionSummary::EMPTY);
            if active_hits.is_empty() {
                let uni = RegionSummary::from_uniform(base_sample, emissive);
                return Ok(acc.map_or(uni, |prev| prev.merge(uni)));
            }
            if (active_hits.len() as u128) < chunk_count {
                let uni = RegionSummary::from_uniform(base_sample, emissive);
                acc = Some(acc.map_or(uni, |prev| prev.merge(uni)));
            }
            for cc in active_hits {
                let sub = self.query_chunk_subbox_summary(cc, min_voxel, max_excl)?;
                acc = Some(acc.map_or(sub, |prev| prev.merge(sub)));
            }
            return Ok(acc.unwrap_or(RegionSummary::EMPTY));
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
                    let sub = self.query_chunk_subbox_summary(cc, min_voxel, clamped_max_excl)?;
                    acc = Some(acc.map_or(sub, |prev| prev.merge(sub)));
                    if acc.is_some_and(|s| {
                        s.state == RegionState::Mixed && s.flags.contains(full_flags)
                    }) {
                        break 'outer;
                    }
                }
            }
        }
        Ok(acc.unwrap_or(RegionSummary::EMPTY))
    }

    /// 结合程序化基线与多尺度编辑覆盖，保守分类任意 LOD 节点区域单态。
    #[must_use]
    pub fn classify_region(&self, lod: LodCoord) -> RegionClass {
        if lod.level == 0 {
            if self.has_active_dirty_in_neighborhood(lod.coord) {
                return RegionClass::MaybeSurface;
            }
        } else if self.lod_overlay.has_dirty_in_node(lod) {
            return RegionClass::MaybeSurface;
        }
        self.generator.classify_lod_node(lod)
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

    fn query_chunk_subbox_summary(
        &self,
        cc: ChunkCoord,
        min_voxel: [i64; 3],
        max_excl: [i128; 3],
    ) -> io::Result<RegionSummary> {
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
            return Ok(RegionSummary::EMPTY);
        }
        if self.vdb_present.contains(&cc) {
            let sub_origin = [ov_min[0] as i64, ov_min[1] as i64, ov_min[2] as i64];
            let sub_dims = [
                (ov_max[0] - ov_min[0]) as u32,
                (ov_max[1] - ov_min[1]) as u32,
                (ov_max[2] - ov_min[2]) as u32,
            ];
            return Ok(self.vdb.query_box_summary(sub_origin, sub_dims));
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
        if let Some(resident) = self.get_active_chunk(cc) {
            return Ok(RegionSummary::from_chunk_subbox(
                &resident, local_min, local_max, emissive,
            ));
        }
        if let Some(cold_source) = self.cold_source.as_deref()
            && let Some(chunk) = cold_source.load_chunk(cc)?
        {
            let cached = self.insert_active_chunk_if_eligible(cc, chunk);
            return Ok(RegionSummary::from_chunk_subbox(
                &cached, local_min, local_max, emissive,
            ));
        }
        if let Some(uni) = self
            .generator
            .coarse_uniform_y_range(ov_min[1] as i64, (ov_max[1] - 1) as i64)
        {
            return Ok(RegionSummary::from_uniform(uni, emissive));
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
            return Ok(acc.unwrap_or(RegionSummary::EMPTY));
        }
        let generated = VOXEL_WORLD_GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(cc, &mut scratch)
            } else {
                self.generator.generate_chunk(cc)
            }
        });
        Ok(RegionSummary::from_chunk_subbox(
            &generated, local_min, local_max, emissive,
        ))
    }
}
