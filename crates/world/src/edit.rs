//! 底层体素编辑几何工具：脏邻域计算、球形自然雕刻/填充与单格自然放置。

use std::num::NonZeroU16;

use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BlockId, BrickIndex, BrickView, BrickVoxel, CHUNK_EDGE, ChunkCoord,
    ChunkData, LocalPos, NaturalId, NaturalSample, VOXEL_SIZE_METERS,
};

use crate::lighting::LightChunkUpdate;

/// 空方块（空气）。
pub const BLOCK_AIR: BlockId = BlockId(0);

const NATURAL_HALO_REACH: u8 = 2;

/// 单次体素编辑结果（同步更新权威碰撞体、光照切片与脏 L0 集合；视觉网格统一经 `poll()` 单通道交付）。
#[derive(Debug, Clone, Default)]
pub struct EditOutcome {
    pub modified_voxels: usize,
    pub dirty_chunks: Vec<ChunkCoord>,
    pub updated_lights: Vec<LightChunkUpdate>,
}

/// 单格自然增量放置（仅在目标格为空气且无硬方块时写入实体密度与材质，绝不覆写已有实体）。
pub(crate) fn apply_single_natural_place(
    chunk: &ChunkData,
    local: LocalPos,
    material: NaturalId,
) -> Option<ChunkData> {
    if material.0 == 0 {
        return None;
    }
    let idx = local.index();
    let old = chunk.get(idx);
    if old.block != BLOCK_AIR || old.natural.is_inside() {
        return None;
    }
    let mut editor = chunk.edit();
    editor.set_natural(idx, NaturalSample::saturated(material));
    Some(editor.finish_compacted())
}

#[inline]
fn dirty_chunks_within(center: ChunkCoord, local: LocalPos, reach: u8) -> Vec<ChunkCoord> {
    let hi_thresh = CHUNK_EDGE - reach;
    let dx_min = if local.x < reach { -1 } else { 0 };
    let dx_max = if local.x >= hi_thresh { 1 } else { 0 };
    let dy_min = if local.y < reach { -1 } else { 0 };
    let dy_max = if local.y >= hi_thresh { 1 } else { 0 };
    let dz_min = if local.z < reach { -1 } else { 0 };
    let dz_max = if local.z >= hi_thresh { 1 } else { 0 };

    let mut out = Vec::with_capacity(8);
    for dz in dz_min..=dz_max {
        for dy in dy_min..=dy_max {
            for dx in dx_min..=dx_max {
                if let Some(c) = center.offset(dx, dy, dz) {
                    out.push(c);
                }
            }
        }
    }
    out
}

/// 精确计算单格硬方块变更触及的 L0 脏块集合（中心块 + 紧贴边界层相邻块，内部 1 块，边界 2–8 块）。
#[must_use]
pub fn block_dirty_chunks(center: ChunkCoord, local: LocalPos) -> Vec<ChunkCoord> {
    dirty_chunks_within(center, local, 1)
}

/// 精确计算单格自然体素变更触及 `HALO = 2` 邻域的 L0 脏块集合。
#[must_use]
pub fn natural_dirty_chunks(center: ChunkCoord, local: LocalPos) -> Vec<ChunkCoord> {
    dirty_chunks_within(center, local, NATURAL_HALO_REACH)
}

/// 计算球形编辑在世界体素空间可能影响的 Chunk 范围（极值/非有限输入安全截断返回 `None`）。
pub(crate) fn sphere_candidate_chunks(
    center_m: [f32; 3],
    radius_m: f32,
) -> Option<([i64; 3], [i64; 3])> {
    if !center_m.iter().all(|v| v.is_finite()) || !radius_m.is_finite() || radius_m <= 0.0 {
        return None;
    }
    let inv = 1.0 / f64::from(VOXEL_SIZE_METERS);
    let reach = f64::from(radius_m) * inv + 1.5;
    let edge = i64::from(CHUNK_EDGE);
    let min_bound = i64::MIN as f64;
    let max_bound = (i64::MAX - 1024) as f64;
    let mut min_c = [0_i64; 3];
    let mut max_c = [0_i64; 3];
    for axis in 0..3 {
        let c = f64::from(center_m[axis]) * inv;
        let lo = (c - reach).floor();
        let hi = (c + reach).ceil();
        if !lo.is_finite() || !hi.is_finite() || lo < min_bound || hi > max_bound || lo > hi {
            return None;
        }
        min_c[axis] = (lo as i64).div_euclid(edge);
        max_c[axis] = (hi as i64).div_euclid(edge);
    }
    Some((min_c, max_c))
}

pub(crate) struct SphereChunkEdit {
    pub(crate) updated: ChunkData,
    pub(crate) dirty_min: [u8; 3],
    pub(crate) dirty_max: [u8; 3],
    pub(crate) edited_points: Vec<[i64; 3]>,
}

/// 将球形自然地形雕刻/填充通过 COW `ChunkEditor` 批量应用到单个 Chunk 的受影响 Brick。
pub(crate) fn apply_sphere_to_chunk(
    chunk: &ChunkData,
    coord: ChunkCoord,
    center_m: [f32; 3],
    radius_m: f32,
    delta_density: i16,
    material: NaturalId,
    default_material: NaturalId,
) -> Option<SphereChunkEdit> {
    let origin = coord.origin_voxel()?;
    let inv_f64 = 1.0 / f64::from(VOXEL_SIZE_METERS);
    let center_vox_f64 = [
        f64::from(center_m[0]) * inv_f64,
        f64::from(center_m[1]) * inv_f64,
        f64::from(center_m[2]) * inv_f64,
    ];
    let radius_vox = radius_m / VOXEL_SIZE_METERS;
    let reach = radius_vox + 1.5;
    let reach_f64 = f64::from(reach);
    let reach_sq = reach * reach;
    let carving = delta_density > 0;

    if let Some(uniform) = chunk.uniform_value()
        && carving
        && uniform.natural == NaturalSample::AIR
    {
        return None;
    }

    let edge_i = i128::from(CHUNK_EDGE);
    let axis_local_range = |c_vox: f64, orig: i64| -> Option<(u8, u8)> {
        let lo_v = (c_vox - reach_f64 - 0.5).floor();
        let hi_v = (c_vox + reach_f64 - 0.5).ceil();
        let orig_i = i128::from(orig);
        let lo = (lo_v as i128 - orig_i).clamp(0, edge_i);
        let hi = (hi_v as i128 - orig_i).clamp(-1, edge_i - 1);
        if lo > hi || lo >= edge_i || hi < 0 {
            return None;
        }
        Some((lo as u8, hi as u8))
    };
    let (min_lx, max_lx) = axis_local_range(center_vox_f64[0], origin[0])?;
    let (min_ly, max_ly) = axis_local_range(center_vox_f64[1], origin[1])?;
    let (min_lz, max_lz) = axis_local_range(center_vox_f64[2], origin[2])?;

    let fill_mat = NonZeroU16::new(if material.0 != 0 {
        material.0
    } else {
        default_material.0
    })
    .expect("填充材料编号非零");

    let mut editor = chunk.edit();
    let mut brick_buf = [NaturalSample::AIR; BRICK_VOLUME];
    let mut brick_edits: Vec<(BrickVoxel, NaturalSample)> = Vec::with_capacity(BRICK_VOLUME);
    let mut edited_points: Vec<[i64; 3]> = Vec::new();
    let mut dirty_min = [CHUNK_EDGE; 3];
    let mut dirty_max = [0_u8; 3];

    let bx_min = min_lx / BRICK_EDGE;
    let bx_max = max_lx / BRICK_EDGE;
    let by_min = min_ly / BRICK_EDGE;
    let by_max = max_ly / BRICK_EDGE;
    let bz_min = min_lz / BRICK_EDGE;
    let bz_max = max_lz / BRICK_EDGE;

    for bz in bz_min..=bz_max {
        let z0 = (bz * BRICK_EDGE).max(min_lz);
        let z1 = ((bz + 1) * BRICK_EDGE - 1).min(max_lz);
        for by in by_min..=by_max {
            let y0 = (by * BRICK_EDGE).max(min_ly);
            let y1 = ((by + 1) * BRICK_EDGE - 1).min(max_ly);
            for bx in bx_min..=bx_max {
                let x0 = (bx * BRICK_EDGE).max(min_lx);
                let x1 = ((bx + 1) * BRICK_EDGE - 1).min(max_lx);
                let brick = BrickIndex::from_coords(bx, by, bz).expect("Brick 坐标位于 0..4");

                let uniform_brick = match chunk.natural_brick(brick) {
                    BrickView::Uniform(s) => {
                        if carving && s == NaturalSample::AIR {
                            continue;
                        }
                        Some(s)
                    }
                    BrickView::Mixed(m) => {
                        m.decode_into(&mut brick_buf);
                        None
                    }
                };

                brick_edits.clear();
                for lz in z0..=z1 {
                    let bz_local = lz & (BRICK_EDGE - 1);
                    let dz = ((origin[2] + i64::from(lz)) as f64 + 0.5 - center_vox_f64[2]) as f32;
                    for ly in y0..=y1 {
                        let by_local = ly & (BRICK_EDGE - 1);
                        let dy =
                            ((origin[1] + i64::from(ly)) as f64 + 0.5 - center_vox_f64[1]) as f32;
                        let yz_sq = dy * dy + dz * dz;
                        if yz_sq > reach_sq {
                            continue;
                        }
                        for lx in x0..=x1 {
                            let bx_local = lx & (BRICK_EDGE - 1);
                            let dx = ((origin[0] + i64::from(lx)) as f64 + 0.5 - center_vox_f64[0])
                                as f32;
                            let d2 = dx * dx + yz_sq;
                            if d2 > reach_sq {
                                continue;
                            }

                            let dist = d2.sqrt();
                            let falloff = ((reach - dist) / 3.0).clamp(0.0, 1.0);
                            if falloff <= 0.0 {
                                continue;
                            }

                            let bv = BrickVoxel::from_coords(bx_local, by_local, bz_local)
                                .expect("Brick 内坐标合法");
                            let old = uniform_brick.unwrap_or_else(|| brick_buf[bv.linear()]);

                            let step = (f32::from(delta_density) * falloff).round() as i32;
                            let mut new_d = (i32::from(old.density()) + step).clamp(0, 255) as u8;
                            if carving
                                && new_d >= NaturalSample::SURFACE
                                && dist <= radius_vox - 1.5
                            {
                                new_d = u8::MAX;
                            }

                            let new_sample = if new_d >= NaturalSample::SURFACE {
                                if new_d == u8::MAX {
                                    NaturalSample::AIR
                                } else {
                                    NaturalSample::from_density(new_d, fill_mat)
                                }
                            } else {
                                let mat = if !old.is_inside() || dist <= radius_vox {
                                    fill_mat
                                } else {
                                    NonZeroU16::new(old.material().0).unwrap_or(fill_mat)
                                };
                                NaturalSample::from_density(new_d, mat)
                            };

                            if new_sample != old {
                                brick_edits.push((bv, new_sample));
                                edited_points.push([
                                    origin[0] + i64::from(lx),
                                    origin[1] + i64::from(ly),
                                    origin[2] + i64::from(lz),
                                ]);
                                dirty_min[0] = dirty_min[0].min(lx);
                                dirty_min[1] = dirty_min[1].min(ly);
                                dirty_min[2] = dirty_min[2].min(lz);
                                dirty_max[0] = dirty_max[0].max(lx);
                                dirty_max[1] = dirty_max[1].max(ly);
                                dirty_max[2] = dirty_max[2].max(lz);
                            }
                        }
                    }
                }

                if !brick_edits.is_empty() {
                    editor.edit_natural_brick(brick, &brick_edits);
                }
            }
        }
    }

    if edited_points.is_empty() {
        None
    } else {
        Some(SphereChunkEdit {
            updated: editor.finish_compacted(),
            dirty_min,
            dirty_max,
            edited_points,
        })
    }
}

/// 根据自然层实际变更的局部包围盒扩充触及 `HALO = 2` 邻域的 L0 脏块集合。
pub(crate) fn insert_natural_dirty_neighbors(
    center: ChunkCoord,
    dirty_min: [u8; 3],
    dirty_max: [u8; 3],
    dirty_set: &mut std::collections::HashSet<ChunkCoord>,
) {
    let hi_thresh = CHUNK_EDGE - NATURAL_HALO_REACH;
    let dx_min = if dirty_min[0] < NATURAL_HALO_REACH {
        -1
    } else {
        0
    };
    let dx_max = if dirty_max[0] >= hi_thresh { 1 } else { 0 };
    let dy_min = if dirty_min[1] < NATURAL_HALO_REACH {
        -1
    } else {
        0
    };
    let dy_max = if dirty_max[1] >= hi_thresh { 1 } else { 0 };
    let dz_min = if dirty_min[2] < NATURAL_HALO_REACH {
        -1
    } else {
        0
    };
    let dz_max = if dirty_max[2] >= hi_thresh { 1 } else { 0 };

    for dz in dz_min..=dz_max {
        for dy in dy_min..=dy_max {
            for dx in dx_min..=dx_max {
                if let Some(c) = center.offset(dx, dy, dz) {
                    dirty_set.insert(c);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_block_chunk_set_counts_interior_and_boundary_neighbors() {
        let c = ChunkCoord::new(0, 0, 0);
        assert_eq!(
            block_dirty_chunks(c, LocalPos::new(10, 10, 10).unwrap()).len(),
            1
        );
        assert_eq!(
            block_dirty_chunks(c, LocalPos::new(0, 10, 10).unwrap()).len(),
            2
        );
        assert_eq!(
            block_dirty_chunks(c, LocalPos::new(31, 0, 10).unwrap()).len(),
            4
        );
        assert_eq!(
            block_dirty_chunks(c, LocalPos::new(0, 31, 0).unwrap()).len(),
            8
        );
    }
}
