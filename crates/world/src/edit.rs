use std::{num::NonZeroU16, sync::Arc};

use mesher::SurfaceGeometry;
use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BlockId, BrickIndex, BrickView, BrickVoxel, CHUNK_EDGE, ChunkCoord,
    ChunkData, LocalPos, NaturalId, NaturalSample,
};

use crate::{collision::VOXEL_SIZE_METERS, lod::LodCoord, worldgen::MAT_ROCK};

/// 空方块（空气）。
pub const BLOCK_AIR: BlockId = BlockId(0);
/// 砌砖硬方块。
pub const BLOCK_BRICK: BlockId = BlockId(1);
/// 加工石砖硬方块。
pub const BLOCK_STONE: BlockId = BlockId(2);
/// 原木硬方块。
pub const BLOCK_WOOD: BlockId = BlockId(3);

const NATURAL_HALO_REACH: u8 = 2;

/// 单次体素编辑结果（供权威端立即同步网格、碰撞体与客户端优先更新）。
#[derive(Debug, Clone, Default)]
pub struct EditOutcome {
    pub modified_voxels: usize,
    pub dirty_chunks: Vec<ChunkCoord>,
    pub updated_meshes: Vec<(LodCoord, Arc<SurfaceGeometry>)>,
}

/// 精确计算单格硬方块变更触及的 L0 脏块集合（中心块 + 紧贴边界层相邻块，内部 1 块，边界 2–8 块）。
pub(crate) fn block_dirty_chunks(center: ChunkCoord, local: LocalPos) -> Vec<ChunkCoord> {
    let max_idx = CHUNK_EDGE - 1;
    let dx_min = if local.x == 0 { -1 } else { 0 };
    let dx_max = if local.x == max_idx { 1 } else { 0 };
    let dy_min = if local.y == 0 { -1 } else { 0 };
    let dy_max = if local.y == max_idx { 1 } else { 0 };
    let dz_min = if local.z == 0 { -1 } else { 0 };
    let dz_max = if local.z == max_idx { 1 } else { 0 };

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

/// 计算球形编辑在世界体素空间可能影响的 Chunk 范围。
pub(crate) fn sphere_candidate_chunks(
    center_m: [f32; 3],
    radius_m: f32,
) -> [([i64; 3], [i64; 3]); 1] {
    let inv = 1.0 / VOXEL_SIZE_METERS;
    let center_vox = [center_m[0] * inv, center_m[1] * inv, center_m[2] * inv];
    let reach = radius_m * inv + 1.5;
    let edge = i64::from(CHUNK_EDGE);
    let min_c = [
        ((center_vox[0] - reach).floor() as i64).div_euclid(edge),
        ((center_vox[1] - reach).floor() as i64).div_euclid(edge),
        ((center_vox[2] - reach).floor() as i64).div_euclid(edge),
    ];
    let max_c = [
        ((center_vox[0] + reach).ceil() as i64).div_euclid(edge),
        ((center_vox[1] + reach).ceil() as i64).div_euclid(edge),
        ((center_vox[2] + reach).ceil() as i64).div_euclid(edge),
    ];
    [(min_c, max_c)]
}

/// 将球形自然地形雕刻/填充通过 COW `ChunkEditor` 批量应用到单个 Chunk 的受影响 Brick。
pub(crate) fn apply_sphere_to_chunk(
    chunk: &ChunkData,
    coord: ChunkCoord,
    center_m: [f32; 3],
    radius_m: f32,
    delta_density: i16,
    material: NaturalId,
) -> Option<(ChunkData, [u8; 3], [u8; 3], usize)> {
    let origin = coord.origin_voxel()?;
    let inv = 1.0 / VOXEL_SIZE_METERS;
    let center_vox = [center_m[0] * inv, center_m[1] * inv, center_m[2] * inv];
    let radius_vox = radius_m * inv;
    let reach = radius_vox + 1.5;
    let reach_sq = reach * reach;
    let carving = delta_density > 0;

    if let Some(uniform) = chunk.uniform_value()
        && carving
        && uniform.natural == NaturalSample::AIR
    {
        return None;
    }

    let edge_i = i64::from(CHUNK_EDGE);
    let min_lx =
        ((center_vox[0] - reach - 0.5).floor() as i64 - origin[0]).clamp(0, edge_i - 1) as u8;
    let max_lx =
        ((center_vox[0] + reach - 0.5).ceil() as i64 - origin[0]).clamp(0, edge_i - 1) as u8;
    let min_ly =
        ((center_vox[1] - reach - 0.5).floor() as i64 - origin[1]).clamp(0, edge_i - 1) as u8;
    let max_ly =
        ((center_vox[1] + reach - 0.5).ceil() as i64 - origin[1]).clamp(0, edge_i - 1) as u8;
    let min_lz =
        ((center_vox[2] - reach - 0.5).floor() as i64 - origin[2]).clamp(0, edge_i - 1) as u8;
    let max_lz =
        ((center_vox[2] + reach - 0.5).ceil() as i64 - origin[2]).clamp(0, edge_i - 1) as u8;

    let fill_mat = NonZeroU16::new(if material.0 != 0 {
        material.0
    } else {
        MAT_ROCK.0
    })
    .expect("填充材料编号非零");

    let mut editor = chunk.edit();
    let mut brick_buf = [NaturalSample::AIR; BRICK_VOLUME];
    let mut brick_edits: Vec<(BrickVoxel, NaturalSample)> = Vec::with_capacity(BRICK_VOLUME);
    let mut modified_count = 0_usize;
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
                    let dz = (origin[2] + i64::from(lz)) as f32 + 0.5 - center_vox[2];
                    for ly in y0..=y1 {
                        let by_local = ly & (BRICK_EDGE - 1);
                        let dy = (origin[1] + i64::from(ly)) as f32 + 0.5 - center_vox[1];
                        let yz_sq = dy * dy + dz * dz;
                        if yz_sq > reach_sq {
                            continue;
                        }
                        for lx in x0..=x1 {
                            let bx_local = lx & (BRICK_EDGE - 1);
                            let dx = (origin[0] + i64::from(lx)) as f32 + 0.5 - center_vox[0];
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
                                // 挖空内腔强制归整到纯空气 255，清理残余密度以保持 Brick 压缩率。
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
                                dirty_min[0] = dirty_min[0].min(lx);
                                dirty_min[1] = dirty_min[1].min(ly);
                                dirty_min[2] = dirty_min[2].min(lz);
                                dirty_max[0] = dirty_max[0].max(lx);
                                dirty_max[1] = dirty_max[1].max(ly);
                                dirty_max[2] = dirty_max[2].max(lz);
                                modified_count += 1;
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

    if modified_count == 0 {
        None
    } else {
        Some((editor.finish(), dirty_min, dirty_max, modified_count))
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
