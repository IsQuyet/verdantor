#[cfg(test)]
use std::collections::HashMap;
use std::num::NonZeroU16;
#[cfg(test)]
use std::sync::Arc;

use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BlockId, BrickIndex, BrickView, BrickVoxel, CHUNK_EDGE, ChunkCoord,
    ChunkData, LocalPos, NaturalId, NaturalSample, VoxelSample,
};

use crate::{
    collision::{RaycastHit, VOXEL_SIZE_METERS},
    content::{ContentRegistry, MaterialForm},
    lighting::LightChunkUpdate,
};

/// 空方块（空气）。
pub const BLOCK_AIR: BlockId = BlockId(0);

const NATURAL_HALO_REACH: u8 = 2;
const BLOCK_PROBE_INWARD_M: f64 = 0.05;
const NATURAL_BREAK_BIAS_M: f64 = 0.25 * VOXEL_SIZE_METERS as f64;
const NATURAL_PLACE_BIAS_M: f64 = 0.35 * VOXEL_SIZE_METERS as f64;

pub(crate) const CARDINAL_OFFSETS: [[i64; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

/// 单次体素编辑结果（同步更新权威碰撞体、光照切片与脏 L0 集合；视觉网格统一经 `poll()` 单通道交付）。
#[derive(Debug, Clone, Default)]
pub struct EditOutcome {
    pub modified_voxels: usize,
    pub dirty_chunks: Vec<ChunkCoord>,
    pub updated_lights: Vec<LightChunkUpdate>,
}

/// 单格原子破坏产出的体素物质凭证（零堆分配，供采集与 1:1 掉落复用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinedVoxel {
    pub coord: [i64; 3],
    pub material_index: usize,
    pub form: MaterialForm,
    pub block_id: Option<BlockId>,
    pub natural_id: Option<NaturalId>,
}

/// 统一射线体素格定位结果（破坏目标格 + 外侧放置格）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PickedVoxel {
    pub break_coord: [i64; 3],
    pub place_coord: [i64; 3],
    pub is_block: bool,
}

#[inline]
fn world_m_to_voxel(p_m: [f64; 3]) -> [i64; 3] {
    let inv = 1.0 / f64::from(VOXEL_SIZE_METERS);
    [
        (p_m[0] * inv).floor() as i64,
        (p_m[1] * inv).floor() as i64,
        (p_m[2] * inv).floor() as i64,
    ]
}

#[inline]
fn voxel_center_m(v: [i64; 3]) -> [f64; 3] {
    let size = f64::from(VOXEL_SIZE_METERS);
    [
        (v[0] as f64 + 0.5) * size,
        (v[1] as f64 + 0.5) * size,
        (v[2] as f64 + 0.5) * size,
    ]
}

#[inline]
fn dist_sq_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn normalize_or_up(n: [f32; 3]) -> [f64; 3] {
    let nx = f64::from(n[0]);
    let ny = f64::from(n[1]);
    let nz = f64::from(n[2]);
    let len_sq = nx * nx + ny * ny + nz * nz;
    if len_sq.is_finite() && len_sq > 1e-12 {
        let inv = 1.0 / len_sq.sqrt();
        [nx * inv, ny * inv, nz * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn dominant_face_step(n: [f64; 3]) -> [i64; 3] {
    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    if ax >= ay && ax >= az {
        [if n[0] >= 0.0 { 1 } else { -1 }, 0, 0]
    } else if ay >= az {
        [0, if n[1] >= 0.0 { 1 } else { -1 }, 0]
    } else {
        [0, 0, if n[2] >= 0.0 { 1 } else { -1 }]
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn sample_at(
    chunks: &HashMap<ChunkCoord, Arc<ChunkData>>,
    world_voxel: [i64; 3],
) -> Option<VoxelSample> {
    let cc = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
    let lp = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
    chunks.get(&cc).map(|c| c.get(lp.index()))
}

#[inline]
pub(crate) const fn checked_add_voxel(base: [i64; 3], delta: [i64; 3]) -> Option<[i64; 3]> {
    let Some(x) = base[0].checked_add(delta[0]) else {
        return None;
    };
    let Some(y) = base[1].checked_add(delta[1]) else {
        return None;
    };
    let Some(z) = base[2].checked_add(delta[2]) else {
        return None;
    };
    Some([x, y, z])
}

#[inline]
fn has_air_6neighbor(
    sample: &mut impl FnMut([i64; 3]) -> Option<VoxelSample>,
    v: [i64; 3],
) -> bool {
    CARDINAL_OFFSETS.iter().any(|&delta| {
        checked_add_voxel(v, delta)
            .and_then(&mut *sample)
            .is_some_and(|s| !s.natural.is_inside() && s.block == BLOCK_AIR)
    })
}

#[inline]
fn has_solid_6neighbor(
    sample: &mut impl FnMut([i64; 3]) -> Option<VoxelSample>,
    v: [i64; 3],
) -> bool {
    CARDINAL_OFFSETS.iter().any(|&delta| {
        checked_add_voxel(v, delta)
            .and_then(&mut *sample)
            .is_some_and(|s| s.natural.is_inside() || s.block != BLOCK_AIR)
    })
}

/// 直接依据碰撞层已确认的命中形态（`hit.is_block`）经唯一权威体素只读路径定位破坏目标格与外侧放置格。
#[must_use]
pub fn pick_voxel_from_hit(
    streamer: &crate::streamer::WorldStreamer,
    hit: RaycastHit,
) -> Option<PickedVoxel> {
    streamer.pick_voxel_from_hit(hit)
}

/// 按已确认的命中形态（`is_block`）经唯一权威体素只读路径定位射线命中点的破坏目标格与外侧放置格，不再二次反猜邻近硬方块。
#[must_use]
pub fn pick_voxel(
    streamer: &crate::streamer::WorldStreamer,
    hit_point: [f32; 3],
    hit_normal: [f32; 3],
    is_block: bool,
) -> Option<PickedVoxel> {
    streamer.pick_voxel(hit_point, hit_normal, is_block)
}

#[must_use]
pub(crate) fn pick_voxel_from_hit_with(
    sample: impl FnMut([i64; 3]) -> Option<VoxelSample>,
    hit: RaycastHit,
) -> Option<PickedVoxel> {
    pick_voxel_inner(
        sample,
        hit.point_m,
        hit.normal,
        hit.is_block,
        Some(hit.hit_voxel),
    )
}

#[must_use]
pub(crate) fn pick_voxel_with(
    sample: impl FnMut([i64; 3]) -> Option<VoxelSample>,
    hit_point: [f32; 3],
    hit_normal: [f32; 3],
    is_block: bool,
) -> Option<PickedVoxel> {
    pick_voxel_inner(sample, hit_point, hit_normal, is_block, None)
}

fn pick_voxel_inner(
    mut sample: impl FnMut([i64; 3]) -> Option<VoxelSample>,
    hit_point: [f32; 3],
    hit_normal: [f32; 3],
    is_block: bool,
    hint_hit_voxel: Option<[i64; 3]>,
) -> Option<PickedVoxel> {
    if !hit_point.iter().all(|v| v.is_finite()) {
        return None;
    }
    let n = normalize_or_up(hit_normal);
    let step = dominant_face_step(n);
    let hit_m = [
        f64::from(hit_point[0]),
        f64::from(hit_point[1]),
        f64::from(hit_point[2]),
    ];

    if is_block {
        if let Some(hit_vox) = hint_hit_voxel
            && sample(hit_vox).is_some_and(|s| s.block != BLOCK_AIR)
        {
            let place_coord = checked_add_voxel(hit_vox, step)?;
            return Some(PickedVoxel {
                break_coord: hit_vox,
                place_coord,
                is_block: true,
            });
        }
        let probe_m = [
            hit_m[0] - n[0] * BLOCK_PROBE_INWARD_M,
            hit_m[1] - n[1] * BLOCK_PROBE_INWARD_M,
            hit_m[2] - n[2] * BLOCK_PROBE_INWARD_M,
        ];
        let probe_vox = world_m_to_voxel(probe_m);
        if sample(probe_vox).is_some_and(|s| s.block != BLOCK_AIR) {
            let place_coord = checked_add_voxel(probe_vox, step)?;
            return Some(PickedVoxel {
                break_coord: probe_vox,
                place_coord,
                is_block: true,
            });
        }
        let mut best_block: Option<(f64, [i64; 3])> = None;
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(v) = checked_add_voxel(probe_vox, [dx, dy, dz]) else {
                        continue;
                    };
                    if !sample(v).is_some_and(|s| s.block != BLOCK_AIR) {
                        continue;
                    }
                    let d2 = dist_sq_m(voxel_center_m(v), probe_m);
                    if d2 <= 0.55 * 0.55 && best_block.is_none_or(|(best_d2, _)| d2 < best_d2) {
                        best_block = Some((d2, v));
                    }
                }
            }
        }
        return best_block.and_then(|(_, block_coord)| {
            Some(PickedVoxel {
                break_coord: block_coord,
                place_coord: checked_add_voxel(block_coord, step)?,
                is_block: true,
            })
        });
    }

    let base_vox = world_m_to_voxel(hit_m);
    let break_ref = [
        hit_m[0] - n[0] * NATURAL_BREAK_BIAS_M,
        hit_m[1] - n[1] * NATURAL_BREAK_BIAS_M,
        hit_m[2] - n[2] * NATURAL_BREAK_BIAS_M,
    ];
    let place_ref = [
        hit_m[0] + n[0] * NATURAL_PLACE_BIAS_M,
        hit_m[1] + n[1] * NATURAL_PLACE_BIAS_M,
        hit_m[2] + n[2] * NATURAL_PLACE_BIAS_M,
    ];

    let mut best_break: Option<(bool, f64, [i64; 3])> = None;
    let mut best_place: Option<(bool, f64, [i64; 3])> = None;

    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let Some(v) = checked_add_voxel(base_vox, [dx, dy, dz]) else {
                    continue;
                };
                let Some(vox) = sample(v) else {
                    continue;
                };
                let center = voxel_center_m(v);

                if vox.natural.is_inside() && vox.block == BLOCK_AIR {
                    let exposed = has_air_6neighbor(&mut sample, v);
                    let d2 = dist_sq_m(center, break_ref);
                    let better = match best_break {
                        None => true,
                        Some((best_exp, best_d2, _)) => {
                            (exposed && !best_exp) || (exposed == best_exp && d2 < best_d2)
                        }
                    };
                    if better {
                        best_break = Some((exposed, d2, v));
                    }
                } else if !vox.natural.is_inside() && vox.block == BLOCK_AIR {
                    let adj_solid = has_solid_6neighbor(&mut sample, v);
                    let d2 = dist_sq_m(center, place_ref);
                    let better = match best_place {
                        None => true,
                        Some((best_adj, best_d2, _)) => {
                            (adj_solid && !best_adj) || (adj_solid == best_adj && d2 < best_d2)
                        }
                    };
                    if better {
                        best_place = Some((adj_solid, d2, v));
                    }
                }
            }
        }
    }

    best_break.and_then(|(_, _, break_coord)| {
        let place_coord = match best_place {
            Some((_, _, p)) => p,
            None => checked_add_voxel(break_coord, step)?,
        };
        Some(PickedVoxel {
            break_coord,
            place_coord,
            is_block: false,
        })
    })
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

/// 单格自然原子破坏准备（先校验 `diggable` 再 COW 清除，返回更新块、`MinedVoxel` 与脏块集合）。
pub(crate) fn prepare_single_natural_break(
    chunk: &ChunkData,
    center: ChunkCoord,
    local: LocalPos,
    world_voxel: [i64; 3],
    registry: &ContentRegistry,
) -> Option<(ChunkData, MinedVoxel, Vec<ChunkCoord>)> {
    let idx = local.index();
    let old = chunk.get(idx);
    if !old.natural.is_inside() {
        return None;
    }
    let nat_id = old.natural.material();
    let def = registry.natural(nat_id).filter(|d| d.diggable)?;
    let mut editor = chunk.edit();
    editor.set_natural(idx, NaturalSample::AIR);
    let mined = MinedVoxel {
        coord: world_voxel,
        material_index: usize::from(def.slot),
        form: MaterialForm::Natural,
        block_id: None,
        natural_id: Some(nat_id),
    };
    Some((
        editor.finish_compacted(),
        mined,
        natural_dirty_chunks(center, local),
    ))
}

/// 统一单格原子破坏准备（硬方块优先，否则破坏自然体素格，按 `diggable` 门控并零分配返回凭证）。
pub(crate) fn prepare_single_voxel_break(
    chunk: &ChunkData,
    center: ChunkCoord,
    local: LocalPos,
    world_voxel: [i64; 3],
    registry: &ContentRegistry,
) -> Option<(ChunkData, MinedVoxel, Vec<ChunkCoord>)> {
    let idx = local.index();
    let sample = chunk.get(idx);
    if sample.block != BLOCK_AIR {
        let def = registry.block(sample.block).filter(|d| d.diggable)?;
        let mut editor = chunk.edit();
        editor.set_block(idx, BLOCK_AIR);
        let mined = MinedVoxel {
            coord: world_voxel,
            material_index: usize::from(def.slot),
            form: MaterialForm::Block,
            block_id: Some(sample.block),
            natural_id: None,
        };
        Some((
            editor.finish_compacted(),
            mined,
            block_dirty_chunks(center, local),
        ))
    } else {
        prepare_single_natural_break(chunk, center, local, world_voxel, registry)
    }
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
pub(crate) fn block_dirty_chunks(center: ChunkCoord, local: LocalPos) -> Vec<ChunkCoord> {
    dirty_chunks_within(center, local, 1)
}

/// 精确计算单格自然体素变更触及 `HALO = 2` 邻域的 L0 脏块集合。
pub(crate) fn natural_dirty_chunks(center: ChunkCoord, local: LocalPos) -> Vec<ChunkCoord> {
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
    use voxel::ChunkIndex;

    use super::*;
    use crate::{ContentRegistry, StreamerConfig, TerrainConfig, TerrainGenerator, WorldStreamer};

    fn setup_l0_streamer() -> WorldStreamer {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(TerrainConfig::default()),
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        streamer
    }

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

    #[test]
    fn natural_incremental_place_preserves_slope_and_break_restores_mined_voxel() {
        let reg = ContentRegistry::builtin_core();
        let grass_id = reg.natural_id_by_name("core:grass").unwrap();
        let rock_id = reg.natural_id_by_name("core:rock").unwrap();
        let rock_slot = usize::from(reg.natural(rock_id).unwrap().slot);

        let mut streamer = setup_l0_streamer();
        // 寻找地表草坡命中点，确保 break_coord 为草、place_coord 为紧邻外侧空气格。
        let (picked, _) = (0..32)
            .filter_map(|ix| {
                let rx = (ix as f32 + 0.5) * VOXEL_SIZE_METERS;
                let hit = streamer
                    .collider()
                    .raycast([rx, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)?;
                let p = streamer.pick_voxel_from_hit(hit)?;
                let s = sample_at(streamer.chunks(), p.break_coord)?;
                (s.natural.material() == grass_id).then_some((p, hit))
            })
            .next()
            .expect("地形中必须存在可命中的草坡采样点");

        let break_cc = ChunkCoord::from_world_voxel(
            picked.break_coord[0],
            picked.break_coord[1],
            picked.break_coord[2],
        );
        let original_solid =
            solid_natural_snapshot(streamer.chunk(break_cc).expect("目标块已加载"));

        // 在已有实体草格上调用增量放置必须直接拒绝，严禁覆写原山坡。
        assert_eq!(
            streamer
                .place_natural_voxel(picked.break_coord, rock_id)
                .modified_voxels,
            0
        );

        let place_out = streamer.place_natural_voxel(picked.place_coord, rock_id);
        assert_eq!(place_out.modified_voxels, 1);
        let place_cc = ChunkCoord::from_world_voxel(
            picked.place_coord[0],
            picked.place_coord[1],
            picked.place_coord[2],
        );
        let mut place_ev = Vec::new();
        streamer.poll(&mut place_ev);
        assert!(place_ev.iter().any(|ev| {
            match ev {
                crate::streamer::WorldEvent::MeshReady { coord, geometry } => {
                    coord.coord == place_cc && coord.level == 0 && !geometry.is_empty()
                }
                crate::streamer::WorldEvent::MeshSwap(b) => b
                    .install
                    .iter()
                    .any(|(c, g)| c.coord == place_cc && c.level == 0 && !g.is_empty()),
                _ => false,
            }
        }));

        let placed_sample = sample_at(streamer.chunks(), picked.place_coord).unwrap();
        assert!(placed_sample.natural.is_inside());
        assert_eq!(placed_sample.natural.material(), rock_id);

        assert_eq!(
            solid_natural_snapshot(streamer.chunk(break_cc).unwrap())
                .into_iter()
                .filter(|(idx, _)| {
                    break_cc != place_cc
                        || *idx
                            != LocalPos::from_world_voxel(
                                picked.place_coord[0],
                                picked.place_coord[1],
                                picked.place_coord[2],
                            )
                            .index()
                })
                .collect::<Vec<_>>(),
            original_solid,
            "原有草坡实体格点材质与密度必须 100% 零变化"
        );

        let (break_out, mined) = streamer.break_natural_voxel(picked.place_coord, reg);
        assert_eq!(break_out.modified_voxels, 1);
        assert_eq!(
            mined,
            Some(MinedVoxel {
                coord: picked.place_coord,
                material_index: rock_slot,
                form: MaterialForm::Natural,
                block_id: None,
                natural_id: Some(rock_id),
            })
        );
        let restored = sample_at(streamer.chunks(), picked.place_coord).unwrap();
        assert!(!restored.natural.is_inside());
        assert_eq!(
            solid_natural_snapshot(streamer.chunk(break_cc).unwrap()),
            original_solid
        );

        // 统一 break_voxel 同样能破坏硬方块并返回 Block 凭证，且尊重 diggable = false。
        let brick_id = reg.block_id_by_name("core:brick").unwrap();
        let brick_slot = usize::from(reg.block(brick_id).unwrap().slot);
        assert_eq!(
            streamer
                .edit_block(picked.place_coord, brick_id)
                .modified_voxels,
            1
        );
        let (blk_out, blk_mined) = streamer.break_voxel(picked.place_coord, reg);
        assert_eq!(blk_out.modified_voxels, 1);
        assert_eq!(
            blk_mined,
            Some(MinedVoxel {
                coord: picked.place_coord,
                material_index: brick_slot,
                form: MaterialForm::Block,
                block_id: Some(brick_id),
                natural_id: None,
            })
        );

        // `diggable = false` 门控：不可挖材质的硬方块与自然体素必须拒绝破坏且零修改。
        let locked_reg = ContentRegistry::from_toml_strs(
            include_str!("../../../packs/core/pack.toml"),
            &include_str!("../../../packs/core/materials.toml")
                .replace("diggable = true", "diggable = false"),
        )
        .unwrap();
        let (locked_nat_out, locked_nat_mined) =
            streamer.break_voxel(picked.break_coord, &locked_reg);
        assert_eq!(locked_nat_out.modified_voxels, 0);
        assert!(locked_nat_mined.is_none());
        assert_eq!(
            streamer
                .edit_block(picked.place_coord, brick_id)
                .modified_voxels,
            1
        );
        let (locked_blk_out, locked_blk_mined) =
            streamer.break_voxel(picked.place_coord, &locked_reg);
        assert_eq!(locked_blk_out.modified_voxels, 0);
        assert!(locked_blk_mined.is_none());
    }

    #[test]
    fn pick_voxel_forwards_hit_form_on_natural_slope_and_block_boundary() {
        let reg = ContentRegistry::builtin_core();
        let grass_id = reg.natural_id_by_name("core:grass").unwrap();
        let brick_id = reg.block_id_by_name("core:brick").unwrap();

        // 1. 构造 45° 自然斜坡（y <= x 为实体草体素）并测试斜坡表面半格偏移拾取不漂移到空气。
        let cc = ChunkCoord::new(0, 0, 0);
        let slope_chunk = Arc::new(ChunkData::from_fn(|idx| {
            let [lx, ly, _] = idx.coords();
            let dist = f64::from(ly) - f64::from(lx);
            let density = NaturalSample::encode_distance(dist);
            let mat = NonZeroU16::new(grass_id.0).unwrap();
            VoxelSample {
                natural: NaturalSample::from_density(density, mat),
                ..VoxelSample::AIR
            }
        }));
        let mut chunks = HashMap::new();
        chunks.insert(cc, slope_chunk);

        let slope_hit_m = [10.45 * VOXEL_SIZE_METERS, 10.65 * VOXEL_SIZE_METERS, 8.25];
        let slope_picked = pick_voxel_with(
            |v| sample_at(&chunks, v),
            slope_hit_m,
            [-0.707, 0.707, 0.0],
            false,
        )
        .expect("斜坡必须锁定破坏与放置格");
        assert!(!slope_picked.is_block);
        assert!(
            sample_at(&chunks, slope_picked.break_coord)
                .unwrap()
                .natural
                .is_inside()
        );
        let place_s = sample_at(&chunks, slope_picked.place_coord).unwrap();
        assert!(!place_s.natural.is_inside() && place_s.block == BLOCK_AIR);

        // 2. 在表面放置硬方块后，射线命中方块外侧面必须锁定硬方块格并沿法线放置；
        //    紧邻硬方块命中的自然曲面即使反推落入硬方块 0.05m 范围内也必须严格保持自然形态。
        let mut streamer = setup_l0_streamer();
        let base_hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .unwrap();
        let base_pick = streamer.pick_voxel_from_hit(base_hit).unwrap();
        let block_coord = base_pick.place_coord;
        assert_eq!(
            streamer.edit_block(block_coord, brick_id).modified_voxels,
            1
        );

        let side_hit_m = [
            (block_coord[0] as f32 + 1.0) * VOXEL_SIZE_METERS,
            (block_coord[1] as f32 + 0.5) * VOXEL_SIZE_METERS,
            (block_coord[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
        ];
        let block_pick = streamer
            .pick_voxel(side_hit_m, [1.0, 0.0, 0.0], true)
            .expect("硬方块侧面必须命中");
        assert!(block_pick.is_block);
        assert_eq!(block_pick.break_coord, block_coord);
        assert_eq!(
            block_pick.place_coord,
            [block_coord[0] + 1, block_coord[1], block_coord[2]]
        );

        // 3. 真实碰撞射线从自然地表邻近格击中自然斜坡 vs 击中紧邻硬方块：
        //    pick_voxel_from_hit 必须严格沿用 RaycastHit::is_block，绝不将自然命中反猜为硬方块。
        let adj_natural_x = (block_coord[0] as f32 + 1.15) * VOXEL_SIZE_METERS;
        let adj_natural_z = (block_coord[2] as f32 + 0.5) * VOXEL_SIZE_METERS;
        let nat_hit = streamer
            .collider()
            .raycast([adj_natural_x, 24.0, adj_natural_z], [0.0, -1.0, 0.0], 32.0)
            .expect("紧邻硬方块侧的自然地表必须命中");
        assert!(!nat_hit.is_block);
        let nat_pick = streamer.pick_voxel_from_hit(nat_hit).unwrap();
        assert!(!nat_pick.is_block);
        assert_ne!(nat_pick.break_coord, block_coord);

        // 即使给定贴近方块外缘 0.01m 处的自然法线点，只要 is_block == false 就绝不反猜为硬方块。
        let boundary_point_m = [
            (block_coord[0] as f32 + 1.02) * VOXEL_SIZE_METERS,
            (block_coord[1] as f32 + 0.2) * VOXEL_SIZE_METERS,
            (block_coord[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
        ];
        let boundary_nat = streamer
            .pick_voxel(boundary_point_m, [1.0, 0.0, 0.0], false)
            .expect("边界处自然形态仍应锁定邻近自然体素");
        assert!(!boundary_nat.is_block);
        assert_ne!(boundary_nat.break_coord, block_coord);

        let blk_ray_x = (block_coord[0] as f32 + 0.5) * VOXEL_SIZE_METERS;
        let blk_hit = streamer
            .collider()
            .raycast([blk_ray_x, 24.0, adj_natural_z], [0.0, -1.0, 0.0], 32.0)
            .expect("硬方块顶面必须命中");
        assert!(blk_hit.is_block);
        let blk_pick = streamer.pick_voxel_from_hit(blk_hit).unwrap();
        assert!(blk_pick.is_block);
        assert_eq!(blk_pick.break_coord, block_coord);
    }

    fn solid_natural_snapshot(chunk: &ChunkData) -> Vec<(ChunkIndex, NaturalSample)> {
        ChunkIndex::all()
            .filter_map(|idx| {
                let nat = chunk.get(idx).natural;
                nat.is_inside().then_some((idx, nat))
            })
            .collect()
    }
}
