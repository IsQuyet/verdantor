//! 体素拾取与按内容规则门控的单格破坏交互。

use std::sync::Arc;

use content::{ContentRegistry, MaterialForm};
use physics::RaycastHit;
use voxel::{
    BlockId, ChunkCoord, ChunkData, LocalPos, NaturalId, NaturalSample, VOXEL_SIZE_METERS,
    VoxelSample,
};
use world::{BLOCK_AIR, EditOutcome, block_dirty_chunks, natural_dirty_chunks};

use crate::world_access::SimulationWorld;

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
pub fn pick_voxel_from_hit(world: &impl SimulationWorld, hit: RaycastHit) -> Option<PickedVoxel> {
    let mut cold_cache = None;
    pick_voxel_inner(
        |v| world.sample_voxel_cached(v, &mut cold_cache),
        hit.point_m,
        hit.normal,
        hit.is_block,
        Some(hit.hit_voxel),
    )
}

/// 按已确认的命中形态（`is_block`）经唯一权威体素只读路径定位射线命中点的破坏目标格与外侧放置格，不再二次反猜邻近硬方块。
#[must_use]
pub fn pick_voxel(
    world: &impl SimulationWorld,
    hit_point: [f32; 3],
    hit_normal: [f32; 3],
    is_block: bool,
) -> Option<PickedVoxel> {
    let mut cold_cache = None;
    pick_voxel_inner(
        |v| world.sample_voxel_cached(v, &mut cold_cache),
        hit_point,
        hit_normal,
        is_block,
        None,
    )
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

fn prepare_single_natural_break(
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

fn prepare_single_voxel_break(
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

fn commit_prepared_break(
    world: &mut impl SimulationWorld,
    world_voxel: [i64; 3],
    prepare: impl FnOnce(
        &ChunkData,
        ChunkCoord,
        LocalPos,
    ) -> Option<(ChunkData, MinedVoxel, Vec<ChunkCoord>)>,
) -> (EditOutcome, Option<MinedVoxel>) {
    if world.is_readonly() {
        return (EditOutcome::default(), None);
    }
    let center = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
    let local = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
    let Some(chunk) = world.resolve_chunk_for_edit(center) else {
        return (EditOutcome::default(), None);
    };
    let Some((updated, mined, dirty)) = prepare(&chunk, center, local) else {
        return (EditOutcome::default(), None);
    };
    let dirty_set = dirty.into_iter().collect();
    let edited_points = [world_voxel];
    let outcome = world.commit_chunk_batch(
        vec![(center, Arc::new(updated))],
        dirty_set,
        1,
        &edited_points,
    );
    (outcome, Some(mined))
}

/// 单格自然体素原子破坏（检查 `diggable`，推回空气并更新受影响块，返回 `MinedVoxel`）。
pub fn break_natural_voxel(
    world: &mut impl SimulationWorld,
    world_voxel: [i64; 3],
    registry: &ContentRegistry,
) -> (EditOutcome, Option<MinedVoxel>) {
    commit_prepared_break(
        world_voxel_args(world),
        world_voxel,
        |chunk, center, local| {
            prepare_single_natural_break(chunk, center, local, world_voxel, registry)
        },
    )
}

/// 统一体素格原子破坏入口（硬方块优先，否则破坏自然体素格并返回 `MinedVoxel`）。
pub fn break_voxel(
    world: &mut impl SimulationWorld,
    world_voxel: [i64; 3],
    registry: &ContentRegistry,
) -> (EditOutcome, Option<MinedVoxel>) {
    commit_prepared_break(
        world_voxel_args(world),
        world_voxel,
        |chunk, center, local| {
            prepare_single_voxel_break(chunk, center, local, world_voxel, registry)
        },
    )
}

#[inline]
fn world_voxel_args<W: SimulationWorld>(world: &mut W) -> &mut W {
    world
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use super::*;
    use crate::world_access::test_world::MemoryWorld;

    #[test]
    fn pick_voxel_forwards_hit_form_on_natural_slope_and_block_boundary() {
        let reg = ContentRegistry::builtin_core();
        let grass_id = reg.natural_id_by_name("core:grass").unwrap();
        let brick_id = reg.block_id_by_name("core:brick").unwrap();

        let mut world = MemoryWorld::default();
        let cc = ChunkCoord::new(0, 0, 0);
        let slope_chunk = ChunkData::from_fn(|idx| {
            let [lx, ly, _] = idx.coords();
            let dist = f64::from(ly) - f64::from(lx);
            let density = NaturalSample::encode_distance(dist);
            let mat = NonZeroU16::new(grass_id.0).unwrap();
            VoxelSample {
                natural: NaturalSample::from_density(density, mat),
                ..VoxelSample::AIR
            }
        });
        world.insert_chunk(cc, slope_chunk);

        let slope_hit_m = [10.45 * VOXEL_SIZE_METERS, 10.65 * VOXEL_SIZE_METERS, 8.25];
        let slope_picked = pick_voxel(&world, slope_hit_m, [-0.707, 0.707, 0.0], false)
            .expect("斜坡必须锁定破坏与放置格");
        assert!(!slope_picked.is_block);
        assert!(
            world
                .sample_voxel(slope_picked.break_coord)
                .unwrap()
                .natural
                .is_inside()
        );
        let place_s = world.sample_voxel(slope_picked.place_coord).unwrap();
        assert!(!place_s.natural.is_inside() && place_s.block == BLOCK_AIR);

        // 紧贴自然斜坡放置硬方块：按命中形态严格分流。
        let block_coord = slope_picked.place_coord;
        world.set_voxel(
            block_coord,
            VoxelSample {
                block: brick_id,
                ..VoxelSample::AIR
            },
        );
        let side_hit_m = [
            (block_coord[0] as f32 + 1.0) * VOXEL_SIZE_METERS,
            (block_coord[1] as f32 + 0.5) * VOXEL_SIZE_METERS,
            (block_coord[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
        ];
        let block_pick =
            pick_voxel(&world, side_hit_m, [1.0, 0.0, 0.0], true).expect("硬方块侧面必须命中");
        assert!(block_pick.is_block);
        assert_eq!(block_pick.break_coord, block_coord);
        assert_eq!(
            block_pick.place_coord,
            [block_coord[0] + 1, block_coord[1], block_coord[2]]
        );

        let boundary_nat = pick_voxel(
            &world,
            [
                (block_coord[0] as f32 + 1.02) * VOXEL_SIZE_METERS,
                (block_coord[1] as f32 + 0.2) * VOXEL_SIZE_METERS,
                (block_coord[2] as f32 + 0.5) * VOXEL_SIZE_METERS,
            ],
            [1.0, 0.0, 0.0],
            false,
        )
        .expect("边界处自然形态仍应锁定邻近自然体素");
        assert!(!boundary_nat.is_block);
        assert_ne!(boundary_nat.break_coord, block_coord);

        let hit = RaycastHit {
            distance: 1.0,
            point_m: side_hit_m,
            normal: [1.0, 0.0, 0.0],
            hit_voxel: block_coord,
            place_voxel: [block_coord[0] + 1, block_coord[1], block_coord[2]],
            is_block: true,
        };
        let from_hit = pick_voxel_from_hit(&world, hit).expect("hint hit_voxel");
        assert_eq!(from_hit.break_coord, block_coord);
        assert!(from_hit.is_block);
    }

    #[test]
    fn break_voxel_respects_diggable_readonly_and_returns_mined_receipt() {
        let reg = ContentRegistry::builtin_core();
        let rock_id = reg.natural_id_by_name("core:rock").unwrap();
        let rock_slot = usize::from(reg.natural(rock_id).unwrap().slot);
        let brick_id = reg.block_id_by_name("core:brick").unwrap();
        let brick_slot = usize::from(reg.block(brick_id).unwrap().slot);

        let mut world = MemoryWorld::default();
        let nat_pos = [5, 10, 5];
        let blk_pos = [6, 10, 5];
        world.set_voxel(
            nat_pos,
            VoxelSample {
                natural: NaturalSample::saturated(rock_id),
                ..VoxelSample::AIR
            },
        );
        world.set_voxel(
            blk_pos,
            VoxelSample {
                block: brick_id,
                ..VoxelSample::AIR
            },
        );

        // 只读态零修改。
        world.set_readonly(true);
        assert!(break_voxel(&mut world, blk_pos, reg).1.is_none());
        assert_eq!(world.sample_voxel(blk_pos).unwrap().block, brick_id);
        world.set_readonly(false);

        // diggable = false 门控拒绝破坏。
        let locked_reg = ContentRegistry::from_toml_strs(
            include_str!("../../../packs/core/pack.toml"),
            &include_str!("../../../packs/core/materials.toml")
                .replace("diggable = true", "diggable = false"),
        )
        .unwrap();
        assert_eq!(
            break_voxel(&mut world, nat_pos, &locked_reg)
                .0
                .modified_voxels,
            0
        );
        assert_eq!(
            break_voxel(&mut world, blk_pos, &locked_reg)
                .0
                .modified_voxels,
            0
        );

        // 正常破坏自然与硬方块分别返回准确凭证并还原空气。
        let (nat_out, nat_mined) = break_natural_voxel(&mut world, nat_pos, reg);
        assert_eq!(nat_out.modified_voxels, 1);
        assert_eq!(
            nat_mined,
            Some(MinedVoxel {
                coord: nat_pos,
                material_index: rock_slot,
                form: MaterialForm::Natural,
                block_id: None,
                natural_id: Some(rock_id),
            })
        );
        assert!(!world.sample_voxel(nat_pos).unwrap().natural.is_inside());

        let (blk_out, blk_mined) = break_voxel(&mut world, blk_pos, reg);
        assert_eq!(blk_out.modified_voxels, 1);
        assert_eq!(
            blk_mined,
            Some(MinedVoxel {
                coord: blk_pos,
                material_index: brick_slot,
                form: MaterialForm::Block,
                block_id: Some(brick_id),
                natural_id: None,
            })
        );
        assert_eq!(world.sample_voxel(blk_pos).unwrap().block, BLOCK_AIR);
    }
}
