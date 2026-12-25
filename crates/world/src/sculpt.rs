use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use voxel::{ChunkCoord, ChunkData, LocalPos, NaturalSample, VoxelSample};

use crate::{
    content::ContentRegistry,
    edit::{BLOCK_AIR, CARDINAL_OFFSETS, EditOutcome, natural_dirty_chunks},
    streamer::WorldStreamer,
};

/// SDF 塑形工具允许的最大离散体素半径（`1..=2`）。
pub const MAX_SCULPT_RADIUS: u8 = 2;
/// SDF 塑形强度档位上限（`0 = Low`, `1 = Med`, `2 = High`）。
pub const MAX_SCULPT_STRENGTH_LEVEL: u8 = 2;
/// 塑形强度三档映射系数（Low / Med / High）。
pub const SCULPT_STRENGTH_VALUES: [f32; 3] = [0.35, 0.60, 0.85];

const DEFAULT_SCULPT_RADIUS: u8 = 1;
const DEFAULT_SCULPT_STRENGTH: u8 = 1;

/// 独立 SDF 几何塑形模式（纯保号密度演化，零离散体素增减）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SculptMode {
    #[default]
    Smooth,
    Sharpen,
}

/// 绑定到 Dock 条目的塑形工具参数预设（向后兼容旧版玩家档案默认反序列化）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SculptContext {
    #[serde(default)]
    pub mode: SculptMode,
    #[serde(default = "default_sculpt_radius")]
    pub radius: u8,
    #[serde(default = "default_sculpt_strength")]
    pub strength: u8,
}

pub(crate) const fn default_sculpt_radius() -> u8 {
    DEFAULT_SCULPT_RADIUS
}

pub(crate) const fn default_sculpt_strength() -> u8 {
    DEFAULT_SCULPT_STRENGTH
}

impl Default for SculptContext {
    fn default() -> Self {
        Self {
            mode: SculptMode::Smooth,
            radius: DEFAULT_SCULPT_RADIUS,
            strength: DEFAULT_SCULPT_STRENGTH,
        }
    }
}

impl SculptContext {
    /// 构造并规范化塑形参数（`radius` 钳制 `1..=2`，`strength` 钳制 `0..=2`）。
    #[inline]
    #[must_use]
    pub const fn new(mode: SculptMode, radius: u8, strength: u8) -> Self {
        Self {
            mode,
            radius: clamp_sculpt_radius(radius, MAX_SCULPT_RADIUS),
            strength: if strength > MAX_SCULPT_STRENGTH_LEVEL {
                MAX_SCULPT_STRENGTH_LEVEL
            } else {
                strength
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn normalized(self, max_radius: u8) -> Self {
        Self {
            mode: self.mode,
            radius: clamp_sculpt_radius(self.radius, max_radius),
            strength: self.strength_level(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn effective_radius(self, max_radius: u8) -> u8 {
        clamp_sculpt_radius(self.radius, max_radius)
    }

    #[inline]
    #[must_use]
    pub const fn strength_level(self) -> u8 {
        if self.strength > MAX_SCULPT_STRENGTH_LEVEL {
            MAX_SCULPT_STRENGTH_LEVEL
        } else {
            self.strength
        }
    }

    #[inline]
    #[must_use]
    pub const fn strength_f32(self) -> f32 {
        SCULPT_STRENGTH_VALUES[self.strength_level() as usize]
    }

    #[inline]
    #[must_use]
    pub const fn strength_label(self) -> &'static str {
        match self.strength_level() {
            0 => "Low",
            1 => "Med",
            _ => "High",
        }
    }

    #[must_use]
    pub fn default_for_item(item_id: &str, content: &ContentRegistry) -> Self {
        let cap = content
            .item_by_id(item_id)
            .and_then(|def| def.shape)
            .map_or(MAX_SCULPT_RADIUS, |s| s.max_radius);
        Self::default().normalized(cap)
    }
}

#[inline]
const fn clamp_sculpt_radius(radius: u8, max_radius: u8) -> u8 {
    let cap = if max_radius == 0 {
        1
    } else if max_radius > MAX_SCULPT_RADIUS {
        MAX_SCULPT_RADIUS
    } else {
        max_radius
    };
    if radius < 1 {
        1
    } else if radius > cap {
        cap
    } else {
        radius
    }
}

/// 单次零套利 SDF 塑形提交结果。
#[derive(Debug, Clone, Default)]
pub struct SculptOutcome {
    pub modified_voxels: usize,
    pub edit_outcome: EditOutcome,
}

/// 经唯一权威体素只读路径计算 SDF 几何塑形的候选自然体素变更（与视觉 `L0` 驻留表解耦）。
#[must_use]
pub fn preview_sdf_sculpt(
    streamer: &WorldStreamer,
    center: [i64; 3],
    mode: SculptMode,
    radius: u8,
    strength: f32,
) -> Vec<([i64; 3], NaturalSample)> {
    if radius == 0 || !strength.is_finite() || strength <= 0.0 {
        return Vec::new();
    }
    let r = i64::from(radius.min(MAX_SCULPT_RADIUS));
    let strength = strength.clamp(0.0, 1.0);
    let r2 = r * r;

    let mut cold_cache = None;
    let mut edits: Vec<([i64; 3], NaturalSample)> = Vec::with_capacity(33);
    for dz in -r..=r {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy + dz * dz > r2 {
                    continue;
                }
                let Some(coord) = crate::edit::checked_add_voxel(center, [dx, dy, dz]) else {
                    continue;
                };
                let Some(old) = streamer.sample_voxel_with_cache(coord, &mut cold_cache) else {
                    continue;
                };
                if old.block != BLOCK_AIR {
                    continue;
                }
                let Some(new_nat) = compute_sculpted_sample(
                    |c| streamer.sample_voxel_with_cache(c, &mut cold_cache),
                    coord,
                    old.natural,
                    mode,
                    strength,
                ) else {
                    continue;
                };
                if new_nat != old.natural {
                    edits.push((coord, new_nat));
                }
            }
        }
    }
    edits
}

/// 执行独立零套利 SDF 几何塑形：严格保持所有格点 `is_inside()`、`NaturalId` 与 `BlockId` 100% 不变，
/// 直接写入权威 `VdbVolume`（不再受当前视觉 L0 渲染切分约束）。
pub fn execute_sdf_sculpt(
    streamer: &mut WorldStreamer,
    center: [i64; 3],
    mode: SculptMode,
    radius: u8,
    strength: f32,
) -> SculptOutcome {
    if streamer.is_storage_poisoned() {
        return SculptOutcome::default();
    }
    let edits = preview_sdf_sculpt(streamer, center, mode, radius, strength);
    if edits.is_empty() {
        return SculptOutcome::default();
    }

    let Some(prepared) = apply_natural_density_edits(streamer, &edits) else {
        return SculptOutcome::default();
    };
    let edited_points: Vec<[i64; 3]> = edits.iter().map(|&(coord, _)| coord).collect();
    let Ok(edit_outcome) = streamer.commit_chunk_batch(
        prepared.modified_chunks,
        prepared.dirty_set,
        prepared.modified_voxels,
        crate::streamer::EditedVoxels::Points(&edited_points),
    ) else {
        return SculptOutcome::default();
    };
    SculptOutcome {
        modified_voxels: edit_outcome.modified_voxels,
        edit_outcome,
    }
}

fn compute_sculpted_sample(
    mut sample: impl FnMut([i64; 3]) -> Option<VoxelSample>,
    coord: [i64; 3],
    old: NaturalSample,
    mode: SculptMode,
    strength: f32,
) -> Option<NaturalSample> {
    let old_f = f32::from(old.density());
    let target_f = match mode {
        SculptMode::Smooth => {
            let mut sum = 0_u32;
            let mut count = 0_u32;
            for delta in CARDINAL_OFFSETS {
                if let Some(nb) = crate::edit::checked_add_voxel(coord, delta)
                    && let Some(ns) = sample(nb)
                    && ns.block == BLOCK_AIR
                {
                    sum += u32::from(ns.natural.density());
                    count += 1;
                }
            }
            if count == 0 {
                return None;
            }
            let avg = sum as f32 / count as f32;
            old_f + (avg - old_f) * strength
        }
        SculptMode::Sharpen => {
            let surf = f32::from(NaturalSample::SURFACE);
            surf + (old_f - surf) * (1.0 + strength)
        }
    };

    let rounded = target_f.round();
    let clamped_d = if old.is_inside() {
        (rounded as i32).clamp(0, i32::from(NaturalSample::SURFACE - 1)) as u8
    } else {
        (rounded as i32).clamp(i32::from(NaturalSample::SURFACE), i32::from(u8::MAX)) as u8
    };
    Some(
        NaturalSample::new(old.material(), clamped_d)
            .expect("保号钳制必须严格维持 (material == 0) == (density >= SURFACE)"),
    )
}

struct PreparedDensityEdits {
    modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    dirty_set: HashSet<ChunkCoord>,
    modified_voxels: usize,
}

fn apply_natural_density_edits(
    streamer: &mut WorldStreamer,
    edits: &[([i64; 3], NaturalSample)],
) -> Option<PreparedDensityEdits> {
    let mut grouped: HashMap<ChunkCoord, Vec<(LocalPos, NaturalSample)>> = HashMap::new();
    for &(coord, sample) in edits {
        let cc = ChunkCoord::from_world_voxel(coord[0], coord[1], coord[2]);
        let lp = LocalPos::from_world_voxel(coord[0], coord[1], coord[2]);
        grouped.entry(cc).or_default().push((lp, sample));
    }

    let mut coords: Vec<ChunkCoord> = grouped.keys().copied().collect();
    coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));

    let mut modified_chunks = Vec::with_capacity(coords.len());
    let mut dirty_set = HashSet::new();
    let mut modified_voxels = 0_usize;
    let mut brick_edits = Vec::new();

    for cc in coords {
        let chunk = streamer.resolve_chunk_for_edit(cc)?;
        let mut locals = grouped.remove(&cc).unwrap_or_default();
        locals.sort_unstable_by_key(|(lp, _)| lp.index().linear());

        let mut editor = chunk.edit();
        let mut chunk_modified = 0_usize;
        let mut i = 0;

        while i < locals.len() {
            let (brick, _) = locals[i].0.index().split();
            brick_edits.clear();
            while i < locals.len() && locals[i].0.index().split().0 == brick {
                let (lp, sample) = locals[i];
                let idx = lp.index();
                let old = chunk.get(idx);
                if old.block == BLOCK_AIR && old.natural != sample {
                    debug_assert_eq!(old.natural.is_inside(), sample.is_inside());
                    debug_assert_eq!(old.natural.material(), sample.material());
                    brick_edits.push((idx.split().1, sample));
                    dirty_set.extend(natural_dirty_chunks(cc, lp));
                    chunk_modified += 1;
                }
                i += 1;
            }
            if !brick_edits.is_empty() {
                editor.edit_natural_brick(brick, &brick_edits);
            }
        }

        if chunk_modified > 0 {
            modified_chunks.push((cc, Arc::new(editor.finish_compacted())));
            modified_voxels += chunk_modified;
        }
    }

    Some(PreparedDensityEdits {
        modified_chunks,
        dirty_set,
        modified_voxels,
    })
}

#[cfg(test)]
mod tests {
    use voxel::{BlockId, ChunkIndex, NaturalId};

    use super::*;
    use crate::edit::sample_at;
    use crate::{
        MaterialForm, PlacementContext, PlacementRequest, PlacementShape, PlayMode,
        SpatialInventory, StreamerConfig, TerrainConfig, TerrainGenerator, VOXEL_SIZE_METERS,
        execute_placement_transaction,
    };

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

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct VoxelInvariantSnapshot {
        inside: bool,
        natural_id: NaturalId,
        block_id: BlockId,
        density: u8,
    }

    fn capture_world_invariants(
        streamer: &WorldStreamer,
        coords: &[ChunkCoord],
    ) -> (Vec<(ChunkCoord, ChunkIndex, VoxelInvariantSnapshot)>, usize) {
        let mut out = Vec::new();
        let mut solid_count = 0_usize;
        for &cc in coords {
            let chunk = streamer.chunk(cc).expect("chunk must stay loaded");
            for idx in ChunkIndex::all() {
                let s = chunk.get(idx);
                if s.natural.is_inside() {
                    solid_count += 1;
                }
                out.push((
                    cc,
                    idx,
                    VoxelInvariantSnapshot {
                        inside: s.natural.is_inside(),
                        natural_id: s.natural.material(),
                        block_id: s.block,
                        density: s.natural.density(),
                    },
                ));
            }
        }
        (out, solid_count)
    }

    #[test]
    fn sdf_sculpt_20_passes_smooth_and_sharpen_preserves_sign_ids_and_updates_meshes() {
        let reg = ContentRegistry::builtin_core();
        let mut streamer = setup_l0_streamer();
        let grass_id = reg.natural_id_by_name("core:grass").unwrap();
        let brick_id = reg.block_id_by_name("core:brick").unwrap();

        let (picked, hit_normal) = (4..28)
            .filter_map(|ix| {
                let rx = (ix as f32 + 0.5) * VOXEL_SIZE_METERS;
                let hit = streamer
                    .collider()
                    .raycast([rx, 24.0, 12.25], [0.0, -1.0, 0.0], 32.0)?;
                let p = streamer.pick_voxel_from_hit(hit)?;
                let s = sample_at(streamer.chunks(), p.break_coord)?;
                (s.natural.material() == grass_id).then_some((p, hit.normal))
            })
            .next()
            .expect("地形中必须存在草坡命中点");

        // 先放一处饱和岩土凸起与 1 格相邻硬方块，验证 Smooth/Sharpen 既有丰富梯度变化又绝对跳过硬方块。
        let mut inv = SpatialInventory::default();
        assert_eq!(inv.add_item("core:rock", 32, reg), 0);
        let mound_req = PlacementRequest {
            item_id: "core:rock".to_owned(),
            anchor: picked.place_coord,
            place_normal: hit_normal,
            context: PlacementContext::new(MaterialForm::Natural, PlacementShape::Sphere, 1, 0),
        };
        let _ = execute_placement_transaction(
            &mut inv,
            PlayMode::Survival,
            &mut streamer,
            None,
            reg,
            &mound_req,
            None,
        );
        let block_guard = [
            picked.place_coord[0] + 1,
            picked.place_coord[1],
            picked.place_coord[2],
        ];
        assert_eq!(
            streamer.edit_block(block_guard, brick_id).modified_voxels,
            1
        );

        let mut loaded_coords: Vec<ChunkCoord> = streamer.chunks().keys().copied().collect();
        loaded_coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));
        let (baseline, baseline_solid_count) = capture_world_invariants(&streamer, &loaded_coords);
        let sculpt_center = picked.place_coord;

        // 连续执行 10 次 Smooth + 10 次 Sharpen（共 20 次塑形）。
        let mut smooth_density_changes = 0_usize;
        let mut sharpen_density_changes = 0_usize;
        for step in 0..20 {
            let mode = if step < 10 {
                SculptMode::Smooth
            } else {
                SculptMode::Sharpen
            };
            let out = execute_sdf_sculpt(&mut streamer, sculpt_center, mode, 2, 0.60);
            if step == 0 || step == 10 {
                assert!(
                    out.modified_voxels > 0,
                    "initial step {step} ({mode:?}) should refine surface densities"
                );
            }
            if mode == SculptMode::Smooth {
                smooth_density_changes += out.modified_voxels;
            } else {
                sharpen_density_changes += out.modified_voxels;
            }
            if out.modified_voxels > 0 {
                let mut step_ev = Vec::new();
                streamer.poll(&mut step_ev);
                let step_geoms: Vec<_> = step_ev
                    .iter()
                    .flat_map(|e| match e {
                        crate::streamer::WorldEvent::MeshReady { coord, geometry } => {
                            vec![(*coord, geometry)]
                        }
                        crate::streamer::WorldEvent::MeshSwap(b) => {
                            b.install.iter().map(|(c, g)| (*c, g)).collect()
                        }
                        _ => Vec::new(),
                    })
                    .collect();
                assert!(
                    step_geoms.iter().any(|(_, geom)| !geom.is_empty()),
                    "step {step} must produce valid updated surface meshes via poll()"
                );
                for (_, geom) in step_geoms {
                    for v in &geom.vertices {
                        assert!(v.position.iter().all(|c| c.is_finite()));
                        assert!(v.normal.iter().all(|c| c.is_finite()));
                    }
                    for &idx in &geom.indices {
                        assert!((idx as usize) < geom.vertices.len());
                    }
                }
            }

            let (after_step, solid_after) = capture_world_invariants(&streamer, &loaded_coords);
            assert_eq!(solid_after, baseline_solid_count);
            for (b, a) in baseline.iter().zip(after_step.iter()) {
                assert_eq!(b.0, a.0);
                assert_eq!(b.1, a.1);
                assert_eq!(
                    b.2.inside, a.2.inside,
                    "sign changed at {:?} {:?} on step {step}",
                    a.0, a.1
                );
                assert_eq!(
                    b.2.natural_id, a.2.natural_id,
                    "NaturalId mutated on step {step}"
                );
                assert_eq!(b.2.block_id, a.2.block_id, "BlockId mutated on step {step}");
            }
        }

        assert!(smooth_density_changes > 0);
        assert!(sharpen_density_changes > 0);
        let (final_state, _) = capture_world_invariants(&streamer, &loaded_coords);
        let changed_densities = baseline
            .iter()
            .zip(final_state.iter())
            .filter(|(b, a)| b.2.density != a.2.density)
            .count();
        assert!(
            changed_densities > 0,
            "20 passes must refine near-surface SDF densities"
        );
        assert_eq!(
            sample_at(streamer.chunks(), block_guard).unwrap().block,
            brick_id
        );
    }

    #[test]
    fn sdf_sculpt_edge_cases_and_context_invariants() {
        let reg = ContentRegistry::builtin_core();
        let def_ctx = SculptContext::default_for_item("core:terrain_shaper", reg);
        assert_eq!(def_ctx.mode, SculptMode::Smooth);
        assert_eq!(def_ctx.effective_radius(2), 1);
        assert!((def_ctx.strength_f32() - 0.60).abs() < 1e-6);

        let clamped = SculptContext::new(SculptMode::Sharpen, 9, 9);
        assert_eq!(clamped.radius, MAX_SCULPT_RADIUS);
        assert_eq!(clamped.strength_level(), MAX_SCULPT_STRENGTH_LEVEL);
        assert!((clamped.strength_f32() - 0.85).abs() < 1e-6);
        assert_eq!(clamped.strength_label(), "High");

        let mut streamer = setup_l0_streamer();
        assert_eq!(
            execute_sdf_sculpt(&mut streamer, [8, 10, 8], SculptMode::Smooth, 0, 0.60)
                .modified_voxels,
            0
        );
        assert_eq!(
            execute_sdf_sculpt(&mut streamer, [8, 10, 8], SculptMode::Smooth, 2, 0.0)
                .modified_voxels,
            0
        );
        assert_eq!(
            execute_sdf_sculpt(&mut streamer, [8, 10, 8], SculptMode::Smooth, 2, f32::NAN)
                .modified_voxels,
            0
        );
        // 深空区域全 255 空气无渐变，塑形 0 修改。
        assert_eq!(
            execute_sdf_sculpt(&mut streamer, [8, 30, 8], SculptMode::Smooth, 2, 0.85)
                .modified_voxels,
            0
        );
    }
}
