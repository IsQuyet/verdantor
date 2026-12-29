//! 表面驱动惰性体积生成（Surface-Driven Lazy Volumetric Generation）统一连续标量场状态模型。
//!
//! 仅服务于纯视觉管线，100% 独立于权威 `VoxelWorld` 与物理碰撞：
//! - `FullVolume`：位于与 L0 对齐的 `ActiveBox` 内核 `[anchor - 3, anchor + 3]`，全量使用权威 `f_final`；
//! - `ActiveShell`：位于 `ActiveBox` 最外圈壳层或跨界粗节点，使用统一连续 `LazyVolumeEval` 在壳层内 `d_in ∈ [2, 6]` 平滑收口；
//! - `SurfaceBand`：`ActiveBox` 外节点（含远端脏编辑/邻域脏块），程序化基线按默认细节带（当前为 `0.0` 即纯宏观地形）求值，脏块从 `VDB` / 冷块源叠加；
//! - `Unevaluated`：`ActiveBox` 外、无脏编辑（`L0` 查 3×3×3 邻域）且宏观含表面带余量为 `AlwaysSolid` 节点，零生成、零供给引用、零构网。

use bevy::platform::collections::HashSet;

use voxel::{CHUNK_EDGE, CHUNK_SIZE_METERS, ChunkCoord, LodCoord, RegionClass};
use world::VoxelWorld;
use worldgen::{FIELD_EDGE, LazyVolumeEval};

use super::{VisualStreamer, delivery_key::DeliveryKey};
use crate::mesh_cache::{CachedMesh, L0GeometryStamp};

/// 当前默认近身全量活动盒半边长（L0 区块数）：`[anchor - 4, anchor + 4]` 共 `9×9×9` 块（`144m³`）。
/// 属于可演进调优默认值，后续可与模拟侧近身活跃区块半径对齐。
pub(super) const ACTIVE_BOX_HALF_EXTENT_CHUNKS: i64 = 4;

/// 当前默认活动盒外宏观表面带细节深度（体素）：`0.0`（盒外仅渲染宏观包络 `f_macro`，零远场细洞穴开销）。
/// 属于可演进调优默认值，待多尺度 3D 史诗地形落地后按特征尺度自然分层。
pub(super) const VISUAL_SURFACE_DETAIL_BAND_VOXELS: f32 = 0.0;

/// 垂直根网格围绕相机保留的最小覆盖余量（米），确保深潜任意深度时覆盖活动盒及邻域。
pub(super) const CAMERA_ROOT_VERT_MARGIN_M: f32 =
    (ACTIVE_BOX_HALF_EXTENT_CHUNKS + 1) as f32 * CHUNK_SIZE_METERS;

/// 将 3×3×3 邻域槽位（`slot != 13`）映射为 26-bit 掩码位索引（`0..26`）。
#[inline]
pub(super) const fn l0_nb_slot_bit(slot: usize) -> u32 {
    if slot < 13 {
        slot as u32
    } else {
        (slot - 1) as u32
    }
}

/// 与 L0 区块对齐的玩家 3D 活动盒（`9×9×9` 块）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ActiveBox {
    pub(super) anchor: ChunkCoord,
}

impl ActiveBox {
    #[inline]
    pub(super) const fn from_anchor(anchor: ChunkCoord) -> Self {
        Self { anchor }
    }

    #[inline]
    pub(super) fn min_chunk_i128(self) -> [i128; 3] {
        let r = i128::from(ACTIVE_BOX_HALF_EXTENT_CHUNKS);
        [
            i128::from(self.anchor.x) - r,
            i128::from(self.anchor.y) - r,
            i128::from(self.anchor.z) - r,
        ]
    }

    #[inline]
    pub(super) fn max_excl_chunk_i128(self) -> [i128; 3] {
        let r_plus_1 = i128::from(ACTIVE_BOX_HALF_EXTENT_CHUNKS) + 1;
        [
            i128::from(self.anchor.x) + r_plus_1,
            i128::from(self.anchor.y) + r_plus_1,
            i128::from(self.anchor.z) + r_plus_1,
        ]
    }

    #[inline]
    pub(super) fn voxel_bounds(self) -> ([i128; 3], [i128; 3]) {
        let edge = i128::from(CHUNK_EDGE);
        let min_c = self.min_chunk_i128();
        let max_c = self.max_excl_chunk_i128();
        (
            [min_c[0] * edge, min_c[1] * edge, min_c[2] * edge],
            [max_c[0] * edge, max_c[1] * edge, max_c[2] * edge],
        )
    }

    #[inline]
    pub(super) fn contains_l0_chunk(self, coord: ChunkCoord) -> bool {
        let r = i128::from(ACTIVE_BOX_HALF_EXTENT_CHUNKS);
        (i128::from(coord.x) - i128::from(self.anchor.x)).abs() <= r
            && (i128::from(coord.y) - i128::from(self.anchor.y)).abs() <= r
            && (i128::from(coord.z) - i128::from(self.anchor.z)).abs() <= r
    }

    #[inline]
    pub(super) fn intersects_lod(self, node: LodCoord) -> bool {
        let min_c = self.min_chunk_i128();
        let max_c = self.max_excl_chunk_i128();
        let scale = 1_i128 << node.level;
        let coords = [
            i128::from(node.coord.x),
            i128::from(node.coord.y),
            i128::from(node.coord.z),
        ];
        for a in 0..3 {
            let n0 = coords[a] * scale;
            let n1 = n0 + scale;
            if n1 <= min_c[a] || n0 >= max_c[a] {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(super) fn contains_with_halo_inside_bubble(self, node: LodCoord) -> bool {
        let Some(origin) = node.origin_voxel() else {
            return false;
        };
        let step = i128::from(node.step());
        let halo_neg = 2 * step;
        let max_off = (i128::from(FIELD_EDGE as i64) - 1) * step - halo_neg;
        let (box_min, box_max_excl) = self.voxel_bounds();
        for a in 0..3 {
            let o = i128::from(origin[a]);
            let lo = o - halo_neg;
            let hi = o + max_off;
            if lo < box_min[a] + 6 || hi > box_max_excl[a] - 7 {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(super) fn rel_min_chunk_for(self, node: LodCoord) -> [i16; 3] {
        let min_c = self.min_chunk_i128();
        let scale = 1_i128 << node.level;
        let n0 = [
            i128::from(node.coord.x) * scale,
            i128::from(node.coord.y) * scale,
            i128::from(node.coord.z) * scale,
        ];
        [
            (min_c[0] - n0[0]).clamp(i128::from(i16::MIN), i128::from(i16::MAX)) as i16,
            (min_c[1] - n0[1]).clamp(i128::from(i16::MIN), i128::from(i16::MAX)) as i16,
            (min_c[2] - n0[2]).clamp(i128::from(i16::MIN), i128::from(i16::MAX)) as i16,
        ]
    }
}

/// 单个视觉节点（L0 或粗尺度 `L1..=L4`）的自包含惰性体积求值印记。
///
/// 完全仅取决于节点自身与 `ActiveBox`（以及节点自身/L0 邻域脏编辑），不依赖任何邻块 LOD 层级或邻块模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum NodeVolumeTag {
    Unevaluated,
    SurfaceBand,
    FullVolume,
    ActiveShell { rel_min_chunk: [i16; 3] },
}

impl NodeVolumeTag {
    #[inline]
    pub(crate) const fn is_unevaluated(self) -> bool {
        matches!(self, Self::Unevaluated)
    }

    /// 构造确定性 `LazyVolumeEval` 选项；`FullVolume`（全量）与 `Unevaluated` 返回 `None`。
    #[inline]
    pub(crate) fn lazy_eval(self, node: LodCoord) -> Option<LazyVolumeEval> {
        match self {
            Self::Unevaluated | Self::FullVolume => None,
            Self::SurfaceBand => Some(LazyVolumeEval {
                surface_band_voxels: VISUAL_SURFACE_DETAIL_BAND_VOXELS,
                active_box_voxels: None,
            }),
            Self::ActiveShell { rel_min_chunk } => {
                let origin = node.origin_voxel()?;
                let edge = i128::from(CHUNK_EDGE);
                let span_chunks = 2 * i128::from(ACTIVE_BOX_HALF_EXTENT_CHUNKS) + 1;
                let min_v = [
                    i128::from(origin[0]) + i128::from(rel_min_chunk[0]) * edge,
                    i128::from(origin[1]) + i128::from(rel_min_chunk[1]) * edge,
                    i128::from(origin[2]) + i128::from(rel_min_chunk[2]) * edge,
                ];
                let span_v = span_chunks * edge;
                let max_excl_v = [min_v[0] + span_v, min_v[1] + span_v, min_v[2] + span_v];
                Some(LazyVolumeEval {
                    surface_band_voxels: VISUAL_SURFACE_DETAIL_BAND_VOXELS,
                    active_box_voxels: Some((min_v, max_excl_v)),
                })
            }
        }
    }
}

/// 查询 `L0` 区块及其 3×3×3 构网邻域内是否存在活跃或持久化脏编辑。
#[inline]
pub(super) fn has_dirty_in_l0_neighborhood(world: &VoxelWorld, coord: ChunkCoord) -> bool {
    let overlay = world.lod_overlay();
    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                if let Some(nb) = coord.offset(dx, dy, dz)
                    && overlay.has_dirty_in_node(LodCoord::l0(nb))
                {
                    return true;
                }
            }
        }
    }
    false
}

impl VisualStreamer {
    #[inline]
    pub(super) fn node_volume_tag(&self, world: &VoxelWorld, node: LodCoord) -> NodeVolumeTag {
        if let Some(ab) = self.scheduling.active_box()
            && ab.intersects_lod(node)
        {
            if ab.contains_with_halo_inside_bubble(node) {
                return NodeVolumeTag::FullVolume;
            }
            return NodeVolumeTag::ActiveShell {
                rel_min_chunk: ab.rel_min_chunk_for(node),
            };
        }
        let has_dirty = if node.level == 0 {
            has_dirty_in_l0_neighborhood(world, node.coord)
        } else {
            world.lod_overlay().has_dirty_in_node(node)
        };
        if !has_dirty
            && self
                .classify_macro_lod_node_with_band_cached(node, VISUAL_SURFACE_DETAIL_BAND_VOXELS)
                == RegionClass::AlwaysSolid
        {
            NodeVolumeTag::Unevaluated
        } else {
            NodeVolumeTag::SurfaceBand
        }
    }

    #[inline]
    pub(super) fn effective_l0_gen_tag(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> Option<NodeVolumeTag> {
        let tag = self.node_volume_tag(world, LodCoord::l0(coord));
        (!tag.is_unevaluated()).then_some(tag)
    }

    #[inline]
    pub(super) fn is_l0_neighbor_unevaluated(&self, world: &VoxelWorld, nb: ChunkCoord) -> bool {
        self.node_volume_tag(world, LodCoord::l0(nb))
            .is_unevaluated()
    }

    pub(super) fn l0_neighbor_masks(&self, world: &VoxelWorld, coord: ChunkCoord) -> (u32, u32) {
        let mut uneval_mask = 0_u32;
        let mut active_mask = 0_u32;
        for slot in 0..27_usize {
            if slot == 13 {
                continue;
            }
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let bit = 1_u32 << l0_nb_slot_bit(slot);
            if let Some(nb) = coord.offset(dx, dy, dz) {
                if self.is_l0_neighbor_unevaluated(world, nb) {
                    uneval_mask |= bit;
                } else {
                    active_mask |= bit;
                }
            }
        }
        (uneval_mask, active_mask)
    }

    /// 当 `ActiveBox` 初始化或跨 L0 区块边界移动时，精确增量对账 `prev_box ∪ next_box` 覆盖的所有节点，
    /// 彻底消除 `16m` 扫描盲区与同块内移动的无效全邻域遍历开销。
    pub(super) fn reconcile_active_box_transition(
        &mut self,
        world: &VoxelWorld,
        prev_box: Option<ActiveBox>,
        next_box: ActiveBox,
        added_set: &HashSet<LodCoord>,
        focus_chunk: ChunkCoord,
    ) {
        let mut mode_flipped_l0 = Vec::new();
        let r = ACTIVE_BOX_HALF_EXTENT_CHUNKS;

        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    let Some(coord) = next_box.anchor.offset(dx, dy, dz) else {
                        continue;
                    };
                    self.reconcile_l0_volume_node(world, coord, added_set, &mut mode_flipped_l0);
                }
            }
        }
        if let Some(prev) = prev_box
            && prev != next_box
        {
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        let Some(coord) = prev.anchor.offset(dx, dy, dz) else {
                            continue;
                        };
                        if next_box.contains_l0_chunk(coord) {
                            continue;
                        }
                        self.reconcile_l0_volume_node(
                            world,
                            coord,
                            added_set,
                            &mut mode_flipped_l0,
                        );
                    }
                }
            }
        }

        if !mode_flipped_l0.is_empty() {
            self.refresh_mode_flipped_l0_neighbors(world, &mode_flipped_l0);
        }

        let max_lod = self.config.max_lod;
        for level in 1..=max_lod {
            let shift = u32::from(level);
            let boxes = [
                (next_box, false),
                (
                    prev_box.unwrap_or(next_box),
                    prev_box.is_some_and(|p| p != next_box),
                ),
            ];
            for (idx, (ab, check_skip)) in boxes.into_iter().enumerate() {
                if idx == 1 && !check_skip {
                    continue;
                }
                let min_c = ab.min_chunk_i128();
                let max_c = ab.max_excl_chunk_i128();
                let lo_x = min_c[0] >> shift;
                let hi_x = (max_c[0] - 1) >> shift;
                let lo_y = min_c[1] >> shift;
                let hi_y = (max_c[1] - 1) >> shift;
                let lo_z = min_c[2] >> shift;
                let hi_z = (max_c[2] - 1) >> shift;
                for cz in lo_z..=hi_z {
                    for cy in lo_y..=hi_y {
                        for cx in lo_x..=hi_x {
                            let (Ok(ix), Ok(iy), Ok(iz)) =
                                (i64::try_from(cx), i64::try_from(cy), i64::try_from(cz))
                            else {
                                continue;
                            };
                            let lod = LodCoord::new(level, ChunkCoord::new(ix, iy, iz));
                            if (idx == 1 && next_box.intersects_lod(lod))
                                || added_set.contains(&lod)
                                || !self.is_desired(lod)
                            {
                                continue;
                            }
                            self.reconcile_coarse_volume_node(world, lod, focus_chunk);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn refresh_mode_flipped_l0_neighbors(
        &mut self,
        world: &VoxelWorld,
        mode_flipped_l0: &[ChunkCoord],
    ) {
        for &flipped in mode_flipped_l0 {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        let Some(nb) = flipped.offset(dx, dy, dz) else {
                            continue;
                        };
                        let nb_lod = LodCoord::l0(nb);
                        if !self.scheduling.lod_tree().contains_l0(nb)
                            || self.node_volume_tag(world, nb_lod).is_unevaluated()
                            || self.scheduling.has_in_flight_mesh(nb)
                        {
                            continue;
                        }
                        let target = self.desired_delivery_key(world, nb_lod);
                        if self.is_delivered_or_staged_matching(nb_lod, target) {
                            self.cancel_l0_mesh(nb);
                        } else {
                            let _ = self.schedule_l0_mesh_deferred(world, nb);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn reconcile_l0_volume_node(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        added_set: &HashSet<LodCoord>,
        mode_flipped_l0: &mut Vec<ChunkCoord>,
    ) {
        let desired_gen_tag = self.effective_l0_gen_tag(world, coord);
        if desired_gen_tag.is_none() {
            let had_visual = self.residency.has_chunk(coord);
            let had_supply = self.residency.get_supply_chunk(coord).is_some();
            let had_supply_ref = self.residency.has_supply_ref(coord);
            self.cancel_l0_mesh(coord);
            self.scheduling.remove_in_flight_mesh(coord);
            let _ = self.remove_chunk(world, coord);
            self.residency.remove_supply_chunk(coord);
            self.scheduling.remove_in_flight_gen(coord);
            self.scheduling.remove_pending_gen_fast(coord);
            if had_visual || had_supply || had_supply_ref {
                mode_flipped_l0.push(coord);
            }
        } else if let Some(existing_origin) = self.residency.chunk_gen_origin(coord)
            && !existing_origin.matches_desired(desired_gen_tag)
        {
            let had_visual = self.residency.has_chunk(coord);
            let had_supply = self.residency.get_supply_chunk(coord).is_some();
            let _ = self.remove_chunk(world, coord);
            self.residency.remove_supply_chunk(coord);
            self.scheduling.remove_in_flight_gen(coord);
            self.scheduling.remove_pending_gen_fast(coord);
            if had_visual
                || had_supply
                || self.scheduling.lod_tree().contains_l0(coord)
                || self.scheduling.hysteresis_contains(coord)
                || self.residency.has_supply_ref(coord)
            {
                self.enqueue_gen(coord);
            }
            if existing_origin.is_procedural() {
                mode_flipped_l0.push(coord);
            }
        } else if let Some(in_flight_tag) = self.scheduling.in_flight_gen_tag(coord)
            && Some(in_flight_tag) != desired_gen_tag
        {
            self.scheduling.remove_in_flight_gen(coord);
            self.scheduling.remove_pending_gen_fast(coord);
            if self.scheduling.lod_tree().contains_l0(coord)
                || self.scheduling.hysteresis_contains(coord)
                || self.residency.has_supply_ref(coord)
            {
                self.enqueue_gen(coord);
            }
        }

        let lod = LodCoord::l0(coord);
        if added_set.contains(&lod) || !self.scheduling.lod_tree().contains_l0(coord) {
            return;
        }
        let target = self.desired_delivery_key(world, lod);
        if self.is_delivered_or_staged_matching(lod, target) {
            self.cancel_l0_mesh(coord);
            self.scheduling.remove_in_flight_mesh(coord);
            return;
        }
        if self.is_in_flight_key_current(world, lod) {
            return;
        }
        let DeliveryKey::L0Full {
            input_rev,
            volume_tag,
        } = target
        else {
            unreachable!("L0 节点的 DeliveryKey 必为 L0Full");
        };
        if volume_tag.is_unevaluated() {
            self.cancel_l0_mesh(coord);
            self.scheduling.remove_in_flight_mesh(coord);
            self.delivery.remove_staged(lod);
            self.stage_node(world, lod, target, None);
            return;
        }

        self.scheduling.remove_in_flight_mesh(coord);
        self.delivery.remove_staged(lod);
        if !self.residency.has_chunk(coord) {
            self.enqueue_gen(coord);
        }
        if let CachedMesh::Hit(mesh) = self
            .scheduling
            .cache_get_l0(coord, L0GeometryStamp::new(input_rev, volume_tag))
        {
            self.cancel_l0_mesh(coord);
            self.stage_node(world, lod, target, mesh);
        } else {
            let _ = self.schedule_l0_mesh_deferred(world, coord);
        }
    }

    pub(super) fn reconcile_coarse_volume_node(
        &mut self,
        world: &VoxelWorld,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
    ) {
        let target = self.desired_delivery_key(world, lod);
        if self.is_delivered_or_staged_matching(lod, target) {
            let _ = self.scheduling.remove_pending_lod(lod);
            self.scheduling.remove_in_flight_lod(lod);
            return;
        }
        if self.is_in_flight_key_current(world, lod) {
            let _ = self.scheduling.remove_pending_lod(lod);
            return;
        }
        let DeliveryKey::Coarse { volume_tag, .. } = target else {
            unreachable!("粗节点 DeliveryKey 必为 Coarse");
        };
        self.delivery.remove_staged(lod);
        self.scheduling.remove_in_flight_lod(lod);
        if volume_tag.is_unevaluated() {
            let _ = self.scheduling.remove_pending_lod(lod);
            self.stage_node(world, lod, target, None);
        } else {
            self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
        }
    }
}
