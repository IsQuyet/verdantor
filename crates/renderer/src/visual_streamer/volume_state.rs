//! 表面驱动惰性体积生成（Surface-Driven Lazy Volumetric Generation）视觉三态状态模型。
//!
//! 仅服务于纯视觉管线，100% 独立于权威 `VoxelWorld` 与物理碰撞：
//! - `FullVolume`：距相机 3D 距离 `<= ACTIVE_VOLUME_RADIUS_M` 或含玩家脏编辑的节点，全量使用 `f_final`；
//! - `SurfaceBand`：活动球外、无脏编辑且宏观非全实心节点，仅在距宏观表面 `<= 12.0m` 内雕刻洞穴；
//! - `Unevaluated`：活动球外、无脏编辑且宏观 `AlwaysSolid` 节点，零生成、零构网，并为邻接块提供保守实心岩封口。

use bevy::platform::collections::HashSet;

use voxel::{CHUNK_SIZE_METERS, ChunkCoord, LodCoord, RegionClass};
use world::VoxelWorld;

use super::{VisualStreamer, delivery_key::DeliveryKey};
use crate::{
    lod_tree::TRANSITION_FACE_DIRS,
    mesh_cache::{CachedMesh, L0GeometryStamp},
};

/// 近身全量活动球半径（米）：球内不限宏观深度全量求值 `f_final`。
pub(super) const ACTIVE_VOLUME_RADIUS_M: f32 = 64.0;
const ACTIVE_VOLUME_RADIUS_SQ_M: f64 =
    (ACTIVE_VOLUME_RADIUS_M as f64) * (ACTIVE_VOLUME_RADIUS_M as f64);

/// 活动球外宏观表面带细节深度（体素）：`24.0` 格 = `12.0` 米。
pub(super) const VISUAL_SURFACE_DETAIL_BAND_VOXELS: f32 = 24.0;

/// 垂直根网格围绕相机保留的最小覆盖余量（米），确保深潜任意深度时覆盖 64m 活动球及邻域。
pub(super) const CAMERA_ROOT_VERT_MARGIN_M: f32 = ACTIVE_VOLUME_RADIUS_M + CHUNK_SIZE_METERS;

/// 活动球边界状态变化增量扫描半径（米）。
const ACTIVE_VOLUME_SCAN_RADIUS_M: f32 = ACTIVE_VOLUME_RADIUS_M + 32.0;

/// 26 邻域全活跃掩码（bits `0..26`）。
pub(super) const L0_ALL_ACTIVE_NB_MASK: u32 = (1_u32 << 26) - 1;
/// `L0` 未求值态标准 `volume_tag`。
pub(super) const L0_VOLUME_TAG_UNEVALUATED: u64 = 0;
/// 粗节点未求值态标准 `volume_tag`。
pub(super) const COARSE_VOLUME_TAG_UNEVALUATED: u8 = 0;
/// 粗节点无未求值邻面的全量态 `volume_tag`。
#[cfg(test)]
pub(super) const COARSE_VOLUME_TAG_FULL: u8 = (VisualVolumeMode::FullVolume as u8) << 6;

/// 单个视觉节点的惰性体积求值三态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(super) enum VisualVolumeMode {
    Unevaluated = 0,
    SurfaceBand = 1,
    FullVolume = 2,
}

/// 判断节点 3D 包围盒是否与相机为中心的 `ACTIVE_VOLUME_RADIUS_M` 活动球相交。
#[inline]
pub(super) fn node_intersects_active_sphere(camera_pos: [f32; 3], node: LodCoord) -> bool {
    let scale = 1_i128 << node.level;
    let chunk_m = f64::from(CHUNK_SIZE_METERS);
    let coords = [node.coord.x, node.coord.y, node.coord.z];
    let mut dist_sq = 0.0_f64;
    for axis in 0..3 {
        let min_m = (i128::from(coords[axis]) * scale) as f64 * chunk_m;
        let max_m = ((i128::from(coords[axis]) + 1) * scale) as f64 * chunk_m;
        let p = f64::from(camera_pos[axis]);
        let d = if p < min_m {
            min_m - p
        } else if p > max_m {
            p - max_m
        } else {
            0.0
        };
        dist_sq += d * d;
    }
    dist_sq <= ACTIVE_VOLUME_RADIUS_SQ_M
}

/// 根据相机活动球、脏编辑叠加与宏观分类计算节点的视觉体积三态。
#[inline]
pub(super) fn classify_node_volume_mode(
    camera_pos: Option<[f32; 3]>,
    has_dirty: bool,
    macro_class: RegionClass,
    node: LodCoord,
) -> VisualVolumeMode {
    if has_dirty || camera_pos.is_some_and(|cam| node_intersects_active_sphere(cam, node)) {
        VisualVolumeMode::FullVolume
    } else if macro_class == RegionClass::AlwaysSolid {
        VisualVolumeMode::Unevaluated
    } else {
        VisualVolumeMode::SurfaceBand
    }
}

/// 将 3×3×3 邻域槽位（`slot != 13`）映射为 26-bit 掩码位索引（`0..26`）。
#[inline]
pub(super) const fn l0_nb_slot_bit(slot: usize) -> u32 {
    if slot < 13 {
        slot as u32
    } else {
        (slot - 1) as u32
    }
}

/// 编码 `L0` 视觉体积状态印记（高 2 位编码三态，低 26 位编码 `unevaluated_nb_mask`）。
#[inline]
pub(super) const fn encode_l0_volume_tag(mode: VisualVolumeMode, unevaluated_nb_mask: u32) -> u64 {
    match mode {
        VisualVolumeMode::Unevaluated => L0_VOLUME_TAG_UNEVALUATED,
        VisualVolumeMode::SurfaceBand | VisualVolumeMode::FullVolume => {
            ((mode as u64) << 26) | ((unevaluated_nb_mask & L0_ALL_ACTIVE_NB_MASK) as u64)
        }
    }
}

/// 从 `L0` `volume_tag` 解码体积三态。
#[inline]
pub(super) const fn l0_volume_mode_from_tag(tag: u64) -> VisualVolumeMode {
    match (tag >> 26) & 0x3 {
        1 => VisualVolumeMode::SurfaceBand,
        2 => VisualVolumeMode::FullVolume,
        _ => VisualVolumeMode::Unevaluated,
    }
}

/// 编码粗尺度节点（`L1..=L4`）视觉体积状态印记（高 2 位编码三态，低 6 位编码 `unevaluated_face_mask`）。
#[inline]
pub(super) const fn encode_coarse_volume_tag(
    mode: VisualVolumeMode,
    unevaluated_face_mask: u8,
) -> u8 {
    match mode {
        VisualVolumeMode::Unevaluated => COARSE_VOLUME_TAG_UNEVALUATED,
        VisualVolumeMode::SurfaceBand | VisualVolumeMode::FullVolume => {
            ((mode as u8) << 6) | (unevaluated_face_mask & 0x3F)
        }
    }
}

#[inline]
pub(super) const fn is_unevaluated_coarse_tag(tag: u8) -> bool {
    tag == COARSE_VOLUME_TAG_UNEVALUATED
}

#[inline]
pub(super) const fn is_full_volume_coarse_tag(tag: u8) -> bool {
    (tag >> 6) == VisualVolumeMode::FullVolume as u8
}

#[inline]
pub(super) const fn unevaluated_face_mask_from_coarse_tag(tag: u8) -> u8 {
    tag & 0x3F
}

impl VisualStreamer {
    #[inline]
    pub(super) fn node_volume_mode(&self, world: &VoxelWorld, node: LodCoord) -> VisualVolumeMode {
        let camera_pos = self.scheduling.view().map(|v| v.camera_pos);
        let has_dirty = world.lod_overlay().has_dirty_in_node(node);
        if has_dirty || camera_pos.is_some_and(|cam| node_intersects_active_sphere(cam, node)) {
            return VisualVolumeMode::FullVolume;
        }
        let macro_class = self.classify_macro_lod_node_cached(node);
        classify_node_volume_mode(camera_pos, false, macro_class, node)
    }

    #[inline]
    pub(super) fn effective_node_volume_mode(
        &self,
        world: &VoxelWorld,
        node: LodCoord,
    ) -> VisualVolumeMode {
        if let Some(cov) = self.desired_covering_node(node) {
            self.node_volume_mode(world, cov)
        } else {
            self.node_volume_mode(world, node)
        }
    }

    #[inline]
    pub(super) fn effective_l0_gen_mode(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> Option<VisualVolumeMode> {
        match self.effective_node_volume_mode(world, LodCoord::l0(coord)) {
            VisualVolumeMode::Unevaluated => None,
            mode => Some(mode),
        }
    }

    #[inline]
    pub(super) fn is_l0_neighbor_unevaluated(&self, world: &VoxelWorld, nb: ChunkCoord) -> bool {
        self.effective_node_volume_mode(world, LodCoord::l0(nb)) == VisualVolumeMode::Unevaluated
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

    pub(super) fn l0_volume_tag(&self, world: &VoxelWorld, coord: ChunkCoord) -> u64 {
        let mode = self.node_volume_mode(world, LodCoord::l0(coord));
        if mode == VisualVolumeMode::Unevaluated {
            return L0_VOLUME_TAG_UNEVALUATED;
        }
        let (uneval_mask, _) = self.l0_neighbor_masks(world, coord);
        encode_l0_volume_tag(mode, uneval_mask)
    }

    pub(super) fn coarse_volume_tag(&self, world: &VoxelWorld, lod: LodCoord) -> u8 {
        let mode = self.node_volume_mode(world, lod);
        if mode == VisualVolumeMode::Unevaluated {
            return COARSE_VOLUME_TAG_UNEVALUATED;
        }
        let mut face_mask = 0_u8;
        for (face, dir) in TRANSITION_FACE_DIRS {
            if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) {
                let nb = LodCoord::new(lod.level, nb_c);
                if self.effective_node_volume_mode(world, nb) == VisualVolumeMode::Unevaluated {
                    face_mask |= face.bit();
                }
            }
        }
        encode_coarse_volume_tag(mode, face_mask)
    }

    /// 增量检查以 `center_cam` 为中心的活动球邻域（`ACTIVE_VOLUME_RADIUS_M + 32m`）内
    /// `volume_tag` 或 L0 数据生成模式发生变化的现有期望节点，消除陈旧代理封口与旧 `SurfaceBand` 缓存。
    pub(super) fn reconcile_volume_state_window(
        &mut self,
        world: &VoxelWorld,
        center_cam: [f32; 3],
        added_set: &HashSet<LodCoord>,
        focus_chunk: ChunkCoord,
    ) {
        let max_lod = self.config.max_lod;
        let l0_radius = (ACTIVE_VOLUME_SCAN_RADIUS_M / CHUNK_SIZE_METERS).ceil() as i64;
        let cam_l0 = ChunkCoord::new(
            (center_cam[0] / CHUNK_SIZE_METERS).floor() as i64,
            (center_cam[1] / CHUNK_SIZE_METERS).floor() as i64,
            (center_cam[2] / CHUNK_SIZE_METERS).floor() as i64,
        );
        let mut mode_flipped_l0 = Vec::new();

        for dz in -l0_radius..=l0_radius {
            for dy in -l0_radius..=l0_radius {
                for dx in -l0_radius..=l0_radius {
                    let Some(coord) = cam_l0.offset(dx, dy, dz) else {
                        continue;
                    };
                    self.reconcile_l0_volume_node(world, coord, added_set, &mut mode_flipped_l0);
                }
            }
        }

        for flipped in mode_flipped_l0 {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        let Some(nb) = flipped.offset(dx, dy, dz) else {
                            continue;
                        };
                        let nb_lod = LodCoord::l0(nb);
                        self.scheduling.cache_invalidate(nb_lod);
                        if self.scheduling.lod_tree().contains_l0(nb)
                            && self.node_volume_mode(world, nb_lod) != VisualVolumeMode::Unevaluated
                        {
                            self.scheduling.remove_in_flight_mesh(nb);
                            self.delivery.remove_staged(nb_lod);
                            let _ = self.schedule_l0_mesh_deferred(world, nb);
                        }
                    }
                }
            }
        }

        for level in 1..=max_lod {
            let node_size_m = CHUNK_SIZE_METERS * (1_u32 << level) as f32;
            let r = ((ACTIVE_VOLUME_RADIUS_M + node_size_m) / node_size_m).ceil() as i64;
            let cam_node = ChunkCoord::new(
                (center_cam[0] / node_size_m).floor() as i64,
                (center_cam[1] / node_size_m).floor() as i64,
                (center_cam[2] / node_size_m).floor() as i64,
            );
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        let Some(c) = cam_node.offset(dx, dy, dz) else {
                            continue;
                        };
                        let lod = LodCoord::new(level, c);
                        if added_set.contains(&lod) || !self.is_desired(lod) {
                            continue;
                        }
                        self.reconcile_coarse_volume_node(world, lod, focus_chunk);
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
        let desired_gen_mode = self.effective_l0_gen_mode(world, coord);
        if let Some(existing_mode) = self.residency.chunk_gen_mode(coord)
            && Some(existing_mode) != desired_gen_mode
        {
            let had_visual = self.residency.has_chunk(coord);
            let had_supply = self.residency.get_supply_chunk(coord).is_some();
            let _ = self.remove_chunk(world, coord);
            self.residency.remove_supply_chunk(coord);
            self.scheduling.remove_in_flight_gen(coord);
            self.scheduling.remove_pending_gen_fast(coord);
            if desired_gen_mode.is_some()
                && (had_visual
                    || had_supply
                    || self.scheduling.lod_tree().contains_l0(coord)
                    || self.scheduling.hysteresis_contains(coord)
                    || self.residency.has_supply_ref(coord))
            {
                self.enqueue_gen(coord);
            }
            mode_flipped_l0.push(coord);
        } else if let Some(in_flight_mode) = self.scheduling.in_flight_gen_mode(coord)
            && Some(in_flight_mode) != desired_gen_mode
        {
            self.scheduling.remove_in_flight_gen(coord);
            self.scheduling.remove_pending_gen_fast(coord);
            if desired_gen_mode.is_some()
                && (self.scheduling.lod_tree().contains_l0(coord)
                    || self.scheduling.hysteresis_contains(coord)
                    || self.residency.has_supply_ref(coord))
            {
                self.enqueue_gen(coord);
            }
        }

        let lod = LodCoord::l0(coord);
        if added_set.contains(&lod) || !self.scheduling.lod_tree().contains_l0(coord) {
            return;
        }
        let target = self.desired_delivery_key(world, lod);
        if self.is_delivered_or_staged_matching(lod, target)
            || self.is_in_flight_key_current(world, lod)
        {
            return;
        }
        let DeliveryKey::L0Full {
            input_rev,
            volume_tag,
        } = target
        else {
            unreachable!("L0 节点的 DeliveryKey 必为 L0Full");
        };
        if volume_tag == L0_VOLUME_TAG_UNEVALUATED {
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
        if self.is_delivered_key_current(world, lod)
            || self.is_staged_key_current(world, lod)
            || self.is_in_flight_key_current(world, lod)
        {
            return;
        }
        let DeliveryKey::Coarse { volume_tag, .. } = target else {
            unreachable!("粗节点 DeliveryKey 必为 Coarse");
        };
        self.delivery.remove_staged(lod);
        self.scheduling.remove_in_flight_lod(lod);
        if is_unevaluated_coarse_tag(volume_tag) {
            let _ = self.scheduling.remove_pending_lod(lod);
            self.stage_node(world, lod, target, None);
        } else {
            self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
        }
    }
}
