//! 物理与共享 `L0` 碰撞保活子系统：独占管理 `WorldCollider`、完整 `L0` 共享几何槽与消费者需求掩码。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::SurfaceGeometry;
use voxel::ChunkCoord;

use crate::{collision::WorldCollider, mesh_cache::L0GeometryStamp};

/// 单个 `L0` 区块的跨消费者共享几何槽位（仅存放完整 `3×3×3` 健康邻域认证通过的有效 `Arc<SurfaceGeometry>`，
/// 与 `WorldCollider` 严格 1:1 对齐；故障降级视觉绝不进入本表）。
#[derive(Debug, Clone)]
struct L0GeometrySlot {
    geometry: Arc<SurfaceGeometry>,
    stamp: L0GeometryStamp,
    visual_held: bool,
    physics_held: bool,
}

/// 解除视觉侧对 `Full` L0 共享槽位持有后的结果。
pub(super) enum VisualReleaseOutcome {
    /// 槽位本不存在（已同步确保 `WorldCollider` 不残留条目）。
    Missing,
    /// 物理消费者仍在持有该槽位，返回当前印记供上层复核有效期。
    StillPhysicsHeld(L0GeometryStamp),
    /// 双方均已释放，已同步移除共享槽与 `WorldCollider`，返回旧载荷供上层按需回填 LRU。
    Removed(Arc<SurfaceGeometry>, L0GeometryStamp),
}

/// 物理/交互保活与 `L0` 共享几何状态机（全部字段严格私有，维持 `l0_geometries` 与 `collider` 1:1 同步）。
pub(super) struct PhysicsRetention {
    collider: WorldCollider,
    /// 跨视觉渲染与物理碰撞的唯一完整有效 `L0` 共享几何表（仅完整 27 邻域认证结果，与 `collider` 1:1 同步）。
    l0_geometries: HashMap<ChunkCoord, L0GeometrySlot>,
    /// 物理/交互消费者当前保活（含异步单飞等待中）的 `L0` 几何需求位图（按消费者位独立保活/释放）。
    physics_l0_demand: HashMap<ChunkCoord, u8>,
    /// 步行移动扫掠消费者当前活跃保活的 `L0` 区块集合（离开扫掠范围即刻释放，绝不退化为常驻球）。
    walk_l0_demand: HashSet<ChunkCoord>,
    /// 瞄准射线消费者当前活跃保活的 `L0` 区块集合（离开射线范围即刻释放，与步行需求互不覆盖）。
    raycast_l0_demand: HashSet<ChunkCoord>,
    /// 高优先级 `L0` 构网目标集合（物理合并请求优先派发）。
    priority_l0_mesh: HashSet<ChunkCoord>,
}

impl PhysicsRetention {
    pub(super) fn new() -> Self {
        Self {
            collider: WorldCollider::new(),
            l0_geometries: HashMap::new(),
            physics_l0_demand: HashMap::new(),
            walk_l0_demand: HashSet::new(),
            raycast_l0_demand: HashSet::new(),
            priority_l0_mesh: HashSet::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.physics_l0_demand.clear();
        self.walk_l0_demand.clear();
        self.raycast_l0_demand.clear();
        self.priority_l0_mesh.clear();
        self.l0_geometries.clear();
        self.collider.clear();
    }

    #[inline]
    pub(super) fn collider(&self) -> &WorldCollider {
        &self.collider
    }

    #[inline]
    pub(super) fn collider_mut(&mut self) -> &mut WorldCollider {
        &mut self.collider
    }

    #[inline]
    pub(super) fn has_demand(&self, coord: ChunkCoord) -> bool {
        self.physics_l0_demand.contains_key(&coord)
    }

    #[inline]
    pub(super) fn add_hold(&mut self, coord: ChunkCoord, mask: u8) {
        *self.physics_l0_demand.entry(coord).or_insert(0) |= mask;
    }

    /// 清除指定消费者的保活掩码位；若该区块已无任何物理保活位则返回 `false` 并同步清除高优标记。
    #[inline]
    pub(super) fn release_hold(&mut self, coord: ChunkCoord, mask: u8) -> bool {
        let still_held = match self.physics_l0_demand.get_mut(&coord) {
            Some(bits) => {
                *bits &= !mask;
                if *bits == 0 {
                    self.physics_l0_demand.remove(&coord);
                    false
                } else {
                    true
                }
            }
            None => false,
        };
        if !still_held {
            self.priority_l0_mesh.remove(&coord);
        }
        still_held
    }

    #[inline]
    pub(super) fn is_walk_empty(&self) -> bool {
        self.walk_l0_demand.is_empty()
    }

    #[inline]
    pub(super) fn walk_contains(&self, coord: ChunkCoord) -> bool {
        self.walk_l0_demand.contains(&coord)
    }

    #[inline]
    pub(super) fn take_walk_demand(&mut self) -> HashSet<ChunkCoord> {
        std::mem::take(&mut self.walk_l0_demand)
    }

    #[inline]
    pub(super) fn replace_walk_demand(&mut self, next: HashSet<ChunkCoord>) -> HashSet<ChunkCoord> {
        std::mem::replace(&mut self.walk_l0_demand, next)
    }

    #[inline]
    pub(super) fn is_raycast_empty(&self) -> bool {
        self.raycast_l0_demand.is_empty()
    }

    #[inline]
    pub(super) fn raycast_contains(&self, coord: ChunkCoord) -> bool {
        self.raycast_l0_demand.contains(&coord)
    }

    #[inline]
    pub(super) fn take_raycast_demand(&mut self) -> HashSet<ChunkCoord> {
        std::mem::take(&mut self.raycast_l0_demand)
    }

    #[inline]
    pub(super) fn replace_raycast_demand(
        &mut self,
        next: HashSet<ChunkCoord>,
    ) -> HashSet<ChunkCoord> {
        std::mem::replace(&mut self.raycast_l0_demand, next)
    }

    #[inline]
    pub(super) fn mark_priority_mesh(&mut self, coord: ChunkCoord) {
        self.priority_l0_mesh.insert(coord);
    }

    #[inline]
    pub(super) fn clear_priority_mesh(&mut self, coord: ChunkCoord) {
        self.priority_l0_mesh.remove(&coord);
    }

    #[inline]
    pub(super) fn is_priority_mesh(&self, coord: ChunkCoord) -> bool {
        self.priority_l0_mesh.contains(&coord)
    }

    #[inline]
    pub(super) fn shared_geometry_if_valid(
        &self,
        coord: ChunkCoord,
        is_stamp_valid: impl FnOnce(L0GeometryStamp) -> bool,
    ) -> Option<&Arc<SurfaceGeometry>> {
        let slot = self.l0_geometries.get(&coord)?;
        if is_stamp_valid(slot.stamp) {
            Some(&slot.geometry)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn has_valid_slot(
        &self,
        coord: ChunkCoord,
        is_stamp_valid: impl FnOnce(L0GeometryStamp) -> bool,
    ) -> bool {
        self.l0_geometries
            .get(&coord)
            .is_some_and(|slot| is_stamp_valid(slot.stamp))
    }

    #[inline]
    pub(super) fn has_valid_physics_slot(
        &self,
        coord: ChunkCoord,
        is_stamp_valid: impl FnOnce(L0GeometryStamp) -> bool,
    ) -> bool {
        self.physics_l0_demand.contains_key(&coord)
            && self
                .l0_geometries
                .get(&coord)
                .is_some_and(|slot| slot.physics_held && is_stamp_valid(slot.stamp))
    }

    #[inline]
    pub(super) fn slot_matches_stamp(&self, coord: ChunkCoord, stamp: L0GeometryStamp) -> bool {
        self.l0_geometries
            .get(&coord)
            .is_some_and(|slot| slot.stamp == stamp)
    }

    #[inline]
    pub(super) fn slot_clone_if_stamp(
        &self,
        coord: ChunkCoord,
        stamp: L0GeometryStamp,
    ) -> Option<(Arc<SurfaceGeometry>, bool, bool)> {
        let slot = self.l0_geometries.get(&coord)?;
        (slot.stamp == stamp).then(|| {
            (
                Arc::clone(&slot.geometry),
                slot.visual_held,
                slot.physics_held,
            )
        })
    }

    #[inline]
    pub(super) fn slot_is_visual_same(
        &self,
        coord: ChunkCoord,
        stamp: L0GeometryStamp,
        geom: &Arc<SurfaceGeometry>,
    ) -> bool {
        self.l0_geometries.get(&coord).is_some_and(|slot| {
            slot.visual_held && slot.stamp == stamp && Arc::ptr_eq(&slot.geometry, geom)
        })
    }

    /// 唯一写入可信共享槽 `l0_geometries` 与 `WorldCollider` 的出口（调用方须已验证 27 邻域健康无故障）。
    pub(super) fn install_complete_slot(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
        visual_held: bool,
        physics_held: bool,
    ) {
        if !visual_held && !physics_held {
            return;
        }
        self.l0_geometries.insert(
            coord,
            L0GeometrySlot {
                geometry: Arc::clone(geom),
                stamp,
                visual_held,
                physics_held,
            },
        );
        self.collider.upsert(coord, Arc::clone(geom));
    }

    pub(super) fn remove_slot(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<(Arc<SurfaceGeometry>, L0GeometryStamp)> {
        let removed = self.l0_geometries.remove(&coord);
        let _ = self.collider.remove_geometry(coord);
        removed.map(|s| (s.geometry, s.stamp))
    }

    /// 解除物理侧对共享槽位的持有；若视觉侧亦未持有，同步移除共享槽与碰撞体并返回载荷供 LRU 回填。
    pub(super) fn release_physics_hold_slot(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<(Arc<SurfaceGeometry>, L0GeometryStamp)> {
        let slot = self.l0_geometries.get_mut(&coord)?;
        if !slot.physics_held {
            return None;
        }
        slot.physics_held = false;
        if slot.visual_held {
            return None;
        }
        let removed = self
            .l0_geometries
            .remove(&coord)
            .expect("方才已确认存在该共享几何槽位");
        let _ = self.collider.remove_geometry(coord);
        Some((removed.geometry, removed.stamp))
    }

    /// 解除视觉侧对共享槽位的持有；若物理侧亦未持有，同步移除共享槽与碰撞体。
    pub(super) fn release_visual_hold_slot(&mut self, coord: ChunkCoord) -> VisualReleaseOutcome {
        let Some(slot) = self.l0_geometries.get_mut(&coord) else {
            let _ = self.collider.remove_geometry(coord);
            return VisualReleaseOutcome::Missing;
        };
        slot.visual_held = false;
        if slot.physics_held {
            return VisualReleaseOutcome::StillPhysicsHeld(slot.stamp);
        }
        let removed = self
            .l0_geometries
            .remove(&coord)
            .expect("方才已确认存在该共享几何槽位");
        let _ = self.collider.remove_geometry(coord);
        VisualReleaseOutcome::Removed(removed.geometry, removed.stamp)
    }

    pub(super) fn clear_faulted_chunk(&mut self, coord: ChunkCoord) {
        self.physics_l0_demand.remove(&coord);
        self.walk_l0_demand.remove(&coord);
        self.raycast_l0_demand.remove(&coord);
        self.priority_l0_mesh.remove(&coord);
        self.l0_geometries.remove(&coord);
        let _ = self.collider.remove_geometry(coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn walk_demand_len(&self) -> usize {
        self.walk_l0_demand.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn raycast_demand_len(&self) -> usize {
        self.raycast_l0_demand.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_walk_demand_for_test(&mut self, coord: ChunkCoord) {
        self.walk_l0_demand.insert(coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn has_l0_geometry(&self, coord: ChunkCoord) -> bool {
        self.l0_geometries.contains_key(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn l0_geometry_is_non_empty(&self, coord: ChunkCoord) -> bool {
        self.l0_geometries
            .get(&coord)
            .is_some_and(|s| !s.geometry.is_empty())
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn l0_geometry_flags(&self, coord: ChunkCoord) -> (bool, bool) {
        let slot = &self.l0_geometries[&coord];
        (slot.visual_held, slot.physics_held)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_demand_for_test(&mut self, coord: ChunkCoord, mask: u8) {
        self.physics_l0_demand.insert(coord, mask);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn remove_demand_for_test(&mut self, coord: ChunkCoord) {
        self.physics_l0_demand.remove(&coord);
    }
}
