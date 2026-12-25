//! 物理/射线查询就绪三态、按需 `L0` 碰撞供给与跨消费者共享几何认证。

use std::{collections::HashSet, sync::Arc};

use mesher::SurfaceGeometry;
use voxel::ChunkCoord;

use super::{
    AabbCollisionReadiness, AimRaycastOutcome, PHYSICS_HOLD_MANUAL, PHYSICS_HOLD_RAYCAST,
    PHYSICS_HOLD_WALK, WorldStreamer, delivery_key::DeliveryKey,
    physics_retention::VisualReleaseOutcome,
};
use crate::{
    collision::{
        RaycastHit, aabb_overhang_chunk_bounds, collect_ray_overhang_chunks, normalize_ray,
    },
    lod::LodCoord,
    lod_tree::RegionClass,
    mesh_cache::L0GeometryStamp,
};

impl WorldStreamer {
    /// 只读访问当前仍满足完整权威有效性的 `L0` 共享几何（渲染与碰撞同源 `Arc<SurfaceGeometry>`）。
    ///
    /// 仅当该区块及其 `3×3×3` 邻域均无故障、全部 27 槽位来自权威输入且版本号未过期时返回 `Some`；
    /// 故障降级视觉绝不通过本共享认证出口。
    #[must_use]
    pub fn shared_l0_geometry(&self, coord: ChunkCoord) -> Option<&Arc<SurfaceGeometry>> {
        self.physics.shared_geometry_if_valid(coord, |stamp| {
            self.is_l0_stamp_complete_and_valid(coord, stamp)
        })
    }

    /// 查询指定 `L0` 区块当前是否由任一物理/交互消费者独立保活（含异步单飞等待中）。
    #[must_use]
    pub fn is_l0_collision_retained(&self, coord: ChunkCoord) -> bool {
        self.physics.has_demand(coord)
    }

    /// 返回当前由步行移动扫掠消费者保活的 `L0` 区块数量（仅单测校验离开后即刻释放，无常驻球膨胀）。
    #[cfg(test)]
    #[must_use]
    pub(super) fn walk_collision_retained_count(&self) -> usize {
        self.physics.walk_demand_len()
    }

    /// 返回当前由瞄准射线消费者保活的 `L0` 区块数量（仅单测校验离开后即刻释放）。
    #[cfg(test)]
    #[must_use]
    pub(super) fn raycast_collision_retained_count(&self) -> usize {
        self.physics.raycast_demand_len()
    }

    #[inline]
    pub(super) fn add_physics_hold(&mut self, coord: ChunkCoord, mask: u8) {
        self.physics.add_hold(coord, mask);
    }

    fn retain_l0_collision_deferred(
        &mut self,
        coord: ChunkCoord,
        mask: u8,
        need_dispatch: &mut bool,
        need_sort_gen: &mut bool,
    ) -> AabbCollisionReadiness {
        self.add_physics_hold(coord, mask);

        let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
        let expected_full = DeliveryKey::L0Full {
            input_rev: expected.input_rev,
        };
        if let Some(in_flight) = self.scheduling.in_flight_mesh_get(coord) {
            if in_flight.key == expected_full {
                return AabbCollisionReadiness::Loading;
            }
            self.scheduling.remove_in_flight_mesh(coord);
        }

        if let Some((geom, _, physics_held)) = self.physics.slot_clone_if_stamp(coord, expected) {
            if physics_held
                && !self.scheduling.needs_mesh_contains(coord)
                && !self.scheduling.ready_mesh_contains(coord)
            {
                return AabbCollisionReadiness::Ready;
            }
            self.install_physics_reused_l0(coord, &geom, expected);
            return AabbCollisionReadiness::Ready;
        }

        if let Some(geom) = self.scheduling.cache_get_l0(coord, expected) {
            self.install_physics_reused_l0(coord, &geom, expected);
            return AabbCollisionReadiness::Ready;
        }

        *need_sort_gen |= self.schedule_l0_mesh_deferred(coord, true);
        *need_dispatch = true;
        AabbCollisionReadiness::Loading
    }

    fn retain_l0_collision_with_mask(
        &mut self,
        coord: ChunkCoord,
        mask: u8,
    ) -> AabbCollisionReadiness {
        let mut need_dispatch = false;
        let mut need_sort_gen = false;
        let state =
            self.retain_l0_collision_deferred(coord, mask, &mut need_dispatch, &mut need_sort_gen);
        if state != AabbCollisionReadiness::Loading || !need_dispatch {
            return state;
        }
        if need_sort_gen {
            self.sort_pending_gen();
        }
        self.dispatch_pending();

        if self.has_valid_physics_l0(coord) && !self.scheduling.has_pending_l0_mesh(coord) {
            AabbCollisionReadiness::Ready
        } else {
            AabbCollisionReadiness::Loading
        }
    }

    fn release_l0_collision_with_mask(&mut self, coord: ChunkCoord, mask: u8) {
        if self.physics.release_hold(coord, mask) {
            return;
        }
        if !self.scheduling.lod_tree().contains_l0(coord) {
            // 仅取消尚未派发到后台线程的排队闭包；已在途执行的同输入 in_flight_mesh 票据保留，
            // 使跨消费者接手时可直接复用同一单飞生产者，到包时若仍无需求则在 handle_done 中自然落缓存/丢弃。
            self.cancel_l0_mesh(coord);
        }
        if let Some((geometry, stamp)) = self.physics.release_physics_hold_slot(coord)
            && self.authoritative_complete_stamp(coord) == Some(stamp)
        {
            self.scheduling.cache_insert_l0(coord, stamp, geometry);
        }
        // 释放最后一份远端物理保活后，若该 L0 仍在视觉 Cut 且当前视觉目标已转为深腹剪枝或 MacroShell，
        // 须立刻清掉旧 Full 碰撞槽并切回目标场求值域，防止假收敛与残留 Full 槽。
        if self.scheduling.lod_tree().contains_l0(coord)
            && (self.is_l0_deep_interior_pruned(coord) || self.use_l0_macro_shell_mesh(coord))
        {
            self.reconcile_single_l0_field_mode(coord);
        }
    }

    /// 供物理/交互消费者按需保活并申请指定 `L0` 区块的完整有效几何（严格遵循同输入 Single-Flight）。
    pub fn retain_l0_collision(&mut self, coord: ChunkCoord) -> AabbCollisionReadiness {
        self.drain_ready_worker_results();
        self.retain_l0_collision_with_mask(coord, PHYSICS_HOLD_MANUAL)
    }

    /// 释放手动物理/交互消费者对指定 `L0` 区块的独立保活（绝不误撤步行或射线消费者持有的同一区块）。
    ///
    /// 若视觉层或其他物理消费者仍在持有或需求该区块，保持共享几何与后台任务原位不动；若所有消费者均已释放，
    /// 则同步取消无消费者任务、回收碰撞体，并仅当该几何仍满足当前权威有效性印记时回填 `MeshLruCache`。
    pub fn release_l0_collision(&mut self, coord: ChunkCoord) {
        self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_MANUAL);
    }

    /// 释放步行移动扫掠消费者当前保活的全部 `L0` 区块（例如切换为飞行模式时调用，防止残留常驻碰撞体）。
    pub fn clear_walk_collision_demand(&mut self) {
        if self.physics.is_walk_empty() {
            return;
        }
        let prev = self.physics.take_walk_demand();
        for coord in prev {
            self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_WALK);
        }
    }

    /// 释放瞄准射线消费者当前保活的全部 `L0` 区块（例如暂停菜单或禁用瞄准时调用）。
    pub fn clear_raycast_collision_demand(&mut self) {
        if self.physics.is_raycast_empty() {
            return;
        }
        let prev = self.physics.take_raycast_demand();
        for coord in prev {
            self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_RAYCAST);
        }
    }

    /// 为步行移动扫掠包围盒（含跨块悬挑余量）同步就绪检查与按需 `L0` 共享碰撞供给。
    pub fn prepare_walk_collision_aabb(
        &mut self,
        min_m: [f32; 3],
        max_m: [f32; 3],
    ) -> AabbCollisionReadiness {
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            self.clear_walk_collision_demand();
            return AabbCollisionReadiness::Loading;
        }
        self.drain_ready_worker_results();

        let lo_m = [
            min_m[0].min(max_m[0]),
            min_m[1].min(max_m[1]),
            min_m[2].min(max_m[2]),
        ];
        let hi_m = [
            min_m[0].max(max_m[0]),
            min_m[1].max(max_m[1]),
            min_m[2].max(max_m[2]),
        ];
        let (min_c, max_c) = aabb_overhang_chunk_bounds(lo_m, hi_m);

        let mut maybe_surface = Vec::new();
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    if self.is_l0_known_surface_free(coord) {
                        continue;
                    }
                    maybe_surface.push(coord);
                }
            }
        }

        let mut next_demand = HashSet::with_capacity(maybe_surface.len());
        let mut need_dispatch = false;
        let mut need_sort_gen = false;
        let mut any_loading = false;

        for coord in maybe_surface {
            next_demand.insert(coord);
            if self.retain_l0_collision_deferred(
                coord,
                PHYSICS_HOLD_WALK,
                &mut need_dispatch,
                &mut need_sort_gen,
            ) == AabbCollisionReadiness::Loading
            {
                any_loading = true;
            }
        }

        let prev = self.physics.replace_walk_demand(next_demand);
        for old in prev {
            if !self.physics.walk_contains(old) {
                self.release_l0_collision_with_mask(old, PHYSICS_HOLD_WALK);
            }
        }

        if need_sort_gen {
            self.sort_pending_gen();
        }
        if need_dispatch {
            self.dispatch_pending();
        }

        if !any_loading && !need_dispatch {
            return AabbCollisionReadiness::Ready;
        }

        self.evaluate_aabb_chunks_readiness(min_c, max_c)
    }

    pub(super) fn evaluate_aabb_chunks_readiness(
        &self,
        min_c: [i64; 3],
        max_c: [i64; 3],
    ) -> AabbCollisionReadiness {
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    if self.chunk_collision_readiness(ChunkCoord::new(cx, cy, cz))
                        == AabbCollisionReadiness::Loading
                    {
                        return AabbCollisionReadiness::Loading;
                    }
                }
            }
        }
        AabbCollisionReadiness::Ready
    }

    /// 供步行/飞行模式共用的瞄准射线查询与按需 `L0` 碰撞供给。
    pub fn raycast_aim(
        &mut self,
        origin_m: [f32; 3],
        dir: [f32; 3],
        max_dist_m: f32,
    ) -> AimRaycastOutcome {
        let Some((norm_dir, inv_dir)) = normalize_ray(origin_m, dir, max_dist_m) else {
            self.clear_raycast_collision_demand();
            return AimRaycastOutcome {
                hit: None,
                readiness: AabbCollisionReadiness::Ready,
            };
        };
        self.drain_ready_worker_results();

        let candidates = collect_ray_overhang_chunks(origin_m, norm_dir, inv_dir, max_dist_m);
        let mut next_demand = HashSet::new();
        let mut best_hit: Option<RaycastHit> = None;
        let mut limit_dist = max_dist_m;
        let mut cutoff_dist = f32::INFINITY;
        let mut cutoff_state = AabbCollisionReadiness::Ready;

        for &(t_enter_m, coord) in &candidates {
            if t_enter_m > limit_dist {
                break;
            }
            if let Some(hit) = best_hit
                && t_enter_m > hit.distance
            {
                break;
            }
            if self.is_l0_known_surface_free(coord) {
                continue;
            }

            match self.retain_l0_collision_with_mask(coord, PHYSICS_HOLD_RAYCAST) {
                AabbCollisionReadiness::Loading => {
                    next_demand.insert(coord);
                    if t_enter_m < cutoff_dist {
                        cutoff_dist = t_enter_m;
                        cutoff_state = AabbCollisionReadiness::Loading;
                    }
                    limit_dist = limit_dist.min(cutoff_dist);
                }
                AabbCollisionReadiness::Ready => {
                    next_demand.insert(coord);
                    if let Some(hit) = self
                        .physics
                        .collider()
                        .raycast_chunk(coord, origin_m, norm_dir, inv_dir, limit_dist)
                        && best_hit.is_none_or(|prev| hit.distance < prev.distance)
                    {
                        best_hit = Some(hit);
                        limit_dist = limit_dist.min(hit.distance);
                    }
                }
            }
        }

        let prev = self.physics.replace_raycast_demand(next_demand);
        for old in prev {
            if !self.physics.raycast_contains(old) {
                self.release_l0_collision_with_mask(old, PHYSICS_HOLD_RAYCAST);
            }
        }

        if let Some(hit) = best_hit
            && hit.distance < cutoff_dist
        {
            AimRaycastOutcome {
                hit: Some(hit),
                readiness: AabbCollisionReadiness::Ready,
            }
        } else {
            AimRaycastOutcome {
                hit: None,
                readiness: cutoff_state,
            }
        }
    }

    /// 判断单个 `L0` 区块在当前查询下的权威几何就绪二态（完全独立于视觉 `LodTree` 层级、2:1 平衡与 GPU 交付）。
    #[must_use]
    pub fn chunk_collision_readiness(&self, coord: ChunkCoord) -> AabbCollisionReadiness {
        if self.is_l0_slot_complete_and_valid(coord) && !self.scheduling.has_pending_l0_mesh(coord)
        {
            return AabbCollisionReadiness::Ready;
        }
        if self.is_l0_known_surface_free(coord) {
            return AabbCollisionReadiness::Ready;
        }
        AabbCollisionReadiness::Loading
    }

    /// 判断单个 `L0` 区块（或由生成器确证的纯空天覆盖区域）的局部碰撞几何是否已就绪。
    #[must_use]
    pub fn is_chunk_collision_ready(&self, coord: ChunkCoord) -> bool {
        self.chunk_collision_readiness(coord).is_ready()
    }

    /// 针对给定世界坐标轴对齐包围盒（含跨块悬挑余量）返回局部碰撞二态就绪结果。
    #[must_use]
    pub fn aabb_collision_readiness(
        &self,
        min_m: [f32; 3],
        max_m: [f32; 3],
    ) -> AabbCollisionReadiness {
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            return AabbCollisionReadiness::Loading;
        }
        let lo_m = [
            min_m[0].min(max_m[0]),
            min_m[1].min(max_m[1]),
            min_m[2].min(max_m[2]),
        ];
        let hi_m = [
            min_m[0].max(max_m[0]),
            min_m[1].max(max_m[1]),
            min_m[2].max(max_m[2]),
        ];
        let (min_c, max_c) = aabb_overhang_chunk_bounds(lo_m, hi_m);
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    if self.chunk_collision_readiness(ChunkCoord::new(cx, cy, cz))
                        == AabbCollisionReadiness::Loading
                    {
                        return AabbCollisionReadiness::Loading;
                    }
                }
            }
        }
        AabbCollisionReadiness::Ready
    }

    /// 仅针对给定世界坐标轴对齐包围盒（含跨块悬挑余量）覆盖的空间区块集合判定局部碰撞是否全部就绪。
    #[must_use]
    pub fn is_aabb_collision_ready(&self, min_m: [f32; 3], max_m: [f32; 3]) -> bool {
        self.aabb_collision_readiness(min_m, max_m).is_ready()
    }

    #[inline]
    fn has_active_surface_dirty_in_neighborhood(&self, coord: ChunkCoord) -> bool {
        self.residency
            .has_active_surface_dirty_in_neighborhood(coord)
    }

    /// 判定指定 `L0` 区块是否已被权威数据确证绝对无固体表面（纯空气或均匀纯水，且 27 邻域无固体表面脏变更）。
    fn is_l0_known_surface_free(&self, coord: ChunkCoord) -> bool {
        if self.has_active_surface_dirty_in_neighborhood(coord)
            || self.physics.collider().contains(coord)
        {
            return false;
        }
        matches!(
            self.classify_lod_node_cached(
                LodCoord::l0(coord),
                crate::worldgen::TerrainFieldMode::Full,
            ),
            RegionClass::AlwaysAir | RegionClass::AlwaysWater
        )
    }

    #[inline]
    pub(super) fn authoritative_complete_stamp(
        &self,
        coord: ChunkCoord,
    ) -> Option<L0GeometryStamp> {
        Some(L0GeometryStamp::new(self.surface_input_rev(coord)))
    }

    /// 唯一权威完整有效性判据：无故障邻居 + 版本号匹配。
    #[inline]
    pub(super) fn is_l0_stamp_complete_and_valid(
        &self,
        coord: ChunkCoord,
        stamp: L0GeometryStamp,
    ) -> bool {
        self.authoritative_complete_stamp(coord) == Some(stamp)
    }

    #[inline]
    pub(super) fn is_l0_slot_complete_and_valid(&self, coord: ChunkCoord) -> bool {
        self.physics.has_valid_slot(coord, |stamp| {
            self.is_l0_stamp_complete_and_valid(coord, stamp)
        })
    }

    pub(super) fn has_valid_physics_l0(&self, coord: ChunkCoord) -> bool {
        self.physics.has_valid_physics_slot(coord, |stamp| {
            self.is_l0_stamp_complete_and_valid(coord, stamp)
        })
    }

    pub(super) fn try_reuse_complete_l0_geometry(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<(Arc<SurfaceGeometry>, L0GeometryStamp)> {
        let expected = self.authoritative_complete_stamp(coord)?;
        if let Some((geom, _, _)) = self.physics.slot_clone_if_stamp(coord, expected) {
            return Some((geom, expected));
        }
        self.scheduling
            .cache_get_l0(coord, expected)
            .map(|geom| (geom, expected))
    }

    /// 唯一写入可信共享槽 `l0_geometries` 与 `WorldCollider` 的出口。
    pub(super) fn install_complete_l0_slot(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
        visual_held: bool,
        physics_held: bool,
    ) {
        self.physics
            .install_complete_slot(coord, geom, stamp, visual_held, physics_held);
    }

    pub(super) fn install_physics_reused_l0(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
    ) {
        let lod = LodCoord::l0(coord);
        let key = DeliveryKey::L0Full {
            input_rev: stamp.input_rev,
        };
        let prev_visual_same = self.physics.slot_is_visual_same(coord, stamp, geom)
            && self.is_delivered_or_staged_matching(lod, key);
        let needs_visual =
            self.is_desired(lod) || self.is_delivered(lod) || self.delivery.staged_contains(lod);

        self.cancel_l0_mesh(coord);
        self.scheduling.remove_in_flight_mesh(coord);
        self.install_complete_l0_slot(coord, geom, stamp, prev_visual_same || needs_visual, true);

        if !needs_visual || prev_visual_same {
            return;
        }

        if self.is_desired(lod) {
            self.stage_node(lod, key, Arc::clone(geom));
        }
    }

    pub(super) fn release_visual_l0_geometry(&mut self, coord: ChunkCoord) {
        let lod = LodCoord::l0(coord);
        if self.is_delivered(lod) || self.delivery.staged_contains(lod) {
            return;
        }
        self.release_visual_full_l0_slot(coord);
    }

    /// 显式解除视觉侧对 `Full` L0 共享槽位（`l0_geometries` 与 `collider`）的持有。
    /// 用于视觉卸载，以及 `L0` 仍留在 Cut 但切换至深腹剪枝空壳或 `MacroShell` 视觉路径时清理旧 `Full` 碰撞槽。
    pub(super) fn release_visual_full_l0_slot(&mut self, coord: ChunkCoord) {
        match self.physics.release_visual_hold_slot(coord) {
            VisualReleaseOutcome::Missing => {}
            VisualReleaseOutcome::StillPhysicsHeld(stamp) => {
                if self.is_l0_stamp_complete_and_valid(coord, stamp) {
                    return;
                }
                let _ = self.physics.remove_slot(coord);
                self.schedule_l0_mesh(coord, true);
            }
            VisualReleaseOutcome::Removed(geometry, stamp) => {
                if self.authoritative_complete_stamp(coord) == Some(stamp) {
                    self.scheduling.cache_insert_l0(coord, stamp, geometry);
                }
            }
        }
    }
}
