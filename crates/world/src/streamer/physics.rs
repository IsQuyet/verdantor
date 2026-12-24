//! 物理/射线查询就绪三态、按需 `L0` 碰撞供给与跨消费者共享几何认证。

use std::{collections::HashSet, sync::Arc};

use mesher::SurfaceGeometry;
use voxel::ChunkCoord;

use super::{
    AabbCollisionReadiness, AimRaycastOutcome, L0GeometrySlot, PHYSICS_HOLD_MANUAL,
    PHYSICS_HOLD_RAYCAST, PHYSICS_HOLD_WALK, WorldEvent, WorldStreamer,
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
        let slot = self.l0_geometries.get(&coord)?;
        if self.is_l0_stamp_complete_and_valid(coord, slot.stamp) {
            Some(&slot.geometry)
        } else {
            None
        }
    }

    /// 查询指定 `L0` 区块当前是否由任一物理/交互消费者独立保活（含异步单飞等待中）。
    #[must_use]
    pub fn is_l0_collision_retained(&self, coord: ChunkCoord) -> bool {
        self.physics_l0_demand.contains_key(&coord)
    }

    /// 返回当前由步行移动扫掠消费者保活的 `L0` 区块数量（仅单测校验离开后即刻释放，无常驻球膨胀）。
    #[cfg(test)]
    #[must_use]
    pub(super) fn walk_collision_retained_count(&self) -> usize {
        self.walk_l0_demand.len()
    }

    /// 返回当前由瞄准射线消费者保活的 `L0` 区块数量（仅单测校验离开后即刻释放）。
    #[cfg(test)]
    #[must_use]
    pub(super) fn raycast_collision_retained_count(&self) -> usize {
        self.raycast_l0_demand.len()
    }

    #[inline]
    pub(super) fn add_physics_hold(&mut self, coord: ChunkCoord, mask: u8) {
        self.pruned_visual_l0.remove(&coord);
        *self.physics_l0_demand.entry(coord).or_insert(0) |= mask;
    }

    fn retain_l0_collision_deferred(
        &mut self,
        coord: ChunkCoord,
        mask: u8,
        need_dispatch: &mut bool,
        need_sort_gen: &mut bool,
    ) -> AabbCollisionReadiness {
        if self.neighborhood_faulted_mask(coord) != 0 {
            self.cleanup_faulted_physics_demand(coord);
            return AabbCollisionReadiness::Faulted;
        }

        self.add_physics_hold(coord, mask);

        let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
        if let Some(&in_flight) = self.in_flight_mesh.get(&coord) {
            if in_flight.input_rev == expected.input_rev
                && !in_flight.fault_degraded
                && in_flight.field_mode == crate::worldgen::TerrainFieldMode::Full
            {
                return AabbCollisionReadiness::Loading;
            }
            self.in_flight_mesh.remove(&coord);
        }

        if let Some(slot) = self.l0_geometries.get(&coord)
            && slot.stamp == expected
        {
            if slot.physics_held
                && !self.needs_mesh.contains(&coord)
                && !self.ready_mesh.contains(&coord)
            {
                return AabbCollisionReadiness::Ready;
            }
            let geom = Arc::clone(&slot.geometry);
            self.install_physics_reused_l0(coord, &geom, expected);
            return AabbCollisionReadiness::Ready;
        }

        if let Some(geom) = self.mesh_cache.get_l0(coord, expected) {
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
        let mut pending = std::mem::take(&mut self.pending_events);
        if self.dispatch_pending(&mut pending) {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;

        if self.neighborhood_faulted_mask(coord) != 0 {
            self.cleanup_faulted_physics_demand(coord);
            AabbCollisionReadiness::Faulted
        } else if self.has_valid_physics_l0(coord)
            && !self.needs_mesh.contains(&coord)
            && !self.ready_mesh.contains(&coord)
            && !self.in_flight_mesh.contains_key(&coord)
        {
            AabbCollisionReadiness::Ready
        } else {
            AabbCollisionReadiness::Loading
        }
    }

    fn release_l0_collision_with_mask(&mut self, coord: ChunkCoord, mask: u8) {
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
        if still_held {
            return;
        }
        self.priority_l0_mesh.remove(&coord);
        if !self.lod_tree.contains_l0(coord) {
            // 仅取消尚未派发到后台线程的排队闭包；已在途执行的同输入 in_flight_mesh 票据保留，
            // 使跨消费者接手时可直接复用同一单飞生产者，到包时若仍无需求则在 handle_done 中自然落缓存/丢弃。
            self.cancel_l0_mesh(coord);
        }
        if let Some(slot) = self.l0_geometries.get_mut(&coord)
            && slot.physics_held
        {
            slot.physics_held = false;
            if !slot.visual_held {
                let removed = self
                    .l0_geometries
                    .remove(&coord)
                    .expect("方才已确认存在该共享几何槽位");
                let _ = self.collider.remove_geometry(coord);
                if self.authoritative_complete_stamp(coord) == Some(removed.stamp) {
                    self.mesh_cache
                        .insert_l0(coord, removed.stamp, removed.geometry);
                }
            }
        }
        // 释放最后一份远端物理保活后，若该 L0 仍在视觉 Cut 且当前视觉目标已转为深腹剪枝或 MacroShell，
        // 须立刻清掉旧 Full 碰撞槽并切回目标场求值域，防止假收敛与残留 Full 槽。
        if self.lod_tree.contains_l0(coord)
            && (self.is_l0_deep_interior_pruned(coord) || self.use_l0_macro_shell_mesh(coord))
        {
            let mut pending = std::mem::take(&mut self.pending_events);
            self.reconcile_single_l0_field_mode(coord, &mut pending);
            self.flush_ready_transitions(&mut pending);
            if !self.pending_events.is_empty() {
                pending.append(&mut self.pending_events);
            }
            self.pending_events = pending;
        }
    }

    /// 供物理/交互消费者按需保活并申请指定 `L0` 区块的完整有效几何（严格遵循同输入 Single-Flight）：
    ///
    /// - 先非阻塞收割已完成待 `poll` 接收的后台回包，直接复用已完成结果，绝不启动新构网；
    /// - 自身或 `3×3×3` 邻域存在不可读故障态时立即清理残留碰撞体并显式返回 `Faulted`；
    /// - 已完成且有效或命中 `MeshLruCache` 时零拷贝共享同一 `Arc` 并返回 `Ready`；
    /// - 正在后台执行或排队中且输入相同时合并需求（并提升排队优先级），绝不另起第二遍构网，返回 `Loading`；
    /// - 输入已变化时建立新任务，旧结果自动失去交付资格。
    pub fn retain_l0_collision(&mut self, coord: ChunkCoord) -> AabbCollisionReadiness {
        let _ = self.sync_storage_faults_into_pending();
        if self.neighborhood_faulted_mask(coord) != 0 {
            self.cleanup_faulted_physics_demand(coord);
            return AabbCollisionReadiness::Faulted;
        }
        self.drain_ready_worker_results_into_pending();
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
        if self.walk_l0_demand.is_empty() {
            return;
        }
        let prev = std::mem::take(&mut self.walk_l0_demand);
        for coord in prev {
            self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_WALK);
        }
    }

    /// 释放瞄准射线消费者当前保活的全部 `L0` 区块（例如暂停菜单或禁用瞄准时调用）。
    pub fn clear_raycast_collision_demand(&mut self) {
        if self.raycast_l0_demand.is_empty() {
            return;
        }
        let prev = std::mem::take(&mut self.raycast_l0_demand);
        for coord in prev {
            self.release_l0_collision_with_mask(coord, PHYSICS_HOLD_RAYCAST);
        }
    }

    /// 为步行移动扫掠包围盒（含跨块悬挑余量）同步就绪检查与按需 `L0` 共享碰撞供给：
    ///
    /// - 完全独立于视觉 `LodTree` 细分、`2:1` 平衡传播与 GPU 网格切换；
    /// - 权威确证无表面（纯空气/均匀纯水且 27 邻域无未折叠脏表面与故障）的区块直接判定 `Ready`，零加载/零冻结；
    /// - 故障态具有最高优先级，覆盖任一故障块时立即返回 `Faulted`；
    /// - 其余可能含表面区块通过 Single-Flight 按需保活并触发局部 `L0` 加载与共享构网，离开扫掠范围后立即释放。
    pub fn prepare_walk_collision_aabb(
        &mut self,
        min_m: [f32; 3],
        max_m: [f32; 3],
    ) -> AabbCollisionReadiness {
        let _ = self.sync_storage_faults_into_pending();
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            self.clear_walk_collision_demand();
            return AabbCollisionReadiness::Loading;
        }
        self.drain_ready_worker_results_into_pending();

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

        let mut any_faulted = false;
        let mut maybe_surface = Vec::new();
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    if self.neighborhood_faulted_mask(coord) != 0 {
                        self.cleanup_faulted_physics_demand(coord);
                        any_faulted = true;
                        continue;
                    }
                    if self.is_l0_known_surface_free(coord) {
                        continue;
                    }
                    maybe_surface.push(coord);
                }
            }
        }

        if any_faulted {
            let mut keep = HashSet::new();
            for &coord in &maybe_surface {
                if self.walk_l0_demand.contains(&coord) {
                    keep.insert(coord);
                }
            }
            let prev = std::mem::replace(&mut self.walk_l0_demand, keep);
            for old in prev {
                if !self.walk_l0_demand.contains(&old) {
                    self.release_l0_collision_with_mask(old, PHYSICS_HOLD_WALK);
                }
            }
            return AabbCollisionReadiness::Faulted;
        }

        let mut next_demand = HashSet::with_capacity(maybe_surface.len());
        let mut need_dispatch = false;
        let mut need_sort_gen = false;
        let mut any_loading = false;

        for coord in maybe_surface {
            next_demand.insert(coord);
            match self.retain_l0_collision_deferred(
                coord,
                PHYSICS_HOLD_WALK,
                &mut need_dispatch,
                &mut need_sort_gen,
            ) {
                AabbCollisionReadiness::Faulted => {
                    next_demand.remove(&coord);
                    any_faulted = true;
                }
                AabbCollisionReadiness::Loading => {
                    any_loading = true;
                }
                AabbCollisionReadiness::Ready => {}
            }
        }

        let prev = std::mem::replace(&mut self.walk_l0_demand, next_demand);
        for old in prev {
            if !self.walk_l0_demand.contains(&old) {
                self.release_l0_collision_with_mask(old, PHYSICS_HOLD_WALK);
            }
        }

        if need_sort_gen {
            self.sort_pending_gen();
        }
        if need_dispatch {
            let mut pending = std::mem::take(&mut self.pending_events);
            if self.dispatch_pending(&mut pending) {
                self.flush_ready_transitions(&mut pending);
            }
            self.pending_events = pending;
        }

        if any_faulted {
            return AabbCollisionReadiness::Faulted;
        }
        if !any_loading && !need_dispatch {
            return AabbCollisionReadiness::Ready;
        }

        // 派发期间可能同步到后台新故障并清理 walk_l0_demand 中的唯一条目；
        // 必须按完整原始扫掠区块范围重判最终三态，绝不可仅遍历残留持有集导致空集误报 Ready。
        self.evaluate_aabb_chunks_readiness_and_cleanup_faults(min_c, max_c)
    }

    pub(super) fn evaluate_aabb_chunks_readiness_and_cleanup_faults(
        &mut self,
        min_c: [i64; 3],
        max_c: [i64; 3],
    ) -> AabbCollisionReadiness {
        let mut still_loading = false;
        let mut post_faulted = Vec::new();
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    match self.chunk_collision_readiness(coord) {
                        AabbCollisionReadiness::Faulted => post_faulted.push(coord),
                        AabbCollisionReadiness::Loading => still_loading = true,
                        AabbCollisionReadiness::Ready => {}
                    }
                }
            }
        }
        if !post_faulted.is_empty() {
            for coord in post_faulted {
                self.cleanup_faulted_physics_demand(coord);
            }
            return AabbCollisionReadiness::Faulted;
        }
        if still_loading {
            AabbCollisionReadiness::Loading
        } else {
            AabbCollisionReadiness::Ready
        }
    }

    /// 供步行/飞行模式共用的瞄准射线查询与按需 `L0` 碰撞供给（按精确悬挑包围盒进入距离由近到远严格遍历）：
    ///
    /// - 沿射线跳过权威确证无表面（纯空气/均匀纯水且无未折叠脏表面与故障）的区块；
    /// - 遇到未就绪的可能有表面近墙或磁盘读取故障块时，在其进入距离 `t_enter_m` 处立即截断，
    ///   拒绝采纳任何位于截断点之后的远墙命中（杜绝隔着未就绪近墙误选后墙）；
    /// - 对正常未就绪近墙触发与步行共享的按需 `L0` 碰撞供给，且绝不触发视觉 `LodTree` 细分或 GPU 切换；
    /// - 离开当前射线覆盖范围的区块立即释放射线保活位（不影响步行或手动保活位）。
    pub fn raycast_aim(
        &mut self,
        origin_m: [f32; 3],
        dir: [f32; 3],
        max_dist_m: f32,
    ) -> AimRaycastOutcome {
        let _ = self.sync_storage_faults_into_pending();
        let Some((norm_dir, inv_dir)) = normalize_ray(origin_m, dir, max_dist_m) else {
            self.clear_raycast_collision_demand();
            return AimRaycastOutcome {
                hit: None,
                readiness: AabbCollisionReadiness::Ready,
            };
        };
        self.drain_ready_worker_results_into_pending();

        let fault_count_before = self.faulted_chunks.len();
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

            if self.neighborhood_faulted_mask(coord) != 0 {
                self.cleanup_faulted_physics_demand(coord);
                if t_enter_m < cutoff_dist {
                    cutoff_dist = t_enter_m;
                    cutoff_state = AabbCollisionReadiness::Faulted;
                } else if (t_enter_m - cutoff_dist).abs() <= f32::EPSILON {
                    cutoff_state = AabbCollisionReadiness::Faulted;
                }
                limit_dist = limit_dist.min(cutoff_dist);
                continue;
            }

            if self.is_l0_known_surface_free(coord) {
                continue;
            }

            match self.retain_l0_collision_with_mask(coord, PHYSICS_HOLD_RAYCAST) {
                AabbCollisionReadiness::Faulted => {
                    if t_enter_m < cutoff_dist {
                        cutoff_dist = t_enter_m;
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    } else if (t_enter_m - cutoff_dist).abs() <= f32::EPSILON {
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    }
                    limit_dist = limit_dist.min(cutoff_dist);
                }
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
                        .collider
                        .raycast_chunk(coord, origin_m, norm_dir, inv_dir, limit_dist)
                        && best_hit.is_none_or(|prev| hit.distance < prev.distance)
                    {
                        best_hit = Some(hit);
                        limit_dist = limit_dist.min(hit.distance);
                    }
                }
            }
        }

        // 若本轮派发期间同步到新的后台存储故障，复核截断点之前沿途块，防止早先跳过的近端块已转故障。
        if self.faulted_chunks.len() > fault_count_before {
            for &(t_enter_m, coord) in &candidates {
                if t_enter_m > limit_dist {
                    break;
                }
                if self.neighborhood_faulted_mask(coord) != 0 {
                    self.cleanup_faulted_physics_demand(coord);
                    next_demand.remove(&coord);
                    if t_enter_m < cutoff_dist {
                        cutoff_dist = t_enter_m;
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    } else if (t_enter_m - cutoff_dist).abs() <= f32::EPSILON {
                        cutoff_state = AabbCollisionReadiness::Faulted;
                    }
                    limit_dist = limit_dist.min(cutoff_dist);
                }
            }
        }

        let prev = std::mem::replace(&mut self.raycast_l0_demand, next_demand);
        for old in prev {
            if !self.raycast_l0_demand.contains(&old) {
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

    /// 判断单个 `L0` 区块在当前查询下的权威几何就绪三态（完全独立于视觉 `LodTree` 层级、2:1 平衡与 GPU 交付）：
    ///
    /// - 自身或其 `3×3×3` 邻域存在不可读故障块时恒定返回 `AabbCollisionReadiness::Faulted`（最高优先级）；
    /// - 已安装完整有效 `L0` 共享几何且无待构网/在途重算任务时返回 `AabbCollisionReadiness::Ready`；
    /// - 权威数据确证绝对无表面（纯空气/均匀纯水且 27 邻域无未折叠脏表面与故障）时返回 `AabbCollisionReadiness::Ready`；
    /// - 其余可能含表面或仍待加载/构网的区块返回 `AabbCollisionReadiness::Loading`。
    #[must_use]
    pub fn chunk_collision_readiness(&self, coord: ChunkCoord) -> AabbCollisionReadiness {
        if self.neighborhood_faulted_mask(coord) != 0 {
            return AabbCollisionReadiness::Faulted;
        }
        if self.is_l0_slot_complete_and_valid(coord)
            && !self.needs_mesh.contains(&coord)
            && !self.ready_mesh.contains(&coord)
            && !self.in_flight_mesh.contains_key(&coord)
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

    /// 针对给定世界坐标轴对齐包围盒（含跨块悬挑余量）返回局部碰撞三态就绪结果。
    ///
    /// 若有限包围盒同时覆盖正常加载中区块（含 `view.is_none()` 尚未建立视锥）与故障块，
    /// 故障态具有最高优先级并立即返回 `AabbCollisionReadiness::Faulted`；非有限坐标返回 `Loading`。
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
        let mut any_loading = false;
        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    match self.chunk_collision_readiness(ChunkCoord::new(cx, cy, cz)) {
                        AabbCollisionReadiness::Faulted => return AabbCollisionReadiness::Faulted,
                        AabbCollisionReadiness::Loading => any_loading = true,
                        AabbCollisionReadiness::Ready => {}
                    }
                }
            }
        }
        if any_loading {
            AabbCollisionReadiness::Loading
        } else {
            AabbCollisionReadiness::Ready
        }
    }

    /// 仅针对给定世界坐标轴对齐包围盒（含跨块悬挑余量）覆盖的空间区块集合判定局部碰撞是否全部就绪。
    #[must_use]
    pub fn is_aabb_collision_ready(&self, min_m: [f32; 3], max_m: [f32; 3]) -> bool {
        self.aabb_collision_readiness(min_m, max_m).is_ready()
    }

    #[inline]
    fn sync_l0_collider(&mut self, coord: ChunkCoord, geom: &Arc<SurfaceGeometry>) {
        self.collider.upsert(coord, Arc::clone(geom));
    }

    #[inline]
    fn has_active_surface_dirty_in_neighborhood(&self, coord: ChunkCoord) -> bool {
        if self.active_surface_dirty_l0.is_empty() {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz)
                        && self.active_surface_dirty_l0.contains(&nb)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// 判定指定 `L0` 区块是否已被权威数据确证绝对无固体表面（纯空气或均匀纯水，且 27 邻域无故障、无固体表面脏变更）。
    ///
    /// 该判定完全独立于视觉 `LodTree` 节点层级与交付状态，且不受纯液体列变化干扰；故意不将均匀纯实心岩（`AlwaysSolid`）
    /// 归入无表面快路径，保持数据语义区分，不在此处预裁实心内部脱困策略。
    fn is_l0_known_surface_free(&self, coord: ChunkCoord) -> bool {
        if self.neighborhood_faulted_mask(coord) != 0
            || self.has_active_surface_dirty_in_neighborhood(coord)
            || self.collider.contains(coord)
        {
            return false;
        }
        matches!(
            self.generator.classify_lod_node(LodCoord::l0(coord)),
            RegionClass::AlwaysAir | RegionClass::AlwaysWater
        )
    }

    pub(super) fn authoritative_complete_stamp(
        &self,
        coord: ChunkCoord,
    ) -> Option<L0GeometryStamp> {
        if self.neighborhood_faulted_mask(coord) != 0 {
            return None;
        }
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
        self.l0_geometries
            .get(&coord)
            .is_some_and(|slot| self.is_l0_stamp_complete_and_valid(coord, slot.stamp))
    }

    /// 校验暂存在 `staged_meshes` 中的 `L0` 网格在放行前是否仍未因编辑或故障而过期。
    pub(super) fn is_staged_l0_valid(&self, coord: ChunkCoord) -> bool {
        if self.pruned_visual_l0.contains(&coord) {
            return self.is_l0_deep_interior_pruned(coord);
        }
        let lod = LodCoord::l0(coord);
        if let Some(&mode @ crate::worldgen::TerrainFieldMode::MacroShell { .. }) =
            self.staged_lod_modes.get(&lod)
        {
            return self.desired_lod_field_mode(lod) == mode
                && self.use_l0_macro_shell_mesh(coord)
                && !self.needs_mesh.contains(&coord)
                && !self.ready_mesh.contains(&coord)
                && !self.in_flight_mesh.contains_key(&coord);
        }
        let current_visual = if self.neighborhood_faulted_mask(coord) != 0 {
            self.fault_degraded_visual_revs.get(&coord) == Some(&self.surface_input_rev(coord))
        } else {
            self.is_l0_slot_complete_and_valid(coord)
        };
        current_visual
            && !self.needs_mesh.contains(&coord)
            && !self.ready_mesh.contains(&coord)
            && !self.in_flight_mesh.contains_key(&coord)
    }

    pub(super) fn has_valid_physics_l0(&self, coord: ChunkCoord) -> bool {
        self.physics_l0_demand.contains_key(&coord)
            && self.l0_geometries.get(&coord).is_some_and(|slot| {
                slot.physics_held && self.is_l0_stamp_complete_and_valid(coord, slot.stamp)
            })
    }

    pub(super) fn try_reuse_complete_l0_geometry(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<(Arc<SurfaceGeometry>, L0GeometryStamp)> {
        let expected = self.authoritative_complete_stamp(coord)?;
        if let Some(slot) = self.l0_geometries.get(&coord)
            && slot.stamp == expected
        {
            return Some((Arc::clone(&slot.geometry), slot.stamp));
        }
        self.mesh_cache
            .get_l0(coord, expected)
            .map(|geom| (geom, expected))
    }

    /// 唯一写入可信共享槽 `l0_geometries` 与 `WorldCollider` 的出口（仅接收完整 27 邻域健康权威结果）。
    pub(super) fn install_complete_l0_slot(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
        visual_held: bool,
        physics_held: bool,
    ) {
        debug_assert_eq!(self.neighborhood_faulted_mask(coord), 0);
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
        self.sync_l0_collider(coord, geom);
    }

    pub(super) fn install_physics_reused_l0(
        &mut self,
        coord: ChunkCoord,
        geom: &Arc<SurfaceGeometry>,
        stamp: L0GeometryStamp,
    ) {
        let lod = LodCoord::l0(coord);
        let prev_visual_same = self.l0_geometries.get(&coord).is_some_and(|slot| {
            slot.visual_held && slot.stamp == stamp && Arc::ptr_eq(&slot.geometry, geom)
        });
        let needs_visual = self.is_desired(lod)
            || self.delivered[0].contains(&coord)
            || self.staged_meshes.contains_key(&lod);

        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        self.fault_degraded_visual_revs.remove(&coord);
        self.install_complete_l0_slot(coord, geom, stamp, prev_visual_same || needs_visual, true);

        if !needs_visual || prev_visual_same {
            return;
        }

        if !self.pending_events.is_empty() {
            self.pending_events.retain(
                |ev| !matches!(ev, WorldEvent::MeshReady { coord: ev_lod, .. } if *ev_lod == lod),
            );
        }
        let mut pending = std::mem::take(&mut self.pending_events);
        if self.deliver_l0_visual_event(coord, Arc::clone(geom), &mut pending) {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;
    }

    pub(super) fn release_visual_l0_geometry(&mut self, coord: ChunkCoord) {
        if self.delivered[0].contains(&coord)
            || self.staged_meshes.contains_key(&LodCoord::l0(coord))
        {
            return;
        }
        self.release_visual_full_l0_slot(coord);
    }

    /// 显式解除视觉侧对 `Full` L0 共享槽位（`l0_geometries` 与 `collider`）的持有。
    /// 用于视觉卸载，以及 `L0` 仍留在 Cut 但切换至深腹剪枝空壳或 `MacroShell` 视觉路径时清理旧 `Full` 碰撞槽。
    pub(super) fn release_visual_full_l0_slot(&mut self, coord: ChunkCoord) {
        self.fault_degraded_visual_revs.remove(&coord);
        let Some(slot) = self.l0_geometries.get_mut(&coord) else {
            let _ = self.collider.remove_geometry(coord);
            return;
        };
        slot.visual_held = false;
        if slot.physics_held {
            let stamp = slot.stamp;
            if self.is_l0_stamp_complete_and_valid(coord, stamp) {
                return;
            }
            // 视觉卸载时物理仍在保活，但原槽位已过期或邻域故障：移除过期槽并走统一单飞重建或故障清理。
            self.l0_geometries.remove(&coord);
            let _ = self.collider.remove_geometry(coord);
            if self.neighborhood_faulted_mask(coord) != 0 {
                self.cleanup_faulted_physics_demand(coord);
            } else {
                self.schedule_l0_mesh(coord, true);
            }
            return;
        }
        let removed = self
            .l0_geometries
            .remove(&coord)
            .expect("方才已确认存在该共享几何槽位");
        let _ = self.collider.remove_geometry(coord);
        if self.authoritative_complete_stamp(coord) == Some(removed.stamp) {
            self.mesh_cache
                .insert_l0(coord, removed.stamp, removed.geometry);
        }
    }

    pub(super) fn cleanup_faulted_physics_demand(&mut self, coord: ChunkCoord) {
        self.physics_l0_demand.remove(&coord);
        self.walk_l0_demand.remove(&coord);
        self.raycast_l0_demand.remove(&coord);
        self.priority_l0_mesh.remove(&coord);
        self.l0_geometries.remove(&coord);
        let _ = self.collider.remove_geometry(coord);
        if !self.lod_tree.contains_l0(coord) {
            self.in_flight_mesh.remove(&coord);
            self.cancel_l0_mesh(coord);
        }
    }
}
