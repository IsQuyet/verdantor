//! 节点视觉交付版本键（`DeliveryKey`）与单一权威对账判定。
//!
//! # Why / Purpose
//! 将每个节点（视觉 `L0` 或粗尺度 `L1..=L4`）的有效视觉版本收束为不可分割的 [`DeliveryKey`]，
//! 使调度、原子换挡放行/回滚、编辑同步与空间探针共用同一份目标键计算与匹配条件，
//! 从数据结构上消除状态失步与历史旧载荷覆写。

use std::sync::Arc;

use mesher::{SurfaceGeometry, TransitionSpec};

use super::WorldStreamer;
use crate::mesh_cache::L0GeometryStamp;
use voxel::LodCoord;

/// 单个 LOD 节点（视觉 `L0` 或粗尺度 `L1..=L4`）的不可分割视觉交付版本键。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::streamer) enum DeliveryKey {
    /// 视觉 `L0` 完整 `3×3×3` 权威邻域共享几何态（与 `l0_geometries` / `WorldCollider` 同步）。
    L0Full { input_rev: u64 },
    /// 粗尺度节点（`L1..=L4`）的完整交付键：过渡面规格与单调内容代次不可分割。
    ///
    /// `content_rev` 初始为 `0`，每次体素编辑触及该粗节点采样带时严格单调递增，刷新消费后
    /// 仍保留最新代次而不回退，从类型与等价关系上杜绝历史旧载荷覆盖更新代次。
    Coarse {
        spec: TransitionSpec,
        content_rev: u64,
    },
}

impl DeliveryKey {
    #[inline]
    pub(in crate::streamer) const fn coarse(spec: TransitionSpec, content_rev: u64) -> Self {
        Self::Coarse { spec, content_rev }
    }

    /// 全系统唯一交付键匹配判定（共用覆盖 `delivered`、`staged`、`in_flight` 与回滚条目）：
    /// 所有变体均要求严格全字段相等（粗节点须过渡面规格与权威内容代次逐位一致；
    /// 视觉 `L0` 节点须输入版本号完全一致），绝不放行落后内容代次的历史载荷。
    #[inline]
    pub(in crate::streamer) fn satisfies(self, target: Self) -> bool {
        self == target
    }

    #[inline]
    pub(in crate::streamer) const fn coarse_spec(self) -> Option<TransitionSpec> {
        match self {
            Self::Coarse { spec, .. } => Some(spec),
            Self::L0Full { .. } => None,
        }
    }

    #[inline]
    pub(in crate::streamer) const fn coarse_content_rev(self) -> Option<u64> {
        match self {
            Self::Coarse { content_rev, .. } => Some(content_rev),
            Self::L0Full { .. } => None,
        }
    }
}

/// 单个已在屏（`delivered`）节点的权威视觉状态条目。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::streamer) struct DeliveredNode {
    pub(in crate::streamer) key: DeliveryKey,
    pub(in crate::streamer) non_empty: bool,
}

impl DeliveredNode {
    #[inline]
    pub(in crate::streamer) const fn new(key: DeliveryKey, non_empty: bool) -> Self {
        Self { key, non_empty }
    }
}

/// 单个等待原子换挡栅栏（`staged_meshes`）的暂存网格条目（网格与完整交付键不可分割）。
#[derive(Debug, Clone)]
pub(in crate::streamer) struct StagedNode {
    pub(in crate::streamer) geometry: Arc<SurfaceGeometry>,
    pub(in crate::streamer) key: DeliveryKey,
}

impl WorldStreamer {
    /// 全系统唯一权威的目标交付键计算入口：调度、过渡放行、编辑折叠与探针共用同一定义。
    #[inline]
    pub(in crate::streamer) fn desired_delivery_key(&self, lod: LodCoord) -> DeliveryKey {
        if lod.level == 0 {
            DeliveryKey::L0Full {
                input_rev: self.surface_input_rev(lod.coord),
            }
        } else {
            DeliveryKey::coarse(
                self.scheduling.lod_tree().transition_spec(lod),
                self.residency.lod_overlay().content_rev(lod),
            )
        }
    }

    #[inline]
    pub(in crate::streamer) fn delivered_node(&self, lod: LodCoord) -> Option<DeliveredNode> {
        self.delivery.delivered_node(lod)
    }

    #[inline]
    pub(in crate::streamer) fn delivered_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.delivered_node(lod).map(|n| n.key)
    }

    #[inline]
    pub(in crate::streamer) fn delivered_spec(&self, lod: LodCoord) -> Option<TransitionSpec> {
        self.delivered_key(lod).and_then(DeliveryKey::coarse_spec)
    }

    #[inline]
    pub(in crate::streamer) fn delivered_non_empty(&self, lod: LodCoord) -> bool {
        self.delivered_node(lod).is_some_and(|n| n.non_empty)
    }

    #[inline]
    pub(in crate::streamer) fn staged_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.delivery.staged_key(lod)
    }

    #[inline]
    pub(in crate::streamer) fn in_flight_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        if lod.level == 0 {
            self.scheduling.in_flight_mesh_key(lod.coord)
        } else {
            self.scheduling.in_flight_lod_key(lod)
        }
    }

    /// 校验 `L0Full` 交付键在共享几何槽位中仍有完整未过期印记支撑。
    #[inline]
    pub(in crate::streamer) fn is_key_backed(&self, lod: LodCoord, key: DeliveryKey) -> bool {
        match key {
            DeliveryKey::L0Full { input_rev } => self
                .physics
                .slot_matches_stamp(lod.coord, L0GeometryStamp::new(input_rev)),
            DeliveryKey::Coarse { .. } => true,
        }
    }

    /// 判定节点已在屏的交付键是否严格满足当前目标键（含 `L0Full` 共享槽印记校验）。
    #[inline]
    pub(in crate::streamer) fn is_delivered_key_current(&self, lod: LodCoord) -> bool {
        let target = self.desired_delivery_key(lod);
        self.delivered_key(lod)
            .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k))
    }

    /// 判定节点暂存网格的交付键是否严格满足当前目标键（含 `L0Full` 共享槽印记校验）。
    #[inline]
    pub(in crate::streamer) fn is_staged_key_current(&self, lod: LodCoord) -> bool {
        let target = self.desired_delivery_key(lod);
        self.staged_key(lod)
            .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k))
    }

    /// 统一放行校验：暂存网格不仅交付键匹配当前目标，且 `L0` 不存在排队/在途重算。
    #[inline]
    pub(in crate::streamer) fn is_staged_current(&self, lod: LodCoord) -> bool {
        let Some(staged_key) = self.staged_key(lod) else {
            return false;
        };
        let target = self.desired_delivery_key(lod);
        if !staged_key.satisfies(target) || !self.is_key_backed(lod, staged_key) {
            return false;
        }
        if lod.level == 0 {
            !self.scheduling.has_pending_l0_mesh(lod.coord)
        } else {
            true
        }
    }

    /// 判定节点后台在途构网任务是否严格匹配当前目标交付键。
    #[inline]
    pub(in crate::streamer) fn is_in_flight_key_current(&self, lod: LodCoord) -> bool {
        let target = self.desired_delivery_key(lod);
        self.in_flight_key(lod).is_some_and(|k| k.satisfies(target))
    }

    /// 判定节点是否已在屏或暂存中持有满足 `target` 的有效视觉版本。
    #[inline]
    pub(in crate::streamer) fn is_delivered_or_staged_matching(
        &self,
        lod: LodCoord,
        target: DeliveryKey,
    ) -> bool {
        let delivered_ok = self
            .delivered_key(lod)
            .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k));
        let staged_ok = self
            .staged_key(lod)
            .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k));
        delivered_ok || staged_ok
    }

    #[inline]
    pub(in crate::streamer) fn remove_staged_and_release_l0(&mut self, lod: LodCoord) {
        if self.delivery.remove_staged(lod).is_some() && lod.level == 0 {
            self.release_visual_l0_geometry(lod.coord);
        }
    }

    #[cfg(test)]
    pub(in crate::streamer) fn delivered_coarse_specs(
        &self,
    ) -> std::collections::HashMap<LodCoord, TransitionSpec> {
        self.delivery.delivered_coarse_specs()
    }
}
