//! 节点视觉交付版本键（`DeliveryKey`）与单一权威对账判定。
//!
//! 视觉 `L0` 输入版本号直接取自 `world::VoxelWorld::surface_input_rev`；粗节点过渡面规格
//! 取自视觉 `LodTree`，内容代次由本地粗刷新追踪器单调递增，避免旧异步回包覆盖新编辑。

use std::sync::Arc;

use mesher::TransitionSpec;
use voxel::LodCoord;
use world::VoxelWorld;

use super::{VisualStreamer, volume_state::NodeVolumeTag};
use crate::mesh_pack::PackedTerrainMesh;

/// 单个 LOD 节点（视觉 `L0` 或粗尺度 `L1..=L4`）的不可分割视觉交付版本键。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::visual_streamer) enum DeliveryKey {
    /// 视觉 `L0` 完整 `3×3×3` 权威邻域快照版本与体积状态印记。
    L0Full {
        input_rev: u64,
        volume_tag: NodeVolumeTag,
    },
    /// 粗尺度节点（`L1..=L4`）的过渡面规格、单调内容代次与体积状态印记。
    Coarse {
        spec: TransitionSpec,
        content_rev: u64,
        volume_tag: NodeVolumeTag,
    },
}

impl DeliveryKey {
    #[inline]
    pub(in crate::visual_streamer) const fn coarse(
        spec: TransitionSpec,
        content_rev: u64,
        volume_tag: NodeVolumeTag,
    ) -> Self {
        Self::Coarse {
            spec,
            content_rev,
            volume_tag,
        }
    }

    #[inline]
    pub(in crate::visual_streamer) fn satisfies(self, target: Self) -> bool {
        self == target
    }

    #[inline]
    pub(in crate::visual_streamer) const fn coarse_spec(self) -> Option<TransitionSpec> {
        match self {
            Self::Coarse { spec, .. } => Some(spec),
            Self::L0Full { .. } => None,
        }
    }

    #[inline]
    pub(in crate::visual_streamer) const fn coarse_content_rev(self) -> Option<u64> {
        match self {
            Self::Coarse { content_rev, .. } => Some(content_rev),
            Self::L0Full { .. } => None,
        }
    }
}

/// 单个已在屏（`delivered`）节点的视觉状态条目。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::visual_streamer) struct DeliveredNode {
    pub(in crate::visual_streamer) key: DeliveryKey,
    pub(in crate::visual_streamer) non_empty: bool,
}

impl DeliveredNode {
    #[inline]
    pub(in crate::visual_streamer) const fn new(key: DeliveryKey, non_empty: bool) -> Self {
        Self { key, non_empty }
    }
}

/// 单个等待原子换挡栅栏（`staged_meshes`）的暂存网格条目。
#[derive(Debug, Clone)]
pub(in crate::visual_streamer) struct StagedNode {
    pub(in crate::visual_streamer) mesh: Option<Arc<PackedTerrainMesh>>,
    pub(in crate::visual_streamer) key: DeliveryKey,
}

impl VisualStreamer {
    /// 全系统唯一视觉目标交付键计算入口（只读引用 `VoxelWorld` 权威表面输入版本）。
    #[inline]
    pub(in crate::visual_streamer) fn desired_delivery_key(
        &self,
        world: &VoxelWorld,
        lod: LodCoord,
    ) -> DeliveryKey {
        if lod.level == 0 {
            DeliveryKey::L0Full {
                input_rev: world.surface_input_rev(lod.coord),
                volume_tag: self.node_volume_tag(world, lod),
            }
        } else {
            DeliveryKey::coarse(
                self.scheduling.lod_tree().transition_spec(lod),
                self.residency.coarse_content_rev(lod),
                self.node_volume_tag(world, lod),
            )
        }
    }

    #[inline]
    pub(in crate::visual_streamer) fn delivered_node(
        &self,
        lod: LodCoord,
    ) -> Option<DeliveredNode> {
        self.delivery.delivered_node(lod)
    }

    #[inline]
    pub(in crate::visual_streamer) fn delivered_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.delivered_node(lod).map(|n| n.key)
    }

    #[inline]
    pub(in crate::visual_streamer) fn delivered_spec(
        &self,
        lod: LodCoord,
    ) -> Option<TransitionSpec> {
        self.delivered_key(lod).and_then(DeliveryKey::coarse_spec)
    }

    #[inline]
    pub(in crate::visual_streamer) fn delivered_non_empty(&self, lod: LodCoord) -> bool {
        self.delivered_node(lod).is_some_and(|n| n.non_empty)
    }

    #[inline]
    pub(in crate::visual_streamer) fn staged_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.delivery.staged_key(lod)
    }

    #[inline]
    pub(in crate::visual_streamer) fn in_flight_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        if lod.level == 0 {
            self.scheduling.in_flight_mesh_key(lod.coord)
        } else {
            self.scheduling.in_flight_lod_key(lod)
        }
    }

    #[inline]
    pub(in crate::visual_streamer) fn is_delivered_key_current(
        &self,
        world: &VoxelWorld,
        lod: LodCoord,
    ) -> bool {
        let target = self.desired_delivery_key(world, lod);
        self.delivered_key(lod).is_some_and(|k| k.satisfies(target))
    }

    #[inline]
    pub(in crate::visual_streamer) fn is_staged_key_current(
        &self,
        world: &VoxelWorld,
        lod: LodCoord,
    ) -> bool {
        let target = self.desired_delivery_key(world, lod);
        self.staged_key(lod).is_some_and(|k| k.satisfies(target))
    }

    /// 统一放行校验：暂存网格交付键匹配当前目标，且 `L0` 不存在排队/在途重算。
    #[inline]
    pub(in crate::visual_streamer) fn is_staged_current(
        &self,
        world: &VoxelWorld,
        lod: LodCoord,
    ) -> bool {
        let Some(staged_key) = self.staged_key(lod) else {
            return false;
        };
        let target = self.desired_delivery_key(world, lod);
        if !staged_key.satisfies(target) {
            return false;
        }
        if lod.level == 0 {
            !self.scheduling.has_pending_l0_mesh(lod.coord)
        } else {
            true
        }
    }

    #[inline]
    pub(in crate::visual_streamer) fn is_in_flight_key_current(
        &self,
        world: &VoxelWorld,
        lod: LodCoord,
    ) -> bool {
        let target = self.desired_delivery_key(world, lod);
        self.in_flight_key(lod).is_some_and(|k| k.satisfies(target))
    }

    #[inline]
    pub(in crate::visual_streamer) fn is_delivered_or_staged_matching(
        &self,
        lod: LodCoord,
        target: DeliveryKey,
    ) -> bool {
        let delivered_ok = self.delivered_key(lod).is_some_and(|k| k.satisfies(target));
        let staged_ok = self.staged_key(lod).is_some_and(|k| k.satisfies(target));
        delivered_ok || staged_ok
    }

    #[inline]
    pub(in crate::visual_streamer) fn remove_staged(&mut self, lod: LodCoord) {
        let _ = self.delivery.remove_staged(lod);
    }
}
