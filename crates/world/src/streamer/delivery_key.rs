//! 节点视觉交付版本键（`DeliveryKey`）与单一权威对账判定。
//!
//! # Why / Purpose
//! 取代原先分散在 `WorldStreamer` 中的多张平行 `HashMap`/`HashSet`（`delivered_lod_specs`、
//! `delivered_lod_modes`、`delivered_non_empty_lod`、`delivered_non_empty_l0_shell`、
//! `pruned_visual_l0`、`fault_degraded_visual_revs`、`staged_lod_specs`、`staged_lod_modes`、
//! `staged_lod_refresh_revs` 及回滚附表），将每个节点（视觉 `L0` 或粗尺度 `L1..=L4`）的有效视觉版本
//! 收束为不可分割的 [`DeliveryKey`]，使调度、原子换挡放行/回滚、编辑同步折叠与空间探针共用
//! 同一份目标键计算与匹配条件，从数据结构上消除状态失步与漏清。

use std::sync::Arc;

use mesher::{SurfaceGeometry, TransitionSpec};
use voxel::ChunkCoord;

use super::{MeshSwapBatch, WorldEvent, WorldStreamer};
use crate::{
    lod::LodCoord, lod_overlay::LodRefreshState, mesh_cache::L0GeometryStamp,
    worldgen::TerrainFieldMode,
};

/// 单个 LOD 节点（视觉 `L0` 或粗尺度 `L1..=L4`）的不可分割视觉交付版本键。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::streamer) enum DeliveryKey {
    /// 视觉 `L0` 深腹剪枝纯视觉跳过态（零生成、零构网、零碰撞槽，恒定空网格）。
    L0Pruned { field_mode: TerrainFieldMode },
    /// 视觉 `L0` 远景宏壳纯表壳构网态（无 3×3×3 供给闭包，不入共享碰撞槽）。
    L0MacroShell { field_mode: TerrainFieldMode },
    /// 视觉 `L0` 完整 `3×3×3` 健康权威邻域共享几何态（与 `l0_geometries` / `WorldCollider` 同步）。
    L0Full { input_rev: u64 },
    /// 视觉 `L0` 自身故障或邻域故障降级视觉态（绝不入 `l0_geometries` / `WorldCollider` / `mesh_cache`）。
    L0FaultDegraded { input_rev: u64 },
    /// 粗尺度节点（`L1..=L4`）的完整交付键：场求值域、过渡面规格与单调内容代次不可分割。
    ///
    /// `content_rev` 初始为 `0`，每次体素编辑触及该粗节点采样带时严格单调递增，刷新消费后
    /// 仍保留最新代次而不回退，从类型与等价关系上杜绝历史旧载荷覆盖更新代次。
    Coarse {
        field_mode: TerrainFieldMode,
        spec: TransitionSpec,
        content_rev: u64,
    },
}

impl DeliveryKey {
    #[inline]
    pub(in crate::streamer) const fn coarse(
        field_mode: TerrainFieldMode,
        spec: TransitionSpec,
        content_rev: u64,
    ) -> Self {
        Self::Coarse {
            field_mode,
            spec,
            content_rev,
        }
    }

    /// 全系统唯一交付键匹配判定（共用覆盖 `delivered`、`staged`、`in_flight` 与回滚条目）：
    /// 所有变体均要求严格全字段相等（粗节点须场求值域、过渡面规格与权威内容代次三者逐位一致；
    /// 视觉 `L0` 节点须变体及其场模式或输入版本号完全一致），绝不放行落后内容代次的历史载荷。
    #[inline]
    pub(in crate::streamer) fn satisfies(self, target: Self) -> bool {
        self == target
    }

    #[inline]
    pub(in crate::streamer) const fn field_mode(self) -> TerrainFieldMode {
        match self {
            Self::L0Pruned { field_mode }
            | Self::L0MacroShell { field_mode }
            | Self::Coarse { field_mode, .. } => field_mode,
            Self::L0Full { .. } | Self::L0FaultDegraded { .. } => TerrainFieldMode::Full,
        }
    }

    #[inline]
    pub(in crate::streamer) const fn coarse_spec(self) -> Option<TransitionSpec> {
        match self {
            Self::Coarse { spec, .. } => Some(spec),
            _ => None,
        }
    }

    #[inline]
    pub(in crate::streamer) const fn coarse_content_rev(self) -> Option<u64> {
        match self {
            Self::Coarse { content_rev, .. } => Some(content_rev),
            _ => None,
        }
    }

    #[inline]
    pub(in crate::streamer) const fn is_l0_pruned(self) -> bool {
        matches!(self, Self::L0Pruned { .. })
    }

    #[inline]
    pub(in crate::streamer) const fn is_l0_macro_shell(self) -> bool {
        matches!(self, Self::L0MacroShell { .. })
    }

    #[inline]
    pub(in crate::streamer) const fn is_l0_fault_degraded(self) -> bool {
        matches!(self, Self::L0FaultDegraded { .. })
    }

    #[inline]
    pub(in crate::streamer) const fn with_coarse_field_mode(
        self,
        field_mode: TerrainFieldMode,
    ) -> Self {
        match self {
            Self::Coarse {
                spec, content_rev, ..
            } => Self::Coarse {
                field_mode,
                spec,
                content_rev,
            },
            other => other,
        }
    }

    #[inline]
    pub(in crate::streamer) const fn with_coarse_spec_and_mode(
        self,
        spec: TransitionSpec,
        field_mode: TerrainFieldMode,
    ) -> Self {
        match self {
            Self::Coarse { content_rev, .. } => Self::Coarse {
                field_mode,
                spec,
                content_rev,
            },
            other => other,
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

/// `MeshSwap` 卸载或覆盖原在屏节点时的完整交付前快照，供未发出批次原样回滚。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::streamer) struct SwapUnloadRollback {
    pub(in crate::streamer) delivered: DeliveredNode,
    pub(in crate::streamer) refresh: Option<LodRefreshState>,
}

/// `MeshSwap` 安装项的完整构建交付键，以及（若是原地更新，如 `UpdateSpec`）覆盖前的旧在屏快照。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::streamer) struct SwapInstallRollback {
    pub(in crate::streamer) key: DeliveryKey,
    pub(in crate::streamer) prev_delivered: Option<SwapUnloadRollback>,
}

/// 单笔滞留在 `pending_events` 中尚未发给客户端的 `MeshSwap` 的完整回滚记录。
#[derive(Debug, Clone)]
pub(in crate::streamer) struct PendingSwapRollback {
    pub(in crate::streamer) unload: Vec<(LodCoord, SwapUnloadRollback)>,
    pub(in crate::streamer) install: Vec<(LodCoord, SwapInstallRollback)>,
}

impl PendingSwapRollback {
    pub(in crate::streamer) fn matches_batch(&self, batch: &MeshSwapBatch) -> bool {
        self.unload.len() == batch.unload.len()
            && self.install.len() == batch.install.len()
            && self
                .unload
                .iter()
                .zip(&batch.unload)
                .all(|((a, _), b)| a == b)
            && self
                .install
                .iter()
                .zip(&batch.install)
                .all(|((a, _), (b, _))| a == b)
    }

    pub(in crate::streamer) fn references_rollback_delivered(&self, lod: LodCoord) -> bool {
        self.unload.iter().any(|&(u, _)| u == lod)
            || self
                .install
                .iter()
                .any(|&(c, meta)| c == lod && meta.prev_delivered.is_some())
    }

    pub(in crate::streamer) fn max_lod_level(&self) -> u8 {
        let unload_max = self.unload.iter().map(|&(u, _)| u.level).max().unwrap_or(0);
        let install_max = self
            .install
            .iter()
            .filter(|(_, meta)| meta.prev_delivered.is_some())
            .map(|&(c, _)| c.level)
            .max()
            .unwrap_or(0);
        unload_max.max(install_max)
    }
}

/// 暂存在 `WorldStreamer::pending_events` 中的待发事件条目：
/// 每笔滞留 `MeshSwap` 在类型层面强制绑定不可分割的 [`PendingSwapRollback`]，
/// 彻底杜绝按调用点忘开快照或回滚猜键兜底。
#[derive(Debug, Clone)]
pub(in crate::streamer) enum PendingEvent {
    Other(WorldEvent),
    MeshSwap {
        batch: MeshSwapBatch,
        rollback: PendingSwapRollback,
    },
}

impl PendingEvent {
    #[inline]
    pub(in crate::streamer) fn into_world_event(self) -> WorldEvent {
        match self {
            Self::Other(ev) => ev,
            Self::MeshSwap { batch, .. } => WorldEvent::MeshSwap(batch),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::streamer) fn as_mesh_swap(&self) -> Option<&MeshSwapBatch> {
        match self {
            Self::MeshSwap { batch, .. } => Some(batch),
            Self::Other(_) => None,
        }
    }
}

/// 流式事件写入汇：外部 `poll` 路径直出 `WorldEvent`（零回滚快照分配）；
/// 内部 `pending_events` 路径强制将 `MeshSwap` 与 `PendingSwapRollback` 结构化绑定。
pub(in crate::streamer) enum EventSink<'a> {
    External(&'a mut Vec<WorldEvent>),
    Pending(&'a mut Vec<PendingEvent>),
}

impl EventSink<'_> {
    #[inline]
    pub(in crate::streamer) fn push(&mut self, event: WorldEvent) {
        debug_assert!(
            !matches!(event, WorldEvent::MeshSwap(_)),
            "MeshSwap 必须经 push_mesh_swap 结构化绑定回滚快照"
        );
        match self {
            Self::External(out) => out.push(event),
            Self::Pending(out) => out.push(PendingEvent::Other(event)),
        }
    }

    #[inline]
    pub(in crate::streamer) fn push_mesh_swap(
        &mut self,
        batch: MeshSwapBatch,
        build_rollback: impl FnOnce() -> PendingSwapRollback,
    ) {
        match self {
            Self::External(out) => out.push(WorldEvent::MeshSwap(batch)),
            Self::Pending(out) => {
                let rollback = build_rollback();
                debug_assert!(
                    rollback.matches_batch(&batch),
                    "PendingEvent::MeshSwap 绑定回滚快照必须与批次逐项对齐"
                );
                out.push(PendingEvent::MeshSwap { batch, rollback });
            }
        }
    }
}

impl WorldStreamer {
    /// 全系统唯一权威的目标交付键计算入口：调度、过渡放行/回滚、编辑折叠与探针共用同一定义。
    #[inline]
    pub(in crate::streamer) fn desired_delivery_key(&self, lod: LodCoord) -> DeliveryKey {
        if lod.level == 0 {
            let coord = lod.coord;
            if self.neighborhood_faulted_mask(coord) != 0 {
                return DeliveryKey::L0FaultDegraded {
                    input_rev: self.surface_input_rev(coord),
                };
            }
            if self.is_l0_deep_interior_pruned(coord) {
                return DeliveryKey::L0Pruned {
                    field_mode: TerrainFieldMode::default_macro_shell(),
                };
            }
            if self.use_l0_macro_shell_mesh(coord) {
                return DeliveryKey::L0MacroShell {
                    field_mode: TerrainFieldMode::default_macro_shell(),
                };
            }
            DeliveryKey::L0Full {
                input_rev: self.surface_input_rev(coord),
            }
        } else {
            DeliveryKey::coarse(
                self.desired_lod_field_mode(lod),
                self.lod_tree.transition_spec(lod),
                self.lod_overlay.content_rev(lod),
            )
        }
    }

    /// 判断节点是否被尚未发给客户端的待发 `MeshSwap` 引用为可回滚旧在屏节点（卸载项或原地覆写前态）。
    ///
    /// 这些节点在客户端屏幕上仍处于在屏状态，编辑刷新义务在 `MeshSwap` 真正经 `poll` 发出前不得清除。
    #[inline]
    pub(in crate::streamer) fn is_in_pending_swap_rollback(&self, lod: LodCoord) -> bool {
        self.pending_events.iter().any(|ev| match ev {
            PendingEvent::MeshSwap { rollback, .. } => rollback.references_rollback_delivered(lod),
            PendingEvent::Other(_) => false,
        })
    }

    /// 查询所有待发 `MeshSwap` 可回滚旧在屏节点中的最高 LOD 层级，供编辑影响枚举兜底。
    #[inline]
    pub(in crate::streamer) fn highest_pending_swap_rollback_lod(&self) -> u8 {
        self.pending_events
            .iter()
            .filter_map(|ev| match ev {
                PendingEvent::MeshSwap { rollback, .. } => Some(rollback.max_lod_level()),
                PendingEvent::Other(_) => None,
            })
            .max()
            .unwrap_or(0)
    }
}

/// 粗节点原地交付尝试并回未出屏 `PendingEvent::MeshSwap` 的结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::streamer) enum PendingSwapMerge {
    /// 未命中任何尚未发给客户端的 `MeshSwap` 安装项，可正常发出独立 `MeshReady`。
    NotInPendingSwap,
    /// 已原地升级对应待发 `MeshSwap` 的安装几何与 `meta.key`，严禁再发独立 `MeshReady`。
    Merged,
    /// 待发 `MeshSwap` 中已存在更新的同规格内容代次，本次迟到的旧代次应直接忽略。
    SupersededByNewer,
}

/// 倒序扫描单段事件切片以查找最近一次触及 `lod` 的事件结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingSwapSliceScan {
    /// 本段切片未触及 `lod`，可继续向前扫描更早的事件段。
    Untouched,
    /// 已命中最近一次触及 `lod` 的事件，但其不是同 `spec` 的 `MeshSwap` 安装项
    /// （如 `MeshReady`、`MeshUnloaded`、`MeshSwap.unload` 或异 `spec` 安装项），
    /// 必须立即停止扫描，严禁越界并入更早的 `MeshSwap`。
    StoppedNoMatch,
    /// 最近一次触及 `lod` 的事件恰好是同 `spec` 的 `MeshSwap` 安装项（允许 `field_mode` 原地升级），已原地并回。
    Merged,
    /// 最近一次触及 `lod` 的事件恰好是同 `spec` 的 `MeshSwap` 安装项且代次更新，忽略本次迟到回包。
    SupersededByNewer,
}

fn try_update_pending_swap_slice(
    events: &mut [PendingEvent],
    lod: LodCoord,
    key: DeliveryKey,
    new_spec: TransitionSpec,
    new_rev: u64,
    geom: &Arc<SurfaceGeometry>,
    consumed_refresh: Option<LodRefreshState>,
) -> PendingSwapSliceScan {
    for ev in events.iter_mut().rev() {
        match ev {
            PendingEvent::Other(WorldEvent::MeshReady { coord, .. }) if *coord == lod => {
                return PendingSwapSliceScan::StoppedNoMatch;
            }
            PendingEvent::Other(WorldEvent::MeshUnloaded(coord)) if *coord == lod => {
                return PendingSwapSliceScan::StoppedNoMatch;
            }
            PendingEvent::Other(_) => continue,
            PendingEvent::MeshSwap { batch, rollback } => {
                if let Some(idx) = batch.install.iter().position(|(c, _)| *c == lod) {
                    let (_, meta) = &mut rollback.install[idx];
                    // 同一待发 MeshSwap 栅栏锁定的是过渡面拓扑 spec：当最近触及该节点的事件恰好是
                    // 同 spec 的待发 MeshSwap 安装项时，即使内部编辑或近身锚点切换使 field_mode 改变
                    // （如 MacroShell -> Full），也必须原地替换为最新完整 DeliveryKey 与几何，
                    // 绝不得绕开原子换挡栅栏发出独立 MeshReady。
                    if meta.key.coarse_spec() != Some(new_spec) {
                        return PendingSwapSliceScan::StoppedNoMatch;
                    }
                    if meta
                        .key
                        .coarse_content_rev()
                        .is_some_and(|old_rev| new_rev < old_rev)
                    {
                        return PendingSwapSliceScan::SupersededByNewer;
                    }
                    batch.install[idx].1 = Arc::clone(geom);
                    meta.key = key;
                    if let Some(prev) = meta.prev_delivered.as_mut()
                        && let Some(refreshed) = consumed_refresh
                    {
                        prev.refresh = Some(match prev.refresh {
                            Some(existing) => LodRefreshState {
                                rev: existing.rev.max(refreshed.rev),
                                dirty_face_mask: existing.dirty_face_mask
                                    | refreshed.dirty_face_mask,
                                dirty_edge_mask: existing.dirty_edge_mask
                                    | refreshed.dirty_edge_mask,
                            },
                            None => refreshed,
                        });
                    }
                    return PendingSwapSliceScan::Merged;
                }
                if batch.unload.contains(&lod) {
                    return PendingSwapSliceScan::StoppedNoMatch;
                }
            }
        }
    }
    PendingSwapSliceScan::Untouched
}

impl WorldStreamer {
    /// 将局部事件缓冲追加回 `self.pending_events`，全程不掏空原队列，确保嵌套故障同步、
    /// 回滚对账与 `LightUnloaded` 始终看到完整真实的待发队列。
    #[inline]
    pub(in crate::streamer) fn push_pending_events(&mut self, emitted: &mut Vec<PendingEvent>) {
        if !emitted.is_empty() {
            self.pending_events.append(emitted);
        }
    }

    /// 若粗节点 `lod` 当前最近一次触及它的待发事件（倒序扫描当前 `EventSink::Pending` 缓冲与
    /// `self.pending_events`）恰好是同 `spec` 的未出屏 `MeshSwap` 安装项，则无论其 `field_mode`
    /// 是否因内部编辑或锚点切换发生变化，都将更新内容代次/求值域的新几何与完整 `DeliveryKey`
    /// 原地并回该 `MeshSwap`（同时把被消费的刷新状态并入回滚前态），避免脱离原子换挡栅栏发出独立
    /// `MeshReady(lod)`；若最近触及 `lod` 的事件为卸载、独立 `MeshReady` 或异 `spec` 批次，
    /// 则立即停止扫描，绝不越界并入更早的 `MeshSwap`。
    pub(in crate::streamer) fn try_update_pending_mesh_swap_install(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        geom: &Arc<SurfaceGeometry>,
        consumed_refresh: Option<LodRefreshState>,
        sink: &mut EventSink<'_>,
    ) -> PendingSwapMerge {
        if lod.level == 0 {
            return PendingSwapMerge::NotInPendingSwap;
        }
        let (Some(new_spec), Some(new_rev)) = (key.coarse_spec(), key.coarse_content_rev()) else {
            return PendingSwapMerge::NotInPendingSwap;
        };
        let scan = if let EventSink::Pending(buf) = sink {
            match try_update_pending_swap_slice(
                buf,
                lod,
                key,
                new_spec,
                new_rev,
                geom,
                consumed_refresh,
            ) {
                PendingSwapSliceScan::Untouched => try_update_pending_swap_slice(
                    &mut self.pending_events,
                    lod,
                    key,
                    new_spec,
                    new_rev,
                    geom,
                    consumed_refresh,
                ),
                other => other,
            }
        } else {
            try_update_pending_swap_slice(
                &mut self.pending_events,
                lod,
                key,
                new_spec,
                new_rev,
                geom,
                consumed_refresh,
            )
        };
        match scan {
            PendingSwapSliceScan::Untouched | PendingSwapSliceScan::StoppedNoMatch => {
                PendingSwapMerge::NotInPendingSwap
            }
            PendingSwapSliceScan::Merged => PendingSwapMerge::Merged,
            PendingSwapSliceScan::SupersededByNewer => PendingSwapMerge::SupersededByNewer,
        }
    }

    /// 将滞留在 `pending_events` 中的所有待发事件交付至外部渲染事件流，
    /// 并在已发出的 `MeshSwap` 真正完成出屏后清理其卸载粗节点的滞留刷新保护。
    pub(in crate::streamer) fn drain_pending_events_into(&mut self, out: &mut Vec<WorldEvent>) {
        if self.pending_events.is_empty() {
            return;
        }
        let drained = std::mem::take(&mut self.pending_events);
        let mut unloaded_coarse = Vec::new();
        for ev in drained {
            if let PendingEvent::MeshSwap { ref batch, .. } = ev {
                for &u in &batch.unload {
                    if u.level > 0 {
                        unloaded_coarse.push(u);
                    }
                }
            }
            out.push(ev.into_world_event());
        }
        for u in unloaded_coarse {
            if !self.is_desired(u) && !self.is_delivered(u) {
                self.lod_overlay.clear_refresh(u);
            }
        }
    }

    #[inline]
    pub(in crate::streamer) fn delivered_node(&self, lod: LodCoord) -> Option<DeliveredNode> {
        self.delivered[lod.level as usize].get(&lod.coord).copied()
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
    pub(in crate::streamer) fn delivered_field_mode(
        &self,
        lod: LodCoord,
    ) -> Option<TerrainFieldMode> {
        self.delivered_key(lod).map(DeliveryKey::field_mode)
    }

    #[inline]
    pub(in crate::streamer) fn delivered_non_empty(&self, lod: LodCoord) -> bool {
        self.delivered_node(lod).is_some_and(|n| n.non_empty)
    }

    #[inline]
    pub(in crate::streamer) fn staged_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.staged_meshes.get(&lod).map(|s| s.key)
    }

    #[inline]
    pub(in crate::streamer) fn in_flight_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        if lod.level == 0 {
            self.in_flight_mesh.get(&lod.coord).map(|m| m.key)
        } else {
            self.in_flight_lod.get(&lod).map(|m| m.key)
        }
    }

    /// 校验 `L0Full` 交付键在共享几何槽位中仍有完整未过期印记支撑（其他变体不依赖共享槽位）。
    #[inline]
    pub(in crate::streamer) fn is_key_backed(&self, lod: LodCoord, key: DeliveryKey) -> bool {
        match key {
            DeliveryKey::L0Full { input_rev } => self
                .l0_geometries
                .get(&lod.coord)
                .is_some_and(|slot| slot.stamp == L0GeometryStamp::new(input_rev)),
            _ => true,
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

    /// 统一放行校验：暂存网格不仅交付键匹配当前目标，且非剪枝 `L0` 不存在排队/在途重算。
    #[inline]
    pub(in crate::streamer) fn is_staged_current(&self, lod: LodCoord) -> bool {
        let Some(staged_key) = self.staged_key(lod) else {
            return false;
        };
        let target = self.desired_delivery_key(lod);
        if !staged_key.satisfies(target) || !self.is_key_backed(lod, staged_key) {
            return false;
        }
        if lod.level == 0 && !staged_key.is_l0_pruned() {
            let coord = lod.coord;
            !self.needs_mesh.contains(&coord)
                && !self.ready_mesh.contains(&coord)
                && !self.in_flight_mesh.contains_key(&coord)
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

    /// 判定视觉 `L0` 节点当前是否以深腹剪枝纯视觉跳过态驻留在已交付或暂存表中。
    #[inline]
    pub(in crate::streamer) fn is_l0_pruned_visual(&self, coord: ChunkCoord) -> bool {
        let lod = LodCoord::l0(coord);
        self.delivered_key(lod)
            .is_some_and(DeliveryKey::is_l0_pruned)
            || self.staged_key(lod).is_some_and(DeliveryKey::is_l0_pruned)
    }

    /// 原地晋升无深洞粗节点在 `delivered` / `staged` 中的场求值域（几何逐位一致，零重建）。
    /// 若暂存节点因本次晋升变为当前有效，返回 `true` 以便调用方唤醒过渡放行。
    pub(in crate::streamer) fn promote_coarse_field_mode(
        &mut self,
        lod: LodCoord,
        desired_mode: TerrainFieldMode,
    ) -> bool {
        debug_assert!(lod.level > 0);
        if let Some(node) = self.delivered[lod.level as usize].get_mut(&lod.coord) {
            node.key = node.key.with_coarse_field_mode(desired_mode);
        }
        let mut staged_promoted = false;
        if let Some(staged) = self.staged_meshes.get_mut(&lod)
            && staged.key.field_mode() != desired_mode
        {
            staged.key = staged.key.with_coarse_field_mode(desired_mode);
            staged_promoted = true;
        }
        staged_promoted
    }

    #[inline]
    pub(in crate::streamer) fn remove_staged_and_release_l0(&mut self, lod: LodCoord) {
        if self.staged_meshes.remove(&lod).is_some() && lod.level == 0 {
            self.release_visual_l0_geometry(lod.coord);
        }
    }

    #[cfg(test)]
    pub(in crate::streamer) fn delivered_coarse_specs(
        &self,
    ) -> std::collections::HashMap<LodCoord, TransitionSpec> {
        let mut out = std::collections::HashMap::new();
        for (lvl, map) in self.delivered.iter().enumerate().skip(1) {
            for (&coord, node) in map {
                if let Some(spec) = node.key.coarse_spec() {
                    out.insert(LodCoord::new(lvl as u8, coord), spec);
                }
            }
        }
        out
    }
}
