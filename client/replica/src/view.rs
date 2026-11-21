use std::sync::Arc;

use net::{BatchId, HoldingBoundary, HoldingEntry, InterestApproval, SubscriptionId};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, CommitPoint};

use crate::directory::ConfirmedDirectory;

/// 一次采用屏障发布的完整不可变确认视图，旧视图可供在途任务继续读取。
#[derive(Debug)]
pub struct ConfirmedView {
    pub(crate) position: ViewPosition,
    pub(crate) directory: ConfirmedDirectory,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ViewPosition {
    Awaiting(SubscriptionId),
    Adopted(HoldingBoundary),
}

impl ConfirmedView {
    /// 建立该视图的订阅生命周期，重订阅完成前旧视图仍保留旧来源。
    #[must_use]
    pub const fn subscription(&self) -> SubscriptionId {
        match self.position {
            ViewPosition::Awaiting(subscription) => subscription,
            ViewPosition::Adopted(boundary) => boundary.batch().subscription(),
        }
    }

    /// 整组观察切点，尚未建立首次完整快照时为 None。
    #[must_use]
    pub const fn at(&self) -> Option<CommitPoint> {
        match self.holding_boundary() {
            Some(boundary) => Some(boundary.at()),
            None => None,
        }
    }

    /// 最后实际采用的批次及观察切点；接收、准备和丢弃均不推进此边界。
    #[must_use]
    pub const fn holding_boundary(&self) -> Option<HoldingBoundary> {
        match self.position {
            ViewPosition::Awaiting(_) => None,
            ViewPosition::Adopted(boundary) => Some(boundary),
        }
    }

    /// 完整实际持有账的元数据，包含未维护缓存，不保证遍历顺序。
    ///
    /// 版本读取安装时验证并保存的凭据，不扫描体素或重新计算载荷摘要。
    pub fn holdings(&self) -> impl Iterator<Item = HoldingEntry> + '_ {
        self.holding_boundary()
            .into_iter()
            .flat_map(|boundary| self.directory.holdings(boundary.at()))
    }

    pub(crate) fn holding_entries(&self) -> Option<crate::directory::HoldingEntries> {
        self.at().map(|at| self.directory.holding_entries(at))
    }

    /// 取得确认区域，未建立基底或不在本组中均不是空气。
    #[must_use]
    pub fn snapshot(&self, key: ChunkKey) -> Lookup<&ChunkSnapshot> {
        if !self.directory.maintains(key) {
            return Lookup::NotResident;
        }
        self.held_snapshot(key)
    }

    /// 当前组的确认区域数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.directory.len()
    }

    /// 当前组是否没有确认区域，空组仍可有有效观察切点。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 遍历本组所有确认事实，不保证目录遍历顺序。
    pub fn chunks(&self) -> impl Iterator<Item = &ChunkSnapshot> {
        self.directory.visible()
    }

    /// 实际持有的区域，包含不再维护的缓存，不代表当前维护切点的数据。
    #[must_use]
    pub fn held_snapshot(&self, key: ChunkKey) -> Lookup<&ChunkSnapshot> {
        self.directory
            .held(key)
            .map_or(Lookup::NotResident, |held| Lookup::Known(&held.snapshot))
    }

    /// 此区域最后被完整确认覆盖的观察切点，缓存不随维护组切点自动前进。
    #[must_use]
    pub fn observed_at(&self, key: ChunkKey) -> Option<CommitPoint> {
        self.at().and_then(|at| self.directory.observed_at(key, at))
    }

    /// 包含缓存的实际持有区域数，丢弃不改变维护合同。
    #[must_use]
    pub fn held_len(&self) -> usize {
        self.directory.held_len()
    }

    /// 服务端批准且已采用的维护合同，区域仍可能因主动丢弃而暂缺载荷。
    #[must_use]
    pub fn maintains(&self, key: ChunkKey) -> bool {
        self.directory.maintains(key)
    }
}

/// 已完整装配但尚未发布的候选，保留清单冻结批准，可用于准备配套交互状态。
///
/// 不可伪造或克隆，丢弃后允许重新准备。采用时仍检查订阅、基底和等待预算。
/// 调用方应在同一个独占屏障内采用本凭证及由其视图准备的交互状态。
#[derive(Debug)]
#[must_use = "候选须在交互状态准备完成后整体采用，或明确丢弃以重新准备"]
pub struct PreparedBatch {
    pub(crate) marker: Arc<()>,
    pub(crate) base: Arc<ConfirmedView>,
    pub(crate) view: Arc<ConfirmedView>,
    pub(crate) batch: BatchId,
    pub(crate) approval: InterestApproval,
    pub(crate) discarded: Box<[ChunkKey]>,
}

impl PreparedBatch {
    /// 本候选对应的完整批次。
    #[must_use]
    pub const fn id(&self) -> BatchId {
        self.batch
    }

    /// 清单冻结的服务端批准，供调用方准备本批配套交互状态。
    #[must_use]
    pub const fn approval(&self) -> InterestApproval {
        self.approval
    }

    /// 尚未发布的完整视图，供配套派生任务读取。
    #[must_use]
    pub const fn view(&self) -> &Arc<ConfirmedView> {
        &self.view
    }
}
