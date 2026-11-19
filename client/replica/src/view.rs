use std::{collections::HashMap, sync::Arc};

use net::{BatchId, SubscriptionId};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, CommitPoint};

/// 一次采用屏障发布的完整不可变确认视图，旧视图可供在途任务继续读取。
#[derive(Debug)]
pub struct ConfirmedView {
    pub(crate) subscription: SubscriptionId,
    pub(crate) at: Option<CommitPoint>,
    pub(crate) chunks: HashMap<ChunkKey, ChunkSnapshot>,
}

impl ConfirmedView {
    /// 建立该视图的订阅生命周期，重订阅完成前旧视图仍保留旧来源。
    #[must_use]
    pub const fn subscription(&self) -> SubscriptionId {
        self.subscription
    }

    /// 整组观察切点，尚未建立首次完整快照时为 None。
    #[must_use]
    pub const fn at(&self) -> Option<CommitPoint> {
        self.at
    }

    /// 取得确认区域，未建立基底或不在本组中均不是空气。
    #[must_use]
    pub fn snapshot(&self, key: ChunkKey) -> Lookup<&ChunkSnapshot> {
        self.chunks
            .get(&key)
            .map_or(Lookup::NotResident, Lookup::Known)
    }

    /// 当前组的确认区域数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// 当前组是否没有确认区域，空组仍可有有效观察切点。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// 遍历本组所有确认事实，不保证目录遍历顺序。
    pub fn chunks(&self) -> impl Iterator<Item = &ChunkSnapshot> {
        self.chunks.values()
    }
}

/// 已完整装配但尚未发布的候选，可用于异步准备配套交互几何。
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
}

impl PreparedBatch {
    /// 本候选对应的完整批次。
    #[must_use]
    pub const fn id(&self) -> BatchId {
        self.batch
    }

    /// 尚未发布的完整视图，供配套派生任务读取。
    #[must_use]
    pub const fn view(&self) -> &Arc<ConfirmedView> {
        &self.view
    }
}
