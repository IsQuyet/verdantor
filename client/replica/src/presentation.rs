use std::{collections::HashMap, sync::Arc};

use edit::OpId;
use space::ChunkKey;
use voxel::Lookup;
use world_state::ChunkSnapshot;

use crate::{ConfirmedView, ViewChangeScope};

pub(crate) type Overlay = HashMap<ChunkKey, ChunkSnapshot>;

/// 冻结的表现输入：完整确认基底与本地编辑的稀疏覆盖。
///
/// 覆盖中的快照携带本地工作序号，仅供派生计算读取。对这些输入复核派生成果时，
/// 应检查实际读取载荷，正式序号与本地工作序号可重复。持有账与网络补丁始终读取确认基底。
#[derive(Debug, Clone)]
pub struct PresentationView {
    pub(crate) confirmed: Arc<ConfirmedView>,
    pub(crate) overlay: Arc<Overlay>,
}

impl PresentationView {
    /// 将完整确认视图用作表现输入，不附加本地覆盖。
    #[must_use]
    pub fn from_confirmed(confirmed: Arc<ConfirmedView>) -> Self {
        Self {
            confirmed,
            overlay: Arc::default(),
        }
    }

    /// 取得该视图绑定的完整确认事实及其观察边界。
    #[must_use]
    pub const fn confirmed(&self) -> &Arc<ConfirmedView> {
        &self.confirmed
    }

    /// 枚举当前冻结视图的本地覆盖，不重复遍历确认基底。
    #[cfg(feature = "memory-inventory")]
    pub fn predicted_chunks(&self) -> impl Iterator<Item = &ChunkSnapshot> {
        self.overlay.values()
    }

    /// 优先读取本地覆盖，其他区域读取同一确认基底。
    #[must_use]
    pub fn snapshot(&self, key: ChunkKey) -> Lookup<&ChunkSnapshot> {
        self.overlay
            .get(&key)
            .map_or_else(|| self.confirmed.snapshot(key), Lookup::Known)
    }

    /// 判断该区域输入是否来自本地预测。
    #[must_use]
    pub fn predicts(&self, key: ChunkKey) -> bool {
        self.overlay.contains_key(&key)
    }
}

/// 已提交的操作与仅属于本次命令的预测结果。
#[derive(Debug)]
pub struct PredictedSubmission {
    /// 会话内分配的操作号。
    pub op: OpId,
    /// 当次尝试的结果，不代表服务端回执。
    pub prediction: Result<PredictedChange, PredictionMiss>,
}

/// 本次命令产生的覆盖范围和相应的冻结表现输入。
#[derive(Debug)]
pub struct PredictedChange {
    pub(crate) view: PresentationView,
    pub(crate) changed: Vec<ChunkKey>,
}

impl PredictedChange {
    /// 获取该次命令实际变更的区块，而非此前操作累积的覆盖范围。
    #[must_use]
    pub fn changed(&self) -> &[ChunkKey] {
        &self.changed
    }

    /// 读取同一次覆盖安装时冻结的表现输入。
    #[must_use]
    pub const fn view(&self) -> &PresentationView {
        &self.view
    }
}

/// 本次命令没有增加本地覆盖的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictionMiss {
    /// 当前输入上没有净变化，命令仍可随基底重放。
    NoChange,
    /// 当前前置或共存条件失败，命令仍可随基底重放。
    StateRejected,
    /// 达到命令、扫描或覆盖预算。覆盖超限时已接纳的命令仍可重放。
    Budget,
    /// 当前订阅、输入或命令不支持计算本地预测。
    Unavailable,
}

/// 最新表现输入及其合并重查义务，同批覆盖变化在交接中一起发布。
#[derive(Debug)]
#[must_use = "消费方须保留并完成交接的重查义务"]
pub struct PresentationChanges {
    pub(crate) view: PresentationView,
    pub(crate) scope: ViewChangeScope,
}

impl PresentationChanges {
    /// 转移最新输入与已合并的重查义务。
    #[must_use]
    pub fn into_parts(self) -> (PresentationView, ViewChangeScope) {
        (self.view, self.scope)
    }
}

pub(crate) fn combine_scope(
    confirmed: Option<ViewChangeScope>,
    predicted: Option<ViewChangeScope>,
    limit: usize,
) -> Option<ViewChangeScope> {
    let (mut keys, predicted) = match (confirmed, predicted) {
        (Some(ViewChangeScope::Reset), _) | (_, Some(ViewChangeScope::Reset)) => {
            return Some(ViewChangeScope::Reset);
        }
        (Some(ViewChangeScope::Keys(keys)), Some(ViewChangeScope::Keys(predicted))) => {
            (keys, predicted)
        }
        (scope, None) | (None, scope) => return scope,
    };
    for key in predicted {
        if keys.insert(key) && keys.len() > limit {
            return Some(ViewChangeScope::Reset);
        }
    }
    Some(ViewChangeScope::Keys(keys))
}
