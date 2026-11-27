use std::{collections::HashSet, sync::Arc};

use space::ChunkKey;

use crate::ConfirmedView;

/// 消费方需要根据最新确认事实重新检查的范围，键集合保留已退出或已丢弃的区域。
#[derive(Debug)]
pub enum ViewChangeScope {
    /// 完整重查，包括消费方仍保留而最新视图中已经消失的目标。
    Reset,
    /// 合并后的重查键，空集合仍可能伴随观察切点推进。
    Keys(HashSet<ChunkKey>),
}

/// 自上次交接后合并的重查义务，以及交接时最新的完整确认视图。
///
/// 交接转移消费责任。消费方应保留尚未完成的义务，并用后续交接的最新视图
/// 继续处理；处理失败时可以将剩余义务提升为完整重查。
#[derive(Debug)]
#[must_use = "消费方须保留并完成交接的重查义务"]
pub struct ViewChanges {
    pub(crate) view: Arc<ConfirmedView>,
    pub(crate) scope: ViewChangeScope,
}

impl ViewChanges {
    /// 拆出最新视图与重查范围，供唯一消费方保留和合并未完成工作。
    #[must_use]
    pub fn into_parts(self) -> (Arc<ConfirmedView>, ViewChangeScope) {
        (self.view, self.scope)
    }
}

#[derive(Default)]
pub(crate) struct PendingChanges(Option<ViewChangeScope>);

impl PendingChanges {
    pub(crate) fn new() -> Self {
        Self(Some(ViewChangeScope::Reset))
    }

    pub(crate) fn reset(&mut self) {
        self.0 = Some(ViewChangeScope::Reset);
    }

    pub(crate) fn record(&mut self, keys: impl IntoIterator<Item = ChunkKey>, limit: usize) {
        let scope = self
            .0
            .get_or_insert_with(|| ViewChangeScope::Keys(HashSet::new()));
        let ViewChangeScope::Keys(pending) = scope else {
            return;
        };
        for key in keys {
            if !pending.contains(&key) && pending.len() == limit {
                self.reset();
                return;
            }
            pending.insert(key);
        }
    }

    pub(crate) fn take_scope(&mut self) -> Option<ViewChangeScope> {
        self.0.take()
    }

    pub(crate) fn take(&mut self, view: &Arc<ConfirmedView>) -> Option<ViewChanges> {
        self.take_scope().map(|scope| ViewChanges {
            view: Arc::clone(view),
            scope,
        })
    }
}

#[cfg(test)]
mod tests {
    use space::SpaceId;

    use super::*;

    fn key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }

    // 重复键只占一个名额，达到上限仍保留精确重查集合。
    #[test]
    fn repeated_keys_share_one_bounded_obligation() {
        let mut pending = PendingChanges(None);
        pending.record([key(0), key(1), key(0)], 2);
        let Some(ViewChangeScope::Keys(keys)) = &pending.0 else {
            panic!("应保留精确键集合");
        };
        assert_eq!(keys, &HashSet::from([key(0), key(1)]));
    }

    // 超限释放键集合并升级为完整重查，后续变化继续由该义务覆盖。
    #[test]
    fn overflow_releases_keys_and_keeps_reset() {
        let mut pending = PendingChanges(None);
        pending.record([key(0), key(1), key(2)], 2);
        pending.record([key(3)], 2);
        assert!(matches!(pending.0, Some(ViewChangeScope::Reset)));
    }

    // 空变化仍登记交接，使纯观察切点推进能送达消费方。
    #[test]
    fn empty_change_still_records_a_handoff() {
        let mut pending = PendingChanges(None);
        pending.record([], 2);
        assert!(matches!(pending.0, Some(ViewChangeScope::Keys(keys)) if keys.is_empty()));
    }
}
