use std::collections::{HashMap, HashSet, hash_map::Entry};

use space::{ChunkKey, ChunkRange, VoxelBox};
use world_state::ChunkSnapshot;
use worldgen::Generator;

use crate::{InterestId, InterestOrder, ResidencyError, interest::Interest};

use super::{directory::Residency, slots::Slot};

impl<G: Generator + 'static> Residency<G> {
    /// 原子替换一个兴趣的加载、滞回与排序事实，较小的 `priority` 优先。
    ///
    /// 加载成员以来源引用计数形成并集，重叠来源不会重复生成。`order` 独立于范围：
    /// 一般范围工作可用盒中点，观察需求传入批准的 Chunk 中心，范围裁剪后仍按该中心评分。
    /// 成员更新只访问量化后范围的进出差量，交集保留当前任务、失败状态及检查义务。
    /// 每个来源的完整加载工作量独立计费。
    ///
    /// 接纳先检查候选全部加载成员、任一候选滞回范围内的现有驻留以及当前无法从
    /// 已确认前缀或生成基线恢复的驻留的去重并集。只枚举有界的加载范围与驻留表。
    /// 成功后实际退休和生成仍分步推进，驻留与物理在途任务继续共同占用实际槽位。
    ///
    /// # Errors
    ///
    /// 滞回范围未包含加载范围、显式中心跨空间、总工作量或候选驻留并集超预算时，
    /// 完整保留原兴趣、检查义务、引用计数、快照及任务事实。
    pub fn set_interest(
        &mut self,
        id: InterestId,
        load: VoxelBox,
        retention: VoxelBox,
        priority: u8,
        order: InterestOrder,
    ) -> Result<(), ResidencyError> {
        if let Some(allowed) = &self.allowed_spaces
            && !allowed.contains(&load.min().space)
        {
            return Err(ResidencyError::UnknownSpace(load.min().space));
        }
        let limit = self.limits.max_interest_work.get();
        let mut replacement = Interest::prepare(load, retention, priority, order, limit)?;
        let previous = self.interests.get(&id);
        let existing = self
            .interest_work
            .checked_sub(previous.map_or(0, |interest| interest.count))
            .ok_or(ResidencyError::InterestBudget { limit })?;
        let interest_work = existing
            .checked_add(replacement.count)
            .filter(|&work| work <= limit)
            .ok_or(ResidencyError::InterestBudget { limit })?;
        let candidate_interests = self
            .interests
            .iter()
            .filter_map(|(&other_id, interest)| (other_id != id).then_some(interest))
            .chain(std::iter::once(&replacement));
        self.check_residency_budget(candidate_interests, &[])?;
        let entering = replacement
            .load
            .difference(previous.map(|interest| &interest.load));
        let leaving = previous.map(|interest| interest.load.difference(Some(&replacement.load)));
        if let Some(previous) = self.interests.remove(&id) {
            replacement.pending_checks = previous.pending_checks;
        }
        if let Some(leaving) = leaving {
            for key in leaving.iter().flatten().flat_map(ChunkRange::keys) {
                #[cfg(test)]
                {
                    self.check_work.membership_keys += 1;
                }
                replacement.pending_checks.remove(&key);
                self.remove_desired(key);
            }
        }
        for key in entering.iter().flatten().flat_map(ChunkRange::keys) {
            #[cfg(test)]
            {
                self.check_work.membership_keys += 1;
            }
            replacement.pending_checks.insert(key);
            self.add_desired(key);
        }
        // 大量退出后回收历史容量，重建成本由累计退出摊销；稳定范围只检查容量和长度。
        if replacement.pending_checks.capacity()
            > replacement.pending_checks.len().saturating_mul(4)
        {
            replacement.pending_checks.shrink_to_fit();
        }
        self.interest_work = interest_work;
        self.interests.insert(id, replacement);
        Ok(())
    }

    pub(super) fn check_residency_budget<'a>(
        &self,
        interests: impl Iterator<Item = &'a Interest> + Clone,
        replacements: &[ChunkSnapshot],
    ) -> Result<(), ResidencyError> {
        // 替换来自已经校验的唯一驻留目标，映射与候选集合均受驻留数上限约束。
        let replacements: HashMap<_, _> = replacements
            .iter()
            .map(|snapshot| (snapshot.key(), snapshot))
            .collect();
        let retention_interests = interests.clone();
        let protected_residents = self.slots.entries.iter().filter_map(|(&key, slot)| {
            let Slot::Resident(resident) = slot else {
                return None;
            };
            let snapshot = replacements
                .get(&key)
                .copied()
                .unwrap_or(&resident.snapshot);
            (!self.can_reload(snapshot)
                || retention_interests
                    .clone()
                    .any(|interest| interest.retention.contains(key)))
            .then_some(key)
        });
        let loads = interests.flat_map(|interest| interest.load.keys());
        let limit = self.limits.max_resident_chunks.get();
        let mut required = HashSet::new();
        for key in loads.chain(protected_residents) {
            if !required.contains(&key) {
                // 在插入下一成员前拒绝，集合长度始终 <= limit，也无需计算可能溢出的总和。
                if required.len() == limit {
                    return Err(ResidencyError::ResidencyBudget { limit });
                }
                required.insert(key);
            }
        }
        Ok(())
    }

    /// 移交一个兴趣当前合并的待检查键，由唯一逻辑消费者重读当前世界事实。
    ///
    /// 世界所有者线程串行登记与消费，调用方接管集合所有权后须保留至处理完成。
    /// 集合中的键只表达重读义务，重复变化合并，本对象不保留事件历史。
    /// 每次返回的集合至多包含当前加载成员数，受 `interest_work` 数量预算约束。
    ///
    /// 通过 `mem::take` 移交集合；已注册但没有待检查键时返回 `Some(empty)`，
    /// 未注册时返回 `None`。删除后重建同一身份会建立新的初始检查集合，旧注册的待检查项随之释放。
    #[must_use]
    pub fn take_interest_changes(&mut self, id: InterestId) -> Option<HashSet<ChunkKey>> {
        self.interests
            .get_mut(&id)
            .map(|interest| std::mem::take(&mut interest.pending_checks))
    }

    pub(super) fn register_interest_changes(
        &mut self,
        changed: impl IntoIterator<Item = ChunkKey>,
    ) {
        for key in changed {
            for interest in self.interests.values_mut() {
                #[cfg(test)]
                {
                    self.check_work.changed_interest_pairs += 1;
                }
                if interest.load.contains(key) {
                    interest.pending_checks.insert(key);
                }
            }
        }
    }

    /// 移除一个来源，仅取消不再需要的任务，不绕过卸载就绪判断。
    pub fn remove_interest(&mut self, id: InterestId) -> bool {
        let Some(removed) = self.interests.remove(&id) else {
            return false;
        };
        self.interest_work -= removed.count;
        for key in removed.load.keys() {
            self.remove_desired(key);
        }
        true
    }

    fn add_desired(&mut self, key: ChunkKey) {
        match self.desired.entry(key) {
            Entry::Occupied(mut entry) => *entry.get_mut() += 1,
            Entry::Vacant(entry) => {
                entry.insert(1);
                self.slots.add_desired(key);
            }
        }
    }

    fn remove_desired(&mut self, key: ChunkKey) {
        if let Entry::Occupied(mut entry) = self.desired.entry(key) {
            if *entry.get() == 1 {
                entry.remove();
                self.geometry.remove(key);
                // Loading 的物理任务仍留在 in_flight，完成时凭 serial 判为过期。
                self.slots.remove_desired(key);
            } else {
                *entry.get_mut() -= 1;
            }
        }
    }
}
