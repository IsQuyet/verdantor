use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use replica::{ConfirmedView, PresentationView, ViewChangeScope};
use space::ChunkKey;

use crate::{DisplayError, DisplayGroupId, NaturalView};

use super::{
    group::{DisplayGroup, Entry, EntryContribution, WorkState},
    state::{NaturalDisplay, ReadyTarget},
};

impl NaturalDisplay {
    /// 切换显示表示，保留确认输入并撤下旧表示的 CPU 结果。
    ///
    /// 旧在途任务仍占物理容量和输入预算，回报消费后才释放，不会作为新方式的结果采用。
    /// 相同方式不改变票号、工作状态或已安装结果。
    ///
    /// # Errors
    ///
    /// 任务域已经失败时保留原方式并返回故障。
    pub fn set_mode(&mut self, mode: NaturalView) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if self.mode != mode {
            self.mode = mode;
            let keys: Vec<_> = self.cache.entries.keys().copied().collect();
            for key in keys {
                self.update_entry(key, |entry, _| {
                    entry.displayed = None;
                    entry.work = WorkState::Idle;
                });
            }
        }
        Ok(())
    }

    /// 完整重绑定本组的目标、调度中心与唯一最新确认视图，其他组保持原状。
    ///
    /// 空目标集删除本组。移除目标保留物理在途容量，重订阅仍按单调票号拒收旧回报。
    ///
    /// # Errors
    ///
    /// 总目标超限、组内重复、跨组归属冲突、运行不符或任务域已失败时原子拒绝。
    pub fn set_targets(
        &mut self,
        group: DisplayGroupId,
        center: ChunkKey,
        keys: &[ChunkKey],
        view: Arc<ConfirmedView>,
    ) -> Result<(), DisplayError> {
        self.set_presentation_targets(group, center, keys, PresentationView::from_confirmed(view))
    }

    /// 完整重绑定本组目标和中心，使用包含可选预测覆盖的冻结表现输入。
    ///
    /// # Errors
    ///
    /// 目标数量、归属、运行或任务域不满足时原子拒绝，见 [`Self::set_targets`]。
    pub fn set_presentation_targets(
        &mut self,
        group: DisplayGroupId,
        center: ChunkKey,
        keys: &[ChunkKey],
        view: PresentationView,
    ) -> Result<(), DisplayError> {
        self.set_presentation_targets_with_changes(
            group,
            center,
            keys,
            view,
            &ViewChangeScope::Reset,
        )
    }

    /// 一次交接新目标、调度中心和最新表现视图，按来源变化复查保留目标。
    ///
    /// `Keys` 须覆盖本组自上次成功交接以来的全部确认和预测输入变化，
    /// 包括退出、丢弃与恢复的来源。空 `Keys` 仍更新视图、中心及目标；
    /// `Reset` 复查全部保留目标。增删成员与已派工作票号的合同同 [`Self::set_targets`]。
    ///
    /// # Errors
    ///
    /// 目标数量、归属、运行或任务域不满足时，保留原组与工作状态；
    /// 调用方继续保留未完成的来源复查义务。
    pub fn set_presentation_targets_with_changes(
        &mut self,
        group: DisplayGroupId,
        center: ChunkKey,
        keys: &[ChunkKey],
        view: PresentationView,
        scope: &ViewChangeScope,
    ) -> Result<(), DisplayError> {
        self.check_view(view.confirmed())?;
        let unique = self.validate_targets(group, keys)?;
        if unique.is_empty() {
            return self.remove_group(group);
        }
        let removed: Vec<_> = self
            .cache
            .groups
            .get(&group)
            .into_iter()
            .flat_map(|old| old.keys.difference(&unique).copied())
            .collect();
        for key in removed {
            self.remove_entry(key);
        }
        let affected = match scope {
            ViewChangeScope::Reset => None,
            ViewChangeScope::Keys(sources) => Some(
                self.cache
                    .groups
                    .get(&group)
                    .map_or_else(HashSet::new, |input| input.targets_using(sources)),
            ),
        };
        let center_changed = self.remove_old_priorities(group, center);
        let input = self
            .cache
            .groups
            .entry(group)
            .or_insert_with(|| DisplayGroup {
                view: view.clone(),
                center,
                keys: HashSet::new(),
                dependents: HashMap::new(),
            });
        input.view = view;
        input.center = center;
        input.keys = unique;
        for &key in keys {
            if let std::collections::hash_map::Entry::Vacant(entry) = self.cache.entries.entry(key)
            {
                let inserted = entry.insert(Entry {
                    group,
                    work: WorkState::Idle,
                    displayed: None,
                });
                self.cache
                    .contribution
                    .replace(EntryContribution::default(), inserted.contribution());
                self.cache.ready.insert(ReadyTarget::new(center, key));
            } else if affected
                .as_ref()
                .is_none_or(|targets| targets.contains(&key))
            {
                self.refresh_entry(key);
            } else if center_changed && self.cache.entries[&key].work.is_queued() {
                self.cache.ready.insert(ReadyTarget::new(center, key));
            }
        }
        if let Some(input) = self.cache.groups.get_mut(&group) {
            input.reclaim_membership_capacity();
        }
        self.retry_capacity();
        Ok(())
    }

    fn validate_targets(
        &self,
        group: DisplayGroupId,
        keys: &[ChunkKey],
    ) -> Result<HashSet<ChunkKey>, DisplayError> {
        let previous = self
            .cache
            .groups
            .get(&group)
            .map_or(0, |group| group.keys.len());
        if keys.len() > self.limits.max_targets.get() - (self.cache.entries.len() - previous) {
            return Err(DisplayError::TargetLimit {
                limit: self.limits.max_targets.get(),
            });
        }
        let mut unique = HashSet::new();
        for &key in keys {
            if !unique.insert(key) {
                return Err(DisplayError::DuplicateTarget { key });
            }
            if let Some(entry) = self.cache.entries.get(&key)
                && entry.group != group
            {
                return Err(DisplayError::TargetConflict {
                    key,
                    owner: entry.group,
                });
            }
        }
        Ok(unique)
    }

    // 待派工作按旧中心入队。新中心生效前移除旧键，未重查的目标也须重新排队。
    fn remove_old_priorities(&mut self, group: DisplayGroupId, center: ChunkKey) -> bool {
        let Some(input) = self
            .cache
            .groups
            .get(&group)
            .filter(|input| input.center != center)
        else {
            return false;
        };
        for &key in &input.keys {
            if self.cache.entries[&key].work.is_queued() {
                self.cache
                    .ready
                    .remove(&ReadyTarget::new(input.center, key));
            }
        }
        true
    }

    /// 接收本组最新视图，并按来源索引去重重查受影响目标。
    ///
    /// Keys 必须覆盖自本组上次成功交接以来的全部实际变化，包括退出、丢弃与恢复。
    /// 仅观察切点推进且事实未变化时可传空 Keys，此时只替换组视图，后续 gather 与回报
    /// 验收读取最新输入。消费义务丢失或键集合超限时使用 Reset 复核整组。
    ///
    /// # Errors
    ///
    /// 未知组、运行不符或任务域已失败时保持原组与全部工作状态，调用方继续保留重查义务。
    pub fn apply_view_changes(
        &mut self,
        group: DisplayGroupId,
        view: &Arc<ConfirmedView>,
        scope: &ViewChangeScope,
    ) -> Result<(), DisplayError> {
        self.apply_presentation_changes(
            group,
            &PresentationView::from_confirmed(Arc::clone(view)),
            scope,
        )
    }

    /// 用最新表现输入覆盖本组，并按合并的确认、预测变化范围去重重查。
    ///
    /// # Errors
    ///
    /// 与 [`Self::apply_view_changes`] 的组身份、运行和任务域要求相同。
    pub fn apply_presentation_changes(
        &mut self,
        group: DisplayGroupId,
        view: &PresentationView,
        scope: &ViewChangeScope,
    ) -> Result<(), DisplayError> {
        self.check_view(view.confirmed())?;
        let input = self
            .cache
            .groups
            .get_mut(&group)
            .ok_or(DisplayError::UnknownGroup { group })?;
        input.view = view.clone();
        let candidates = match scope {
            ViewChangeScope::Reset => input.keys.clone(),
            ViewChangeScope::Keys(sources) => input.targets_using(sources),
        };
        for key in candidates {
            // 重查义务自身触发输入重试，同一 Arc 的补交与 Reset 也须完成。
            self.refresh_entry(key);
        }
        Ok(())
    }

    /// 删除整组目标与依赖索引，物理任务继续占用容量直至消费回报。
    ///
    /// 未登记的组幂等成功。
    ///
    /// # Errors
    ///
    /// 任务域已经失败时保留全部原状态并返回故障。
    pub fn remove_group(&mut self, group: DisplayGroupId) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if let Some(input) = self.cache.groups.get(&group) {
            let keys: Vec<_> = input.keys.iter().copied().collect();
            for key in keys {
                self.remove_entry(key);
            }
            self.cache.groups.remove(&group);
            self.retry_capacity();
        }
        Ok(())
    }

    fn check_view(&self, view: &ConfirmedView) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if let Some(point) = view.at()
            && point.run() != self.run
        {
            return Err(DisplayError::WrongRun {
                expected: self.run,
                actual: point.run(),
            });
        }
        Ok(())
    }
}
