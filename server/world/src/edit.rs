use std::sync::Arc;

use content::CompiledContent;
use edit::{ChunkSource, EditCandidate, EditCommand, EditError, EditPreparation, evaluate_command};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, CommitPoint};
use worldgen::Generator;

use crate::{ChunkReplacement, EditPublishError, PublishedCommit, Residency};

impl<G: Generator + 'static> ChunkSource for Residency<G> {
    fn chunk(&self, key: ChunkKey) -> Lookup<content::ContentChunk> {
        match self.snapshot_ref(key) {
            Lookup::Known(snapshot) => Lookup::Known(snapshot.data().clone()),
            Lookup::NotResident => Lookup::NotResident,
        }
    }
}

impl<G: Generator + 'static> Residency<G> {
    /// 当前世界运行绑定的不可变编译内容快照。
    #[must_use]
    pub fn content(&self) -> &Arc<CompiledContent> {
        self.generator.content()
    }

    /// 基于当前驻留快照只读计算一条编辑命令的候选结果，不修改权威状态。
    ///
    /// # Errors
    ///
    /// 命令内容非法、目标未驻留、前置失配或违反共存放置规则时返回 [`EditError`]。
    pub fn evaluate_edit(&self, command: &EditCommand) -> Result<EditPreparation, EditError> {
        evaluate_command(command, self.generator.content(), self)
    }

    /// 在模拟线程发布屏障内复核候选的读写集，将写集贴回当前区域，
    /// 经由 `reserve` 预留存储等下游容量后再原子发布。
    ///
    /// 若同一区域内的无关 Brick 已被其他事务修改，只要本候选读写集内的 Brick
    /// 未变化，复核仍可通过且只替换候选写集内的 Brick。若 `reserve` 返回错误，
    /// 不替换任何快照、不推进提交切点、不登记兴趣变化。
    ///
    /// # Errors
    ///
    /// 复核冲突、驻留/字节预算不足或下游预留拒绝时返回 [`EditPublishError`]。
    pub fn publish_candidate<T, R, F>(
        &mut self,
        candidate: &EditCandidate,
        reserve: F,
    ) -> Result<Option<(PublishedCommit, T)>, EditPublishError<R>>
    where
        R: std::fmt::Debug,
        F: FnOnce(CommitPoint, &[ChunkSnapshot]) -> Result<T, R>,
    {
        let merged = candidate.verify_and_merge(self.generator.content(), self)?;
        let mut updates = Vec::with_capacity(merged.len());
        for item in merged {
            let Lookup::Known(current) = self.snapshot_ref(item.key) else {
                return Err(EditPublishError::Revalidate(
                    edit::RevalidateError::NotResident(item.key),
                ));
            };
            updates.push(ChunkReplacement {
                key: item.key,
                base: current.changed_at(),
                data: item.data,
            });
        }
        self.publish_with_reservation(updates, reserve)
    }

    /// 模拟线程同步编辑入口：计算候选、复核合并、预留容量并原子发布。
    ///
    /// 若命令逻辑合法但无净变化，直接返回 `Ok(None)` 且不调用 `reserve`。
    ///
    /// # Errors
    ///
    /// 候选计算失败、复核冲突、驻留容量不足或下游预留拒绝时返回 [`EditPublishError`]。
    pub fn apply_edit<T, R, F>(
        &mut self,
        command: &EditCommand,
        reserve: F,
    ) -> Result<Option<(PublishedCommit, T)>, EditPublishError<R>>
    where
        R: std::fmt::Debug,
        F: FnOnce(CommitPoint, &[ChunkSnapshot]) -> Result<T, R>,
    {
        match self.evaluate_edit(command)? {
            EditPreparation::NoChange => Ok(None),
            EditPreparation::Candidate(candidate) => self.publish_candidate(&candidate, reserve),
        }
    }
}
