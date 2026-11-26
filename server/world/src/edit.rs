use std::sync::Arc;

use content::CompiledContent;
use edit::{ChunkSource, EditCandidate, EditCommand, EditError, EditPreparation, evaluate_command};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, CommitPoint, StateError};
use worldgen::Generator;

use crate::{
    ChunkReplacement, EditPublishError, PublishedCommit, Residency, ResidencyError, task::RunScope,
};

/// 绑定特定驻留实例与世界运行的编辑候选，防止跨运行误发到具有相同基线的新世界。
#[derive(Debug, Clone)]
pub struct WorldEditCandidate {
    owner: Arc<RunScope>,
    inner: EditCandidate,
}

impl WorldEditCandidate {
    /// 读取底层纯体素编辑候选。
    #[must_use]
    pub const fn candidate(&self) -> &EditCandidate {
        &self.inner
    }
}

/// 绑定运行身份的编辑候选计算结果。
#[derive(Debug)]
pub enum WorldEditPreparation {
    /// 命令合法但未产生逻辑净变化，无需分配提交号。
    NoChange,
    /// 产生了绑定当前世界运行与读写集的待发布候选。
    Candidate(WorldEditCandidate),
}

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

    /// 基于当前驻留快照只读计算一条编辑命令的候选结果，并绑定当前驻留运行身份。
    ///
    /// # Errors
    ///
    /// 命令内容非法、目标未驻留、前置失配或违反共存放置规则时返回 [`EditError`]。
    pub fn evaluate_edit(&self, command: &EditCommand) -> Result<WorldEditPreparation, EditError> {
        match evaluate_command(command, self.generator.content(), self)? {
            EditPreparation::NoChange => Ok(WorldEditPreparation::NoChange),
            EditPreparation::Candidate(inner) => {
                Ok(WorldEditPreparation::Candidate(WorldEditCandidate {
                    owner: Arc::clone(&self.owner),
                    inner,
                }))
            }
        }
    }

    /// 在模拟线程发布屏障内复核候选的运行归属与读写集，将写集贴回当前区域，
    /// 经由 `reserve` 预留存储等下游容量后再原子发布。
    ///
    /// 若同一区域内的无关 Brick 已被其他事务修改，只要本候选读写集内的 Brick
    /// 未变化，复核仍可通过且只替换候选写集内的 Brick。若 `reserve` 返回错误，
    /// 不替换任何快照、不推进提交切点、不登记兴趣变化。
    ///
    /// # Errors
    ///
    /// 候选不属于当前驻留实例、复核冲突、驻留/字节预算不足或下游预留拒绝时返回 [`EditPublishError`]。
    pub fn publish_candidate<T, R, F>(
        &mut self,
        candidate: &WorldEditCandidate,
        reserve: F,
    ) -> Result<Option<(PublishedCommit, T)>, EditPublishError<R>>
    where
        R: std::fmt::Debug,
        F: FnOnce(CommitPoint, &[ChunkSnapshot]) -> Result<T, R>,
    {
        if !Arc::ptr_eq(&self.owner, &candidate.owner) {
            return Err(ResidencyError::from(StateError::RunMismatch).into());
        }
        let merged = candidate
            .inner
            .verify_and_merge(self.generator.content(), self)?;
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
            WorldEditPreparation::NoChange => Ok(None),
            WorldEditPreparation::Candidate(candidate) => {
                self.publish_candidate(&candidate, reserve)
            }
        }
    }
}
