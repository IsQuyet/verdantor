use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk};
use edit::{ChunkSource, EditCandidate, EditCommand, EditError, prepare_command};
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

/// 从单个权威切点冻结的命令与有界输入，不依赖执行线程上的活世界。
#[derive(Debug)]
pub struct FrozenWorldEdit {
    owner: Arc<RunScope>,
    content: Arc<CompiledContent>,
    command: EditCommand,
    chunks: HashMap<ChunkKey, ChunkSnapshot>,
}

impl FrozenWorldEdit {
    /// 冻结区块的载荷费用，按独立快照计量供任务接纳使用。
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.chunks.values().fold(0_usize, |bytes, snapshot| {
            bytes.saturating_add(snapshot.payload_bytes())
        })
    }

    /// 在调用方选择的线程计算候选，无变化时也保留读集供发布线程复核。
    ///
    /// # Errors
    ///
    /// 命令、前置条件或冻结区域不满足共享编辑规则时拒绝候选。
    pub fn prepare(self) -> Result<WorldEditCandidate, EditError> {
        let inner = prepare_command(&self.command, &self.content, &self)?;
        Ok(WorldEditCandidate {
            owner: self.owner,
            inner,
        })
    }
}

impl ChunkSource for FrozenWorldEdit {
    fn chunk(&self, key: ChunkKey) -> Lookup<ContentChunk> {
        self.chunks
            .get(&key)
            .map_or(Lookup::NotResident, |snapshot| {
                Lookup::Known(snapshot.data().clone())
            })
    }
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

    /// 冻结命令的可访问区域；未驻留的区域保持未知，由候选计算按实际读取判断。
    ///
    /// # Errors
    ///
    /// 命令预检范围非法或超出编辑预算时拒绝。
    pub fn freeze_edit(&self, command: EditCommand) -> Result<FrozenWorldEdit, EditError> {
        let chunks = command
            .scope()?
            .chunks()
            .filter_map(|key| match self.snapshot(key) {
                Lookup::Known(snapshot) => Some((key, snapshot)),
                Lookup::NotResident => None,
            })
            .collect();
        Ok(FrozenWorldEdit {
            owner: Arc::clone(&self.owner),
            content: Arc::clone(self.content()),
            command,
            chunks,
        })
    }

    fn prepare_edit(&self, command: &EditCommand) -> Result<WorldEditCandidate, EditError> {
        Ok(WorldEditCandidate {
            owner: Arc::clone(&self.owner),
            inner: prepare_command(command, self.content(), self)?,
        })
    }

    /// 基于当前驻留快照只读计算一条编辑命令的候选结果，并绑定当前驻留运行身份。
    ///
    /// # Errors
    ///
    /// 命令内容非法、目标未驻留、前置失配或违反共存放置规则时返回 [`EditError`]。
    pub fn evaluate_edit(&self, command: &EditCommand) -> Result<WorldEditPreparation, EditError> {
        let candidate = self.prepare_edit(command)?;
        if candidate.inner.write_chunks().next().is_none() {
            Ok(WorldEditPreparation::NoChange)
        } else {
            Ok(WorldEditPreparation::Candidate(candidate))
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
        let candidate = self.prepare_edit(command)?;
        self.publish_candidate(&candidate, reserve)
    }
}
