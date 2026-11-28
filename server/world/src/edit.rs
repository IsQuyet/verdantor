use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk};
use edit::{
    CheckedEdit, ChunkSource, EditCandidate, EditCommand, EditError, prepare_checked_command,
    prepare_command,
};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, CommitPoint, StateError};
use worldgen::Generator;

use crate::{
    ChunkReplacement, EditPublishError, PublishedCommit, Residency, ResidencyError,
    geometry::{self, GeometryBatch},
    publication,
    task::RunScope,
};

/// 绑定特定驻留实例与世界运行的编辑候选，防止跨运行误发到具有相同基线的新世界。
#[derive(Debug, Clone)]
pub struct WorldEditCandidate {
    owner: Arc<RunScope>,
    inner: EditCandidate,
    prepared: Option<Box<PreparedEdit>>,
}

#[derive(Debug, Default, Clone)]
struct PreparedEdit {
    geometry: GeometryBatch,
    overlay: HashMap<ChunkKey, ChunkSnapshot>,
    rejection: Option<EditError>,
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
    samples: u32,
    base: CommitPoint,
    chunks: HashMap<ChunkKey, ChunkSnapshot>,
    geometry: HashMap<ChunkKey, Option<Arc<mesh::InteractionGeometry>>>,
}

impl FrozenWorldEdit {
    /// 冻结区块和可复用几何的载荷费用，按独立来源计量供任务接纳使用。
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.chunks
            .values()
            .map(ChunkSnapshot::payload_bytes)
            .chain(
                self.geometry
                    .values()
                    .flatten()
                    .map(|part| part.retained_bytes()),
            )
            .fold(0_usize, usize::saturating_add)
    }

    /// 编辑扫描格数与可能需要重新提取交互几何的归属数，供调度成本估计使用。
    #[must_use]
    pub fn work_upper_bound(&self) -> (u32, usize) {
        (self.samples, self.geometry.len())
    }

    /// 在调用方选择的线程计算候选数据和交互几何。无变化时保留实读集以供复核。
    ///
    /// # Errors
    ///
    /// 编辑规则不满足、切点耗尽或几何预算不足时拒绝候选。
    pub fn prepare(self) -> Result<WorldEditCandidate, EditPublishError> {
        let (inner, rejection) = match prepare_checked_command(&self.command, &self.content, &self)?
        {
            CheckedEdit::Candidate(candidate) => (candidate, None),
            CheckedEdit::Rejected { reason, reads } => (reads, Some(reason)),
        };
        let mut prepared = self.prepare_geometry(&inner)?;
        prepared.rejection = rejection;
        Ok(WorldEditCandidate {
            owner: self.owner,
            inner,
            prepared: Some(Box::new(prepared)),
        })
    }

    fn prepare_geometry(&self, inner: &EditCandidate) -> Result<PreparedEdit, EditPublishError> {
        if inner.write_chunks().next().is_none() {
            return Ok(PreparedEdit::default());
        }
        let at = self.base.next().map_err(ResidencyError::from)?;
        let mut overlay = HashMap::new();
        for merged in inner.verify_and_merge(&self.content, self)? {
            let previous = self
                .chunks
                .get(&merged.key)
                .ok_or(ResidencyError::NotResident { key: merged.key })?;
            let update = ChunkReplacement {
                key: merged.key,
                base: previous.changed_at(),
                data: merged.data,
            };
            if let Some(change) = publication::prepare(previous, update)? {
                overlay.insert(merged.key, change.finish(at)?);
            }
        }
        let roots = geometry::roots(
            overlay
                .values()
                .map(|snapshot| (snapshot.key(), geometry::solid_mask(snapshot))),
            |key| self.geometry.contains_key(&key),
            |_| true,
        )?;
        let geometry = GeometryBatch::prepare(
            &roots,
            |key| {
                overlay
                    .get(&key)
                    .or_else(|| self.chunks.get(&key))
                    .map_or(Lookup::NotResident, Lookup::Known)
            },
            |key| self.geometry.get(&key).and_then(Option::as_ref),
        )?;
        Ok(PreparedEdit {
            geometry,
            overlay,
            rejection: None,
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
        let scope = command.scope()?;
        let geometry: HashMap<_, _> = scope
            .chunks()
            .flat_map(geometry::neighborhood)
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .filter(|&key| self.wants_interaction(key))
            .map(|key| (key, self.geometry.get(key).cloned()))
            .collect();
        let chunks = scope
            .chunks()
            .chain(geometry.keys().copied().flat_map(geometry::neighborhood))
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .filter_map(|key| match self.snapshot(key) {
                Lookup::Known(snapshot) => Some((key, snapshot)),
                Lookup::NotResident => None,
            })
            .collect();
        Ok(FrozenWorldEdit {
            owner: Arc::clone(&self.owner),
            content: Arc::clone(self.content()),
            command,
            samples: scope.samples(),
            base: self.published_at(),
            chunks,
            geometry,
        })
    }

    fn prepare_edit(&self, command: &EditCommand) -> Result<WorldEditCandidate, EditError> {
        Ok(WorldEditCandidate {
            owner: Arc::clone(&self.owner),
            inner: prepare_command(command, self.content(), self)?,
            prepared: None,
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
        let verified = candidate.inner.verify(self.content(), self)?;
        let prepared = candidate.prepared.as_deref();
        if let Some(reason) = prepared.and_then(|draft| draft.rejection) {
            return Err(reason.into());
        }
        let mut updates = Vec::new();
        for key in candidate.inner.write_chunks() {
            let Lookup::Known(current) = self.snapshot_ref(key) else {
                return Err(edit::RevalidateError::NotResident(key).into());
            };
            let data = match prepared.and_then(|draft| draft.overlay.get(&key)) {
                Some(draft) => {
                    let (live, unchanged) = verified
                        .target(key)
                        .ok_or(edit::RevalidateError::NotResident(key))?;
                    if unchanged {
                        draft.data().clone()
                    } else {
                        // 只贴回写集，保留后台几何刚验证过的同一批混合槽引用。
                        let masks = candidate
                            .inner
                            .write_patch(key)
                            .ok_or(edit::RevalidateError::NotResident(key))?
                            .masks();
                        let data = live.data().overlay_bricks(draft.data().data(), masks);
                        ContentChunk::new(Arc::clone(self.content()), data).map_err(
                            |(index, reason)| edit::RevalidateError::InvalidMergedChunk {
                                key,
                                index,
                                reason,
                            },
                        )?
                    }
                }
                None => verified.merge(key)?,
            };
            updates.push(ChunkReplacement {
                key,
                base: current.changed_at(),
                data,
            });
        }
        let geometry = prepared.map(|draft| &draft.geometry);
        self.publish_prepared_with_reservation(updates, geometry, reserve)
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
