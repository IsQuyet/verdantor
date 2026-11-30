use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use bevy_ecs::prelude::Resource;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkIndex, Lookup};
use world_state::{ChunkSnapshot, CommitPoint, SavedWatermark, StateError, WorldRun};
use worldgen::Generator;

use crate::{
    ChunkReplacement, EditPublishError, InterestId, PublishedCommit, ResidencyError,
    geometry::{self, GeometryBatch, GeometryCache},
    interest::Interest,
    publication,
    task::RunScope,
};

use super::{
    slots::{Slot, SlotTable, WorkState},
    types::{ResidencyLimits, ResidencyStats, SampleRef},
};

/// 基础 Chunk 的兴趣、任务与驻留所有者，由模拟线程独占写入。
///
/// 生成任务不持有本对象，也不能直接安装结果。生成完成安装基线，内容转换另经整批发布。
/// 卸载按区域最近持久变化与同运行耐久前缀判断，不能凭兴趣消失直接丢弃状态。
#[derive(Resource)]
pub struct Residency<G: Generator + 'static> {
    pub(crate) generator: Arc<G>,
    pub(super) limits: ResidencyLimits,
    pub(crate) owner: Arc<RunScope>,
    // Some 绑定了能恢复本世代精确快照的加载器；None 仅能重新生成基线。
    pub(super) saved: Option<SavedWatermark>,
    pub(super) published: CommitPoint,
    pub(super) allowed_spaces: Option<HashSet<SpaceId>>,
    pub(super) next_serial: u64,
    pub(super) interests: HashMap<InterestId, Interest>,
    // 每个来源对 load 范围内的 key 恰好贡献一次，只有零边界会改变 Slot。
    pub(super) desired: HashMap<ChunkKey, usize>,
    pub(super) interest_work: usize,
    pub(super) slots: SlotTable,
    pub(super) in_flight: HashMap<u64, ChunkKey>,
    pub(crate) geometry: GeometryCache,
    #[cfg(test)]
    pub(super) check_work: CheckWork,
}

#[cfg(test)]
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct CheckWork {
    pub(super) membership_keys: usize,
    pub(super) changed_interest_pairs: usize,
}

impl<G: Generator + 'static> Residency<G> {
    /// 建立新的驻留实例，旧实例任务即使编号相同也不能安装到这里。
    #[must_use]
    pub fn new(run: WorldRun, generator: Arc<G>, limits: ResidencyLimits) -> Self {
        Self::build(run, None, generator, limits)
    }

    /// 从已确认耐久切点建立持久驻留实例。
    ///
    /// 任务须通过 [`crate::GenerationJob::run_with`] 使用本次运行的恢复器；
    /// 恢复器须能从已确认前缀重建快照的内容、列版本和逐 Brick 历史。
    ///
    /// # Errors
    ///
    /// 起始切点的运行身份与 `run` 不一致时返回 [`StateError::RunMismatch`]。
    pub fn new_at(
        run: WorldRun,
        published: CommitPoint,
        generator: Arc<G>,
        limits: ResidencyLimits,
    ) -> Result<Self, ResidencyError> {
        if published.run() != run {
            return Err(StateError::RunMismatch.into());
        }
        Ok(Self::build(
            run,
            Some(SavedWatermark::from_confirmed(published)),
            generator,
            limits,
        ))
    }

    fn build(
        run: WorldRun,
        saved: Option<SavedWatermark>,
        generator: Arc<G>,
        limits: ResidencyLimits,
    ) -> Self {
        let owner = Arc::new(RunScope::new(run));
        #[cfg(feature = "profiling")]
        if owner.diagnostic_id.is_none() {
            tracing::info!(
                target: "verdantor::profiling",
                world_run = ?run,
                outcome = "diagnostic_identity_unavailable",
                "world.generation.owner_identity.result",
            );
        }
        Self {
            generator,
            limits,
            owner,
            saved,
            published: saved.map_or_else(|| CommitPoint::baseline(run), SavedWatermark::point),
            allowed_spaces: None,
            next_serial: 0,
            interests: HashMap::new(),
            desired: HashMap::new(),
            interest_work: 0,
            slots: SlotTable::default(),
            in_flight: HashMap::new(),
            geometry: GeometryCache::default(),
            #[cfg(test)]
            check_work: CheckWork::default(),
        }
    }

    /// 限制本次运行允许接纳兴趣的空间清单；未设置时沿用生成器支持的全部空间。
    pub fn set_allowed_spaces(&mut self, spaces: impl IntoIterator<Item = SpaceId>) {
        self.allowed_spaces = Some(spaces.into_iter().collect());
    }

    /// 本次驻留所属的世界与启动世代。
    #[must_use]
    pub fn run_id(&self) -> WorldRun {
        self.owner.run
    }

    /// 本次世界运行使用的内容解释身份，空驻留状态同样可用于协议上下文校验。
    #[must_use]
    pub fn content_id(&self) -> content::ContentId {
        self.generator.content().id()
    }

    /// 当前完整发布的世界观察切点，生成任务与驻留迁移不会推进它。
    #[must_use]
    pub const fn published_at(&self) -> CommitPoint {
        self.published
    }

    /// 去重后期望载入的 Chunk 数，供加载容量接纳直接读取。
    #[must_use]
    pub fn desired_len(&self) -> usize {
        self.desired.len()
    }

    /// 将已驻留区域的条件替换作为同一次内容提交发布。
    ///
    /// 全部前置状态、来源与最终容量检查通过后，才替换任一区域并推进切点。
    /// 返回 `None` 表示全部载荷没有逻辑净变化，不分配提交号。
    /// 此入口不执行玩家操作、不校验跨区域读依赖，也不承担持久化。
    ///
    /// # Errors
    ///
    /// 重复目标、目标未驻留、前置状态或内容上下文失配、提交号耗尽、容量不足时
    /// 保留全部原快照、计费与发布切点。
    pub fn publish(
        &mut self,
        updates: Vec<ChunkReplacement>,
    ) -> Result<Option<CommitPoint>, ResidencyError> {
        match self
            .publish_with_reservation(updates, |_, _| -> Result<(), std::convert::Infallible> {
                Ok(())
            }) {
            Ok(Some((commit, ()))) => Ok(Some(commit.point())),
            Ok(None) => Ok(None),
            Err(EditPublishError::Residency(error)) => Err(error),
            Err(
                EditPublishError::Evaluation(_)
                | EditPublishError::Revalidate(_)
                | EditPublishError::Reservation(_),
            ) => unreachable!("publish 内部仅产生驻留错误"),
        }
    }

    /// 在发布屏障内先校验全部前置条件与驻留预算，再通过 `reserve` 预留外部容量后原子安装。
    ///
    /// 仅在产生非空净变化且全部驻留校验通过后才调用 `reserve`；
    /// `reserve` 返回错误时，原快照、计费、切点与兴趣变化均保持不变。
    ///
    /// # Errors
    ///
    /// 驻留前置或容量校验失败返回 [`EditPublishError::Residency`]，
    /// 下游预留拒绝返回 [`EditPublishError::Reservation`]。
    pub fn publish_with_reservation<T, R, F>(
        &mut self,
        updates: Vec<ChunkReplacement>,
        reserve: F,
    ) -> Result<Option<(PublishedCommit, T)>, EditPublishError<R>>
    where
        R: std::fmt::Debug,
        F: FnOnce(CommitPoint, &[ChunkSnapshot]) -> Result<T, R>,
    {
        self.publish_prepared_with_reservation(updates, None, reserve)
    }

    pub(crate) fn publish_prepared_with_reservation<T, R, F>(
        &mut self,
        updates: Vec<ChunkReplacement>,
        draft: Option<&GeometryBatch>,
        reserve: F,
    ) -> Result<Option<(PublishedCommit, T)>, EditPublishError<R>>
    where
        R: std::fmt::Debug,
        F: FnOnce(CommitPoint, &[ChunkSnapshot]) -> Result<T, R>,
    {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "world.publish",
            world_run = ?self.run_id(),
            update_count = updates.len(),
        )
        .entered();
        let result: Result<Option<(PublishedCommit, T)>, EditPublishError<R>> = (|| {
            let mut keys = HashSet::with_capacity(updates.len());
            let mut changes = Vec::with_capacity(updates.len());
            for update in updates {
                let key = update.key;
                if !keys.insert(key) {
                    return Err(ResidencyError::DuplicateUpdate { key }.into());
                }
                let Some(Slot::Resident(previous)) = self.slots.entries.get(&key) else {
                    return Err(ResidencyError::NotResident { key }.into());
                };
                if update.base.run() != self.run_id() {
                    return Err(ResidencyError::from(StateError::RunMismatch).into());
                }
                if let Some(change) = publication::prepare(&previous.snapshot, update)? {
                    changes.push(change);
                }
            }
            if changes.is_empty() {
                return Ok(None);
            }
            let at = self.published.next().map_err(ResidencyError::from)?;
            let snapshots = changes
                .into_iter()
                .map(|change| change.finish(at))
                .collect::<Result<Vec<_>, _>>()?;
            self.check_residency_budget(self.interests.values(), &snapshots)?;
            let planned = self.slots.plan_replace_batch(snapshots, self.limits)?;
            let commit_snapshots = planned.snapshots();
            let geometry_changes = commit_snapshots
                .iter()
                .map(|snapshot| (snapshot.key(), geometry::solid_mask(snapshot)))
                .collect::<Vec<_>>();
            let geometry = self.prepare_interaction(&commit_snapshots, draft)?;
            let ticket = reserve(at, &commit_snapshots).map_err(EditPublishError::Reservation)?;
            let published_keys = self.slots.apply_planned_batch(planned);
            self.geometry.remove_changed(geometry_changes);
            self.geometry.apply(&geometry);
            self.published = at;
            self.register_interest_changes(published_keys);
            Ok(Some((
                PublishedCommit::new(at, commit_snapshots, geometry),
                ticket,
            )))
        })();
        #[cfg(feature = "profiling")]
        match &result {
            Ok(Some((commit, _))) => tracing::info!(
                target: "verdantor::profiling",
                world_run = ?self.run_id(),
                outcome = "published",
                commit_point = ?commit.point(),
                "world.publish.result",
            ),
            Ok(None) => tracing::info!(
                target: "verdantor::profiling",
                world_run = ?self.run_id(),
                outcome = "no_logical_change",
                "world.publish.result",
            ),
            Err(error) => tracing::info!(
                target: "verdantor::profiling",
                world_run = ?self.run_id(),
                outcome = "failed",
                error = ?error,
                "world.publish.result",
            ),
        }
        result
    }

    fn prepare_interaction(
        &self,
        snapshots: &[ChunkSnapshot],
        draft: Option<&GeometryBatch>,
    ) -> Result<GeometryBatch, ResidencyError> {
        let roots = geometry::roots(
            snapshots
                .iter()
                .map(|snapshot| (snapshot.key(), geometry::solid_mask(snapshot))),
            |key| self.desired.contains_key(&key),
            |key| matches!(self.snapshot_ref(key), Lookup::Known(_)),
        )?;
        let updates: HashMap<_, _> = snapshots
            .iter()
            .map(|snapshot| (snapshot.key(), snapshot))
            .collect();
        let lookup = |key| {
            updates
                .get(&key)
                .map_or_else(|| self.snapshot_ref(key), |&snap| Lookup::Known(snap))
        };
        match draft {
            Some(draft) => draft.rebound(&roots, lookup),
            None => GeometryBatch::prepare(&roots, lookup, |key| self.geometry.get(key)),
        }
    }

    pub(crate) fn wants_interaction(&self, key: ChunkKey) -> bool {
        self.desired.contains_key(&key)
            && geometry::neighborhood(key)
                .all(|source| matches!(self.snapshot_ref(source), Lookup::Known(_)))
    }

    /// 按需准备已驻留区块的交互几何，并安装到当前世界的派生缓存。
    ///
    /// 不改变驻留需求、快照、发布切点或 I/O 状态。可寻址世界边界之外的来源沿用
    /// 几何构建器定义的合法延拓；其余邻域来源必须全部已驻留。
    ///
    /// # Errors
    ///
    /// 归属区块或必需邻域未驻留、几何构建失败或载荷超出缓存预算时拒绝，且不安装
    /// 部分结果。
    ///
    /// # Panics
    ///
    /// 仅当单根几何批次违反其内部“每个请求根恰有一个结果”的不变量时触发。
    pub fn prepare_interaction_geometry(
        &mut self,
        key: ChunkKey,
    ) -> Result<Arc<mesh::InteractionGeometry>, ResidencyError> {
        if matches!(self.snapshot_ref(key), Lookup::NotResident) {
            return Err(ResidencyError::NotResident { key });
        }
        for source in geometry::neighborhood(key).filter(|&source| source != key) {
            if matches!(self.snapshot_ref(source), Lookup::NotResident) {
                return Err(ResidencyError::NotResident { key: source });
            }
        }
        let batch = GeometryBatch::prepare(
            &[key],
            |source| self.snapshot_ref(source),
            |root| self.geometry.get(root),
        )?;
        let geometry = Arc::clone(
            &batch
                .entries()
                .first()
                .expect("单根几何批次包含请求归属区块")
                .1,
        );
        self.geometry.apply(&batch);
        Ok(geometry)
    }

    /// 读取最近一次配套安装的权威交互几何。未准备或已失效时返回 `None`。
    #[must_use]
    pub fn interaction(&self, key: ChunkKey) -> Option<&Arc<mesh::InteractionGeometry>> {
        self.geometry.get(key)
    }

    /// 采纳存储确认的完整前缀，供后续兴趣准入和卸载使用。
    ///
    /// 返回持久实例的水位是否推进。临时实例仍以生成基线作为可恢复边界。
    ///
    /// # Errors
    ///
    /// 水位跨运行、越过完整发布切点或后退时拒绝，保留原水位。
    pub fn observe_saved(&mut self, saved: SavedWatermark) -> Result<bool, ResidencyError> {
        let through = saved.point();
        if through.compare(self.published)?.is_gt() {
            return Err(ResidencyError::FutureWatermark);
        }
        let Some(previous) = self.saved else {
            return Ok(false);
        };
        let next = previous.advance(through)?;
        self.saved = Some(next);
        Ok(next != previous)
    }

    pub(super) fn can_reload(&self, snapshot: &ChunkSnapshot) -> bool {
        let saved = self
            .saved
            .unwrap_or_else(|| SavedWatermark::baseline(self.run_id()));
        saved.covers(snapshot.changed_at()) == Ok(true)
            && snapshot.generation() == self.generator.input_id(snapshot.key().space())
            && snapshot.data().content().id() == self.generator.content().id()
    }

    /// 取得可跨任务持有的不可变驻留快照，未知或失败均不是空气。
    #[must_use]
    pub fn snapshot(&self, key: ChunkKey) -> Lookup<ChunkSnapshot> {
        match self.snapshot_ref(key) {
            Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
            Lookup::NotResident => Lookup::NotResident,
        }
    }

    /// 借用当前驻留快照供同步预检使用；借用期间驻留状态保持不可变。
    ///
    /// 需要跨越当前调用阶段持有快照时使用 [`Self::snapshot`] 取得拥有值。
    #[must_use]
    pub fn snapshot_ref(&self, key: ChunkKey) -> Lookup<&ChunkSnapshot> {
        match self.slots.entries.get(&key) {
            Some(Slot::Resident(data)) => Lookup::Known(&data.snapshot),
            _ => Lookup::NotResident,
        }
    }

    /// 查询精确世界格，并保留与编号绑定的内容上下文。
    #[must_use]
    pub fn sample(&self, pos: WorldPos) -> Lookup<SampleRef<'_>> {
        match self.slots.entries.get(&ChunkKey::containing(pos)) {
            Some(Slot::Resident(data)) => Lookup::Known(SampleRef::new(
                data.snapshot.data().data().get(ChunkIndex::containing(pos)),
                &data.snapshot,
            )),
            _ => Lookup::NotResident,
        }
    }

    /// 返回当前目录和物理在途请求的统计，不计外部仍持有的快照。
    #[must_use]
    pub fn stats(&self) -> ResidencyStats {
        let mut stats = ResidencyStats {
            desired: self.desired.len(),
            queued: 0,
            in_flight: self.in_flight.len(),
            resident: self.slots.resident.chunks,
            resident_bytes: self.slots.resident.bytes,
            failed: 0,
            blocked: 0,
        };
        for slot in self.slots.entries.values() {
            match slot {
                Slot::Pending(WorkState::Queued) => stats.queued += 1,
                Slot::Pending(WorkState::Failed) => stats.failed += 1,
                Slot::Pending(WorkState::Blocked) => stats.blocked += 1,
                Slot::Pending(WorkState::Loading(_) | WorkState::Deferred) | Slot::Resident(_) => {}
            }
        }
        stats
    }

    /// 当前因外部存储未确认切点暂缓恢复的槽位数，随最后一个兴趣移除自动回收。
    #[must_use]
    pub fn deferred_count(&self) -> usize {
        self.slots.deferred.len()
    }

    /// 将当前仍被需要的暂缓恢复项按预算重新排队，返回本次恢复排队的数量。
    pub fn resume_deferred(&mut self, budget: usize) -> usize {
        if budget == 0 || self.slots.deferred.is_empty() {
            return 0;
        }
        let mut deferred: Vec<_> = self.slots.deferred.iter().copied().collect();
        deferred.sort_unstable_by_key(|key| (key.space().0, key.coords()));
        let mut resumed = 0;
        for key in deferred.into_iter().take(budget) {
            if self.slots.set_pending(key, WorkState::Queued) {
                resumed += 1;
            }
        }
        resumed
    }
}
