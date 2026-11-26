use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use bevy_ecs::prelude::Resource;
use space::{ChunkKey, WorldPos};
use voxel::{ChunkIndex, Lookup};
use world_state::{ChunkSnapshot, CommitPoint, StateError, WorldRun};
use worldgen::Generator;

use crate::{
    ChunkReplacement, InterestId, ResidencyError, interest::Interest, publication, task::RunScope,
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
    pub(super) generator: Arc<G>,
    pub(super) limits: ResidencyLimits,
    pub(super) owner: Arc<RunScope>,
    pub(super) published: CommitPoint,
    pub(super) next_serial: u64,
    pub(super) interests: HashMap<InterestId, Interest>,
    // 每个来源对 load 范围内的 key 恰好贡献一次，只有零边界会改变 Slot。
    pub(super) desired: HashMap<ChunkKey, usize>,
    pub(super) interest_work: usize,
    pub(super) slots: SlotTable,
    pub(super) in_flight: HashMap<u64, ChunkKey>,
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
            published: CommitPoint::baseline(run),
            next_serial: 0,
            interests: HashMap::new(),
            desired: HashMap::new(),
            interest_work: 0,
            slots: SlotTable::default(),
            in_flight: HashMap::new(),
            #[cfg(test)]
            check_work: CheckWork::default(),
        }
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
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "world.publish",
            world_run = ?self.run_id(),
            update_count = updates.len(),
        )
        .entered();
        let result: Result<Option<CommitPoint>, ResidencyError> = (|| {
            let mut keys = HashSet::with_capacity(updates.len());
            let mut changes = Vec::with_capacity(updates.len());
            for update in updates {
                let key = update.key;
                if !keys.insert(key) {
                    return Err(ResidencyError::DuplicateUpdate { key });
                }
                let Some(Slot::Resident(previous)) = self.slots.entries.get(&key) else {
                    return Err(ResidencyError::NotResident { key });
                };
                if update.base.run() != self.run_id() {
                    return Err(StateError::RunMismatch.into());
                }
                if let Some(change) = publication::prepare(&previous.snapshot, update)? {
                    changes.push(change);
                }
            }
            if changes.is_empty() {
                return Ok(None);
            }
            let at = self.published.next()?;
            let snapshots = changes
                .into_iter()
                .map(|change| change.finish(at))
                .collect::<Result<Vec<_>, _>>()?;
            self.check_residency_budget(self.interests.values(), &snapshots)?;
            let published_keys = self.slots.replace_batch(snapshots, self.limits)?;
            self.published = at;
            self.register_interest_changes(published_keys);
            Ok(Some(at))
        })();
        #[cfg(feature = "profiling")]
        match &result {
            Ok(Some(at)) => tracing::info!(
                target: "verdantor::profiling",
                world_run = ?self.run_id(),
                outcome = "published",
                commit_point = ?at,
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

    // 当前恢复路径只有同一生成输入的基线；持久水位和载荷外观均不提供历史恢复能力。
    // 兴趣接纳、候选发布与实际卸载共同消费这个加载器能力判断。
    pub(super) fn can_reload(&self, snapshot: &ChunkSnapshot) -> bool {
        snapshot.changed_at() == CommitPoint::baseline(self.run_id())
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
                Slot::Pending(WorkState::Loading(_)) | Slot::Resident(_) => {}
            }
        }
        stats
    }
}
