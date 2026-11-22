use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    num::NonZeroUsize,
    sync::Arc,
};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use space::{ChunkKey, ChunkRange, VoxelBox, WorldPos};
use voxel::{ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, CommitPoint, SavedWatermark, StateError, WorldRun};
use worldgen::Generator;

use crate::{
    ChunkUpdate, GenerationCompletion, GenerationJob, InterestId, InterestOrder, ResidencyError,
    interest::Interest,
    publication,
    task::{JobOutput, RunScope},
};

/// 驻留与任务接纳的有界预算。
#[derive(Debug, Clone, Copy)]
pub struct ResidencyLimits {
    /// 所有兴趣的加载成员数量上限，重叠兴趣按各自工作量保守计费。
    ///
    /// 每个兴趣的待检查集合是当前加载成员的子集，其条目数量也由此预算约束。
    /// 此预算约束工作项数量，`HashSet` 的容量与分配器开销由容器管理。
    pub max_interest_work: NonZeroUsize,
    /// 尚未交回结果的物理任务上限，取消需求不会提前释放此容量。
    pub max_in_flight: NonZeroUsize,
    /// 必须加载或保留的去重 Chunk 并集上限，同时约束实际驻留与物理在途任务总数。
    ///
    /// 接纳并集包含全部活动加载成员、任一滞回内的现有驻留，以及当前加载器无法恢复的
    /// 现有驻留；实际退休前的额外基线驻留继续占用调度槽位。
    pub max_resident_chunks: NonZeroUsize,
    /// 按每个 `ChunkData` 可达内存之和计费的载荷预算。
    ///
    /// 不跨 Chunk 扣除共享，也不包含共享内容快照、目录元数据和外部持有的旧快照。
    pub max_resident_bytes: NonZeroUsize,
}

/// 一次完成结果的明确处置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    /// 结果通过来源与容量检查，成为当前驻留数据。
    Installed,
    /// 请求或所属实例已失效，结果未修改当前状态。
    Stale,
    /// 尚未执行的任务被取消，当前仍需要时保留排队需求。
    Cancelled,
}

/// 从目录事实派生的只读统计。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyStats {
    /// 去重后期望载入的 Chunk 数。
    pub desired: usize,
    /// 等待派发的 Chunk 数。
    pub queued: usize,
    /// 物理在途任务数，包括已经取消需求但尚未交回的任务。
    pub in_flight: usize,
    /// 当前驻留 Chunk 数。
    pub resident: usize,
    /// 当前驻留载荷的保守计费字节数。
    pub resident_bytes: usize,
    /// 生成或来源校验失败、等待显式重试的 Chunk 数。
    pub failed: usize,
    /// 因驻留容量不足而等待的 Chunk 数。
    pub blocked: usize,
}

/// 一次借用查询中的合法采样及其内容解释上下文。
#[derive(Debug, Clone, Copy)]
pub struct SampleRef<'a> {
    sample: VoxelSample,
    source: &'a ChunkSnapshot,
}
impl SampleRef<'_> {
    /// 单格三列值。
    #[must_use]
    pub const fn sample(&self) -> VoxelSample {
        self.sample
    }
    /// 解释这份采样编号的不可变内容快照。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        self.source.data().content()
    }

    /// 运行、区域、生成来源和列版本均来自这份不可变事实。
    #[must_use]
    pub const fn source(&self) -> &ChunkSnapshot {
        self.source
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkState {
    Queued,
    Loading(u64),
    Failed,
    Blocked,
}

#[derive(Debug)]
struct ResidentSlot {
    snapshot: ChunkSnapshot,
    // 由不可变 ChunkData 一次派生，随该驻留事实替换或移除，不跨区域扣除共享。
    payload_bytes: usize,
}

#[derive(Debug)]
enum Slot {
    Pending(WorkState),
    Resident(ResidentSlot),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ResidentUsage {
    chunks: usize,
    bytes: usize,
}

#[derive(Default)]
struct SlotTable {
    entries: HashMap<ChunkKey, Slot>,
    // entries 是唯一事实来源，只有 install/evict 可以改变 Resident 及此派生合计。
    resident: ResidentUsage,
    // 仅索引 entries 中的 Queued，状态转换在本所有者内同步维护。
    queued: HashSet<ChunkKey>,
}
impl SlotTable {
    fn pending(&self, key: &ChunkKey) -> Option<WorkState> {
        match self.entries.get(key) {
            Some(Slot::Pending(state)) => Some(*state),
            _ => None,
        }
    }

    // 不暴露可变状态引用，所有非驻留转换都同步更新派发索引。
    fn set_pending(&mut self, key: ChunkKey, state: WorkState) -> bool {
        let Some(Slot::Pending(previous)) = self.entries.get_mut(&key) else {
            return false;
        };
        *previous = state;
        if state == WorkState::Queued {
            self.queued.insert(key);
        } else {
            self.queued.remove(&key);
        }
        true
    }

    fn add_desired(&mut self, key: ChunkKey) {
        if let Entry::Vacant(entry) = self.entries.entry(key) {
            entry.insert(Slot::Pending(WorkState::Queued));
            self.queued.insert(key);
        }
    }

    fn remove_desired(&mut self, key: ChunkKey) {
        if matches!(self.entries.get(&key), Some(Slot::Pending(_))) {
            self.entries.remove(&key);
            self.queued.remove(&key);
        }
    }

    fn install(
        &mut self,
        snapshot: ChunkSnapshot,
        limits: ResidencyLimits,
    ) -> Result<(), ResidencyError> {
        let key = snapshot.key();
        let (resident, payload_bytes) = match self.plan_install(&snapshot, limits) {
            Ok(plan) => plan,
            Err(error) => {
                self.set_pending(key, WorkState::Blocked);
                return Err(error);
            }
        };
        self.entries.insert(
            key,
            Slot::Resident(ResidentSlot {
                snapshot,
                payload_bytes,
            }),
        );
        self.queued.remove(&key);
        self.resident = resident;
        Ok(())
    }

    fn plan_install(
        &self,
        snapshot: &ChunkSnapshot,
        limits: ResidencyLimits,
    ) -> Result<(ResidentUsage, usize), ResidencyError> {
        let key = snapshot.key();
        let previous = match self.entries.get(&key) {
            Some(Slot::Resident(previous)) => Some(previous.payload_bytes),
            _ => None,
        };
        let chunks = self
            .resident
            .chunks
            .checked_sub(usize::from(previous.is_some()))
            .and_then(|chunks| chunks.checked_add(1))
            .filter(|&chunks| chunks <= limits.max_resident_chunks.get())
            .ok_or(ResidencyError::ResidentLimit { key })?;
        let required = snapshot.data().data().memory_usage().total_bytes();
        let used = self
            .resident
            .bytes
            .checked_sub(previous.unwrap_or(0))
            .ok_or(ResidencyError::PayloadLimit {
                key,
                required,
                remaining: 0,
            })?;
        let remaining = limits.max_resident_bytes.get().checked_sub(used).ok_or(
            ResidencyError::PayloadLimit {
                key,
                required,
                remaining: 0,
            },
        )?;
        let bytes = used
            .checked_add(required)
            .filter(|&bytes| bytes <= limits.max_resident_bytes.get())
            .ok_or(ResidencyError::PayloadLimit {
                key,
                required,
                remaining,
            })?;
        Ok((ResidentUsage { chunks, bytes }, required))
    }

    // 调用方持有唯一可变借用，所有可能失败的容量检查先于任何替换。
    fn replace_batch(
        &mut self,
        snapshots: Vec<ChunkSnapshot>,
        limits: ResidencyLimits,
    ) -> Result<HashSet<ChunkKey>, ResidencyError> {
        let mut bytes = self.resident.bytes;
        let mut replacements = Vec::with_capacity(snapshots.len());
        let mut keys = HashSet::with_capacity(snapshots.len());
        for snapshot in snapshots {
            let key = snapshot.key();
            if !keys.insert(key) {
                return Err(ResidencyError::DuplicateUpdate { key });
            }
            let Some(Slot::Resident(previous)) = self.entries.get(&key) else {
                return Err(ResidencyError::NotResident { key });
            };
            bytes =
                bytes
                    .checked_sub(previous.payload_bytes)
                    .ok_or(ResidencyError::PayloadLimit {
                        key,
                        required: 0,
                        remaining: 0,
                    })?;
            let payload_bytes = snapshot.data().data().memory_usage().total_bytes();
            replacements.push(ResidentSlot {
                snapshot,
                payload_bytes,
            });
        }
        for replacement in &replacements {
            let key = replacement.snapshot.key();
            let remaining = limits.max_resident_bytes.get().saturating_sub(bytes);
            bytes = bytes
                .checked_add(replacement.payload_bytes)
                .filter(|&total| total <= limits.max_resident_bytes.get())
                .ok_or(ResidencyError::PayloadLimit {
                    key,
                    required: replacement.payload_bytes,
                    remaining,
                })?;
        }
        for replacement in replacements {
            self.entries
                .insert(replacement.snapshot.key(), Slot::Resident(replacement));
        }
        self.resident.bytes = bytes;
        Ok(keys)
    }

    fn evict(&mut self, keys: &[ChunkKey]) -> Result<(), ResidencyError> {
        let Some(&first) = keys.first() else {
            return Ok(());
        };
        // keys 来自本表一次只读收集的唯一候选，全部 checked 预检后才移除任何驻留事实。
        let mut removed_bytes = 0_usize;
        for key in keys {
            let Some(Slot::Resident(resident)) = self.entries.get(key) else {
                return Err(ResidencyError::SourceMismatch { key: *key });
            };
            removed_bytes = removed_bytes.checked_add(resident.payload_bytes).ok_or(
                ResidencyError::PayloadLimit {
                    key: *key,
                    required: resident.payload_bytes,
                    remaining: 0,
                },
            )?;
        }
        let chunks = self
            .resident
            .chunks
            .checked_sub(keys.len())
            .ok_or(ResidencyError::ResidentLimit { key: first })?;
        let bytes =
            self.resident
                .bytes
                .checked_sub(removed_bytes)
                .ok_or(ResidencyError::PayloadLimit {
                    key: first,
                    required: removed_bytes,
                    remaining: self.resident.bytes,
                })?;
        for key in keys {
            self.entries.remove(key);
        }
        self.resident = ResidentUsage { chunks, bytes };
        for (&key, slot) in &mut self.entries {
            if let Slot::Pending(state @ WorkState::Blocked) = slot {
                *state = WorkState::Queued;
                self.queued.insert(key);
            }
        }
        Ok(())
    }
}

/// 基础 Chunk 的兴趣、任务与驻留所有者，由模拟线程独占写入。
///
/// 生成任务不持有本对象，也不能直接安装结果。生成完成安装基线，内容转换另经整批发布。
/// 卸载按区域最近持久变化与同运行耐久前缀判断，不能凭兴趣消失直接丢弃状态。
#[derive(Resource)]
pub struct Residency<G: Generator + 'static> {
    generator: Arc<G>,
    limits: ResidencyLimits,
    owner: Arc<RunScope>,
    published: CommitPoint,
    next_serial: u64,
    interests: HashMap<InterestId, Interest>,
    // 每个来源对 load 范围内的 key 恰好贡献一次，只有零边界会改变 Slot。
    desired: HashMap<ChunkKey, usize>,
    interest_work: usize,
    slots: SlotTable,
    in_flight: HashMap<u64, ChunkKey>,
    #[cfg(test)]
    check_work: CheckWork,
}

#[cfg(test)]
#[derive(Debug, Default, PartialEq, Eq)]
struct CheckWork {
    membership_keys: usize,
    changed_interest_pairs: usize,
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
        updates: Vec<ChunkUpdate>,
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

    /// 原子替换一个兴趣的加载、滞回与排序事实，较小的 `priority` 优先。
    ///
    /// 加载成员以来源引用计数形成并集，重叠来源不会重复生成。`order` 独立于范围：
    /// 一般范围工作可用盒中点，观察需求传入批准的 Chunk 中心，范围裁剪后仍按该中心评分。
    /// 成员更新只访问量化后范围的进出差量，交集保留当前任务、失败状态及检查义务。
    /// 每个来源的完整加载工作量独立计费。
    ///
    /// 接纳先检查候选全部加载成员、任一候选滞回范围内的现有驻留以及加载器无法恢复的
    /// 现有驻留的去重并集。只枚举受工作预算约束的加载范围与有界驻留表，滞回只做包含查询。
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

    // 当前恢复路径只有同一生成输入的基线；持久水位和载荷外观均不提供历史恢复能力。
    // 兴趣接纳、候选发布与实际卸载共同消费这个加载器能力判断。
    fn can_reload(&self, snapshot: &ChunkSnapshot) -> bool {
        snapshot.changed_at() == CommitPoint::baseline(self.run_id())
            && snapshot.generation() == self.generator.input_id(snapshot.key().space())
            && snapshot.data().content().id() == self.generator.content().id()
    }

    fn check_residency_budget<'a>(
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

    fn register_interest_changes(&mut self, changed: impl IntoIterator<Item = ChunkKey>) {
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
                // Loading 的物理任务仍留在 in_flight，完成时凭 serial 判为过期。
                self.slots.remove_desired(key);
            } else {
                *entry.get_mut() -= 1;
            }
        }
    }

    /// 按每次预算移交生成请求，任务须执行或取消后交回完成结果。
    ///
    /// 已取消需求的物理任务仍占在途容量，防止反复移动兴趣创建无限后台工作。
    ///
    /// # Errors
    ///
    /// 任务编号不足以完整派发本批时拒绝本批，不回绕或部分派发。
    pub fn load_requests(
        &mut self,
        budget: usize,
    ) -> Result<Vec<GenerationJob<G>>, ResidencyError> {
        let physical = self.in_flight.len();
        let available = self
            .limits
            .max_in_flight
            .get()
            .saturating_sub(physical)
            .min(
                self.limits
                    .max_resident_chunks
                    .get()
                    .saturating_sub(self.slots.resident.chunks)
                    .saturating_sub(physical),
            )
            .min(budget);
        if available == 0 {
            return Ok(Vec::new());
        }
        // 只扫描可派发索引，以最新来源评分，不缓存中心或优先级变化前的距离。
        let mut keys = Vec::with_capacity(self.slots.queued.len());
        for &key in &self.slots.queued {
            let rank = self
                .interests
                .values()
                .filter_map(|interest| interest.rank(key))
                .min()
                .ok_or(ResidencyError::SourceMismatch { key })?;
            keys.push((rank, key));
        }
        let order = |(rank, key): &((u8, u128), ChunkKey)| (*rank, key.space().0, key.coords());
        if available < keys.len() {
            keys.select_nth_unstable_by_key(available, order);
            keys.truncate(available);
        }
        keys.sort_unstable_by_key(order);
        let count = u64::try_from(keys.len()).map_err(|_| ResidencyError::TicketExhausted)?;
        self.next_serial
            .checked_add(count)
            .ok_or(ResidencyError::TicketExhausted)?;
        let mut jobs = Vec::with_capacity(keys.len());
        for (_, key) in keys {
            self.next_serial += 1;
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(
                target: "verdantor::profiling",
                "world.generation.dispatch",
                world_run = ?self.owner.run,
                generation_owner_id = ?self.owner.diagnostic_id,
                generation_serial = self.next_serial,
                chunk = ?key,
            )
            .entered();
            self.slots
                .set_pending(key, WorkState::Loading(self.next_serial));
            self.in_flight.insert(self.next_serial, key);
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", world_run = ?self.owner.run, generation_owner_id = ?self.owner.diagnostic_id, generation_serial = self.next_serial, chunk = ?key, outcome = "dispatched", "world.generation.dispatch.result");
            jobs.push(GenerationJob {
                generator: Arc::clone(&self.generator),
                owner: Arc::clone(&self.owner),
                serial: self.next_serial,
                key,
                input: self.generator.input_id(key.space()),
            });
        }
        Ok(jobs)
    }

    /// 在所有者线程检查并接纳一个完成结果，不允许任务直接发布。
    ///
    /// # Errors
    ///
    /// 生成失败、输入或内容来源不符、驻留数或载荷字节超预算时不安装结果。
    /// 生成错误等待显式重试，容量错误在腾出驻留空间后可重试。
    pub fn complete(
        &mut self,
        completion: GenerationCompletion,
    ) -> Result<InstallOutcome, ResidencyError> {
        let GenerationCompletion {
            owner,
            serial,
            key,
            input,
            result,
        } = completion;
        #[cfg(feature = "profiling")]
        let source_owner_id = owner.diagnostic_id;
        #[cfg(feature = "profiling")]
        let target_owner_id = self.owner.diagnostic_id;
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "world.generation.install",
            world_run = ?owner.run,
            source_owner_id = ?source_owner_id,
            target_owner_id = ?target_owner_id,
            generation_serial = serial,
            chunk = ?key,
        )
        .entered();
        if !Arc::ptr_eq(&self.owner, &owner) || self.in_flight.get(&serial) != Some(&key) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "stale_owner_or_serial", "world.generation.install.result");
            return Ok(InstallOutcome::Stale);
        }
        self.in_flight.remove(&serial);
        if self.slots.pending(&key) != Some(WorkState::Loading(serial)) {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "stale_pending_state", "world.generation.install.result");
            return Ok(InstallOutcome::Stale);
        }
        let result = match result {
            JobOutput::Cancelled => {
                self.slots.set_pending(key, WorkState::Queued);
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "cancelled", "world.generation.install.result");
                return Ok(InstallOutcome::Cancelled);
            }
            JobOutput::Generated(result) => result,
        };
        if input != self.generator.input_id(key.space()) {
            self.slots.set_pending(key, WorkState::Failed);
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "invalid_generation_input", "world.generation.install.result");
            return Err(ResidencyError::SourceMismatch { key });
        }
        let data = match result {
            Ok(data) => data,
            Err((index, error)) => {
                self.slots.set_pending(key, WorkState::Failed);
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "generation_failed", "world.generation.install.result");
                return Err(ResidencyError::Generation { key, index, error });
            }
        };
        if data.content().id() != self.generator.content().id() {
            self.slots.set_pending(key, WorkState::Failed);
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "content_mismatch", "world.generation.install.result");
            return Err(ResidencyError::SourceMismatch { key });
        }
        if let Err(error) = self.slots.install(
            ChunkSnapshot::baseline(self.owner.run, key, input, data),
            self.limits,
        ) {
            #[cfg(feature = "profiling")]
            tracing::info!(
                target: "verdantor::profiling",
                world_run = ?owner.run,
                source_owner_id = ?source_owner_id,
                target_owner_id = ?target_owner_id,
                generation_serial = serial,
                chunk = ?key,
                outcome = if matches!(
                    &error,
                    ResidencyError::ResidentLimit { .. } | ResidencyError::PayloadLimit { .. }
                ) {
                    "capacity_blocked"
                } else {
                    "install_failed"
                },
                "world.generation.install.result",
            );
            return Err(error);
        }
        self.register_interest_changes([key]);
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", world_run = ?owner.run, source_owner_id = ?source_owner_id, target_owner_id = ?target_owner_id, generation_serial = serial, chunk = ?key, outcome = "installed", "world.generation.install.result");
        Ok(InstallOutcome::Installed)
    }

    /// 将仍然需要的失败或容量阻塞项重新排队，不扫描世界或丢失原需求。
    pub fn retry(&mut self, key: ChunkKey) -> bool {
        if matches!(
            self.slots.pending(&key),
            Some(WorkState::Failed | WorkState::Blocked)
        ) {
            self.slots.set_pending(key, WorkState::Queued)
        } else {
            false
        }
    }

    /// 按预算卸载已离开所有滞回范围、耐久且可由当前加载器恢复的 Chunk。
    ///
    /// 当前加载器只能重建生成基线。非零变化历史即使已经保存或载荷恢复原值，
    /// 仍保留权威快照，直到恢复加载路径能够恢复内容与历史，不能仅凭水位卸载。
    ///
    /// # Errors
    ///
    /// 耐久前缀不属于本次世界运行时拒绝，不卸载任何数据。
    pub fn evict_saved(
        &mut self,
        budget: usize,
        saved: SavedWatermark,
    ) -> Result<Vec<ChunkKey>, ResidencyError> {
        if saved.point().run() != self.run_id() {
            return Err(StateError::RunMismatch.into());
        }
        let mut candidates: Vec<_> = self
            .slots
            .entries
            .iter()
            .filter_map(|(&key, slot)| {
                let Slot::Resident(data) = slot else {
                    return None;
                };
                (self.can_reload(&data.snapshot)
                    && !self
                        .interests
                        .values()
                        .any(|interest| interest.retention.contains(key)))
                .then_some((key, data.snapshot.changed_at()))
            })
            .collect();
        candidates.sort_unstable_by_key(|(key, _)| (key.space().0, key.coords()));
        let mut evicted = Vec::new();
        for (key, changed) in candidates {
            if evicted.len() == budget {
                break;
            }
            if saved.covers(changed)? {
                evicted.push(key);
            }
        }
        self.slots.evict(&evicted)?;
        self.register_interest_changes(evicted.iter().copied());
        Ok(evicted)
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
            Some(Slot::Resident(data)) => Lookup::Known(SampleRef {
                sample: data.snapshot.data().data().get(ChunkIndex::containing(pos)),
                source: &data.snapshot,
            }),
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

#[cfg(test)]
mod tests {
    use content::{ContentChunk, ContentRuleError, PackSource, compile};
    use proptest::prelude::*;
    use space::{RegionId, SpaceId};
    use voxel::{ChunkData, NaturalId, NaturalSample};
    use world_state::{ColumnVersion, CommitPoint, CommitSeq, RunEpoch, WorldId};
    use worldgen::{DensityBounds, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

    use super::*;

    #[cfg(feature = "profiling")]
    #[derive(Clone)]
    struct ProfilingCapture(Arc<std::sync::Mutex<Vec<String>>>);

    #[cfg(feature = "profiling")]
    impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
    where
        S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _id: &tracing::span::Id,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let mut fields = ProfilingFields::default();
            attrs.record(&mut fields);
            self.0.lock().unwrap().push(format!(
                "span:{}:{}:{}",
                attrs.metadata().target(),
                attrs.metadata().name(),
                fields.0,
            ));
        }

        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let mut fields = ProfilingFields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(format!(
                "event:{}:{}:{}",
                event.metadata().target(),
                event.metadata().name(),
                fields.0,
            ));
        }
    }

    #[cfg(feature = "profiling")]
    #[derive(Default)]
    struct ProfilingFields(String);

    #[cfg(feature = "profiling")]
    impl tracing::field::Visit for ProfilingFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            use std::fmt::Write as _;
            let _ = write!(self.0, "{}={value:?};", field.name());
        }
    }

    fn directory() -> Residency<TerrainGenerator> {
        let source = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let generator = TerrainGenerator::new(
            Arc::new(compile(&[source]).unwrap()),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap();
        Residency::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(generator),
            ResidencyLimits {
                max_interest_work: NonZeroUsize::new(2).unwrap(),
                max_in_flight: NonZeroUsize::new(2).unwrap(),
                max_resident_chunks: NonZeroUsize::new(2).unwrap(),
                max_resident_bytes: NonZeroUsize::new(4096).unwrap(),
            },
        )
    }

    fn request_two(directory: &mut Residency<TerrainGenerator>) {
        let bounds = VoxelBox::new(
            WorldPos::new(SpaceId(1), [0, 1024, 0]),
            WorldPos::new(SpaceId(1), [63, 1055, 31]),
        )
        .unwrap();
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
    }

    // 生产路径的成员登记工作量只等于进出差量，未消费集合连续移动后仍受当前加载体积约束。
    #[test]
    fn pending_membership_work_visits_only_entering_and_leaving_keys() {
        let mut directory = shared_directory(1024, 1_000_000, false);
        directory.limits.max_interest_work = NonZeroUsize::new(2048).unwrap();
        let id = InterestId(1);
        directory
            .set_interest(
                id,
                accounting_bounds(0, 1023),
                accounting_bounds(0, 1025),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.check_work.membership_keys, 1024);
        for min in [1, 2] {
            directory
                .set_interest(
                    id,
                    accounting_bounds(min, min + 1023),
                    accounting_bounds(0, 1025),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            let interest = &directory.interests[&id];
            assert_eq!(interest.pending_checks.len(), interest.count);
            assert!(
                interest
                    .pending_checks
                    .iter()
                    .all(|key| interest.load.contains(*key))
            );
        }
        assert_eq!(directory.check_work.membership_keys, 1028);
        let checks = directory.take_interest_changes(id).unwrap();
        assert_eq!(
            checks,
            (2..=1025).map(accounting_key).collect::<HashSet<_>>()
        );
        directory
            .set_interest(
                id,
                accounting_bounds(2, 1025),
                accounting_bounds(-5, 1030),
                3,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.check_work.membership_keys, 1028);
        assert_eq!(directory.check_work.changed_interest_pairs, 0);
        assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
        assert_eq!(directory.desired_len(), 1024);
        assert_eq!(directory.interest_work, 1024);
    }

    // 未消费集合从大范围缩成单成员时回收历史容量，交集义务和新进入义务均完整保留。
    #[test]
    fn shrinking_load_reclaims_pending_capacity_without_losing_checks() {
        for target in [512, 2048] {
            let mut directory = shared_directory(1024, 1_000_000, false);
            directory.limits.max_interest_work = NonZeroUsize::new(1024).unwrap();
            let id = InterestId(1);
            directory
                .set_interest(
                    id,
                    accounting_bounds(0, 1023),
                    accounting_bounds(0, 1023),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            let original_capacity = directory.interests[&id].pending_checks.capacity();
            assert!(original_capacity >= 1024);
            directory
                .set_interest(
                    id,
                    accounting_bounds(target, target),
                    accounting_bounds(target, target),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            let interest = &directory.interests[&id];
            assert_eq!(
                interest.pending_checks,
                HashSet::from([accounting_key(target)])
            );
            assert!(interest.pending_checks.capacity() <= 4 * interest.pending_checks.len());
            assert!(interest.pending_checks.capacity() < original_capacity);
            let delta_work = if target < 1024 { 1023 } else { 1025 };
            assert_eq!(directory.check_work.membership_keys, 1024 + delta_work);
            assert_eq!(directory.interest_work, 1);
            assert_eq!(
                directory.take_interest_changes(id),
                Some(HashSet::from([accounting_key(target)]))
            );
        }
    }

    // 离开全部未消费键且没有新进入键时，空集合也释放旧分配。
    #[test]
    fn shrinking_load_releases_empty_pending_capacity() {
        let mut directory = shared_directory(1024, 1_000_000, false);
        directory.limits.max_interest_work = NonZeroUsize::new(1024).unwrap();
        let id = InterestId(1);
        directory
            .set_interest(
                id,
                accounting_bounds(0, 0),
                accounting_bounds(0, 0),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        directory.take_interest_changes(id).unwrap();
        directory
            .set_interest(
                id,
                accounting_bounds(0, 1023),
                accounting_bounds(0, 1023),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.interests[&id].pending_checks.len(), 1023);
        directory
            .set_interest(
                id,
                accounting_bounds(0, 0),
                accounting_bounds(0, 0),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.interests[&id].pending_checks.capacity(), 0);
        assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
        assert_eq!(directory.check_work.membership_keys, 1 + 1023 + 1023);
    }

    // 生产登记按变化键与来源的笛卡尔积检查包含关系，无净变化和失败发布均不登记。
    #[test]
    fn changed_fact_registration_visits_interests_without_enumerating_load_members() {
        let mut directory = shared_directory(1024, 1_000_000, false);
        directory.limits.max_interest_work = NonZeroUsize::new(2048).unwrap();
        directory
            .set_interest(
                InterestId(1),
                accounting_bounds(0, 1023),
                accounting_bounds(0, 1023),
                2,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        directory
            .set_interest(
                InterestId(2),
                accounting_bounds(0, 0),
                accounting_bounds(0, 0),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let job = directory.load_requests(1).unwrap().pop().unwrap();
        assert_eq!(job.key(), accounting_key(0));
        assert_eq!(
            directory.complete(job.run(&mut ())).unwrap(),
            InstallOutcome::Installed
        );
        assert_eq!(directory.check_work.changed_interest_pairs, 2);
        let base = directory.published_at();
        let original = directory.generator.data.clone();
        assert_eq!(
            directory.publish(vec![ChunkUpdate {
                key: accounting_key(0),
                base,
                data: original.clone(),
            }]),
            Ok(None)
        );
        assert_eq!(directory.check_work.changed_interest_pairs, 2);
        let mut edit = original.data().edit();
        edit.set_natural(
            ChunkIndex::new(0).unwrap(),
            NaturalSample::new(NaturalId(0), 200).unwrap(),
        );
        let changed = ContentChunk::new(Arc::clone(original.content()), edit.finish()).unwrap();
        let at = directory
            .publish(vec![ChunkUpdate {
                key: accounting_key(0),
                base,
                data: changed,
            }])
            .unwrap()
            .unwrap();
        assert_eq!(directory.check_work.changed_interest_pairs, 4);
        for id in [InterestId(1), InterestId(2)] {
            directory.take_interest_changes(id).unwrap();
        }
        assert!(
            directory
                .publish(vec![ChunkUpdate {
                    key: accounting_key(0),
                    base,
                    data: original.clone(),
                }])
                .is_err()
        );
        assert_eq!(directory.check_work.changed_interest_pairs, 4);
        directory
            .publish(vec![ChunkUpdate {
                key: accounting_key(0),
                base: at,
                data: original,
            }])
            .unwrap()
            .unwrap();
        assert_eq!(directory.check_work.changed_interest_pairs, 6);
        for id in [InterestId(1), InterestId(2)] {
            assert_eq!(
                directory.take_interest_changes(id),
                Some(HashSet::from([accounting_key(0)]))
            );
        }
        assert_eq!(directory.check_work.membership_keys, 1025);
    }

    // 卸载只在成功后按实际键检查当前来源，范围外键不会进入待检查集合。
    #[test]
    fn eviction_registration_counts_only_successful_actual_keys() {
        let mut directory = shared_directory(2, 1_000_000, false);
        let id = InterestId(1);
        directory
            .set_interest(
                id,
                accounting_bounds(0, 1),
                accounting_bounds(0, 1),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        directory.take_interest_changes(id).unwrap();
        directory
            .set_interest(
                id,
                accounting_bounds(1, 1),
                accounting_bounds(1, 1),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let before = directory.check_work.changed_interest_pairs;
        let saved = SavedWatermark::baseline(directory.run_id());
        assert!(directory.evict_saved(0, saved).unwrap().is_empty());
        assert_eq!(directory.check_work.changed_interest_pairs, before);
        assert_eq!(
            directory.evict_saved(2, saved).unwrap(),
            [accounting_key(0)]
        );
        assert_eq!(directory.check_work.changed_interest_pairs, before + 1);
        assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
        assert!(directory.evict_saved(2, saved).unwrap().is_empty());
        assert_eq!(directory.check_work.changed_interest_pairs, before + 1);
    }

    // 量化范围不变时保留全部状态，加载表面退出也不能重置交集内的失败或阻塞项。
    #[test]
    fn quantized_motion_and_overlap_preserve_pending_states() {
        let mut directory = shared_directory(4, 1_000_000, false);
        let initial = accounting_bounds(0, 2);
        directory
            .set_interest(
                InterestId(1),
                initial,
                initial,
                2,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        directory
            .slots
            .set_pending(accounting_key(0), WorkState::Failed);
        directory
            .slots
            .set_pending(accounting_key(1), WorkState::Blocked);
        let loading = directory.load_requests(1).unwrap().pop().unwrap();
        assert_eq!(loading.key(), accounting_key(2));
        let same_chunks = VoxelBox::new(
            initial.min().checked_offset([1, 1, 1]).unwrap(),
            initial
                .max_inclusive()
                .checked_offset([-1, -1, -1])
                .unwrap(),
        )
        .unwrap();
        let before = directory.stats();
        directory
            .set_interest(
                InterestId(1),
                same_chunks,
                initial,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.stats(), before);
        assert_eq!(
            directory.slots.pending(&accounting_key(0)),
            Some(WorkState::Failed)
        );
        assert_eq!(
            directory.slots.pending(&accounting_key(1)),
            Some(WorkState::Blocked)
        );
        assert_eq!(
            directory.slots.pending(&accounting_key(2)),
            Some(WorkState::Loading(loading.serial))
        );
        let shifted = accounting_bounds(1, 3);
        directory
            .set_interest(
                InterestId(1),
                shifted,
                shifted,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.slots.pending(&accounting_key(0)), None);
        assert_eq!(
            directory.slots.pending(&accounting_key(1)),
            Some(WorkState::Blocked)
        );
        assert_eq!(
            directory.slots.pending(&accounting_key(2)),
            Some(WorkState::Loading(loading.serial))
        );
        assert_eq!(
            directory.slots.pending(&accounting_key(3)),
            Some(WorkState::Queued)
        );
        assert_eq!(
            directory.complete(loading.cancel()).unwrap(),
            InstallOutcome::Cancelled
        );
        assert_resident_accounting(&directory);
    }

    // 最后退出后重入的排队或加载状态不会被旧 serial 完成覆盖，物理容量只归还一次。
    #[test]
    fn stale_serial_after_reentry_preserves_queued_or_loading_replacement() {
        for dispatch_new in [false, true] {
            let mut directory = shared_directory(4, 1_000_000, false);
            let bounds = accounting_bounds(0, 0);
            directory
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            let old = directory.load_requests(1).unwrap().pop().unwrap();
            assert!(directory.remove_interest(InterestId(1)));
            directory
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            let new = dispatch_new.then(|| directory.load_requests(1).unwrap().pop().unwrap());
            let expected = new
                .as_ref()
                .map_or(WorkState::Queued, |job| WorkState::Loading(job.serial));
            let stale = old.cancel();
            assert_eq!(
                directory.complete(stale.clone()).unwrap(),
                InstallOutcome::Stale
            );
            assert_eq!(directory.slots.pending(&accounting_key(0)), Some(expected));
            assert_eq!(directory.stats().in_flight, usize::from(dispatch_new));
            let before = directory.stats();
            assert_eq!(directory.complete(stale).unwrap(), InstallOutcome::Stale);
            assert_eq!(directory.stats(), before);
            if let Some(new) = new {
                assert_eq!(
                    directory.complete(new.cancel()).unwrap(),
                    InstallOutcome::Cancelled
                );
            }
            assert_resident_accounting(&directory);
        }
    }

    // 实际成员更新支持世界两端、负坐标和跨空间，旧成员每次都完整退出。
    #[test]
    fn singleton_interest_motion_handles_world_edges_and_space_changes() {
        let mut directory = shared_directory(4, 1_000_000, false);
        for pos in [
            WorldPos::new(SpaceId(1), [i64::MIN; 3]),
            WorldPos::new(SpaceId(1), [i64::MAX; 3]),
            WorldPos::new(SpaceId(2), [i64::MAX; 3]),
            WorldPos::new(SpaceId(2), [-1; 3]),
        ] {
            let bounds = VoxelBox::new(pos, pos).unwrap();
            let key = ChunkKey::containing(pos);
            directory
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            assert_eq!(directory.desired, HashMap::from([(key, 1)]));
            assert_eq!(directory.slots.queued, HashSet::from([key]));
            assert_eq!(directory.slots.entries.len(), 1);
            let job = directory.load_requests(1).unwrap().pop().unwrap();
            assert_eq!(job.key(), key);
            directory.complete(job.cancel()).unwrap();
        }
        assert!(directory.remove_interest(InterestId(1)));
        assert!(directory.desired.is_empty());
        assert!(directory.slots.entries.is_empty());
        assert_resident_accounting(&directory);
    }

    // 超预算替换在改变成员、来源排序、工作量和在途凭证之前整体拒绝。
    #[test]
    fn rejected_replacement_preserves_membership_priority_and_loading_ticket() {
        let mut directory = shared_directory(8, 1_000_000, false);
        directory.limits.max_interest_work = NonZeroUsize::new(4).unwrap();
        directory
            .set_interest(
                InterestId(1),
                accounting_bounds(0, 1),
                accounting_bounds(0, 1),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        directory
            .set_interest(
                InterestId(2),
                accounting_bounds(1, 2),
                accounting_bounds(1, 2),
                2,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let loading = directory.load_requests(1).unwrap().pop().unwrap();
        let before = directory.stats();
        let desired = directory.desired.clone();
        assert_eq!(
            directory.set_interest(
                InterestId(1),
                accounting_bounds(0, 2),
                accounting_bounds(0, 2),
                3,
                InterestOrder::RangeMidpoint
            ),
            Err(ResidencyError::InterestBudget { limit: 4 })
        );
        assert_eq!(directory.stats(), before);
        assert_eq!(directory.desired, desired);
        assert_eq!(directory.interest_work, 4);
        assert_eq!(directory.interests[&InterestId(1)].priority, 0);
        assert_eq!(
            directory.complete(loading.cancel()).unwrap(),
            InstallOutcome::Cancelled
        );
        let jobs = directory.load_requests(4).unwrap();
        assert_eq!(
            jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
            [accounting_key(0), accounting_key(1), accounting_key(2)]
        );
        for job in jobs {
            directory.complete(job.cancel()).unwrap();
        }
        assert_resident_accounting(&directory);
    }

    proptest! {
        // 多来源移动、跨空间、优先级变更和退出与朴素全重建保持同一引用计数和派发次序。
        #[test]
        fn incremental_interests_match_full_rebuild_oracle(
            operations in prop::collection::vec(
                (0_u8..4, any::<bool>(), 0_u32..2,
                 prop::array::uniform3(-2_i64..=2),
                 prop::array::uniform3(0_i64..=2), 0_u8..4, 0_usize..=8),
                0..100,
            ),
        ) {
            check_interest_trajectory(operations)?;
        }
    }

    type InterestOperation = (u8, bool, u32, [i64; 3], [i64; 3], u8, usize);

    fn check_interest_trajectory(
        operations: Vec<InterestOperation>,
    ) -> proptest::test_runner::TestCaseResult {
        let mut directory = shared_directory(32, 1_000_000, false);
        directory.limits.max_interest_work = NonZeroUsize::new(32).unwrap();
        let mut sources: HashMap<InterestId, (VoxelBox, u8)> = HashMap::new();
        for (source, remove, space, min, size, priority, budget) in operations {
            let id = InterestId(u64::from(source));
            if remove {
                prop_assert_eq!(directory.remove_interest(id), sources.remove(&id).is_some());
            } else {
                let lower = ChunkKey::new(SpaceId(space), min).unwrap();
                let upper = ChunkKey::new(
                    SpaceId(space),
                    std::array::from_fn(|axis| min[axis] + size[axis]),
                )
                .unwrap();
                let load =
                    VoxelBox::new(lower.origin(), RegionId::from(upper).max_inclusive()).unwrap();
                let other_work: usize = sources
                    .iter()
                    .filter(|(key, _)| **key != id)
                    .map(|(_, (bounds, _))| {
                        bounds.cover_at_level(space::CHUNK_LEVEL).unwrap().count()
                    })
                    .sum();
                let count = load.cover_at_level(space::CHUNK_LEVEL).unwrap().count();
                let before = directory.stats();
                let result =
                    directory.set_interest(id, load, load, priority, InterestOrder::RangeMidpoint);
                if other_work + count > 32 {
                    prop_assert_eq!(result, Err(ResidencyError::InterestBudget { limit: 32 }));
                    prop_assert_eq!(directory.stats(), before);
                } else {
                    prop_assert_eq!(result, Ok(()));
                    sources.insert(id, (load, priority));
                }
            }
            let InterestOracle { counts, mut ranked } = rebuild_interest_oracle(&sources);
            prop_assert_eq!(&directory.desired, &counts);
            prop_assert_eq!(directory.interest_work, counts.values().sum::<usize>());
            for (id, (bounds, _)) in &sources {
                let expected_checks: HashSet<_> = bounds
                    .cover_at_level(space::CHUNK_LEVEL)
                    .unwrap()
                    .map(|region| ChunkKey::try_from(region).unwrap())
                    .collect();
                prop_assert_eq!(&directory.interests[id].pending_checks, &expected_checks);
            }
            prop_assert_eq!(directory.slots.entries.len(), counts.len());
            prop_assert_eq!(
                &directory.slots.queued,
                &counts.keys().copied().collect::<HashSet<_>>()
            );
            ranked.sort_unstable_by_key(|(rank, key)| (*rank, key.space().0, key.coords()));
            let expected: Vec<_> = ranked
                .into_iter()
                .take(budget.min(4))
                .map(|(_, key)| key)
                .collect();
            let jobs = directory.load_requests(budget).unwrap();
            prop_assert_eq!(
                jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
                expected
            );
            for job in jobs {
                prop_assert_eq!(
                    directory.complete(job.cancel()).unwrap(),
                    InstallOutcome::Cancelled
                );
            }
            assert_resident_accounting(&directory);
        }
        Ok(())
    }

    struct InterestOracle {
        counts: HashMap<ChunkKey, usize>,
        ranked: Vec<((u8, u128), ChunkKey)>,
    }

    fn rebuild_interest_oracle(sources: &HashMap<InterestId, (VoxelBox, u8)>) -> InterestOracle {
        let mut counts = HashMap::new();
        let mut ranks = HashMap::new();
        for &(bounds, priority) in sources.values() {
            let min = ChunkKey::containing(bounds.min()).coords();
            let max = ChunkKey::containing(bounds.max_inclusive()).coords();
            for region in bounds.cover_at_level(space::CHUNK_LEVEL).unwrap() {
                let key = ChunkKey::try_from(region).unwrap();
                *counts.entry(key).or_default() += 1;
                let distance = key
                    .coords()
                    .into_iter()
                    .enumerate()
                    .map(|(axis, value)| {
                        let offset =
                            2 * i128::from(value) - i128::from(min[axis]) - i128::from(max[axis]);
                        offset.unsigned_abs().pow(2)
                    })
                    .sum::<u128>();
                let rank = (priority, distance);
                ranks
                    .entry(key)
                    .and_modify(|previous: &mut (u8, u128)| *previous = (*previous).min(rank))
                    .or_insert(rank);
            }
        }
        InterestOracle {
            counts,
            ranked: ranks.into_iter().map(|(key, rank)| (rank, key)).collect(),
        }
    }

    // 列来源归零与水位推进均不代表当前加载器能恢复非零变化历史。
    #[test]
    fn restored_columns_and_saved_watermarks_do_not_make_history_regenerable() {
        let mut directory = directory();
        request_two(&mut directory);
        for job in directory.load_requests(2).unwrap() {
            directory
                .complete(job.run(&mut Scratch::default()))
                .unwrap();
        }
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let Lookup::Known(baseline) = directory.snapshot(key) else {
            panic!("已驻留基线");
        };
        let changed = CommitPoint::new(directory.run_id(), CommitSeq::new(5));
        let restored = ChunkSnapshot::new(
            key,
            baseline.generation(),
            baseline.data().clone(),
            [ColumnVersion::BASELINE; 3],
            changed,
            world_state::BrickChanges::uniform((changed).seq()),
        )
        .unwrap();
        directory.slots.install(restored, directory.limits).unwrap();
        directory.remove_interest(InterestId(1));
        let saved =
            SavedWatermark::from_confirmed(CommitPoint::new(directory.run_id(), CommitSeq::new(4)));
        let evicted = directory.evict_saved(2, saved).unwrap();
        assert_eq!(evicted, [ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap()]);
        assert!(matches!(directory.snapshot(key), Lookup::Known(_)));
        assert!(
            directory
                .evict_saved(2, saved.advance(changed).unwrap())
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            directory.set_interest(
                InterestId(2),
                accounting_bounds(1, 2),
                accounting_bounds(1, 2),
                0,
                InterestOrder::RangeMidpoint,
            ),
            Err(ResidencyError::ResidencyBudget { limit: 2 })
        );
        assert_eq!(directory.take_interest_changes(InterestId(2)), None);
    }

    // 请求编号必须足以容纳整批，否则保持排队状态与容量。
    #[test]
    fn insufficient_serials_reject_the_whole_batch_without_wrapping() {
        let mut directory = directory();
        request_two(&mut directory);
        directory.next_serial = u64::MAX - 1;
        assert!(matches!(
            directory.load_requests(2),
            Err(ResidencyError::TicketExhausted)
        ));
        assert_eq!(directory.stats().queued, 2);
        assert_eq!(directory.stats().in_flight, 0);
        let job = directory.load_requests(1).unwrap().pop().unwrap();
        assert_eq!(job.serial, u64::MAX);
        directory.complete(job.cancel()).unwrap();
        assert!(matches!(
            directory.load_requests(1),
            Err(ResidencyError::TicketExhausted)
        ));
        assert_eq!(directory.stats().queued, 2);
        assert_eq!(directory.stats().in_flight, 0);
    }

    // 相同任务凭证不能绕过生成输入来源校验。
    #[test]
    fn matching_ticket_with_wrong_generation_input_cannot_install() {
        let mut directory = directory();
        request_two(&mut directory);
        let job = directory.load_requests(1).unwrap().pop().unwrap();
        let key = job.key();
        let alternate = TerrainGenerator::new(
            Arc::clone(directory.generator.content()),
            TerrainParameters {
                seed: 1,
                ..TerrainParameters::default()
            },
            &TerrainBindings::default(),
        )
        .unwrap();
        let mut completion = job.run(&mut Scratch::default());
        completion.input = alternate.input_id(key.space());
        assert_eq!(
            directory.complete(completion),
            Err(ResidencyError::SourceMismatch { key })
        );
        assert_eq!(directory.stats().resident, 0);
        assert_eq!(directory.stats().failed, 1);
        assert!(matches!(directory.snapshot(key), Lookup::NotResident));
        assert_resident_accounting(&directory);
    }

    struct SharedGenerator {
        base: Arc<TerrainGenerator>,
        data: ContentChunk,
    }
    impl Generator for SharedGenerator {
        type Scratch = ();

        fn content(&self) -> &Arc<CompiledContent> {
            self.base.content()
        }

        fn input_id(&self, space: space::SpaceId) -> world_state::GenerationId {
            self.base.input_id(space)
        }

        fn point(&self, pos: WorldPos) -> VoxelSample {
            self.data.data().get(ChunkIndex::containing(pos))
        }

        fn bounds(&self, _region: RegionId) -> DensityBounds {
            DensityBounds { min: 0, max: 255 }
        }

        fn chunk(
            &self,
            _key: ChunkKey,
            _scratch: &mut (),
        ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
            Ok(self.data.clone())
        }
    }

    fn shared_directory(chunks: usize, bytes: usize, mixed: bool) -> Residency<SharedGenerator> {
        let original = directory();
        let run = original.run_id();
        let base = original.generator;
        let data = ChunkData::from_fn(|index| {
            if mixed && index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        let data = ContentChunk::new(Arc::clone(base.content()), data).unwrap();
        Residency::new(
            run,
            Arc::new(SharedGenerator { base, data }),
            ResidencyLimits {
                max_interest_work: NonZeroUsize::new(16).unwrap(),
                max_in_flight: NonZeroUsize::new(4).unwrap(),
                max_resident_chunks: NonZeroUsize::new(chunks).unwrap(),
                max_resident_bytes: NonZeroUsize::new(bytes).unwrap(),
            },
        )
    }

    fn accounting_key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
    }

    fn accounting_bounds(min: i64, max: i64) -> VoxelBox {
        VoxelBox::new(
            accounting_key(min).origin(),
            RegionId::from(accounting_key(max)).max_inclusive(),
        )
        .unwrap()
    }

    // 从权威目录完整重算，不把条目费用或合计缓存当作 oracle。
    fn assert_resident_accounting<G: Generator + 'static>(directory: &Residency<G>) {
        let mut expected = ResidencyStats {
            desired: directory.desired.len(),
            queued: 0,
            in_flight: directory.in_flight.len(),
            resident: 0,
            resident_bytes: 0,
            failed: 0,
            blocked: 0,
        };
        for slot in directory.slots.entries.values() {
            match slot {
                Slot::Resident(resident) => {
                    let actual = resident.snapshot.data().data().memory_usage().total_bytes();
                    assert_eq!(resident.payload_bytes, actual);
                    expected.resident = expected.resident.checked_add(1).unwrap();
                    expected.resident_bytes = expected.resident_bytes.checked_add(actual).unwrap();
                }
                Slot::Pending(WorkState::Queued) => expected.queued += 1,
                Slot::Pending(WorkState::Failed) => expected.failed += 1,
                Slot::Pending(WorkState::Blocked) => expected.blocked += 1,
                Slot::Pending(WorkState::Loading(_)) => {}
            }
        }
        assert_eq!(
            directory.slots.resident,
            ResidentUsage {
                chunks: expected.resident,
                bytes: expected.resident_bytes
            }
        );
        assert_eq!(directory.stats(), expected);
        let queued = directory
            .slots
            .entries
            .iter()
            .filter_map(|(&key, slot)| {
                matches!(slot, Slot::Pending(WorkState::Queued)).then_some(key)
            })
            .collect::<HashSet<_>>();
        assert_eq!(directory.slots.queued, queued);
    }

    // 计数耗尽不影响无净变化提交，也不能让失败发布留下新快照。
    #[test]
    fn publication_exhaustion_preserves_state_and_accepts_noops() {
        let mut directory = shared_directory(1, 1_000_000, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let base = directory.published_at();
        directory.take_interest_changes(InterestId(1)).unwrap();
        let check_work = directory.check_work.changed_interest_pairs;
        directory.published = CommitPoint::new(directory.run_id(), CommitSeq::new(u64::MAX));
        let before = directory.stats();
        assert_eq!(
            directory.publish(vec![ChunkUpdate {
                key: accounting_key(0),
                base,
                data: directory.generator.data.clone(),
            }]),
            Ok(None)
        );
        let data = shared_directory(1, 1_000_000, true).generator.data.clone();
        assert_eq!(
            directory.publish(vec![ChunkUpdate {
                key: accounting_key(0),
                base,
                data
            }]),
            Err(ResidencyError::State(StateError::CounterExhausted))
        );
        assert_eq!(directory.stats(), before);
        assert_eq!(directory.check_work.changed_interest_pairs, check_work);
        assert_eq!(
            directory.take_interest_changes(InterestId(1)),
            Some(HashSet::new())
        );
        assert_eq!(directory.published_at().seq(), CommitSeq::new(u64::MAX));
        let Lookup::Known(snapshot) = directory.snapshot(accounting_key(0)) else {
            panic!("已驻留事实")
        };
        assert_eq!(snapshot.changed_at(), base);
    }

    fn fill_residents(directory: &mut Residency<SharedGenerator>) {
        for job in directory.load_requests(usize::MAX).unwrap() {
            assert_resident_accounting(directory);
            assert_eq!(
                directory.complete(job.run(&mut ())).unwrap(),
                InstallOutcome::Installed
            );
            assert_resident_accounting(directory);
        }
    }

    #[test]
    fn work_transitions_preserve_resident_usage() {
        // 取消、重复回报、生成失败、来源错误和重试都不能提前增加或扣除驻留载荷。
        let mut directory = shared_directory(4, 1_000_000, true);
        let bounds = accounting_bounds(0, 2);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let mut jobs = directory.load_requests(3).unwrap().into_iter();
        let cancellation = jobs.next().unwrap().cancel();
        assert_eq!(
            directory.complete(cancellation.clone()).unwrap(),
            InstallOutcome::Cancelled
        );
        assert_resident_accounting(&directory);
        assert_eq!(
            directory.complete(cancellation).unwrap(),
            InstallOutcome::Stale
        );
        assert_resident_accounting(&directory);
        let mut failed = jobs.next().unwrap().run(&mut ());
        let failed_key = failed.key();
        failed.result = JobOutput::Generated(Err((
            ChunkIndex::new(0).unwrap(),
            ContentRuleError::UnknownBlock(voxel::BlockId(1)),
        )));
        assert!(matches!(
            directory.complete(failed),
            Err(ResidencyError::Generation { .. })
        ));
        assert_resident_accounting(&directory);
        let mut wrong_content = jobs.next().unwrap().run(&mut ());
        let wrong_key = wrong_content.key();
        wrong_content.result = JobOutput::Generated(Ok(ContentChunk::new(
            Arc::new(compile(&[]).unwrap()),
            ChunkData::uniform(VoxelSample::AIR),
        )
        .unwrap()));
        assert_eq!(
            directory.complete(wrong_content),
            Err(ResidencyError::SourceMismatch { key: wrong_key })
        );
        assert_resident_accounting(&directory);
        assert!(directory.retry(failed_key));
        assert!(directory.retry(wrong_key));
        assert_resident_accounting(&directory);
        fill_residents(&mut directory);
        let before = directory.stats();
        assert!(!directory.retry(failed_key));
        assert_eq!(directory.stats(), before);
        assert_resident_accounting(&directory);
    }

    #[test]
    fn stale_results_and_interest_changes_preserve_accounting() {
        // 旧实例、旧订阅同一区域和未交回的物理任务都不由缓存决定身份。
        let mut directory = shared_directory(4, 1_000_000, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let old = directory.load_requests(1).unwrap().pop().unwrap();
        directory.remove_interest(InterestId(1));
        assert_resident_accounting(&directory);
        directory
            .set_interest(
                InterestId(2),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let current = directory.load_requests(1).unwrap().pop().unwrap();
        let completion = current.run(&mut ());
        assert_eq!(
            directory.complete(completion.clone()).unwrap(),
            InstallOutcome::Installed
        );
        assert_resident_accounting(&directory);
        assert_eq!(
            directory.complete(completion).unwrap(),
            InstallOutcome::Stale
        );
        assert_resident_accounting(&directory);
        assert_eq!(
            directory.complete(old.run(&mut ())).unwrap(),
            InstallOutcome::Stale
        );
        assert_resident_accounting(&directory);
        let mut other = shared_directory(4, 1_000_000, false);
        other
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let alien = other.load_requests(1).unwrap().pop().unwrap().run(&mut ());
        let before = directory.stats();
        assert_eq!(directory.complete(alien).unwrap(), InstallOutcome::Stale);
        assert_eq!(directory.stats(), before);
        assert_resident_accounting(&directory);
    }

    #[test]
    fn eviction_respects_retention_saved_watermarks_and_external_snapshots() {
        // 手工恢复“列版本归零但最近持久变化未保存”的事实，也必须经过同一安装计费边界。
        let mut directory = shared_directory(4, 1_000_000, true);
        let bounds = accounting_bounds(0, 2);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let Lookup::Known(held) = directory.snapshot(accounting_key(0)) else {
            panic!("已驻留事实");
        };
        let changed = CommitPoint::new(directory.run_id(), CommitSeq::new(5));
        let restored = ChunkSnapshot::new(
            held.key(),
            held.generation(),
            held.data().clone(),
            [ColumnVersion::BASELINE; 3],
            changed,
            world_state::BrickChanges::uniform((changed).seq()),
        )
        .unwrap();
        directory.slots.install(restored, directory.limits).unwrap();
        assert_resident_accounting(&directory);
        let load = accounting_bounds(2, 2);
        directory
            .set_interest(
                InterestId(1),
                load,
                accounting_bounds(1, 2),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_resident_accounting(&directory);
        let saved =
            SavedWatermark::from_confirmed(CommitPoint::new(directory.run_id(), CommitSeq::new(4)));
        assert!(directory.evict_saved(4, saved).unwrap().is_empty());
        assert_resident_accounting(&directory);
        let other_run = WorldRun {
            epoch: directory.run_id().epoch.next().unwrap(),
            ..directory.run_id()
        };
        let before = directory.stats();
        assert_eq!(
            directory.evict_saved(4, SavedWatermark::baseline(other_run)),
            Err(StateError::RunMismatch.into())
        );
        assert_eq!(directory.stats(), before);
        directory.remove_interest(InterestId(1));
        assert_resident_accounting(&directory);
        assert_eq!(
            directory.evict_saved(1, saved).unwrap(),
            [accounting_key(1)]
        );
        assert_resident_accounting(&directory);
        assert_eq!(
            directory
                .evict_saved(1, saved.advance(changed).unwrap())
                .unwrap(),
            [accounting_key(2)]
        );
        assert_resident_accounting(&directory);
        assert!(directory.evict_saved(0, saved).unwrap().is_empty());
        assert!(directory.evict_saved(4, saved).unwrap().is_empty());
        assert_resident_accounting(&directory);
        assert_eq!(directory.stats().resident, 1);
        assert!(held.data().data().memory_usage().total_bytes() > 0);
    }

    #[test]
    fn exact_payload_capacity_counts_shared_chunks_without_metadata() {
        // 同一非均匀底层载荷由多个区域共享时仍逐区计费，新增目录缓存元数据不能进入载荷预算。
        let source = shared_directory(2, 1_000_000, true);
        let charge = source.generator.data.data().memory_usage().total_bytes();
        let exact = charge.checked_mul(2).unwrap();
        for capacity in [exact, exact - 1] {
            let mut directory = shared_directory(2, capacity, true);
            let bounds = accounting_bounds(0, 1);
            directory
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            let mut jobs = directory.load_requests(2).unwrap().into_iter();
            assert_eq!(
                directory
                    .complete(jobs.next().unwrap().run(&mut ()))
                    .unwrap(),
                InstallOutcome::Installed
            );
            assert_resident_accounting(&directory);
            let second = jobs.next().unwrap();
            let key = second.key();
            let result = directory.complete(second.run(&mut ()));
            if capacity == exact {
                assert_eq!(result, Ok(InstallOutcome::Installed));
                assert_eq!(directory.stats().resident_bytes, exact);
                assert!(directory.load_requests(1).unwrap().is_empty());
            } else {
                assert_eq!(
                    result,
                    Err(ResidencyError::PayloadLimit {
                        key,
                        required: charge,
                        remaining: charge - 1
                    })
                );
                assert_eq!(directory.stats().resident, 1);
                assert_eq!(directory.stats().blocked, 1);
                assert!(directory.retry(key));
                assert_resident_accounting(&directory);
                let retried = directory.load_requests(1).unwrap().pop().unwrap();
                assert!(matches!(
                    directory.complete(retried.run(&mut ())),
                    Err(ResidencyError::PayloadLimit { .. })
                ));
                assert_resident_accounting(&directory);
                directory
                    .set_interest(
                        InterestId(1),
                        accounting_bounds(1, 1),
                        accounting_bounds(1, 1),
                        0,
                        InterestOrder::RangeMidpoint,
                    )
                    .unwrap();
                assert_eq!(
                    directory
                        .evict_saved(1, SavedWatermark::baseline(directory.run_id()))
                        .unwrap(),
                    [accounting_key(0)]
                );
                assert_eq!(directory.slots.pending(&key), Some(WorkState::Queued));
                assert_resident_accounting(&directory);
                fill_residents(&mut directory);
                assert_eq!(directory.stats().resident_bytes, charge);
            }
            assert_resident_accounting(&directory);
        }
    }

    #[test]
    fn count_limit_and_resident_replacement_preflight_usage() {
        // 满计数下替换同一个驻留项不应额外占一项，失败替换保持原事实和计费。
        let mut directory = shared_directory(1, 1_000_000, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let Lookup::Known(first) = directory.snapshot(accounting_key(0)) else {
            panic!("已驻留事实");
        };
        let second = ChunkSnapshot::baseline(
            directory.run_id(),
            accounting_key(1),
            first.generation(),
            first.data().clone(),
        );
        directory.slots.add_desired(accounting_key(1));
        let before = directory.stats();
        assert_eq!(
            directory.slots.install(second, directory.limits),
            Err(ResidencyError::ResidentLimit {
                key: accounting_key(1)
            })
        );
        assert_eq!(directory.stats().resident, before.resident);
        assert_eq!(directory.stats().resident_bytes, before.resident_bytes);
        assert_eq!(directory.stats().blocked, 1);
        assert_resident_accounting(&directory);
        let mixed = shared_directory(1, 1_000_000, true);
        let larger = ChunkSnapshot::baseline(
            directory.run_id(),
            first.key(),
            first.generation(),
            mixed.generator.data.clone(),
        );
        directory.limits.max_resident_bytes = NonZeroUsize::new(before.resident_bytes).unwrap();
        assert!(matches!(
            directory.slots.install(larger.clone(), directory.limits),
            Err(ResidencyError::PayloadLimit { .. })
        ));
        assert_resident_accounting(&directory);
        assert_eq!(directory.stats().resident_bytes, before.resident_bytes);
        directory.limits.max_resident_bytes = NonZeroUsize::new(1_000_000).unwrap();
        directory.slots.install(larger, directory.limits).unwrap();
        assert_resident_accounting(&directory);
        assert_eq!(directory.stats().resident, 1);
        assert!(directory.stats().resident_bytes > before.resident_bytes);
        directory.slots.install(first, directory.limits).unwrap();
        assert_resident_accounting(&directory);
        assert_eq!(directory.stats().resident_bytes, before.resident_bytes);
    }

    #[test]
    fn checked_usage_failures_precede_resident_mutation() {
        // 用私有计数字段注入实际分配无法达到的边界，只核对算术失败不造成半次增删。
        let mut directory = shared_directory(2, usize::MAX, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let original = directory.slots.resident;
        let Lookup::Known(snapshot) = directory.snapshot(accounting_key(0)) else {
            panic!("已驻留事实");
        };
        let next = ChunkSnapshot::baseline(
            directory.run_id(),
            accounting_key(1),
            snapshot.generation(),
            snapshot.data().clone(),
        );
        directory.slots.resident.chunks = usize::MAX;
        assert!(matches!(
            directory.slots.install(next.clone(), directory.limits),
            Err(ResidencyError::ResidentLimit { .. })
        ));
        assert!(!directory.slots.entries.contains_key(&accounting_key(1)));
        directory.slots.resident = ResidentUsage {
            bytes: usize::MAX,
            ..original
        };
        assert!(matches!(
            directory.slots.install(next, directory.limits),
            Err(ResidencyError::PayloadLimit { .. })
        ));
        assert!(!directory.slots.entries.contains_key(&accounting_key(1)));
        directory.slots.resident = ResidentUsage {
            chunks: 0,
            ..original
        };
        assert!(matches!(
            directory.slots.evict(&[snapshot.key()]),
            Err(ResidencyError::ResidentLimit { .. })
        ));
        assert!(directory.slots.entries.contains_key(&snapshot.key()));
        directory.slots.resident = ResidentUsage {
            bytes: original.bytes - 1,
            ..original
        };
        assert!(matches!(
            directory.slots.evict(&[snapshot.key()]),
            Err(ResidencyError::PayloadLimit { .. })
        ));
        assert!(directory.slots.entries.contains_key(&snapshot.key()));
        directory.slots.resident = original;
        assert_resident_accounting(&directory);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        // 随机交错兴趣切换、执行、取消、失败、重复回报、容量阻塞、重试和已保存卸载。
        #[test]
        fn resident_usage_matches_oracle_through_random_lifecycle(
            operations in prop::collection::vec((0_u8..9, -4_i64..=4, any::<usize>()), 0..160),
        ) {
            check_resident_lifecycle(operations)?;
        }
    }

    fn check_resident_lifecycle(
        operations: Vec<(u8, i64, usize)>,
    ) -> proptest::test_runner::TestCaseResult {
        let source = shared_directory(4, 1_000_000, true);
        let charge = source.generator.data.data().memory_usage().total_bytes();
        let mut directory = shared_directory(4, charge.checked_mul(2).unwrap(), true);
        let mut jobs = Vec::new();
        let mut previous: Option<GenerationCompletion> = None;
        let saved = SavedWatermark::baseline(directory.run_id());
        for (operation, x, selector) in operations {
            match operation {
                0 => directory
                    .set_interest(
                        InterestId(1),
                        accounting_bounds(x, x),
                        accounting_bounds(x - 1, x + 1),
                        0,
                        InterestOrder::RangeMidpoint,
                    )
                    .unwrap(),
                1 => jobs.extend(directory.load_requests(2).unwrap()),
                2 | 3 | 8 if !jobs.is_empty() => {
                    let job: GenerationJob<SharedGenerator> =
                        jobs.swap_remove(selector % jobs.len());
                    let mut completion = if operation == 3 {
                        job.cancel()
                    } else {
                        job.run(&mut ())
                    };
                    if operation == 8 {
                        completion.result = JobOutput::Generated(Err((
                            ChunkIndex::new(0).unwrap(),
                            ContentRuleError::UnknownBlock(voxel::BlockId(1)),
                        )));
                    }
                    previous = Some(completion.clone());
                    prop_assert!(
                        matches!(
                            directory.complete(completion),
                            Ok(_)
                                | Err(ResidencyError::Generation { .. }
                                    | ResidencyError::PayloadLimit { .. })
                        ),
                        "完成结果只允许正常处置、注入失败或载荷容量阻塞"
                    );
                }
                4 => {
                    directory.remove_interest(InterestId(1));
                }
                5 => {
                    directory.evict_saved(1, saved).unwrap();
                }
                6 => {
                    if let Some(previous) = &previous {
                        let before = directory.stats();
                        prop_assert_eq!(
                            directory.complete(previous.clone()).unwrap(),
                            InstallOutcome::Stale
                        );
                        prop_assert_eq!(directory.stats(), before);
                    }
                }
                7 => {
                    directory.retry(accounting_key(x));
                }
                _ => {}
            }
            assert_resident_accounting(&directory);
            prop_assert_eq!(directory.stats().in_flight, jobs.len());
            prop_assert!(directory.stats().resident_bytes <= charge * 2);
        }
        for job in jobs {
            directory.complete(job.cancel()).unwrap();
            assert_resident_accounting(&directory);
        }
        directory.remove_interest(InterestId(1));
        directory.evict_saved(usize::MAX, saved).unwrap();
        assert_resident_accounting(&directory);
        prop_assert_eq!(directory.slots.resident, ResidentUsage::default());
        Ok(())
    }

    // scoped subscriber 在实际执行线程记录生成身份和安装结果。
    #[cfg(feature = "profiling")]
    #[test]
    fn scoped_subscriber_observes_generation_dispatch_execution_and_install() {
        use tracing_subscriber::layer::SubscriberExt;

        let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let records = Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber =
            tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
        tracing::subscriber::with_default(subscriber, || {
            let mut directory = directory();
            request_two(&mut directory);
            let job = directory.load_requests(1).unwrap().remove(0);
            let completion = job.run(&mut Scratch::default());
            assert_eq!(
                directory.complete(completion),
                Ok(InstallOutcome::Installed)
            );
        });
        let records = records.lock().unwrap().join("\n");
        assert!(records.contains("verdantor::profiling:world.generation.dispatch"));
        assert!(records.contains("generation_serial="));
        assert!(records.contains("verdantor::profiling:world.generation.execute"));
        assert!(records.contains("verdantor::profiling:world.generation.install"));
        assert!(records.contains("world.generation.install.result"));
        assert!(records.contains("outcome=\"installed\""));
    }

    // 相同世界运行、任务序号和区域键上的旧回报仍能识别来源与目标驻留实例。
    #[cfg(feature = "profiling")]
    #[test]
    fn scoped_subscriber_distinguishes_generation_owner_instances() {
        use tracing_subscriber::layer::SubscriberExt;

        let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let records = Arc::new(std::sync::Mutex::new(Vec::new()));
        let owner_ids = Arc::new(std::sync::Mutex::new(None));
        let subscriber =
            tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
        tracing::subscriber::with_default(subscriber, || {
            let mut source = directory();
            request_two(&mut source);
            let source_job = source.load_requests(1).unwrap().remove(0);
            let source_key = source_job.key();
            let source_serial = source_job.serial;
            let source_owner_id = source.owner.diagnostic_id.unwrap();
            let stale = source_job.run(&mut Scratch::default());

            let mut target = directory();
            request_two(&mut target);
            let target_job = target.load_requests(1).unwrap().remove(0);
            let target_owner_id = target.owner.diagnostic_id.unwrap();
            *owner_ids.lock().unwrap() = Some((source_owner_id, target_owner_id));
            assert_eq!(target.run_id(), source.run_id());
            assert_eq!(target_job.key(), source_key);
            assert_eq!(target_job.serial, source_serial);
            assert_ne!(source_owner_id, target_owner_id);

            assert_eq!(target.complete(stale), Ok(InstallOutcome::Stale));
            assert_eq!(
                target.complete(target_job.run(&mut Scratch::default())),
                Ok(InstallOutcome::Installed)
            );
        });
        let (source_owner_id, target_owner_id) = owner_ids.lock().unwrap().unwrap();
        let records = records.lock().unwrap();
        let stale_event = records
            .iter()
            .find(|record| record.contains("stale_owner_or_serial"))
            .expect("旧 owner 回报事件");
        assert!(stale_event.contains(&format!("source_owner_id=Some({source_owner_id:?})")));
        assert!(stale_event.contains(&format!("target_owner_id=Some({target_owner_id:?})")));
    }

    // 直接返回的重复目标保留原错误、驻留事实与检查义务，并记录失败事件。
    #[cfg(feature = "profiling")]
    #[test]
    fn scoped_subscriber_observes_duplicate_publish_failure() {
        use tracing_subscriber::layer::SubscriberExt;

        let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let records = Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber =
            tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
        tracing::subscriber::with_default(subscriber, || {
            let mut directory = shared_directory(2, 1_000_000, false);
            let bounds = accounting_bounds(0, 0);
            directory
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            fill_residents(&mut directory);
            let checks = directory.take_interest_changes(InterestId(1)).unwrap();
            assert!(!checks.is_empty());
            let key = accounting_key(0);
            let base = directory.published_at();
            let data = directory.generator.data.clone();
            let before = directory.stats();
            let revision = match directory.snapshot(key) {
                Lookup::Known(snapshot) => snapshot.revision_id(),
                Lookup::NotResident => panic!("重复目标已经驻留"),
            };
            let error = directory.publish(vec![
                ChunkUpdate {
                    key,
                    base,
                    data: data.clone(),
                },
                ChunkUpdate { key, base, data },
            ]);
            assert_eq!(error, Err(ResidencyError::DuplicateUpdate { key }));
            assert_eq!(directory.stats(), before);
            assert_eq!(directory.published_at(), base);
            assert!(matches!(
                directory.snapshot(key),
                Lookup::Known(snapshot) if snapshot.revision_id() == revision
            ));
            assert_eq!(
                directory.take_interest_changes(InterestId(1)),
                Some(HashSet::new())
            );
        });
        let records = records.lock().unwrap();
        let mut events = records
            .iter()
            .filter(|record| record.contains("world.publish.result"));
        let event = events.next().expect("重复目标发布失败事件");
        assert!(event.contains("DuplicateUpdate"));
        assert!(event.contains("outcome=\"failed\""));
        assert!(event.contains("world_run="));
        assert!(events.next().is_none());
    }

    // 容量错误通过问号传播，统一结果事件保留原错误且不改权威状态。
    #[cfg(feature = "profiling")]
    #[test]
    fn scoped_subscriber_observes_capacity_publish_failure() {
        use tracing_subscriber::layer::SubscriberExt;

        let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let records = Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber =
            tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
        tracing::subscriber::with_default(subscriber, || {
            let air_bytes = ChunkData::uniform(VoxelSample::AIR)
                .memory_usage()
                .total_bytes();
            let mut mixed = ChunkData::uniform(VoxelSample::AIR).edit();
            mixed.set_natural(
                ChunkIndex::new(0).unwrap(),
                NaturalSample::new(NaturalId(0), 200).unwrap(),
            );
            let mut directory = shared_directory(2, air_bytes * 2, false);
            let bounds = accounting_bounds(0, 1);
            directory
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            fill_residents(&mut directory);
            let checks = directory.take_interest_changes(InterestId(1)).unwrap();
            assert!(!checks.is_empty());
            let base = directory.published_at();
            let before = directory.stats();
            let key = accounting_key(0);
            let revision = match directory.snapshot(key) {
                Lookup::Known(snapshot) => snapshot.revision_id(),
                Lookup::NotResident => panic!("容量拒绝前的目标已经驻留"),
            };
            let data = ContentChunk::new(Arc::clone(directory.generator.content()), mixed.finish())
                .unwrap();
            let error = directory.publish(vec![ChunkUpdate { key, base, data }]);
            assert!(matches!(error, Err(ResidencyError::PayloadLimit { .. })));
            assert_eq!(directory.stats(), before);
            assert_eq!(directory.published_at(), base);
            assert!(matches!(
                directory.snapshot(key),
                Lookup::Known(snapshot) if snapshot.revision_id() == revision
            ));
            assert_eq!(
                directory.take_interest_changes(InterestId(1)),
                Some(HashSet::new())
            );
        });
        let records = records.lock().unwrap();
        let mut events = records
            .iter()
            .filter(|record| record.contains("world.publish.result"));
        let event = events.next().expect("容量发布失败事件");
        assert!(event.contains("PayloadLimit"));
        assert!(event.contains("outcome=\"failed\""));
        assert!(event.contains("world_run="));
        assert!(events.next().is_none());
    }
}
