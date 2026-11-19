use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
    sync::Arc,
};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use space::{ChunkKey, VoxelBox, WorldPos};
use voxel::{ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, CommitPoint, SavedWatermark, StateError, WorldRun};
use worldgen::Generator;

use crate::{
    ChunkUpdate, GenerationCompletion, GenerationJob, InterestId, ResidencyError,
    interest::Interest,
    publication,
    task::{JobOutput, RunScope},
};

/// 驻留与任务接纳的有界预算。
#[derive(Debug, Clone, Copy)]
pub struct ResidencyLimits {
    /// 所有兴趣的请求工作项总数，重叠兴趣按各自工作量保守计费。
    pub max_interest_work: NonZeroUsize,
    /// 尚未交回结果的物理任务上限，取消需求不会提前释放此容量。
    pub max_in_flight: NonZeroUsize,
    /// 最多同时保留的驻留 Chunk 数。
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
}
impl SlotTable {
    fn pending(&self, key: &ChunkKey) -> Option<WorkState> {
        match self.entries.get(key) {
            Some(Slot::Pending(state)) => Some(*state),
            _ => None,
        }
    }

    // 可变能力只覆盖非驻留状态，调用方无法借此绕过驻留计费的增删边界。
    fn pending_mut(&mut self, key: &ChunkKey) -> Option<&mut WorkState> {
        match self.entries.get_mut(key) {
            Some(Slot::Pending(state)) => Some(state),
            _ => None,
        }
    }

    fn retain_desired(&mut self, desired: &HashMap<ChunkKey, (u8, u128)>) {
        self.entries
            .retain(|key, slot| desired.contains_key(key) || matches!(slot, Slot::Resident(_)));
        for &key in desired.keys() {
            self.entries
                .entry(key)
                .or_insert(Slot::Pending(WorkState::Queued));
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
                if let Some(state) = self.pending_mut(&key) {
                    *state = WorkState::Blocked;
                }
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
    ) -> Result<(), ResidencyError> {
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
        Ok(())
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
        for slot in self.entries.values_mut() {
            if let Slot::Pending(state @ WorkState::Blocked) = slot {
                *state = WorkState::Queued;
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
    desired: HashMap<ChunkKey, (u8, u128)>,
    slots: SlotTable,
    in_flight: HashMap<u64, ChunkKey>,
}

impl<G: Generator + 'static> Residency<G> {
    /// 建立新的驻留实例，旧实例任务即使编号相同也不能安装到这里。
    #[must_use]
    pub fn new(run: WorldRun, generator: Arc<G>, limits: ResidencyLimits) -> Self {
        Self {
            generator,
            limits,
            owner: Arc::new(RunScope { run }),
            published: CommitPoint::baseline(run),
            next_serial: 0,
            interests: HashMap::new(),
            desired: HashMap::new(),
            slots: SlotTable::default(),
            in_flight: HashMap::new(),
        }
    }

    /// 本次驻留所属的世界与启动世代。
    #[must_use]
    pub fn run_id(&self) -> WorldRun {
        self.owner.run
    }

    /// 当前完整发布的世界观察切点，生成任务与驻留迁移不会推进它。
    #[must_use]
    pub const fn published_at(&self) -> CommitPoint {
        self.published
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
        self.slots.replace_batch(snapshots, self.limits)?;
        self.published = at;
        Ok(Some(at))
    }

    /// 设置一个兴趣来源的加载与滞回范围，较小的 priority 优先，随后按距离排序。
    ///
    /// 加载范围覆盖的 Chunk 形成并集，重叠来源不会重复生成。
    ///
    /// # Errors
    ///
    /// 滞回范围不包含加载范围、空间错误或总请求工作量超预算时，保留原状态。
    pub fn set_interest(
        &mut self,
        id: InterestId,
        load: VoxelBox,
        retention: VoxelBox,
        priority: u8,
    ) -> Result<(), ResidencyError> {
        let limit = self.limits.max_interest_work.get();
        let replacement = Interest::prepare(load, retention, priority, limit)?;
        let existing: usize = self
            .interests
            .iter()
            .filter(|(key, _)| **key != id)
            .map(|(_, interest)| interest.requested.len())
            .sum();
        if replacement.requested.len() > limit - existing {
            return Err(ResidencyError::InterestBudget { limit });
        }
        self.interests.insert(id, replacement);
        self.rebuild_desired();
        Ok(())
    }

    /// 移除一个来源，仅取消不再需要的任务，不绕过卸载就绪判断。
    pub fn remove_interest(&mut self, id: InterestId) -> bool {
        let removed = self.interests.remove(&id).is_some();
        if removed {
            self.rebuild_desired();
        }
        removed
    }

    fn rebuild_desired(&mut self) {
        self.desired.clear();
        for interest in self.interests.values() {
            for &(key, priority) in &interest.requested {
                self.desired
                    .entry(key)
                    .and_modify(|previous| *previous = (*previous).min(priority))
                    .or_insert(priority);
            }
        }
        self.slots.retain_desired(&self.desired);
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
        let mut keys: Vec<_> = self
            .desired
            .iter()
            .filter(|(key, _)| self.slots.pending(key) == Some(WorkState::Queued))
            .map(|(&key, &priority)| (priority, key))
            .collect();
        keys.sort_unstable_by_key(|(priority, key)| (*priority, key.space().0, key.coords()));
        keys.truncate(available);
        let count = u64::try_from(keys.len()).map_err(|_| ResidencyError::TicketExhausted)?;
        self.next_serial
            .checked_add(count)
            .ok_or(ResidencyError::TicketExhausted)?;
        let mut jobs = Vec::with_capacity(keys.len());
        for (_, key) in keys {
            self.next_serial += 1;
            let state = self
                .slots
                .pending_mut(&key)
                .ok_or(ResidencyError::SourceMismatch { key })?;
            *state = WorkState::Loading(self.next_serial);
            self.in_flight.insert(self.next_serial, key);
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
        if !Arc::ptr_eq(&self.owner, &owner) || self.in_flight.get(&serial) != Some(&key) {
            return Ok(InstallOutcome::Stale);
        }
        self.in_flight.remove(&serial);
        let Some(state) = self.slots.pending_mut(&key) else {
            return Ok(InstallOutcome::Stale);
        };
        if *state != WorkState::Loading(serial) {
            return Ok(InstallOutcome::Stale);
        }
        let result = match result {
            JobOutput::Cancelled => {
                *state = WorkState::Queued;
                return Ok(InstallOutcome::Cancelled);
            }
            JobOutput::Generated(result) => result,
        };
        if input != self.generator.input_id(key.space()) {
            *state = WorkState::Failed;
            return Err(ResidencyError::SourceMismatch { key });
        }
        let data = match result {
            Ok(data) => data,
            Err((index, error)) => {
                *state = WorkState::Failed;
                return Err(ResidencyError::Generation { key, index, error });
            }
        };
        if data.content().id() != self.generator.content().id() {
            *state = WorkState::Failed;
            return Err(ResidencyError::SourceMismatch { key });
        }
        self.slots.install(
            ChunkSnapshot::baseline(self.owner.run, key, input, data),
            self.limits,
        )?;
        Ok(InstallOutcome::Installed)
    }

    /// 将仍然需要的失败或容量阻塞项重新排队，不扫描世界或丢失原需求。
    pub fn retry(&mut self, key: ChunkKey) -> bool {
        if let Some(state @ (WorkState::Failed | WorkState::Blocked)) = self.slots.pending_mut(&key)
        {
            *state = WorkState::Queued;
            true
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
                (data.snapshot.changed_at().seq() == world_state::CommitSeq::BASELINE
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
        Ok(evicted)
    }

    /// 取得可跨任务持有的不可变驻留快照，未知或失败均不是空气。
    #[must_use]
    pub fn snapshot(&self, key: ChunkKey) -> Lookup<ChunkSnapshot> {
        match self.slots.entries.get(&key) {
            Some(Slot::Resident(data)) => Lookup::Known(data.snapshot.clone()),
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
            .set_interest(InterestId(1), bounds, bounds, 0)
            .unwrap();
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
    }

    #[test]
    fn 请求编号不足时整批拒绝且不会回绕() {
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

    #[test]
    fn 相同任务凭证但输入来源不符仍然拒绝安装() {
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
    }

    // 计数耗尽不影响无净变化提交，也不能让失败发布留下新快照。
    #[test]
    fn publication_exhaustion_preserves_state_and_accepts_noops() {
        let mut directory = shared_directory(1, 1_000_000, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(InterestId(1), bounds, bounds, 0)
            .unwrap();
        fill_residents(&mut directory);
        let base = directory.published_at();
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
            .set_interest(InterestId(1), bounds, bounds, 0)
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
            .set_interest(InterestId(1), bounds, bounds, 0)
            .unwrap();
        let old = directory.load_requests(1).unwrap().pop().unwrap();
        directory.remove_interest(InterestId(1));
        assert_resident_accounting(&directory);
        directory
            .set_interest(InterestId(2), bounds, bounds, 0)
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
            .set_interest(InterestId(1), bounds, bounds, 0)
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
            .set_interest(InterestId(1), bounds, bounds, 0)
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
            .set_interest(InterestId(1), load, accounting_bounds(1, 2), 0)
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
                .set_interest(InterestId(1), bounds, bounds, 0)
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
        let bounds = accounting_bounds(0, 1);
        directory
            .set_interest(InterestId(1), bounds, bounds, 0)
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
            .set_interest(InterestId(1), bounds, bounds, 0)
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
        #[test]
        fn resident_usage_matches_oracle_through_random_lifecycle(
            operations in prop::collection::vec((0_u8..9, -4_i64..=4, any::<usize>()), 0..160),
        ) {
            // 随机交错兴趣切换、执行、取消、失败、重复回报、容量阻塞、重试和已保存卸载。
            let source = shared_directory(4, 1_000_000, true);
            let charge = source.generator.data.data().memory_usage().total_bytes();
            let mut directory = shared_directory(4, charge.checked_mul(2).unwrap(), true);
            let mut jobs = Vec::new();
            let mut previous: Option<GenerationCompletion> = None;
            let saved = SavedWatermark::baseline(directory.run_id());
            for (operation, x, selector) in operations {
                match operation {
                    0 => directory.set_interest(InterestId(1), accounting_bounds(x, x), accounting_bounds(x - 1, x + 1), 0).unwrap(),
                    1 => jobs.extend(directory.load_requests(2).unwrap()),
                    2 | 3 | 8 if !jobs.is_empty() => {
                        let job: GenerationJob<SharedGenerator> = jobs.swap_remove(selector % jobs.len());
                        let mut completion = if operation == 3 { job.cancel() } else { job.run(&mut ()) };
                        if operation == 8 {
                            completion.result = JobOutput::Generated(Err((ChunkIndex::new(0).unwrap(), ContentRuleError::UnknownBlock(voxel::BlockId(1)))));
                        }
                        previous = Some(completion.clone());
                        prop_assert!(matches!(directory.complete(completion), Ok(_) | Err(ResidencyError::Generation { .. } | ResidencyError::PayloadLimit { .. })), "完成结果只允许正常处置、注入失败或载荷容量阻塞");
                    }
                    4 => { directory.remove_interest(InterestId(1)); }
                    5 => { directory.evict_saved(1, saved).unwrap(); }
                    6 => if let Some(previous) = &previous {
                        let before = directory.stats();
                        prop_assert_eq!(directory.complete(previous.clone()).unwrap(), InstallOutcome::Stale);
                        prop_assert_eq!(directory.stats(), before);
                    },
                    7 => { directory.retry(accounting_key(x)); }
                    _ => {}
                }
                assert_resident_accounting(&directory);
                prop_assert_eq!(directory.stats().in_flight, jobs.len());
                prop_assert!(directory.stats().resident_bytes <= charge * 2);
            }
            for job in jobs { directory.complete(job.cancel()).unwrap(); assert_resident_accounting(&directory); }
            directory.remove_interest(InterestId(1));
            directory.evict_saved(usize::MAX, saved).unwrap();
            assert_resident_accounting(&directory);
            prop_assert_eq!(directory.slots.resident, ResidentUsage::default());
        }
    }
}
