use std::{collections::HashMap, num::NonZeroUsize, sync::Arc};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use space::{ChunkKey, VoxelBox, WorldPos};
use voxel::{ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, SavedWatermark, StateError, WorldRun};
use worldgen::Generator;

use crate::{
    GenerationCompletion, GenerationJob, InterestId, ResidencyError,
    interest::Interest,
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

#[derive(Debug)]
enum Slot {
    Queued,
    Loading(u64),
    Resident(ChunkSnapshot),
    Failed,
    Blocked,
}

/// 基础 Chunk 的兴趣、任务与驻留所有者，由模拟线程独占写入。
///
/// 生成任务不持有本对象，也不能直接安装结果。当前只加载生成基线，
/// 卸载按区域最近持久变化与同运行耐久前缀判断，不能凭兴趣消失直接丢弃状态。
#[derive(Resource)]
pub struct Residency<G: Generator + 'static> {
    generator: Arc<G>,
    limits: ResidencyLimits,
    owner: Arc<RunScope>,
    next_serial: u64,
    interests: HashMap<InterestId, Interest>,
    desired: HashMap<ChunkKey, (u8, u128)>,
    slots: HashMap<ChunkKey, Slot>,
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
            next_serial: 0,
            interests: HashMap::new(),
            desired: HashMap::new(),
            slots: HashMap::new(),
            in_flight: HashMap::new(),
        }
    }

    /// 本次驻留所属的世界与启动世代。
    #[must_use]
    pub fn run_id(&self) -> WorldRun {
        self.owner.run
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
        self.slots.retain(|key, slot| {
            self.desired.contains_key(key) || matches!(slot, Slot::Resident(_))
        });
        for &key in self.desired.keys() {
            self.slots.entry(key).or_insert(Slot::Queued);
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
                    .saturating_sub(self.stats().resident + physical),
            )
            .min(budget);
        let mut keys: Vec<_> = self
            .desired
            .iter()
            .filter(|(key, _)| matches!(self.slots.get(key), Some(Slot::Queued)))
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
            self.slots.insert(key, Slot::Loading(self.next_serial));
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
        if !matches!(self.slots.get(&key), Some(Slot::Loading(current)) if *current == serial) {
            return Ok(InstallOutcome::Stale);
        }
        let result = match result {
            JobOutput::Cancelled => {
                self.slots.insert(key, Slot::Queued);
                return Ok(InstallOutcome::Cancelled);
            }
            JobOutput::Generated(result) => result,
        };
        if input != self.generator.input_id(key.space()) {
            self.slots.insert(key, Slot::Failed);
            return Err(ResidencyError::SourceMismatch { key });
        }
        let data = match result {
            Ok(data) => data,
            Err((index, error)) => {
                self.slots.insert(key, Slot::Failed);
                return Err(ResidencyError::Generation { key, index, error });
            }
        };
        if data.content().id() != self.generator.content().id() {
            self.slots.insert(key, Slot::Failed);
            return Err(ResidencyError::SourceMismatch { key });
        }
        let stats = self.stats();
        if stats.resident >= self.limits.max_resident_chunks.get() {
            self.slots.insert(key, Slot::Blocked);
            return Err(ResidencyError::ResidentLimit { key });
        }
        let required = data.data().memory_usage().total_bytes();
        let remaining = self.limits.max_resident_bytes.get() - stats.resident_bytes;
        if required > remaining {
            self.slots.insert(key, Slot::Blocked);
            return Err(ResidencyError::PayloadLimit {
                key,
                required,
                remaining,
            });
        }
        self.slots.insert(
            key,
            Slot::Resident(ChunkSnapshot::baseline(self.run_id(), key, input, data)),
        );
        Ok(InstallOutcome::Installed)
    }

    /// 将仍然需要的失败或容量阻塞项重新排队，不扫描世界或丢失原需求。
    pub fn retry(&mut self, key: ChunkKey) -> bool {
        if matches!(self.slots.get(&key), Some(Slot::Failed | Slot::Blocked)) {
            self.slots.insert(key, Slot::Queued);
            true
        } else {
            false
        }
    }

    /// 按预算卸载已离开所有滞回范围且持久变化已保存的 Chunk。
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
            .iter()
            .filter_map(|(&key, slot)| {
                let Slot::Resident(data) = slot else {
                    return None;
                };
                (!self
                    .interests
                    .values()
                    .any(|interest| interest.retention.contains(key)))
                .then_some((key, data.changed_at()))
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
        for key in &evicted {
            self.slots.remove(key);
        }
        if !evicted.is_empty() {
            for slot in self.slots.values_mut() {
                if matches!(slot, Slot::Blocked) {
                    *slot = Slot::Queued;
                }
            }
        }
        Ok(evicted)
    }

    /// 取得可跨任务持有的不可变驻留快照，未知或失败均不是空气。
    #[must_use]
    pub fn snapshot(&self, key: ChunkKey) -> Lookup<ChunkSnapshot> {
        match self.slots.get(&key) {
            Some(Slot::Resident(data)) => Lookup::Known(data.clone()),
            _ => Lookup::NotResident,
        }
    }

    /// 查询精确世界格，并保留与编号绑定的内容上下文。
    #[must_use]
    pub fn sample(&self, pos: WorldPos) -> Lookup<SampleRef<'_>> {
        match self.slots.get(&ChunkKey::containing(pos)) {
            Some(Slot::Resident(data)) => Lookup::Known(SampleRef {
                sample: data.data().data().get(ChunkIndex::containing(pos)),
                source: data,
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
            resident: 0,
            resident_bytes: 0,
            failed: 0,
            blocked: 0,
        };
        for slot in self.slots.values() {
            match slot {
                Slot::Queued => stats.queued += 1,
                Slot::Resident(data) => {
                    stats.resident += 1;
                    stats.resident_bytes += data.data().data().memory_usage().total_bytes();
                }
                Slot::Failed => stats.failed += 1,
                Slot::Blocked => stats.blocked += 1,
                Slot::Loading(_) => {}
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use content::{PackSource, compile};
    use space::SpaceId;
    use world_state::{ColumnVersion, CommitPoint, CommitSeq, RunEpoch, WorldId};
    use worldgen::{Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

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

    #[test]
    fn 归零的列标记不能使尚未保存的最近持久变化被卸载() {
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
        )
        .unwrap();
        directory.slots.insert(key, Slot::Resident(restored));
        directory.remove_interest(InterestId(1));
        let saved =
            SavedWatermark::from_confirmed(CommitPoint::new(directory.run_id(), CommitSeq::new(4)));
        let evicted = directory.evict_saved(2, saved).unwrap();
        assert_eq!(evicted, [ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap()]);
        assert!(matches!(directory.snapshot(key), Lookup::Known(_)));
        assert_eq!(
            directory
                .evict_saved(2, saved.advance(changed).unwrap())
                .unwrap(),
            [key]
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
    }
}
