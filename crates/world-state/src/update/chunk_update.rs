use std::sync::Arc;

use content::{CompiledContent, VerifiedChunkPayload};
use space::ChunkKey;
use voxel::{ChunkPatch, MemoryUsage};

use super::resolve::{ChunkResolvePlan, ResolveInput, UpdateResolution};
use super::target::{ChunkBase, ChunkTarget};
use crate::{ChunkContentId, ChunkRevisionId, ChunkSnapshot, CommitPoint, StateError, UpdateError};

/// 区域更新承载完整载荷或相对精确基底的自有 Brick 载荷。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkUpdateKind {
    /// 不需要基底即可重建目标。
    Full,
    /// 只能在匹配观察切点和版本的真实基底上重建目标。
    Patch,
}

/// 一个冻结目标的完整或增量更新。
///
/// 完整更新从同一不可变快照取得受检内容和目标身份。补丁仅保留选中的
/// 完整 Brick 编码，不通过源 Chunk 的共享句柄留住未传输的载荷。
#[derive(Debug, Clone)]
pub struct ChunkUpdate {
    target: ChunkTarget,
    storage: Storage,
}

/// 借用已有快照的更新预检结果，可在同步准备阶段复用已计算的目标身份。
///
/// Plan 不拥有载荷，也不应跨越借用快照的调用阶段存入待处理状态。
#[derive(Debug)]
pub struct ChunkUpdatePlan<'a> {
    snapshot: &'a ChunkSnapshot,
    content_id: ChunkContentId,
    revision: ChunkRevisionId,
}

#[derive(Debug, Clone)]
pub(super) enum Storage {
    Full(VerifiedChunkPayload),
    Patch {
        base: ChunkBase,
        payload: ChunkPatch,
    },
}

impl ChunkUpdate {
    /// 从真实快照建立轻量预检，内容身份只计算一次，版本身份复用该结果。
    #[must_use]
    pub fn plan(snapshot: &ChunkSnapshot) -> ChunkUpdatePlan<'_> {
        let content_id = snapshot.content_id();
        let revision = snapshot.revision_with_content_id(content_id);
        ChunkUpdatePlan {
            snapshot,
            content_id,
            revision,
        }
    }

    /// 冻结完整目标，内容身份只计算一次，版本身份复用该结果。
    #[must_use]
    pub fn full(snapshot: ChunkSnapshot) -> Self {
        let plan = Self::plan(&snapshot);
        let target = ChunkTarget::from_snapshot_ids(&snapshot, plan.content_id, plan.revision);
        Self {
            target,
            storage: Storage::Full(snapshot.into_data().into_verified_payload()),
        }
    }

    #[cfg(test)]
    pub(super) const fn storage(&self) -> &Storage {
        &self.storage
    }

    /// 建立接收解析计划前要求的暂态预算下界。
    ///
    /// 覆盖目标验证、基底身份核对及内容/版本指纹阶段的显式 Hasher 与编码缓冲区，
    /// 不含调用方最终容器中的计划条目内联费用。接收方须在调用任何计划或目标验证
    /// 前满足此额度；返回的计划布局费用随后单独核验。
    #[must_use]
    pub fn planning_extra_bytes() -> usize {
        crate::fingerprint::planning_extra_bytes()
    }

    /// 预检完整或补丁更新，借用更新与基底直至计划完成。
    ///
    /// 目标合法性和补丁掩码先于缺基底判断。`Ok(None)` 仅表示现有 `MissingBase`
    /// 修复分支；其他来源、历史与费用问题均以错误返回。
    ///
    /// # Errors
    ///
    /// 目标/运行/掩码/历史无效，或计划费用无法表示时返回对应错误。
    pub fn plan_resolve<'a>(
        &'a self,
        base: Option<(&'a ChunkSnapshot, CommitPoint)>,
    ) -> Result<Option<ChunkResolvePlan<'a>>, UpdateError> {
        self.target.validate()?;
        let input = match &self.storage {
            Storage::Full(data) => ResolveInput::Full { data },
            Storage::Patch {
                base: expected,
                payload,
            } => {
                self.target.validate_base_run(*expected)?;
                if payload.masks() != self.target.bricks.since(expected.observed.seq()) {
                    return Err(UpdateError::MasksMismatch);
                }
                let Some((snapshot, observed)) = base else {
                    return Ok(None);
                };
                if observed != expected.observed
                    || ChunkBase::new(snapshot, observed).ok() != Some(*expected)
                {
                    return Ok(None);
                }
                self.target.validate_history(snapshot, *expected)?;
                ResolveInput::Patch {
                    base: snapshot,
                    apply: payload.plan_apply(snapshot.data().data())?,
                }
            }
        };
        Ok(Some(ChunkResolvePlan::new(&self.target, input)?))
    }

    /// 按目标在基底观察切点之后的历史提取自有 Brick 载荷。
    ///
    /// 基底观察切点可以晚于目标最近变化。目标所属批次的观察切点由上层核对。
    ///
    /// # Errors
    ///
    /// 目标与声明基底运行不同时拒绝，精确基底与目标历史在解析时继续验证。
    pub fn patch(target: &ChunkSnapshot, base: ChunkBase) -> Result<Self, UpdateError> {
        Self::full(target.clone()).as_patch(base)
    }

    /// 从同一冻结完整目标提取补丁，无需重新扫描内容，复用冻结目标描述符。
    ///
    /// 新补丁不保留本对象的完整载荷。宿主可以保留完整更新供缺基底修复与重试，
    /// 同时向不同接收方按各自确认切点提取相同目标的补丁。
    ///
    /// # Errors
    ///
    /// 本对象不是完整更新，或声明基底与目标运行不同时拒绝。
    pub fn as_patch(&self, base: ChunkBase) -> Result<Self, UpdateError> {
        let Storage::Full(data) = &self.storage else {
            return Err(UpdateError::ExpectedFull);
        };
        self.target.validate()?;
        self.target.validate_base_run(base)?;
        Ok(Self {
            target: self.target.clone(),
            storage: Storage::Patch {
                base,
                payload: ChunkPatch::from_chunk(
                    data.data(),
                    self.target.bricks.since(base.observed.seq()),
                ),
            },
        })
    }

    /// 借用唯一的完整目标描述符，不包含载荷或基底要求。
    #[must_use]
    pub const fn target(&self) -> &ChunkTarget {
        &self.target
    }

    /// 消费更新并移出目标描述符，不克隆目标历史 owner。
    #[must_use]
    pub fn into_target(self) -> ChunkTarget {
        self.target
    }

    /// 目标区域的精确空间身份。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.target.key
    }

    /// 目标最近持久变化，不是传输批次观察切点。
    #[must_use]
    pub const fn changed_at(&self) -> CommitPoint {
        self.target.changed
    }

    /// 冻结时计算的完整目标版本身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn revision(&self) -> ChunkRevisionId {
        self.target.revision
    }

    /// 冻结时计算的规范目标内容身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn content_id(&self) -> ChunkContentId {
        self.target.content_id
    }

    /// 目标载荷绑定的不可变内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.target.content
    }

    /// 本对象是完整更新还是相对基底的补丁。
    #[must_use]
    pub const fn kind(&self) -> ChunkUpdateKind {
        match &self.storage {
            Storage::Full(_) => ChunkUpdateKind::Full,
            Storage::Patch { .. } => ChunkUpdateKind::Patch,
        }
    }

    /// 补丁要求的精确基底，完整更新没有基底要求。
    #[must_use]
    pub const fn base(&self) -> Option<ChunkBase> {
        match &self.storage {
            Storage::Full(_) => None,
            Storage::Patch { base, .. } => Some(*base),
        }
    }

    /// 实际传输的三列空间 Brick 掩码，完整更新包含全部槽位。
    #[must_use]
    pub const fn masks(&self) -> [u64; 3] {
        match &self.storage {
            Storage::Full(_) => [u64::MAX; 3],
            Storage::Patch { payload, .. } => payload.masks(),
        }
    }

    /// 核对完整目标描述符，不以摘要相同代替元数据与历史核对。
    ///
    /// 不比较载荷，不证明尚未解析的补丁已经通过验证。完整更新和补丁可以具有
    /// 相同目标，完整对象相等性还会继续比较各自的实际载荷及基底要求。
    #[must_use]
    pub fn same_target(&self, other: &Self) -> bool {
        self.target == other.target
    }

    /// 预测从快照构造完整更新的内存，不计算内容身份或构造更新。
    ///
    /// 快照必须是已验证的现有状态。只追加数据载荷与目标历史的堆内存，更新、
    /// 载荷句柄及目标描述符的内联布局统一由 `ChunkUpdate` 自身计费。返回值表示
    /// Full 最终保留的内存，不含构造期间的临时峰值；峰值预算由调用层另行安排。
    #[must_use]
    pub fn full_memory_usage(snapshot: &ChunkSnapshot) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes,
        }
    }

    /// 预测从快照提取相对基底补丁的内存，不创建 Full 或补丁载荷。
    ///
    /// 掩码严格来自快照中晚于观察切点的真实 Brick 历史，允许观察切点晚于目标
    /// 最近变化。运行不匹配时拒绝，避免跨运行比较裸提交序号。返回值表示 Patch
    /// 最终保留的内存，不含构造期间的临时峰值；峰值预算由调用层另行安排。
    ///
    /// # Errors
    ///
    /// 基底观察切点与快照不属于同一运行时返回 [`StateError::RunMismatch`]。
    pub fn patch_memory_usage(
        snapshot: &ChunkSnapshot,
        base: ChunkBase,
    ) -> Result<MemoryUsage, UpdateError> {
        if snapshot.changed_at().run() != base.observed.run() {
            return Err(StateError::RunMismatch.into());
        }
        let payload = ChunkPatch::from_chunk_memory_usage(
            snapshot.data().data(),
            snapshot.brick_changes().since(base.observed.seq()),
        );
        Ok(MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: payload.heap_bytes + snapshot.brick_changes().memory_usage().heap_bytes,
        })
    }

    /// 内联对象、实际可达载荷编码与详细 Brick 历史的保守内存计费。
    ///
    /// 不含共享内容表与分配器开销，不跨更新扣除 Arc 共享。嵌套对象已经在内联
    /// 对象或其容器中计费，只追加它们的堆内存，不重复计算内联大小。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let payload_heap = match &self.storage {
            Storage::Full(data) => data.data().memory_usage().heap_bytes,
            Storage::Patch { payload, .. } => payload.memory_usage().heap_bytes,
        };
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: payload_heap + self.target.memory_usage().heap_bytes,
        }
    }

    /// 核对目标描述符，在私有候选中取得可交付的已验证快照。
    ///
    /// 完整更新复用冻结时已验证的内容。补丁按实际重建内容验证规则和身份，
    /// 并要求真实基底的观察切点与完整版本精确匹配，缺失或不符返回
    /// [`UpdateResolution::MissingBase`]，不修改旧状态。完整更新不依赖基底，
    /// 与已有状态之间的替换历史合同继续由上层安装方验证。
    ///
    /// # Errors
    ///
    /// 可直接判定的非法目标不被缺基底掩盖。基底匹配后若来源、历史、同版本列的
    /// 载荷、内容规则或完整目标摘要不符则返回具体错误，不降格为缺基底。
    pub fn resolve(
        &self,
        base: Option<(&ChunkSnapshot, CommitPoint)>,
    ) -> Result<UpdateResolution, UpdateError> {
        let Some(plan) = self.plan_resolve(base)? else {
            return Ok(UpdateResolution::MissingBase);
        };
        Ok(UpdateResolution::Ready(
            plan.prepare(usize::MAX)?.finish(usize::MAX)?,
        ))
    }
}

impl PartialEq for ChunkUpdate {
    fn eq(&self, other: &Self) -> bool {
        self.same_target(other)
            && match (&self.storage, &other.storage) {
                (Storage::Full(left), Storage::Full(right)) => {
                    left.data().differing_bricks(right.data()) == [0; 3]
                }
                (
                    Storage::Patch {
                        base: left_base,
                        payload: left,
                    },
                    Storage::Patch {
                        base: right_base,
                        payload: right,
                    },
                ) => left_base == right_base && left == right,
                _ => false,
            }
    }
}

impl Eq for ChunkUpdate {}

impl<'a> ChunkUpdatePlan<'a> {
    /// 借用用于预检的真实快照。
    #[must_use]
    pub const fn snapshot(&self) -> &'a ChunkSnapshot {
        self.snapshot
    }

    /// 此快照逻辑载荷的规范内容身份。
    #[must_use]
    pub const fn content_id(&self) -> ChunkContentId {
        self.content_id
    }

    /// 此快照来源、内容及完整历史的规范版本身份。
    #[must_use]
    pub const fn revision(&self) -> ChunkRevisionId {
        self.revision
    }

    /// 材化完整更新并复用预检阶段计算的身份。
    #[must_use]
    pub fn into_full(self) -> ChunkUpdate {
        let target = ChunkTarget::from_snapshot_ids(self.snapshot, self.content_id, self.revision);
        ChunkUpdate {
            target,
            storage: Storage::Full(self.snapshot.data().verified_payload()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use content::{ContentChunk, ContentRuleError, compile};
    use voxel::{BlockId, ChunkData, ChunkIndex, ChunkPatch, VoxelSample};

    use super::{ChunkBase, ChunkTarget, ChunkUpdate, Storage, UpdateResolution};
    use crate::{
        ChunkContentId, ChunkRevisionId, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq,
        GenerationId, RunEpoch, StateError, UpdateError, WorldId, WorldRun,
    };

    fn baseline() -> ChunkSnapshot {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        ChunkSnapshot::baseline(
            run,
            space::ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap(),
            GenerationId::from_hash(blake3::hash(b"generator")),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        )
    }

    fn assert_revision_rejected(update: &ChunkUpdate) {
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::RevisionMismatch)
        ));
    }

    // 可直接判定的损坏目标和补丁掩码不能被缺基底降格为修复请求。
    #[test]
    fn invalid_target_and_masks_are_rejected_before_missing_base() {
        let snapshot = baseline();
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let valid = ChunkUpdate::full(snapshot.clone()).as_patch(base).unwrap();
        let mut update = valid.clone();
        update.target.columns[0] = ColumnVersion::from_commit(CommitSeq::new(1));
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::State(StateError::ColumnFromFuture))
        ));
        assert!(matches!(
            update.target().rebind_cached(&snapshot),
            Err(UpdateError::State(StateError::ColumnFromFuture))
        ));
        let mut update = valid.clone();
        update.target.bricks = crate::BrickChanges::uniform(CommitSeq::new(1));
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::State(StateError::BrickFromFuture))
        ));
        assert!(matches!(
            update.target().rebind_cached(&snapshot),
            Err(UpdateError::State(StateError::BrickFromFuture))
        ));
        let mut update = valid.clone();
        update.target.revision = ChunkRevisionId::from_hash(blake3::hash(b"wrong revision"));
        assert_revision_rejected(&update);
        assert!(matches!(
            update.target().rebind_cached(&snapshot),
            Err(UpdateError::RevisionMismatch)
        ));
        let mut update = valid.clone();
        let Storage::Patch { base, .. } = &mut update.storage else {
            unreachable!()
        };
        base.observed = CommitPoint::baseline(WorldRun {
            epoch: RunEpoch::FIRST.next().unwrap(),
            ..base.observed.run()
        });
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::State(StateError::RunMismatch))
        ));
        let mut update = valid;
        let Storage::Patch { payload, .. } = &mut update.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(snapshot.data().data(), [1, 0, 0]);
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::MasksMismatch)
        ));
    }

    // 未绑定的载荷仍须校验实际规则与内容摘要，已绑定 Full 仍须核对目标版本。
    #[test]
    fn raw_payload_and_patch_validate_rules_and_full_checks_target_revision() {
        let snapshot = baseline();
        let full = ChunkUpdate::full(snapshot.clone());
        let invalid = ChunkData::uniform(VoxelSample {
            block: BlockId(99),
            ..VoxelSample::AIR
        });
        assert!(matches!(
            full.target().rebuild(invalid),
            Err(UpdateError::InvalidContent {
                index,
                source: ContentRuleError::UnknownBlock(BlockId(99))
            }) if index == ChunkIndex::new(0).unwrap()
        ));
        let mut incorrect_content = full.clone();
        incorrect_content.target.content_id =
            ChunkContentId::from_hash(blake3::hash(b"incorrect content"));
        incorrect_content.target.revision = crate::fingerprint::chunk_revision_id(
            incorrect_content.target.key,
            incorrect_content.target.generation,
            incorrect_content.target.changed,
            incorrect_content.target.columns,
            &incorrect_content.target.bricks,
            incorrect_content.target.content_id,
        );
        assert!(matches!(
            incorrect_content
                .target()
                .rebuild(snapshot.data().data().clone()),
            Err(UpdateError::ContentMismatch)
        ));
        let mut incorrect_revision = full;
        incorrect_revision.target.revision =
            ChunkRevisionId::from_hash(blake3::hash(b"incorrect revision"));
        assert_revision_rejected(&incorrect_revision);
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let mut patch = ChunkUpdate::full(snapshot.clone()).as_patch(base).unwrap();
        patch.target.content_id = incorrect_content.target.content_id;
        patch.target.revision = incorrect_content.target.revision;
        assert!(matches!(
            patch.resolve(Some((&snapshot, base.observed))),
            Err(UpdateError::ChangeConflict)
        ));
        patch.target.changed = CommitPoint::new(base.observed.run(), CommitSeq::new(1));
        patch.target.revision = crate::fingerprint::chunk_revision_id(
            patch.target.key,
            patch.target.generation,
            patch.target.changed,
            patch.target.columns,
            &patch.target.bricks,
            patch.target.content_id,
        );
        assert!(matches!(
            patch.resolve(Some((&snapshot, base.observed))),
            Err(UpdateError::ContentMismatch)
        ));
    }

    // 匹配基底且掩码与历史合法的补丁，仍须拒绝选中载荷中的非法内容编号。
    #[test]
    fn matching_patch_rejects_invalid_content_in_selected_bricks() {
        let snapshot = baseline();
        let sequence = CommitSeq::new(1);
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let mut patch = ChunkUpdate::full(snapshot.clone()).as_patch(base).unwrap();
        patch.target.changed = CommitPoint::new(base.observed.run(), sequence);
        patch.target.columns[1] = ColumnVersion::from_commit(sequence);
        patch.target.bricks = crate::BrickChanges::BASELINE
            .advanced(sequence, [0, 1, 0])
            .unwrap();
        patch.target.revision = crate::fingerprint::chunk_revision_id(
            patch.target.key,
            patch.target.generation,
            patch.target.changed,
            patch.target.columns,
            &patch.target.bricks,
            patch.target.content_id,
        );
        let Storage::Patch { payload, .. } = &mut patch.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(
            &ChunkData::uniform(VoxelSample {
                block: BlockId(99),
                ..VoxelSample::AIR
            }),
            [0, 1, 0],
        );
        assert!(matches!(
            patch.resolve(Some((&snapshot, base.observed))),
            Err(UpdateError::InvalidContent { index, source: ContentRuleError::UnknownBlock(BlockId(99)) })
                if index == ChunkIndex::new(0).unwrap()
        ));
    }

    // 同一目标摘要不是载荷相等证明，Full 与 Patch 的 Eq 都检查真实逻辑载荷。
    #[test]
    fn equality_compares_payload_even_when_the_target_descriptor_is_equal() {
        let snapshot = baseline();
        let full = ChunkUpdate::full(snapshot.clone());
        let mut different = full.clone();
        different.storage = Storage::Full(
            ContentChunk::new(
                Arc::clone(snapshot.data().content()),
                ChunkData::uniform(VoxelSample {
                    natural: voxel::NaturalSample::new(voxel::NaturalId(0), 144).unwrap(),
                    ..VoxelSample::AIR
                }),
            )
            .unwrap()
            .into_verified_payload(),
        );
        assert!(full.same_target(&different));
        assert_ne!(full, different);
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let mut left = full.as_patch(base).unwrap();
        let Storage::Patch { payload, .. } = &mut left.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(snapshot.data().data(), [1, 0, 0]);
        let mut right = left.clone();
        let Storage::Patch { payload, .. } = &mut right.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(
            &ChunkData::uniform(VoxelSample {
                natural: voxel::NaturalSample::new(voxel::NaturalId(0), 144).unwrap(),
                ..VoxelSample::AIR
            }),
            [1, 0, 0],
        );
        assert!(left.same_target(&right));
        assert_ne!(left, right);
        assert!(matches!(
            ChunkUpdate::full(snapshot).resolve(None).unwrap(),
            UpdateResolution::Ready(_)
        ));
    }

    // Plan 在实际内容指纹入口扫描一次，Full 与 Patch 材化及费用报价不重算内容身份。
    #[test]
    fn plan_reuses_single_content_fingerprint_through_full_and_patch_materialization() {
        let snapshot = baseline();
        let expected_content = snapshot.content_id();
        let expected_revision = snapshot.revision_id();
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();

        crate::fingerprint::reset_content_fingerprint_calls();
        let plan = ChunkUpdate::plan(&snapshot);
        assert!(std::ptr::eq(plan.snapshot(), &raw const snapshot));
        assert_eq!(plan.content_id(), expected_content);
        assert_eq!(plan.revision(), expected_revision);
        let full = plan.into_full();
        assert_eq!(full.content_id(), expected_content);
        assert_eq!(full.revision(), expected_revision);
        let patch = full.as_patch(base).unwrap();
        assert_eq!(patch.content_id(), expected_content);
        assert_eq!(patch.revision(), expected_revision);
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 1);

        crate::fingerprint::reset_content_fingerprint_calls();
        let full = ChunkUpdate::full(snapshot.clone());
        assert_eq!(full.content_id(), expected_content);
        assert_eq!(full.revision(), expected_revision);
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 1);

        crate::fingerprint::reset_content_fingerprint_calls();
        let _full = ChunkUpdate::full_memory_usage(&snapshot);
        let _patch = ChunkUpdate::patch_memory_usage(&snapshot, base).unwrap();
        let _target = ChunkTarget::snapshot_memory_usage(&snapshot);
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 0);
    }

    // planning_extra 与实际哈希工作区使用同一权威常量，覆盖每个计划前的指纹峰值。
    #[test]
    fn planning_extra_tracks_authoritative_fingerprint_work_buffers() {
        assert_eq!(
            ChunkUpdate::planning_extra_bytes(),
            std::mem::size_of::<blake3::Hasher>() + 3 * voxel::BRICK_VOLUME,
        );
        assert_eq!(
            ChunkUpdate::planning_extra_bytes(),
            crate::fingerprint::validation_work_bytes(),
        );
    }
}
