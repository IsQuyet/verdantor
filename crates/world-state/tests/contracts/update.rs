//! 完整目标与自有 Brick 补丁的基底、历史、内容和内存合同。

use std::sync::Arc;

use content::{CompiledContent, ContentChunk};
use voxel::{
    BlockId, BrickPosition, ChunkData, ChunkIndex, ChunkPatch, ColumnKind, LiquidId, NaturalId,
    NaturalSample, VoxelSample,
};
use world_state::{
    BrickChanges, ChunkBase, ChunkSnapshot, ChunkTarget, ChunkUpdate, ChunkUpdateKind,
    ColumnVersion, CommitPoint, CommitSeq, StateError, UpdateError, UpdateResolution, WorldRun,
};

use super::support::{context, input, key, run};

fn baseline(content: Arc<CompiledContent>, data: ChunkData) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(1),
        key(0),
        input(b"generator"),
        ContentChunk::new(content, data).unwrap(),
    )
}

fn published(
    base: &ChunkSnapshot,
    data: ChunkData,
    sequence: u64,
    columns: [ColumnVersion; 3],
) -> ChunkSnapshot {
    let sequence = CommitSeq::new(sequence);
    let differences = base.data().data().differing_bricks(&data);
    ChunkSnapshot::new(
        base.key(),
        base.generation(),
        ContentChunk::new(Arc::clone(base.data().content()), data).unwrap(),
        columns,
        CommitPoint::new(base.changed_at().run(), sequence),
        base.brick_changes()
            .advanced(sequence, differences)
            .unwrap(),
    )
    .unwrap()
}

fn ready(update: &ChunkUpdate, base: Option<(&ChunkSnapshot, CommitPoint)>) -> ChunkSnapshot {
    match update.resolve(base).unwrap() {
        UpdateResolution::Ready(snapshot) => snapshot,
        UpdateResolution::MissingBase => panic!("测试预期具有精确基底"),
    }
}

fn point(sequence: u64) -> CommitPoint {
    CommitPoint::new(run(1), CommitSeq::new(sequence))
}

fn cached_and_current() -> (ChunkSnapshot, ChunkSnapshot) {
    let data = ChunkData::from_fn(|index| match index.coords()[0] % 3 {
        0 => VoxelSample {
            natural: NaturalSample::saturated(NaturalId(1)),
            ..VoxelSample::AIR
        },
        1 => VoxelSample {
            block: BlockId(1),
            ..VoxelSample::AIR
        },
        _ => VoxelSample {
            liquid: LiquidId(1),
            ..VoxelSample::AIR
        },
    });
    let cached = ChunkSnapshot::new(
        key(0),
        input(b"old generator"),
        ContentChunk::new(context(), data.clone()).unwrap(),
        [11, 47, 73].map(|seq| ColumnVersion::from_commit(CommitSeq::new(seq))),
        point(91),
        BrickChanges::BASELINE
            .advanced(CommitSeq::new(73), [1, 2, 4])
            .unwrap(),
    )
    .unwrap();
    let current = ChunkSnapshot::new(
        cached.key(),
        input(b"current generator"),
        ContentChunk::new(context(), data).unwrap(),
        [3, 5, 8].map(|seq| ColumnVersion::from_commit(CommitSeq::new(seq))),
        CommitPoint::new(
            WorldRun {
                epoch: cached.changed_at().run().epoch.next().unwrap(),
                ..cached.changed_at().run()
            },
            CommitSeq::new(13),
        ),
        BrickChanges::BASELINE
            .advanced(CommitSeq::new(8), [2, 4, 8])
            .unwrap()
            .advanced(CommitSeq::new(13), [16, 32, 64])
            .unwrap(),
    )
    .unwrap();
    (cached, current)
}

// 缓存跨世代只复用逻辑载荷，候选完整采用当前目标的来源与历史，旧缓存保持不变。
#[test]
fn cached_payload_rebinds_to_current_run_and_history_without_mutating_cache() {
    let (cached, current) = cached_and_current();
    let old_revision = cached.revision_id();
    let old_content = cached.content_id();
    let old_history = cached.brick_changes().clone();
    let old_columns = cached.column_versions();
    let old_generation = cached.generation();
    let old_changed = cached.changed_at();
    let update = ChunkUpdate::full(current.clone());
    assert_eq!(
        cached.changed_at().run().world,
        current.changed_at().run().world
    );
    assert_ne!(
        cached.changed_at().run().epoch,
        current.changed_at().run().epoch
    );
    assert_ne!(cached.generation(), current.generation());
    assert_ne!(cached.column_versions(), current.column_versions());
    assert_ne!(cached.brick_changes(), current.brick_changes());
    assert!(!Arc::ptr_eq(
        cached.data().content(),
        current.data().content()
    ));
    assert_eq!(
        update
            .as_patch(ChunkBase::new(&cached, cached.changed_at()).unwrap())
            .unwrap_err(),
        UpdateError::State(StateError::RunMismatch)
    );
    let candidate = update.target().rebind_cached(&cached).unwrap();
    assert_eq!(candidate.revision_id(), current.revision_id());
    assert_eq!(candidate.content_id(), current.content_id());
    assert_eq!(candidate.key(), current.key());
    assert_eq!(candidate.generation(), current.generation());
    assert_eq!(candidate.column_versions(), current.column_versions());
    assert_eq!(candidate.brick_changes(), current.brick_changes());
    assert_eq!(candidate.changed_at(), current.changed_at());
    assert!(Arc::ptr_eq(
        candidate.data().content(),
        current.data().content()
    ));
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        assert!(
            candidate
                .data()
                .data()
                .shares_column(cached.data().data(), column)
        );
    }
    assert_eq!(cached.revision_id(), old_revision);
    assert_eq!(cached.content_id(), old_content);
    assert_eq!(cached.brick_changes(), &old_history);
    assert_eq!(cached.column_versions(), old_columns);
    assert_eq!(cached.generation(), old_generation);
    assert_eq!(cached.changed_at(), old_changed);
    assert_eq!(update.target(), ChunkUpdate::full(current).target());
}

// 同一运行中的生成来源和历史也可不同，缓存命中仍只取决于定位、内容解释与实际载荷。
#[test]
fn cached_payload_with_different_history_in_the_same_run_can_be_rebound() {
    let (cached, current) = cached_and_current();
    let target = ChunkSnapshot::new(
        current.key(),
        current.generation(),
        current.data().clone(),
        current.column_versions(),
        CommitPoint::new(cached.changed_at().run(), current.changed_at().seq()),
        current.brick_changes().clone(),
    )
    .unwrap();
    assert_ne!(target.revision_id(), cached.revision_id());
    assert_eq!(target.content_id(), cached.content_id());
    let update = ChunkUpdate::full(target.clone());
    let candidate = update.target().rebind_cached(&cached).unwrap();
    assert_eq!(candidate.revision_id(), target.revision_id());
    assert_eq!(candidate.changed_at(), target.changed_at());
    assert_eq!(candidate.brick_changes(), target.brick_changes());
}

// 相同载荷摘要仍必须来自同一世界和区域，其他定位的缓存不能用于当前冻结目标。
#[test]
fn cached_payload_from_a_different_world_or_chunk_is_rejected() {
    let (cached, current) = cached_and_current();
    let update = ChunkUpdate::full(current);
    for (other_key, other_run) in [(cached.key(), run(2)), (key(1), cached.changed_at().run())] {
        let other = ChunkSnapshot::new(
            other_key,
            cached.generation(),
            cached.data().clone(),
            cached.column_versions(),
            CommitPoint::new(other_run, cached.changed_at().seq()),
            cached.brick_changes().clone(),
        )
        .unwrap();
        assert_eq!(other.content_id(), cached.content_id());
        assert_eq!(
            update.target().rebind_cached(&other).unwrap_err(),
            UpdateError::SourceMismatch
        );
    }
}

// 即使全部采样都是空气，编译内容身份不同仍拒绝复用旧编号解释。
#[test]
fn cached_payload_with_a_different_content_context_is_rejected() {
    let current = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let cached = baseline(
        Arc::new(content::compile(&[]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    );
    assert_eq!(
        current.data().data().differing_bricks(cached.data().data()),
        [0; 3]
    );
    assert_ne!(current.data().content().id(), cached.data().content().id());
    assert_eq!(
        ChunkUpdate::full(current)
            .target()
            .rebind_cached(&cached)
            .unwrap_err(),
        UpdateError::SourceMismatch
    );
}

// 缓存内容即使合法且定位相同，也必须与当前冻结目标的完整载荷摘要一致。
#[test]
fn cached_payload_with_different_logical_data_is_rejected() {
    let (cached, current) = cached_and_current();
    let wrong = baseline(
        Arc::clone(cached.data().content()),
        ChunkData::uniform(VoxelSample::AIR),
    );
    assert_ne!(wrong.content_id(), current.content_id());
    assert_eq!(
        ChunkUpdate::full(current)
            .target()
            .rebind_cached(&wrong)
            .unwrap_err(),
        UpdateError::ContentMismatch
    );
}

// 保留旧来源但篡改一个采样的缓存必须重算载荷摘要，不能凭旧元数据成为可采用候选。
#[test]
fn corrupted_cached_payload_is_rejected_without_changing_the_target() {
    let (cached, current) = cached_and_current();
    let index = ChunkIndex::from_coords([1, 0, 0]).unwrap();
    let mut editor = cached.data().data().edit();
    editor.set_block(index, BlockId(2));
    let corrupted = ChunkSnapshot::new(
        cached.key(),
        cached.generation(),
        ContentChunk::new(Arc::clone(cached.data().content()), editor.finish()).unwrap(),
        cached.column_versions(),
        cached.changed_at(),
        cached.brick_changes().clone(),
    )
    .unwrap();
    let update = ChunkUpdate::full(current);
    let target = update.target().clone();
    assert_eq!(corrupted.column_versions(), cached.column_versions());
    assert_eq!(corrupted.brick_changes(), cached.brick_changes());
    assert_ne!(corrupted.content_id(), cached.content_id());
    assert_eq!(
        corrupted.data().data().summary(),
        cached.data().data().summary()
    );
    assert_eq!(
        target.rebind_cached(&corrupted).unwrap_err(),
        UpdateError::ContentMismatch
    );
    assert_eq!(target, *update.target());
    assert_eq!(cached.data().data().get(index).block, BlockId(1));
}

// 每列单个空间 Brick 的完整替换均保留其他两列与旧快照。
#[test]
fn single_brick_updates_each_column_and_shares_unselected_columns() {
    let original = baseline(
        context(),
        ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            match (x + y + z) % 3 {
                0 => VoxelSample {
                    natural: NaturalSample::saturated(NaturalId(1)),
                    ..VoxelSample::AIR
                },
                1 => VoxelSample {
                    block: BlockId(1),
                    ..VoxelSample::AIR
                },
                _ => VoxelSample {
                    liquid: LiquidId(1),
                    ..VoxelSample::AIR
                },
            }
        }),
    );
    let observed = point(4);
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        let x = 24 + u8::try_from(column.index()).unwrap();
        let index = ChunkIndex::from_coords([x, 16, 8]).unwrap();
        let (position, _) = index.split();
        let old = original.data().data().get(index);
        let mut editor = original.data().data().edit();
        match column {
            ColumnKind::Natural => {
                editor.set_natural(index, NaturalSample::new(NaturalId(0), 144).unwrap());
            }
            ColumnKind::Block => editor.set_block(index, BlockId(2)),
            ColumnKind::Liquid => editor.set_liquid(index, LiquidId(2)),
        }
        let mut columns = [ColumnVersion::BASELINE; 3];
        columns[column.index()] = ColumnVersion::from_commit(CommitSeq::new(7));
        let target = published(&original, editor.finish(), 7, columns);
        let base = ChunkBase::new(&original, observed).unwrap();
        let update = ChunkUpdate::patch(&target, base).unwrap();
        let mut masks = [0; 3];
        masks[column.index()] = 1 << position.linear();
        assert_eq!(update.kind(), ChunkUpdateKind::Patch);
        assert_eq!(update.masks(), masks);
        assert_eq!(update.base(), Some(base));
        assert_eq!(update.key(), target.key());
        assert_eq!(update.changed_at(), target.changed_at());
        let resolved = ready(&update, Some((&original, observed)));
        assert_eq!(resolved.revision_id(), target.revision_id());
        assert_eq!(resolved.content_id(), target.content_id());
        assert_eq!(
            resolved
                .data()
                .data()
                .differing_bricks(target.data().data()),
            [0; 3]
        );
        assert_eq!(original.data().data().get(index), old);
        for unselected in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            if unselected != column {
                assert!(
                    resolved
                        .data()
                        .data()
                        .shares_column(original.data().data(), unselected)
                );
            }
        }
    }
}

// 空气材料的详细外部密度必须按完整自然 Brick 传输，不能按占用信息省略。
#[test]
fn detailed_outside_density_survives_patch_and_content_validation() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let index = ChunkIndex::from_coords([31, 31, 31]).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_natural(index, NaturalSample::new(NaturalId(0), 144).unwrap());
    let target = published(
        &original,
        editor.finish(),
        3,
        [
            ColumnVersion::from_commit(CommitSeq::new(3)),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
    );
    let observed = point(0);
    let update = ChunkUpdate::patch(&target, ChunkBase::new(&original, observed).unwrap()).unwrap();
    assert_eq!(update.masks(), [1 << 63, 0, 0]);
    assert_eq!(
        original.data().data().summary(),
        target.data().data().summary()
    );
    let resolved = ready(&update, Some((&original, observed)));
    assert_eq!(resolved.data().data().get(index).natural.density(), 144);
    assert_ne!(resolved.content_id(), original.content_id());
    assert_eq!(resolved.content_id(), target.content_id());
}

// 改后改回仍发送历史变化槽位，即使最终载荷和列来源恢复为基线。
#[test]
fn restoration_transfers_default_bricks_and_keeps_advanced_history() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let index = ChunkIndex::new(17).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_block(index, BlockId(1));
    let edited = published(
        &original,
        editor.finish(),
        2,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
    );
    let mut editor = edited.data().data().edit();
    editor.set_block(index, BlockId(0));
    let target = published(&edited, editor.finish(), 5, [ColumnVersion::BASELINE; 3]);
    let original_base = ChunkBase::new(&original, point(0)).unwrap();
    let edited_base = ChunkBase::new(&edited, point(3)).unwrap();
    for (base, snapshot) in [(original_base, &original), (edited_base, &edited)] {
        let update = ChunkUpdate::patch(&target, base).unwrap();
        assert_eq!(update.masks(), [0, 1 << index.split().0.linear(), 0]);
        let resolved = ready(&update, Some((snapshot, base.observed)));
        assert_eq!(resolved.content_id(), original.content_id());
        assert_eq!(resolved.column_versions(), [ColumnVersion::BASELINE; 3]);
        assert_eq!(resolved.brick_changes(), target.brick_changes());
        assert_ne!(resolved.revision_id(), original.revision_id());
        assert_eq!(resolved.revision_id(), target.revision_id());
    }
}

// 区域最后变化不等于观察切点，观察晚于目标最近变化时合法空补丁仍能解析。
#[test]
fn empty_patch_accepts_observed_after_changed_and_full_needs_no_base() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let full = ChunkUpdate::full(original.clone());
    let base = ChunkBase::new(&original, point(9)).unwrap();
    let patch = full.as_patch(base).unwrap();
    assert_eq!(base.observed, point(9));
    assert_eq!(patch.masks(), [0; 3]);
    assert_eq!(full.kind(), ChunkUpdateKind::Full);
    assert_eq!(full.base(), None);
    assert_eq!(full.masks(), [u64::MAX; 3]);
    assert!(full.same_target(&patch));
    assert_ne!(full, patch);
    assert_eq!(full.content().id(), original.data().content().id());
    assert_eq!(ready(&full, None).revision_id(), original.revision_id());
    assert_eq!(
        ready(&patch, Some((&original, point(9)))).revision_id(),
        original.revision_id()
    );
    assert!(matches!(
        patch.resolve(None).unwrap(),
        UpdateResolution::MissingBase
    ));
    assert_eq!(patch.as_patch(base).unwrap_err(), UpdateError::ExpectedFull);
    let second_base = ChunkBase::new(&original, point(12)).unwrap();
    let second = full.as_patch(second_base).unwrap();
    assert!(patch.same_target(&second));
    assert_eq!(patch.revision(), second.revision());
    assert_ne!(patch, second);
}

// 全部 Brick 均在基底之后变化时完整掩码补丁与 Full 重建相同目标。
#[test]
fn full_mask_patch_and_full_update_share_target_identity_and_logical_result() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let sequence = CommitSeq::new(4);
    let target = ChunkSnapshot::new(
        key(0),
        original.generation(),
        original.data().clone(),
        [ColumnVersion::BASELINE; 3],
        point(4),
        BrickChanges::uniform(sequence),
    )
    .unwrap();
    let full = ChunkUpdate::full(target.clone());
    let patch = full
        .as_patch(ChunkBase::new(&original, point(0)).unwrap())
        .unwrap();
    assert_eq!(patch.masks(), [u64::MAX; 3]);
    assert!(full.same_target(&patch));
    assert_eq!(full.revision(), patch.revision());
    assert_eq!(full.content_id(), patch.content_id());
    assert_eq!(ready(&full, None).revision_id(), target.revision_id());
    assert_eq!(
        ready(&patch, Some((&original, point(0)))).revision_id(),
        target.revision_id()
    );
}

// 声明的观察切点与版本必须同时匹配真实基底，缺失或错误均不修改旧状态。
#[test]
fn missing_or_wrong_observation_and_revision_preserve_previous_snapshot() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let index = ChunkIndex::new(0).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_block(index, BlockId(1));
    let target = published(
        &original,
        editor.finish(),
        7,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(7)),
            ColumnVersion::BASELINE,
        ],
    );
    let observed = point(4);
    let update = ChunkUpdate::patch(&target, ChunkBase::new(&original, observed).unwrap()).unwrap();
    let old_revision = original.revision_id();
    for base in [None, Some((&original, point(3))), Some((&target, observed))] {
        assert!(matches!(
            update.resolve(base).unwrap(),
            UpdateResolution::MissingBase
        ));
        assert_eq!(original.revision_id(), old_revision);
        assert_eq!(original.data().data().get(index), VoxelSample::AIR);
    }
    let other = baseline(
        context(),
        ChunkData::uniform(VoxelSample {
            block: BlockId(2),
            ..VoxelSample::AIR
        }),
    );
    assert!(matches!(
        update.resolve(Some((&other, observed))).unwrap(),
        UpdateResolution::MissingBase
    ));
    assert_eq!(original.revision_id(), old_revision);
    assert_eq!(
        ready(&update, Some((&original, observed))).revision_id(),
        target.revision_id()
    );
}

// 跨运行的观察和更新声明被拒绝，观察切点不能早于所声明快照的最近变化。
#[test]
fn cross_run_and_observation_before_snapshot_change_are_rejected() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let foreign = CommitPoint::baseline(run(2));
    assert_eq!(
        ChunkBase::new(&original, foreign),
        Err(UpdateError::State(StateError::RunMismatch))
    );
    let future = ChunkSnapshot::new(
        key(0),
        original.generation(),
        original.data().clone(),
        [ColumnVersion::BASELINE; 3],
        point(8),
        BrickChanges::BASELINE,
    )
    .unwrap();
    assert_eq!(
        ChunkBase::new(&future, point(7)),
        Err(UpdateError::ObservationBeforeChange)
    );
    let base = ChunkBase {
        observed: foreign,
        revision: original.revision_id(),
    };
    assert_eq!(
        ChunkUpdate::patch(&original, base).unwrap_err(),
        UpdateError::State(StateError::RunMismatch)
    );
    assert_eq!(
        ChunkUpdate::full(original).as_patch(base).unwrap_err(),
        UpdateError::State(StateError::RunMismatch)
    );
}

// 未选历史必须继承真实基底，不能借合法目标摘要追改已经观察到的历史。
#[test]
fn changing_unselected_brick_history_is_an_error_not_missing_base() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let mut editor = original.data().data().edit();
    editor.set_block(ChunkIndex::new(0).unwrap(), BlockId(1));
    let previous = published(
        &original,
        editor.finish(),
        2,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
    );
    let mut editor = previous.data().data().edit();
    editor.set_natural(
        ChunkIndex::from_coords([8, 0, 0]).unwrap(),
        NaturalSample::saturated(NaturalId(1)),
    );
    let target = ChunkSnapshot::new(
        previous.key(),
        previous.generation(),
        ContentChunk::new(Arc::clone(previous.data().content()), editor.finish()).unwrap(),
        [
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
        point(5),
        BrickChanges::BASELINE
            .advanced(CommitSeq::new(5), [1 << 1, 0, 0])
            .unwrap(),
    )
    .unwrap();
    let observed = point(3);
    let update = ChunkUpdate::patch(&target, ChunkBase::new(&previous, observed).unwrap()).unwrap();
    assert_eq!(update.masks(), [1 << 1, 0, 0]);
    assert!(matches!(
        update.resolve(Some((&previous, observed))),
        Err(UpdateError::HistoryConflict { column: ColumnKind::Block, position }) if position == BrickPosition::new(0).unwrap()
    ));
    assert_eq!(
        previous
            .brick_changes()
            .at(ColumnKind::Block, BrickPosition::new(0).unwrap()),
        CommitSeq::new(2)
    );
}

// 相同列来源不能传来不同载荷，未记录的载荷变化也不能成为可安装的空补丁。
#[test]
fn equal_column_versions_and_omitted_payload_changes_are_rejected() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let mut editor = original.data().data().edit();
    editor.set_block(ChunkIndex::new(0).unwrap(), BlockId(1));
    let data = ContentChunk::new(Arc::clone(original.data().content()), editor.finish()).unwrap();
    let observed = point(0);
    let base = ChunkBase::new(&original, observed).unwrap();
    let same_column = ChunkSnapshot::new(
        key(0),
        original.generation(),
        data.clone(),
        [ColumnVersion::BASELINE; 3],
        point(5),
        BrickChanges::BASELINE
            .advanced(CommitSeq::new(5), [0, 1, 0])
            .unwrap(),
    )
    .unwrap();
    let update = ChunkUpdate::patch(&same_column, base).unwrap();
    assert!(matches!(
        update.resolve(Some((&original, observed))),
        Err(UpdateError::ColumnConflict {
            column: ColumnKind::Block
        })
    ));
    let omitted = ChunkSnapshot::new(
        key(0),
        original.generation(),
        data,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::BASELINE,
        ],
        point(5),
        BrickChanges::BASELINE,
    )
    .unwrap();
    let update = ChunkUpdate::patch(&omitted, base).unwrap();
    assert_eq!(update.masks(), [0; 3]);
    assert!(matches!(
        update.resolve(Some((&original, observed))),
        Err(UpdateError::ContentMismatch)
    ));
}

// 独立目标只保留描述符与详细历史，解析后丢弃 Full 不影响目标核对。
#[test]
fn target_descriptor_retains_identity_without_payload_and_counts_only_history() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let uniform = ChunkUpdate::full(original.clone());
    assert_eq!(
        uniform.target().memory_usage().inline_bytes,
        size_of::<ChunkTarget>()
    );
    assert_eq!(uniform.target().memory_usage().heap_bytes, 0);
    let index = ChunkIndex::new(0).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_block(index, BlockId(1));
    let snapshot = published(
        &original,
        editor.finish(),
        5,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::BASELINE,
        ],
    );
    let full = ChunkUpdate::full(snapshot.clone());
    let patch = full
        .as_patch(ChunkBase::new(&original, point(3)).unwrap())
        .unwrap();
    let target = full.target().clone();
    assert_eq!(target, *patch.target());
    assert_eq!(target.key(), snapshot.key());
    assert_eq!(target.changed_at(), snapshot.changed_at());
    assert_eq!(target.revision(), snapshot.revision_id());
    assert_eq!(target.content_id(), snapshot.content_id());
    assert_eq!(target.content().id(), snapshot.data().content().id());
    assert_eq!(target.memory_usage().inline_bytes, size_of::<ChunkTarget>());
    assert_eq!(
        target.memory_usage().heap_bytes,
        snapshot.brick_changes().memory_usage().heap_bytes
    );
    assert!(target.memory_usage().heap_bytes > 0);
    assert_eq!(target.clone().memory_usage(), target.memory_usage());
    let resolved = ready(&full, None);
    drop(full);
    drop(patch);
    drop(snapshot);
    assert_eq!(target.revision(), resolved.revision_id());
    assert_eq!(target.content_id(), resolved.content_id());
}

// 补丁只有自有选中 Brick 与目标历史，计费不含整源 Chunk 或重复内联对象。
#[test]
fn patch_memory_counts_only_owned_selected_payload_and_detailed_history() {
    let original = baseline(
        context(),
        ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords().map(u16::from);
            match (x + y + z) % 3 {
                0 => VoxelSample {
                    natural: NaturalSample::new(
                        NaturalId(1),
                        u8::try_from((x + 2 * y + 3 * z) % 128).unwrap(),
                    )
                    .unwrap(),
                    ..VoxelSample::AIR
                },
                1 => VoxelSample {
                    block: BlockId(1 + (x + y) % 2),
                    ..VoxelSample::AIR
                },
                _ => VoxelSample {
                    liquid: LiquidId(1 + (x + z) % 3),
                    ..VoxelSample::AIR
                },
            }
        }),
    );
    let index = ChunkIndex::from_coords([4, 0, 0]).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_block(index, BlockId(2));
    let target = published(
        &original,
        editor.finish(),
        5,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::BASELINE,
        ],
    );
    let full = ChunkUpdate::full(target.clone());
    let patch = full
        .as_patch(ChunkBase::new(&original, point(3)).unwrap())
        .unwrap();
    let selected = ChunkPatch::from_chunk(target.data().data(), patch.masks());
    let history_heap = target.brick_changes().memory_usage().heap_bytes;
    assert!(history_heap > 0);
    assert_eq!(patch.memory_usage().inline_bytes, size_of::<ChunkUpdate>());
    assert_eq!(
        patch.memory_usage().heap_bytes,
        selected.memory_usage().heap_bytes + history_heap
    );
    assert_eq!(full.memory_usage().inline_bytes, size_of::<ChunkUpdate>());
    assert_eq!(
        full.memory_usage().heap_bytes,
        target.data().data().memory_usage().heap_bytes + history_heap
    );
    assert!(patch.memory_usage().total_bytes() * 4 < full.memory_usage().total_bytes());
    assert_eq!(patch.clone().memory_usage(), patch.memory_usage());
    assert_eq!(full.clone().memory_usage(), full.memory_usage());
    let revision = full.revision();
    drop(full);
    drop(target);
    assert_eq!(
        ready(&patch, Some((&original, point(3)))).revision_id(),
        revision
    );
    let uniform = ChunkUpdate::full(baseline(context(), ChunkData::uniform(VoxelSample::AIR)));
    assert_eq!(uniform.memory_usage().heap_bytes, 0);
    let empty = uniform
        .as_patch(ChunkBase {
            observed: point(9),
            revision: uniform.revision(),
        })
        .unwrap();
    assert_eq!(empty.memory_usage().heap_bytes, 0);
}

// 费用预检与 Full、Patch、目标描述符的实际布局一致，且遵循快照历史观察语义。
#[test]
fn snapshot_memory_quotes_match_full_patch_and_target_descriptors() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let data = ChunkData::from_fn(|index| {
        let (position, local) = index.split();
        match position.linear() {
            0 => VoxelSample {
                natural: NaturalSample::new(
                    NaturalId(0),
                    if local.linear() % 2 == 0 { 144 } else { 255 },
                )
                .unwrap(),
                ..VoxelSample::AIR
            },
            31 => VoxelSample {
                block: BlockId(1 + u16::from(local.linear() % 2 == 0)),
                ..VoxelSample::AIR
            },
            63 => VoxelSample {
                liquid: LiquidId(1 + u16::try_from(local.linear() % 3).unwrap()),
                ..VoxelSample::AIR
            },
            _ => VoxelSample::AIR,
        }
    });
    let sequence = CommitSeq::new(5);
    let target = published(
        &original,
        data,
        sequence.value(),
        [ColumnVersion::from_commit(sequence); 3],
    );
    let full = ChunkUpdate::full(target.clone());
    assert_eq!(ChunkUpdate::full_memory_usage(&target), full.memory_usage(),);
    assert_eq!(
        ChunkTarget::snapshot_memory_usage(&target),
        full.target().memory_usage(),
    );
    assert_eq!(
        ChunkUpdate::full_memory_usage(&target).inline_bytes,
        size_of::<ChunkUpdate>(),
    );

    let earlier_base = ChunkBase::new(&original, point(2)).unwrap();
    let patch = full.as_patch(earlier_base).unwrap();
    assert_eq!(patch.masks(), [1, 1 << 31, 1 << 63]);
    assert_eq!(
        ChunkUpdate::patch_memory_usage(&target, earlier_base).unwrap(),
        patch.memory_usage(),
    );

    let later_base = ChunkBase::new(&target, point(9)).unwrap();
    let empty_patch = full.as_patch(later_base).unwrap();
    assert_eq!(empty_patch.masks(), [0; 3]);
    assert_eq!(
        ChunkUpdate::patch_memory_usage(&target, later_base).unwrap(),
        empty_patch.memory_usage(),
    );

    let other_run = ChunkBase {
        observed: CommitPoint::baseline(run(2)),
        revision: earlier_base.revision,
    };
    assert_eq!(
        ChunkUpdate::patch_memory_usage(&target, other_run),
        Err(UpdateError::State(StateError::RunMismatch)),
    );
}
