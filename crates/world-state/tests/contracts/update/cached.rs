use std::sync::Arc;

use content::ContentChunk;
use voxel::{
    BlockId, ChunkData, ChunkIndex, ColumnKind, LiquidId, NaturalId, NaturalSample, VoxelSample,
};
use world_state::{
    BrickChanges, ChunkBase, ChunkSnapshot, ChunkUpdate, ColumnVersion, CommitPoint, CommitSeq,
    StateError, UpdateError, WorldRun,
};

use super::super::support::{context, input, key, run};
use super::support::{baseline, point};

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
