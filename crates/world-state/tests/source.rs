//! 核对版本来源、耐久前缀和区域快照的不同语义。

use std::{cmp::Ordering, num::NonZeroU64, sync::Arc};

use content::{ContentChunk, PackSource, compile};
use space::{ChunkKey, SpaceId};
use uuid::Uuid;
use voxel::{ChunkData, ChunkIndex, ColumnKind, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, SavedWatermark,
    StateError, WorldId, WorldRun,
};

fn run(world: u128) -> WorldRun {
    WorldRun {
        world: WorldId::new(Uuid::from_u128(world)),
        epoch: RunEpoch::FIRST,
    }
}
fn data() -> ContentChunk {
    let source = PackSource::parse(
        r#"{"format_version":1,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    ContentChunk::new(
        Arc::new(compile(&[source]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    )
    .unwrap()
}
fn input(tag: &[u8]) -> GenerationId {
    GenerationId::from_hash(blake3::hash(tag))
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

#[test]
fn 提交只能在同一世界运行内比较且所有计数都不回绕() {
    let first = CommitPoint::baseline(run(1));
    let next = first.next().unwrap();
    assert_eq!(next.seq(), CommitSeq::new(1));
    assert_eq!(first.compare(next), Ok(Ordering::Less));
    assert_eq!(next.compare(first), Ok(Ordering::Greater));
    assert_eq!(next.compare(next), Ok(Ordering::Equal));
    assert_eq!(
        first.compare(CommitPoint::baseline(run(2))),
        Err(StateError::RunMismatch)
    );
    let mut restarted = run(1);
    restarted.epoch = restarted.epoch.next().unwrap();
    assert_eq!(
        first.compare(CommitPoint::baseline(restarted)),
        Err(StateError::RunMismatch)
    );
    assert_eq!(
        CommitSeq::new(u64::MAX).next(),
        Err(StateError::CounterExhausted)
    );
    assert_eq!(
        RunEpoch::new(NonZeroU64::MAX).next(),
        Err(StateError::CounterExhausted)
    );
}

#[test]
fn 耐久前缀拒绝回退与旧运行确认并按完整前缀覆盖() {
    let baseline = SavedWatermark::baseline(run(1));
    let saved = baseline
        .advance(CommitPoint::new(run(1), CommitSeq::new(3)))
        .unwrap();
    assert!(
        saved
            .covers(CommitPoint::new(run(1), CommitSeq::new(2)))
            .unwrap()
    );
    assert!(
        !saved
            .covers(CommitPoint::new(run(1), CommitSeq::new(4)))
            .unwrap()
    );
    assert_eq!(
        saved.advance(CommitPoint::new(run(1), CommitSeq::new(2))),
        Err(StateError::WatermarkRegression)
    );
    assert_eq!(
        saved.covers(CommitPoint::baseline(run(2))),
        Err(StateError::RunMismatch)
    );
    assert_eq!(
        saved.advance(CommitPoint::baseline(run(2))),
        Err(StateError::RunMismatch)
    );
    assert_eq!(saved.point().seq(), CommitSeq::new(3));
}

#[test]
fn 恢复基线的列标记可以归零但持久变化仍然需要保存() {
    let original = ChunkSnapshot::baseline(run(1), key(0), input(b"base"), data());
    let restored = ChunkSnapshot::new(
        key(0),
        input(b"base"),
        original.data().clone(),
        [ColumnVersion::BASELINE; 3],
        CommitPoint::new(run(1), CommitSeq::new(9)),
    )
    .unwrap();
    assert!(restored.same_column(&original, ColumnKind::Natural));
    assert!(restored.same_column(&original, ColumnKind::Block));
    assert_eq!(restored.column_versions(), [ColumnVersion::BASELINE; 3]);
    let saved = SavedWatermark::from_confirmed(CommitPoint::new(run(1), CommitSeq::new(8)));
    assert!(!saved.covers(restored.changed_at()).unwrap());
    assert!(
        saved
            .advance(restored.changed_at())
            .unwrap()
            .covers(restored.changed_at())
            .unwrap()
    );
}

#[test]
fn 区域元数据不能包含晚于最近持久变化的列来源() {
    let result = ChunkSnapshot::new(
        key(0),
        input(b"base"),
        data(),
        [
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        CommitPoint::new(run(1), CommitSeq::new(4)),
    );
    assert!(matches!(result, Err(StateError::ColumnFromFuture)));
}

#[test]
fn 相同数值标记不能跨区域运行生成或内容上下文复用() {
    let payload = data();
    let original = ChunkSnapshot::baseline(run(1), key(0), input(b"base"), payload.clone());
    for other in [
        ChunkSnapshot::baseline(run(1), key(1), input(b"base"), payload.clone()),
        ChunkSnapshot::baseline(run(2), key(0), input(b"base"), payload.clone()),
        ChunkSnapshot::baseline(run(1), key(0), input(b"changed-generator"), payload),
        ChunkSnapshot::baseline(
            run(1),
            key(0),
            input(b"base"),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        ),
    ] {
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            assert!(!original.same_column(&other, column));
        }
    }
}

#[test]
fn 另一列变化不改变本列来源且内容解释随快照保留() {
    let original = ChunkSnapshot::baseline(run(1), key(0), input(b"base"), data());
    let mut edit = original.data().data().edit();
    edit.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::saturated(NaturalId(1)),
    );
    let changed_data =
        ContentChunk::new(Arc::clone(original.data().content()), edit.finish()).unwrap();
    let updated = ChunkSnapshot::new(
        key(0),
        input(b"base"),
        changed_data,
        [
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        CommitPoint::new(run(1), CommitSeq::new(1)),
    )
    .unwrap();
    assert!(!updated.same_column(&original, ColumnKind::Natural));
    assert!(updated.same_column(&original, ColumnKind::Block));
    assert!(updated.same_column(&original, ColumnKind::Liquid));
    assert!(Arc::ptr_eq(
        updated.data().content(),
        original.data().content()
    ));
    assert_eq!(updated.key(), key(0));
    assert_eq!(updated.generation(), input(b"base"));
}
