//! 区域快照的列来源与内容解释合同。

use std::sync::Arc;

use content::{ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use voxel::{ChunkData, ChunkIndex, ColumnKind, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, SavedWatermark, StateError,
};

use super::support::{input, key, run};

fn data() -> ContentChunk {
    let source = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#),
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    ContentChunk::new(
        Arc::new(compile(&[source]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    )
    .unwrap()
}

// 恢复基线的列标记可以归零但持久变化仍然需要保存
#[test]
fn restored_column_versions_can_reset_while_durable_changes_still_need_saving() {
    let original = ChunkSnapshot::baseline(run(1), key(0), input(b"base"), data());
    let restored = ChunkSnapshot::new(
        key(0),
        input(b"base"),
        original.data().clone(),
        [ColumnVersion::BASELINE; 3],
        CommitPoint::new(run(1), CommitSeq::new(9)),
        world_state::BrickChanges::uniform((CommitPoint::new(run(1), CommitSeq::new(9))).seq()),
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

// 区域元数据不能包含晚于最近持久变化的列来源
#[test]
fn snapshot_rejects_column_versions_newer_than_its_last_durable_change() {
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
        world_state::BrickChanges::uniform((CommitPoint::new(run(1), CommitSeq::new(4))).seq()),
    );
    assert!(matches!(result, Err(StateError::ColumnFromFuture)));
}

// 基线不分配变化号，恢复元数据不能把未来 Brick 变化带入较旧区域。
#[test]
fn snapshot_baseline_has_no_brick_changes_and_rejects_future_metadata() {
    let baseline = ChunkSnapshot::baseline(run(1), key(0), input(b"base"), data());
    assert_eq!(
        baseline.brick_changes(),
        &world_state::BrickChanges::BASELINE
    );
    assert_eq!(baseline.changed_at(), CommitPoint::baseline(run(1)));
    let result = ChunkSnapshot::new(
        key(0),
        input(b"base"),
        baseline.data().clone(),
        [ColumnVersion::BASELINE; 3],
        CommitPoint::new(run(1), CommitSeq::new(4)),
        world_state::BrickChanges::BASELINE
            .advanced(CommitSeq::new(5), [0, 0, 1 << 63])
            .unwrap(),
    );
    assert!(matches!(result, Err(StateError::BrickFromFuture)));
}

// 相同数值标记不能跨区域运行生成或内容上下文复用
#[test]
fn equal_version_values_do_not_match_across_different_source_contexts() {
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

// 另一列变化不改变本列来源且内容解释随快照保留
#[test]
fn unrelated_columns_keep_their_sources_and_snapshots_retain_content_context() {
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
        world_state::BrickChanges::uniform((CommitPoint::new(run(1), CommitSeq::new(1))).seq()),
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
