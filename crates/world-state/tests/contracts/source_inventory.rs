//! 来源清单的持有量盘点合同。

use std::sync::Arc;

use content::{ContentChunk, compile};
use voxel::{BrickPosition, ChunkIndex, ColumnKind, NaturalId, NaturalSample};
use world_state::{
    BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, SourceManifest,
};

use super::{source::snapshot, support::run};

// 清单只记录读过的 Brick，但盘点包括同一冻结区块中仍被强持有的未读体素材荷。
#[test]
fn source_inventory_includes_unread_payload_held_by_the_snapshot() {
    let base = snapshot(0, [0; 3], 0);
    let mut editor = base.data().data().edit();
    editor.set_natural(
        ChunkIndex::new(32767).unwrap(),
        NaturalSample::new(NaturalId(0), 140).unwrap(),
    );
    let data = editor.finish();
    let expected = data.memory_usage().heap_bytes;
    assert!(expected > 0);
    let snapshot = ChunkSnapshot::new(
        base.key(),
        base.generation(),
        ContentChunk::new(Arc::new(compile(&[]).unwrap()), data).unwrap(),
        [ColumnVersion::BASELINE; 3],
        CommitPoint::new(run(1), CommitSeq::new(0)),
        BrickChanges::BASELINE,
    )
    .unwrap();
    let mut sources = SourceManifest::new(run(1), Arc::new(compile(&[]).unwrap()));
    sources
        .record_brick(
            &snapshot,
            ColumnKind::Natural,
            BrickPosition::new(0).unwrap(),
        )
        .unwrap();
    drop(snapshot);
    let mut reached = 0;
    sources.visit_payload_allocations(|allocation| {
        reached += allocation.bytes();
        true
    });
    assert_eq!(reached, expected);
}
