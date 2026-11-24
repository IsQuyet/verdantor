use std::sync::Arc;

use content::{CompiledContent, ContentChunk};
use voxel::ChunkData;
use world_state::{
    ChunkSnapshot, ChunkUpdate, ColumnVersion, CommitPoint, CommitSeq, UpdateResolution,
};

use super::super::support::{input, key, run};

pub(super) fn baseline(content: Arc<CompiledContent>, data: ChunkData) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(1),
        key(0),
        input(b"generator"),
        ContentChunk::new(content, data).unwrap(),
    )
}

pub(super) fn published(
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

pub(super) fn ready(
    update: &ChunkUpdate,
    base: Option<(&ChunkSnapshot, CommitPoint)>,
) -> ChunkSnapshot {
    match update.resolve(base).unwrap() {
        UpdateResolution::Ready(snapshot) => snapshot,
        UpdateResolution::MissingBase => panic!("测试预期具有精确基底"),
    }
}

pub(super) fn point(sequence: u64) -> CommitPoint {
    CommitPoint::new(run(1), CommitSeq::new(sequence))
}
