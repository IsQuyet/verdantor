use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk, compile};
use mesh::ChunkNeighborhood;
use space::{ChunkKey, WorldPos};
use voxel::{ChunkData, ColumnKind, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId};

use super::super::fixtures::run;

pub(super) fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}

pub(super) fn marker(key: ChunkKey) -> NaturalSample {
    let [x, y, z] = key.coords().map(|coord| coord.rem_euclid(128));
    let offset = u8::try_from((x + 3 * y + 9 * z).rem_euclid(128)).unwrap();
    NaturalSample::new(NaturalId(0), 128 + offset).unwrap()
}

pub(super) fn snapshot(key: ChunkKey, content: &Arc<CompiledContent>) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"mesh-test")),
        ContentChunk::new(
            Arc::clone(content),
            ChunkData::uniform(VoxelSample {
                natural: marker(key),
                ..VoxelSample::AIR
            }),
        )
        .unwrap(),
    )
}

pub(super) fn expected_source(key: ChunkKey, index: [i32; 3]) -> WorldPos {
    let coords = std::array::from_fn(|axis| {
        let coord = i128::from(key.origin().coords[axis]) + i128::from(index[axis]);
        i64::try_from(coord.clamp(i128::from(i64::MIN), i128::from(i64::MAX))).unwrap()
    });
    WorldPos::new(key.space(), coords)
}

pub(super) fn changed_brick(
    baseline: &ChunkSnapshot,
    column: ColumnKind,
    position: voxel::BrickPosition,
) -> ChunkSnapshot {
    let mut masks = [0; 3];
    masks[column.index()] = 1 << position.linear();
    let sequence = CommitSeq::new(1);
    let mut columns = baseline.column_versions();
    columns[column.index()] = ColumnVersion::from_commit(sequence);
    ChunkSnapshot::new(
        baseline.key(),
        baseline.generation(),
        baseline.data().clone(),
        columns,
        CommitPoint::new(run(), sequence),
        baseline.brick_changes().advanced(sequence, masks).unwrap(),
    )
    .unwrap()
}

pub(super) fn source_manifests_match_exactly(
    frozen: &HashMap<ChunkKey, ChunkSnapshot>,
    actual: &world_state::SourceManifest,
    expected: &world_state::SourceManifest,
) -> bool {
    frozen.values().all(|baseline| {
        voxel::BrickPosition::all().all(|position| {
            let changed = changed_brick(baseline, ColumnKind::Natural, position);
            let actual_matches = actual.matches(|key| {
                Lookup::Known(if key == changed.key() {
                    &changed
                } else {
                    &frozen[&key]
                })
            });
            let expected_matches = expected.matches(|key| {
                Lookup::Known(if key == changed.key() {
                    &changed
                } else {
                    &frozen[&key]
                })
            });
            actual_matches == expected_matches
        })
    })
}

pub(super) fn extract_both(input: &ChunkNeighborhood) -> [mesh::NaturalMesh; 2] {
    [
        mesh::surface_nets(input, &mut mesh::SurfaceScratch::default()).unwrap(),
        mesh::marching_cubes(input, &mut mesh::MarchingScratch::default()).unwrap(),
    ]
}
