use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk};
use mesh::RawNeighborhood;
use space::ChunkKey;
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::super::fixtures::run;

pub(super) fn snapshot(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    data: ChunkData,
) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"raw-cubes-test")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

pub(super) fn cells(cells: &[([u8; 3], NaturalId)]) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    for &(position, material) in cells {
        data.set_natural(
            ChunkIndex::from_coords(position).unwrap(),
            NaturalSample::saturated(material),
        );
    }
    data.finish()
}

pub(super) fn neighborhood(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    chunks: &HashMap<ChunkKey, ChunkData>,
) -> RawNeighborhood {
    RawNeighborhood::gather(key, |key| {
        Lookup::Known(snapshot(
            key,
            content,
            chunks
                .get(&key)
                .cloned()
                .unwrap_or_else(|| ChunkData::uniform(VoxelSample::AIR)),
        ))
    })
    .unwrap()
}
