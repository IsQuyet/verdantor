//! 合同测试共用的地形来源和索引搭建。

use std::{collections::HashMap, num::NonZeroU16, sync::Arc};

use content::{BlockState, ContentChunk, PackSource, QuarterTurn, StableName, compile};
use mesh::{InteractionGeometry, InteractionScratch};
use query::{Hit, Query, QueryResult, TerrainChunk};
use space::{CHUNK_EDGE, ChunkKey, SpaceId};
use voxel::{ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

pub(super) fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

pub(super) fn snapshots(
    roots: &[ChunkKey],
    mut sample: impl FnMut([i64; 3]) -> VoxelSample,
) -> HashMap<ChunkKey, ChunkSnapshot> {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = Arc::new(compile(&[source]).unwrap());
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let generation = GenerationId::from_hash(blake3::hash(b"query-generation"));
    let mut snapshots = HashMap::new();
    for &root in roots {
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    let Ok(key) = root.checked_offset([x, y, z]) else {
                        continue;
                    };
                    snapshots.entry(key).or_insert_with(|| {
                        let data = ChunkData::from_fn(|index| {
                            let coords = index.coords();
                            sample(std::array::from_fn(|axis| {
                                key.origin().coords[axis] + i64::from(coords[axis])
                            }))
                        });
                        ChunkSnapshot::baseline(
                            run,
                            key,
                            generation,
                            ContentChunk::new(Arc::clone(&content), data).unwrap(),
                        )
                    });
                }
            }
        }
    }
    snapshots
}

fn scene(
    roots: impl Iterator<Item = ChunkKey>,
    sample: impl FnMut([i64; 3]) -> VoxelSample,
) -> HashMap<ChunkKey, TerrainChunk> {
    let roots: Vec<_> = roots.collect();
    let inputs = snapshots(&roots, sample);
    prepare_scene(&roots, &inputs)
}

pub(super) fn prepare_scene(
    roots: &[ChunkKey],
    inputs: &HashMap<ChunkKey, ChunkSnapshot>,
) -> HashMap<ChunkKey, TerrainChunk> {
    let mut scratch = InteractionScratch::default();
    roots
        .iter()
        .copied()
        .map(|key| {
            let geometry = InteractionGeometry::build(
                key,
                |source| {
                    inputs
                        .get(&source)
                        .map_or(Lookup::NotResident, |value| Lookup::Known(value.clone()))
                },
                &mut scratch,
                16 << 20,
            )
            .unwrap();
            (key, TerrainChunk::build(Arc::new(geometry)).unwrap())
        })
        .collect()
}

pub(super) fn hit(query: &Query, terrain: &HashMap<ChunkKey, TerrainChunk>) -> Hit {
    let QueryResult::Hit(hit) = query.execute(|key| terrain.get(&key)).unwrap() else {
        panic!("场景应产生可靠命中");
    };
    hit
}

pub(super) fn window_block() -> voxel::BlockId {
    let pack = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = compile(&[pack]).unwrap();
    content
        .block_state_id(&BlockState {
            kind: StableName::new("verdantor:stone_window_frame").unwrap(),
            rotation: QuarterTurn::R0,
        })
        .unwrap()
}

pub(super) fn window_scene(query: &Query) -> HashMap<ChunkKey, TerrainChunk> {
    let block = window_block();
    scene(query.required_chunks(), |at| VoxelSample {
        block: if at == [12; 3] {
            block
        } else {
            voxel::BlockId(0)
        },
        ..VoxelSample::AIR
    })
}

pub(super) fn plane_scene(query: &Query, window: Option<[i64; 3]>) -> HashMap<ChunkKey, TerrainChunk> {
    let pack = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = compile(&[pack]).unwrap();
    let rock = NonZeroU16::new(content.natural_id("verdantor:rock").unwrap().0).unwrap();
    let block = window.map(|position| (position, window_block()));
    let (axis, outside) = if window.is_some() { (2, 132) } else { (0, 160) };
    scene(query.required_chunks(), |at| VoxelSample {
        natural: NaturalSample::from_density(
            if at[axis] < CHUNK_EDGE { 32 } else { outside },
            rock,
        ),
        block: block
            .filter(|(position, _)| *position == at)
            .map_or(voxel::BlockId(0), |(_, id)| id),
        ..VoxelSample::AIR
    })
}
