use std::{collections::HashMap, sync::Arc};

use content::ContentChunk;
use mesh::{
    BlockNeighborhood, BlockScratch, CubeNeighborhood, CubeScratch, block_mesh, greedy_cubes,
};
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkData, ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq};

use super::super::fixtures::{Placed, root};
use super::fixtures::{content, data, neighborhood, run, snapshot};

// 空证明与原逐格 Cube 路径的 Chunk/Brick 读集一致，涵盖未整理空气及开放世界边界。
#[test]
fn air_proof_preserves_reference_brick_dependencies_and_uncompacted_air() {
    let content = content();
    let cube = content.block_id("test:cube").unwrap();
    for (key, uncompacted) in [
        (root(), false),
        (root(), true),
        (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
            false,
        ),
        (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
            true,
        ),
    ] {
        let mut snapshots = HashMap::new();
        let mut air = ChunkData::uniform(VoxelSample::AIR);
        if uncompacted {
            let mut editor = air.edit();
            for position in voxel::BrickPosition::all() {
                let index =
                    ChunkIndex::from_brick(position, voxel::BrickIndex::all().next().unwrap());
                editor.set_block(index, cube);
                editor.set_block(index, BlockId(0));
            }
            air = editor.finish();
            assert!(matches!(
                air.block_brick(voxel::BrickPosition::all().next().unwrap()),
                voxel::BrickView::Mixed(_)
            ));
        }
        let blocks = BlockNeighborhood::gather(key, |requested| {
            let snapshot = snapshot(requested, &content, air.clone());
            snapshots.insert(requested, snapshot.clone());
            Lookup::Known(snapshot)
        })
        .unwrap();
        let cubes = CubeNeighborhood::gather(key, |requested| {
            Lookup::Known(snapshots[&requested].clone())
        })
        .unwrap();
        let reference = greedy_cubes(&cubes, &mut CubeScratch::default()).unwrap();
        let result = block_mesh(
            &blocks,
            &mut BlockScratch::default(),
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert!(result.quads().is_empty());
        assert!(reference.quads().is_empty());
        assert_eq!(result.sources().len(), reference.sources().len());
        assert_eq!(
            result.sources().memory_usage(),
            reference.sources().memory_usage()
        );
        for (&changed_key, baseline) in &snapshots {
            for position in voxel::BrickPosition::all() {
                let sequence = CommitSeq::new(1);
                let mut edited = baseline.data().data().edit();
                edited.set_block(
                    ChunkIndex::from_brick(position, voxel::BrickIndex::all().next().unwrap()),
                    cube,
                );
                let changed = ChunkSnapshot::new(
                    changed_key,
                    baseline.generation(),
                    ContentChunk::new(Arc::clone(&content), edited.finish()).unwrap(),
                    [
                        ColumnVersion::BASELINE,
                        ColumnVersion::from_commit(sequence),
                        ColumnVersion::BASELINE,
                    ],
                    CommitPoint::new(run(), sequence),
                    baseline
                        .brick_changes()
                        .advanced(sequence, [0, 1 << position.linear(), 0])
                        .unwrap(),
                )
                .unwrap();
                let lookup = |requested| {
                    Lookup::Known(if requested == changed_key {
                        &changed
                    } else {
                        &snapshots[&requested]
                    })
                };
                assert_eq!(
                    result.sources().matches(lookup),
                    reference.sources().matches(lookup),
                    "{key:?} changed={changed_key:?}/{position:?} uncompacted={uncompacted}"
                );
            }
        }
    }
}

// 面层 Brick 的未采样内部实体使证明回退，同时保留原空结果与同一精确来源。
#[test]
fn solid_inside_neighbor_face_brick_falls_back_without_expanding_dependencies() {
    let content = content();
    let neighbor = root().checked_offset([1, 0, 0]).unwrap();
    let placed = [Placed::new([33, 2, 2], "cube")];
    let blocks = neighborhood(root(), &content, &placed);
    let cubes = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            data(&content, &placed, key.coords()),
        ))
    })
    .unwrap();
    let reference = greedy_cubes(&cubes, &mut CubeScratch::default()).unwrap();
    let result = block_mesh(
        &blocks,
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert!(result.quads().is_empty());
    assert!(reference.quads().is_empty());
    assert_eq!(result.sources().len(), 7);
    assert_eq!(
        result.sources().memory_usage(),
        reference.sources().memory_usage()
    );
    let baseline = snapshot(
        neighbor,
        &content,
        data(&content, &placed, neighbor.coords()),
    );
    for (coords, expected) in [([0, 0, 0], false), ([1, 0, 0], true)] {
        let position = voxel::BrickPosition::from_coords(coords).unwrap();
        let sequence = CommitSeq::new(1);
        let changed = ChunkSnapshot::new(
            neighbor,
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(sequence),
                ColumnVersion::BASELINE,
            ],
            CommitPoint::new(run(), sequence),
            baseline
                .brick_changes()
                .advanced(sequence, [0, 1 << position.linear(), 0])
                .unwrap(),
        )
        .unwrap();
        let mut current = HashMap::new();
        BlockNeighborhood::gather(root(), |key| {
            let snapshot = if key == neighbor {
                changed.clone()
            } else {
                snapshot(key, &content, data(&content, &placed, key.coords()))
            };
            current.insert(key, snapshot.clone());
            Lookup::Known(snapshot)
        })
        .unwrap();
        let lookup = |key| Lookup::Known(&current[&key]);
        assert_eq!(result.sources().matches(lookup), expected);
        assert_eq!(
            result.sources().matches(lookup),
            reference.sources().matches(lookup)
        );
    }
}
