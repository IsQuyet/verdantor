use std::{collections::HashMap, sync::Arc};

use content::compile;
use mesh::{BlockNeighborhood, BlockScratch, MeshError, block_mesh};
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, StateError, WorldRun};

use super::super::fixtures::{Placed, column_changes, root};
use super::fixtures::{content, data, id, neighborhood, run, snapshot};
use super::oracle::{expand, oracle};

// 完整邻域只查询一次并冻结全部27块且支持corner实际形状。
#[test]
fn full_neighborhoods_freeze_all_27_chunks_once_and_expose_real_corner_shapes() {
    let content = content();
    let placed = Placed::new([0; 3], "step");
    let mut calls = HashMap::new();
    let mut expected_payload = 0_usize;
    let input = BlockNeighborhood::gather(root(), |key| {
        *calls.entry(key).or_insert(0) += 1;
        let data = ChunkData::uniform(VoxelSample {
            block: id(&content, placed),
            ..VoxelSample::AIR
        });
        expected_payload += data.memory_usage().total_bytes();
        Lookup::Known(snapshot(key, &content, data))
    })
    .unwrap();
    assert_eq!(calls.len(), 27);
    assert!(calls.values().all(|&count| count == 1));
    assert!(input.new_sources().is_empty());
    assert_eq!(input.payload_bytes(), Some(expected_payload));
    for index in [[-1; 3], [32; 3], [-1, 32, 0], [0, -1, 32], [32, 0, -1]] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Ok(Some(id(&content, placed)))
        );
        assert_eq!(
            input
                .shape_boxes(index, &mut input.new_sources())
                .unwrap()
                .unwrap(),
            content.block_shape(id(&content, placed)).unwrap().boxes()
        );
    }
    for index in [[-2, 0, 0], [0, 33, 0], [i32::MAX; 3]] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Err(MeshError::OutsideStencil { index })
        );
    }
}

// 面邻域保持七块合同且未绑定corner不是空气。
#[test]
fn face_neighborhoods_keep_seven_dependencies_and_do_not_treat_unbound_corners_as_air() {
    let content = content();
    let placed = [Placed::new([8; 3], "window")];
    let mut calls = 0;
    let input = BlockNeighborhood::gather_faces(root(), |key| {
        calls += 1;
        assert!(key.coords().into_iter().map(i64::abs).sum::<i64>() <= 1);
        Lookup::Known(snapshot(
            key,
            &content,
            data(&content, &placed, key.coords()),
        ))
    })
    .unwrap();
    assert_eq!(calls, 7);
    assert!(input.new_sources().is_empty());
    assert!(matches!(
        input.block([-1; 3], &mut input.new_sources()),
        Err(MeshError::MissingChunk { .. })
    ));
    let mesh = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
    assert_eq!(mesh.sources().len(), 7);
}

// 合法根块及全部26邻居缺失都拒绝即使根块是空气。
#[test]
fn air_roots_still_reject_missing_roots_and_every_legal_neighbor() {
    let content = content();
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let missing = root().checked_offset([dx, dy, dz]).unwrap();
                let result = BlockNeighborhood::gather(root(), |key| {
                    if key == missing {
                        Lookup::NotResident
                    } else {
                        Lookup::Known(snapshot(
                            key,
                            &content,
                            ChunkData::uniform(VoxelSample::AIR),
                        ))
                    }
                });
                assert!(matches!(result, Err(MeshError::MissingChunk { key }) if key == missing));
            }
        }
    }
}

// 对角来源的错区域运行和内容都拒绝。
#[test]
fn wrong_chunks_runs_and_content_in_corner_sources_are_rejected() {
    let content = content();
    let corner = root().checked_offset([-1; 3]).unwrap();
    let baseline = snapshot(corner, &content, ChunkData::uniform(VoxelSample::AIR));
    for (alternative, expected) in [
        (
            snapshot(root(), &content, ChunkData::uniform(VoxelSample::AIR)),
            MeshError::WrongChunk {
                expected: corner,
                actual: root(),
            },
        ),
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                corner,
                baseline.generation(),
                baseline.data().clone(),
            ),
            MeshError::Source {
                key: corner,
                error: StateError::RunMismatch,
            },
        ),
        (
            snapshot(
                corner,
                &Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            ),
            MeshError::Source {
                key: corner,
                error: StateError::ContentMismatch,
            },
        ),
    ] {
        let result = BlockNeighborhood::gather(root(), |key| {
            Lookup::Known(if key == corner {
                alternative.clone()
            } else {
                snapshot(key, &content, ChunkData::uniform(VoxelSample::AIR))
            })
        });
        assert!(matches!(result, Err(error) if error == expected));
    }
}

// 世界边界不伪造邻居且template边界保持开放。
#[test]
fn world_boundaries_do_not_fabricate_neighbors_and_keep_template_faces_open() {
    let content = content();
    for coords in [[i64::MIN; 3], [i64::MAX; 3], [i64::MIN, 0, i64::MAX]] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let mut cell = [8; 3];

        for axis in 0..3 {
            if coords[axis] != 0 {
                cell[axis] = if coords[axis] == i64::MIN { 0 } else { 31 };
            }
        }
        let placed = [Placed::new(cell, "window")];
        let input = neighborhood(key, &content, &placed);
        assert!(input.new_sources().is_empty());
        for axis in 0..3 {
            if coords[axis] == 0 {
                continue;
            }
            let mut index = [8; 3];
            index[axis] = if coords[axis] == i64::MIN { -1 } else { 32 };
            assert_eq!(input.block(index, &mut input.new_sources()), Ok(None));
            assert!(
                input
                    .shape_boxes(index, &mut input.new_sources())
                    .unwrap()
                    .is_none()
            );
        }
        let mesh =
            block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(expand(&mesh), oracle(&content, &placed));
    }
}

// 完整邻域冻结不等于实读，对角未读方块变化不使结果失效。
#[test]
fn frozen_sources_ignore_unread_diagonal_block_changes() {
    let content = content();
    let placed = [Placed::new([8; 3], "step")];
    let mut current = HashMap::new();
    let input = BlockNeighborhood::gather(root(), |key| {
        let snapshot = snapshot(key, &content, data(&content, &placed, key.coords()));
        current.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let mut scratch = BlockScratch::default();
    let old = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    let corner = root().checked_offset([1; 3]).unwrap();
    let baseline = current[&corner].clone();
    let changed = |versions| {
        ChunkSnapshot::new(
            corner,
            baseline.generation(),
            baseline.data().clone(),
            versions,
            CommitPoint::new(run(), CommitSeq::new(1)),
            column_changes(versions),
        )
        .unwrap()
    };
    current.insert(
        corner,
        changed([
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(1)),
        ]),
    );
    assert!(old.sources().matches(|key| Lookup::Known(&current[&key])));
    current.insert(
        corner,
        changed([
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
        ]),
    );
    assert!(old.sources().matches(|key| Lookup::Known(&current[&key])));
    current.insert(
        root(),
        snapshot(root(), &content, ChunkData::uniform(VoxelSample::AIR)),
    );
    let again = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    assert_eq!(again.quads(), old.quads());
    assert_eq!(expand(&again), oracle(&content, &placed));
}
