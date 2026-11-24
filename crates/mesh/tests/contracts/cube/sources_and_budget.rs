use std::{collections::HashMap, sync::Arc};

use content::{ContentChunk, compile};
use mesh::{CubeMesh, CubeNeighborhood, CubeScratch, MeshError, greedy_cubes};
use space::{ChunkKey, SpaceId};
use voxel::{BlockId, ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, StateError, WorldRun};

use super::super::fixtures::{column_changes, root, run};
use super::fixtures::{NORMALS, cells, content, expand, id, oracle, snapshot, uniform};

// 只冻结七个面依赖并且对角与过宽采样明确拒绝。
#[test]
fn only_seven_face_dependencies_are_frozen_and_diagonal_or_wide_samples_are_rejected() {
    let content = content();
    let block = id(&content, "a");
    let mut calls = HashMap::new();
    let input = CubeNeighborhood::gather(root(), |key| {
        *calls.entry(key).or_insert(0) += 1;
        assert!(key.coords().into_iter().map(i64::abs).sum::<i64>() <= 1);
        Lookup::Known(snapshot(
            key,
            &content,
            uniform(if key == root() { BlockId(0) } else { block }),
        ))
    })
    .unwrap();
    assert_eq!(calls.len(), 7);
    assert!(calls.values().all(|&count| count == 1));
    assert!(input.new_sources().is_empty());
    assert_eq!(input.new_sources().run_id(), run());
    assert!(Arc::ptr_eq(input.content(), &content));
    assert_eq!(
        input.block([0; 3], &mut input.new_sources()),
        Ok(Some(BlockId(0)))
    );
    for index in [
        [-1, 0, 31],
        [32, 31, 0],
        [0, -1, 31],
        [31, 32, 0],
        [0, 31, -1],
        [31, 0, 32],
    ] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Ok(Some(block))
        );
    }
    for index in [
        [-1, -1, 0],
        [32, 0, 32],
        [-2, 0, 0],
        [33, 0, 0],
        [i32::MIN, 0, 0],
        [i32::MAX, 0, 0],
    ] {
        assert_eq!(
            input.block(index, &mut input.new_sources()),
            Err(MeshError::OutsideStencil { index })
        );
    }
}

// 空气根块同样拒绝未知根块和每个合法面依赖。
#[test]
fn air_roots_reject_missing_roots_and_every_legal_face_dependency() {
    let content = content();
    for missing in std::iter::once(root())
        .chain(NORMALS.map(|normal| root().checked_offset(normal.map(i64::from)).unwrap()))
    {
        let result = CubeNeighborhood::gather(root(), |key| {
            if key == missing {
                Lookup::NotResident
            } else {
                Lookup::Known(snapshot(key, &content, uniform(BlockId(0))))
            }
        });
        assert!(matches!(result, Err(MeshError::MissingChunk { key }) if key == missing));
    }
}

// 错区域错空间错运行与错内容来源均在装配时拒绝。
#[test]
fn wrong_chunks_spaces_runs_and_content_are_rejected_during_gathering() {
    let content = content();
    let requested = root().checked_offset([-1, 0, 0]).unwrap();
    let wrong_space = ChunkKey::new(SpaceId(2), requested.coords()).unwrap();
    let baseline = snapshot(requested, &content, uniform(BlockId(0)));
    for (alternative, expected) in [
        (
            snapshot(root(), &content, uniform(BlockId(0))),
            MeshError::WrongChunk {
                expected: requested,
                actual: root(),
            },
        ),
        (
            snapshot(wrong_space, &content, uniform(BlockId(0))),
            MeshError::WrongChunk {
                expected: requested,
                actual: wrong_space,
            },
        ),
        (
            ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                requested,
                baseline.generation(),
                baseline.data().clone(),
            ),
            MeshError::Source {
                key: requested,
                error: StateError::RunMismatch,
            },
        ),
        (
            snapshot(
                requested,
                &Arc::new(compile(&[]).unwrap()),
                uniform(BlockId(0)),
            ),
            MeshError::Source {
                key: requested,
                error: StateError::ContentMismatch,
            },
        ),
    ] {
        let result = CubeNeighborhood::gather(root(), |key| {
            Lookup::Known(if key == requested {
                alternative.clone()
            } else {
                snapshot(key, &content, uniform(BlockId(0)))
            })
        });
        assert!(matches!(result, Err(error) if error == expected));
    }
}

// 来源只随方块列失效且冻结输入不会读取后来的状态。
#[test]
fn sources_depend_only_on_block_columns_and_frozen_input_ignores_later_state() {
    let content = content();
    let mut current = HashMap::new();
    let input = CubeNeighborhood::gather(root(), |key| {
        let snapshot = snapshot(
            key,
            &content,
            if key == root() {
                cells(&[([8; 3], id(&content, "a"))])
            } else {
                uniform(BlockId(0))
            },
        );
        current.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let mut scratch = CubeScratch::default();
    let old = greedy_cubes(&input, &mut scratch).unwrap();
    let baseline = current[&root()].clone();
    current.insert(
        root(),
        ChunkSnapshot::new(
            root(),
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ],
            CommitPoint::new(run(), CommitSeq::new(1)),
            column_changes([
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ]),
        )
        .unwrap(),
    );
    assert!(old.sources().matches(|key| Lookup::Known(&current[&key])));
    current.insert(
        root(),
        ChunkSnapshot::new(
            root(),
            baseline.generation(),
            ContentChunk::new(Arc::clone(&content), cells(&[([8; 3], id(&content, "c"))])).unwrap(),
            [
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ],
            CommitPoint::new(run(), CommitSeq::new(2)),
            column_changes([
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ]),
        )
        .unwrap(),
    );
    assert!(!old.sources().matches(|key| Lookup::Known(&current[&key])));
    let updated =
        CubeNeighborhood::gather(root(), |key| Lookup::Known(current[&key].clone())).unwrap();
    let new = greedy_cubes(&updated, &mut scratch).unwrap();
    assert_eq!(expand(&old), oracle(&input));
    assert_eq!(expand(&new), oracle(&updated));
    assert_ne!(expand(&old), expand(&new));
    assert_eq!(
        input.block([8; 3], &mut input.new_sources()),
        Ok(Some(id(&content, "a")))
    );
    assert!(new.sources().matches(|key| Lookup::Known(&current[&key])));
}

// 根块自然材料完全不参与真实方块的占据或绘制语义。
#[test]
fn natural_materials_do_not_affect_real_block_occupancy_or_draw_semantics() {
    let content = content();
    let natural = content.natural_id("test:natural").unwrap();
    let input = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::saturated(natural),
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert!(mesh.quads().is_empty());
    assert_eq!(expand(&mesh), oracle(&input));
}

// 计费覆盖完整持有载荷且复用缓冲不污染旧结果或已知空结果。
#[test]
fn accounting_covers_all_payloads_and_scratch_reuse_preserves_old_and_empty_results() {
    let content = content();
    let data = cells(&[([8; 3], id(&content, "a"))]);
    let input = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(key, &content, data.clone()))
    })
    .unwrap();
    assert_eq!(
        input.payload_bytes(),
        Some(7 * data.memory_usage().total_bytes())
    );
    let mut scratch = CubeScratch::default();
    assert_eq!(scratch.memory_usage().heap_bytes, 0);
    let mesh = greedy_cubes(&input, &mut scratch).unwrap();
    let old = expand(&mesh);
    let warm = scratch.memory_usage();
    assert_eq!(warm.inline_bytes, size_of::<CubeScratch>());
    assert!(warm.heap_bytes >= 32_usize.pow(3) * size_of::<BlockId>());
    assert_eq!(mesh.memory_usage().inline_bytes, size_of::<CubeMesh>());
    assert_eq!(
        mesh.memory_usage().heap_bytes,
        4 * size_of::<usize>()
            + size_of_val(mesh.quads())
            + mesh.sources().memory_usage().total_bytes()
    );
    assert_eq!(mesh.clone().quads(), mesh.quads());
    for block in [BlockId(0), id(&content, "d")] {
        let input = CubeNeighborhood::gather(root(), |key| {
            Lookup::Known(snapshot(key, &content, uniform(block)))
        })
        .unwrap();
        let empty = greedy_cubes(&input, &mut scratch).unwrap();
        assert!(empty.quads().is_empty());
        assert_eq!(empty.sources().len(), 7);
        assert_eq!(scratch.memory_usage(), warm);
    }
    assert_eq!(expand(&mesh), old);
}
