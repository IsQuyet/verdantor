use std::{collections::HashMap, sync::Arc};

use content::{ContentChunk, compile};
use mesh::{
    MeshError, RawGeometry, RawNaturalMesh, RawNeighborhood, RawScratch, RawVertex,
    raw_natural_cubes,
};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, StateError, WorldRun};

use super::super::fixtures::{column_changes, natural_content as content, root, run};
use super::fixtures::{cells, snapshot};

// 只查询一次七个面依赖并明确拒绝对角和过宽边带。
#[test]
fn seven_face_dependencies_are_queried_once_and_diagonal_or_wide_stencils_are_rejected() {
    let content = content();
    let mut calls = HashMap::new();
    let input = RawNeighborhood::gather(root(), |key| {
        *calls.entry(key).or_insert(0) += 1;
        let distance = key.coords().into_iter().map(i64::abs).sum::<i64>();
        if distance > 1 {
            return Lookup::NotResident;
        }
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                natural: if key == root() {
                    NaturalSample::AIR
                } else {
                    NaturalSample::saturated(NaturalId(1))
                },
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    assert_eq!(calls.len(), 7);
    assert!(calls.values().all(|&count| count == 1));
    assert_eq!(input.key(), root());
    assert!(input.new_sources().is_empty());
    assert_eq!(input.new_sources().run_id(), run());
    assert!(Arc::ptr_eq(input.content(), &content));
    assert_eq!(
        input.material([0; 3], &mut input.new_sources()),
        Ok(Some(NaturalId(0)))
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
            input.material(index, &mut input.new_sources()),
            Ok(Some(NaturalId(1)))
        );
    }
    for index in [
        [-1, -1, 0],
        [32, 0, 32],
        [-1; 3],
        [-2, 0, 0],
        [33, 0, 0],
        [i32::MIN, 0, 0],
        [i32::MAX, 0, 0],
    ] {
        assert_eq!(
            input.material(index, &mut input.new_sources()),
            Err(MeshError::OutsideStencil { index })
        );
    }
    assert_eq!(calls.len(), 7);
}

// 空气根块也不能将缺失的合法面邻块补为空气。
#[test]
fn air_roots_do_not_replace_missing_legal_face_neighbors_with_air() {
    let content = content();
    for offset in [
        [-1, 0, 0],
        [1, 0, 0],
        [0, -1, 0],
        [0, 1, 0],
        [0, 0, -1],
        [0, 0, 1],
    ] {
        let missing = root().checked_offset(offset).unwrap();
        let result = RawNeighborhood::gather(root(), |key| {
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

// 错误区域空间运行及内容解释均在装配阶段拒绝。
#[test]
fn wrong_chunks_spaces_runs_and_content_are_rejected_during_gathering() {
    let content = content();
    let requested = root().checked_offset([-1, 0, 0]).unwrap();
    let wrong_space = ChunkKey::new(SpaceId(2), requested.coords()).unwrap();
    let baseline = snapshot(requested, &content, ChunkData::uniform(VoxelSample::AIR));
    let alternatives = [
        (
            snapshot(root(), &content, ChunkData::uniform(VoxelSample::AIR)),
            MeshError::WrongChunk {
                expected: requested,
                actual: root(),
            },
        ),
        (
            snapshot(wrong_space, &content, ChunkData::uniform(VoxelSample::AIR)),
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
                ChunkData::uniform(VoxelSample::AIR),
            ),
            MeshError::Source {
                key: requested,
                error: StateError::ContentMismatch,
            },
        ),
    ];
    for (alternative, expected) in alternatives {
        let result = RawNeighborhood::gather(root(), |key| {
            Lookup::Known(if key == requested {
                alternative.clone()
            } else {
                snapshot(key, &content, ChunkData::uniform(VoxelSample::AIR))
            })
        });
        assert!(matches!(result, Err(error) if error == expected));
    }
}

// 同形材料替换保留几何并只使自然列来源失效。
#[test]
fn shape_preserving_material_changes_keep_geometry_and_invalidate_only_natural_sources() {
    let content = content();
    let mut current = HashMap::new();
    let input = RawNeighborhood::gather(root(), |key| {
        let data = if key == root() {
            cells(&[([8; 3], NaturalId(1))])
        } else {
            ChunkData::uniform(VoxelSample::AIR)
        };
        let snapshot = snapshot(key, &content, data);
        current.insert(key, snapshot.clone());
        Lookup::Known(snapshot)
    })
    .unwrap();
    let mut scratch = RawScratch::default();
    let old = raw_natural_cubes(&input, &mut scratch).unwrap();
    let baseline = current[&root()].clone();
    current.insert(
        root(),
        ChunkSnapshot::new(
            root(),
            baseline.generation(),
            baseline.data().clone(),
            [
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ],
            CommitPoint::new(run(), CommitSeq::new(1)),
            column_changes([
                ColumnVersion::BASELINE,
                ColumnVersion::from_commit(CommitSeq::new(1)),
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
            ContentChunk::new(Arc::clone(&content), cells(&[([8; 3], NaturalId(2))])).unwrap(),
            [
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ],
            CommitPoint::new(run(), CommitSeq::new(2)),
            column_changes([
                ColumnVersion::from_commit(CommitSeq::new(2)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
                ColumnVersion::from_commit(CommitSeq::new(1)),
            ]),
        )
        .unwrap(),
    );
    assert!(!old.sources().matches(|key| Lookup::Known(&current[&key])));
    let updated =
        RawNeighborhood::gather(root(), |key| Lookup::Known(current[&key].clone())).unwrap();
    let new = raw_natural_cubes(&updated, &mut scratch).unwrap();
    assert_eq!(old.geometry().vertices(), new.geometry().vertices());
    assert_eq!(old.geometry().indices(), new.geometry().indices());
    assert_eq!(old.geometry().bounds(), new.geometry().bounds());
    assert_eq!(old.materials(), &[NaturalId(1); 24]);
    assert_eq!(new.materials(), &[NaturalId(2); 24]);
    assert_eq!(
        input.material([8; 3], &mut input.new_sources()),
        Ok(Some(NaturalId(1)))
    );
    assert!(new.sources().matches(|key| Lookup::Known(&current[&key])));
}

// 输入完整计费输出真实载荷计费且缓冲复用不改旧结果。
#[test]
fn input_and_output_payloads_are_fully_accounted_and_scratch_reuse_preserves_old_results() {
    let content = content();
    let data = cells(&[([8; 3], NaturalId(1))]);
    let input = RawNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(key, &content, data.clone()))
    })
    .unwrap();
    assert_eq!(
        input.payload_bytes(),
        Some(7 * data.memory_usage().total_bytes())
    );
    let mut scratch = RawScratch::default();
    assert_eq!(scratch.memory_usage().heap_bytes, 0);
    let mesh = raw_natural_cubes(&input, &mut scratch).unwrap();
    let warm_capacity = scratch.memory_usage();
    assert_eq!(warm_capacity.inline_bytes, size_of::<RawScratch>());
    assert!(warm_capacity.heap_bytes >= 32_usize.pow(3) * size_of::<NaturalId>());
    assert_eq!(size_of::<RawVertex>(), 4);
    let expected_heap = 3 * 2 * size_of::<usize>()
        + size_of::<RawGeometry>()
        + size_of_val(mesh.geometry().vertices())
        + size_of_val(mesh.geometry().indices())
        + size_of_val(mesh.materials())
        + mesh.sources().memory_usage().total_bytes();
    assert_eq!(
        mesh.memory_usage().inline_bytes,
        size_of::<RawNaturalMesh>()
    );
    assert_eq!(mesh.memory_usage().heap_bytes, expected_heap);
    let shared = mesh.clone();
    assert!(Arc::ptr_eq(mesh.geometry(), shared.geometry()));
    assert_eq!(mesh.memory_usage(), shared.memory_usage());
    let old_vertices = mesh.geometry().vertices().to_vec();
    let old_indices = mesh.geometry().indices().to_vec();
    for sample in [NaturalSample::saturated(NaturalId(2)), NaturalSample::AIR] {
        let input = RawNeighborhood::gather(root(), |key| {
            Lookup::Known(snapshot(
                key,
                &content,
                ChunkData::uniform(VoxelSample {
                    natural: sample,
                    ..VoxelSample::AIR
                }),
            ))
        })
        .unwrap();
        let new = raw_natural_cubes(&input, &mut scratch).unwrap();
        assert!(new.geometry().indices().is_empty());
        assert_eq!(scratch.memory_usage(), warm_capacity);
    }
    assert_eq!(mesh.geometry().vertices(), old_vertices);
    assert_eq!(mesh.geometry().indices(), old_indices);
    assert_eq!(mesh.materials(), &[NaturalId(1); 24]);
}

// 全空气或全遮挡均返回带来源的已知空几何。
#[test]
fn all_air_and_fully_occluded_inputs_return_known_empty_geometry_with_sources() {
    let content = content();
    let mut scratch = RawScratch::default();
    for material in [NaturalId(0), NaturalId(1)] {
        let input = RawNeighborhood::gather(root(), |key| {
            Lookup::Known(snapshot(
                key,
                &content,
                ChunkData::uniform(VoxelSample {
                    natural: NaturalSample::saturated(material),
                    ..VoxelSample::AIR
                }),
            ))
        })
        .unwrap();
        assert_eq!(
            input.material([0; 3], &mut input.new_sources()),
            Ok(Some(material))
        );
        assert_eq!(
            input.material([-1, 0, 0], &mut input.new_sources()),
            Ok(Some(material))
        );
        let mesh = raw_natural_cubes(&input, &mut scratch).unwrap();
        assert_eq!(mesh.geometry().key(), root());
        assert!(mesh.geometry().vertices().is_empty());
        assert!(mesh.geometry().indices().is_empty());
        assert!(mesh.materials().is_empty());
        assert_eq!(mesh.geometry().bounds(), None);
        assert_eq!(mesh.sources().len(), if material.0 == 0 { 1 } else { 7 });
    }
}
