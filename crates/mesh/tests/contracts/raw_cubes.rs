//! 原始自然格盒的公共契约验证，不借用自然曲面载荷或内部实现。

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use content::{CompiledContent, ContentChunk, compile};
use mesh::{
    MeshError, RawGeometry, RawNaturalMesh, RawNeighborhood, RawScratch, RawVertex,
    raw_natural_cubes,
};

use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, StateError, WorldRun,
};

use super::fixtures::{natural_content as content, root, run};

fn snapshot(key: ChunkKey, content: &Arc<CompiledContent>, data: ChunkData) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"raw-cubes-test")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

fn cells(cells: &[([u8; 3], NaturalId)]) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    for &(position, material) in cells {
        data.set_natural(
            ChunkIndex::from_coords(position).unwrap(),
            NaturalSample::saturated(material),
        );
    }
    data.finish()
}

fn neighborhood(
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

// 单格保留六面整数角点且所有三角形绕序匹配朝外法线。
#[test]
fn single_cells_keep_integer_face_corners_and_outward_triangle_winding() {
    let content = content();
    let chunks = HashMap::from([(root(), cells(&[([8; 3], NaturalId(1))]))]);
    let input = neighborhood(root(), &content, &chunks);
    let mesh = raw_natural_cubes(&input, &mut RawScratch::default()).unwrap();
    let geometry = mesh.geometry();
    assert_eq!(geometry.key(), root());
    assert_eq!(geometry.vertices().len(), 24);
    assert_eq!(geometry.indices().len(), 36);
    assert_eq!(mesh.materials(), &[NaturalId(1); 24]);
    let bounds = geometry.bounds().unwrap();
    assert_eq!(bounds.min().map(f64::to_bits), [8.0_f64.to_bits(); 3]);
    assert_eq!(bounds.max().map(f64::to_bits), [9.0_f64.to_bits(); 3]);
    let mut normals = BTreeSet::new();
    for vertex in geometry.vertices() {
        assert!(
            vertex
                .position()
                .into_iter()
                .all(|value| value == 8 || value == 9)
        );
        let normal = vertex.normal();
        assert_eq!(
            normal
                .into_iter()
                .map(|value| value * value)
                .sum::<f64>()
                .to_bits(),
            1.0_f64.to_bits()
        );
        normals.insert(normal.map(|value| i32::from(value > 0.0) - i32::from(value < 0.0)));
    }
    assert_eq!(
        normals,
        BTreeSet::from([
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ])
    );
    for triangle in geometry.indices().chunks_exact(3) {
        let vertices: [_; 3] =
            std::array::from_fn(|i| geometry.vertices()[usize::try_from(triangle[i]).unwrap()]);
        let [a, b, c] = vertices.map(|vertex| vertex.position().map(i32::from));
        let ab: [i32; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
        let ac: [i32; 3] = std::array::from_fn(|axis| c[axis] - a[axis]);
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let expected = cross.map(|value| f64::from(value).to_bits());
        assert_eq!(expected, vertices[0].normal().map(f64::to_bits));
        assert!(
            vertices
                .iter()
                .all(|vertex| vertex.normal().map(f64::to_bits) == expected)
        );
    }
}

// 相邻异材两格剔除共享内面但不贪心合并外面。
#[test]
fn adjacent_cells_with_distinct_materials_cull_internal_faces_without_greedy_merging() {
    let content = content();
    let chunks = HashMap::from([(
        root(),
        cells(&[([8; 3], NaturalId(1)), ([9, 8, 8], NaturalId(2))]),
    )]);
    let input = neighborhood(root(), &content, &chunks);
    let mesh = raw_natural_cubes(&input, &mut RawScratch::default()).unwrap();
    assert_eq!(mesh.geometry().vertices().len(), 40);
    assert_eq!(mesh.geometry().indices().len(), 60);
    assert_eq!(
        mesh.materials()
            .iter()
            .filter(|&&id| id == NaturalId(1))
            .count(),
        20
    );
    assert_eq!(
        mesh.materials()
            .iter()
            .filter(|&&id| id == NaturalId(2))
            .count(),
        20
    );
    for quad in mesh.geometry().vertices().chunks_exact(4) {
        assert!(!quad.iter().all(|vertex| vertex.position()[0] == 9));
        let mut extents: [u8; 3] = std::array::from_fn(|axis| {
            let values = quad.iter().map(|vertex| vertex.position()[axis]);
            values.clone().max().unwrap() - values.min().unwrap()
        });
        extents.sort_unstable();
        assert_eq!(extents, [0, 1, 1]);
    }
}

// 跨块相邻格各自只输出五个归属面。
#[test]
fn adjacent_chunks_each_publish_only_their_five_owned_faces() {
    let content = content();
    let right = root().checked_offset([1, 0, 0]).unwrap();
    let chunks = HashMap::from([
        (root(), cells(&[([31, 8, 8], NaturalId(1))])),
        (right, cells(&[([0, 8, 8], NaturalId(2))])),
    ]);
    let mut scratch = RawScratch::default();
    for (key, shared_plane) in [(root(), 32), (right, 0)] {
        let input = neighborhood(key, &content, &chunks);
        let mesh = raw_natural_cubes(&input, &mut scratch).unwrap();
        assert_eq!(mesh.geometry().key(), key);
        assert_eq!(mesh.geometry().vertices().len(), 20);
        assert_eq!(mesh.geometry().indices().len(), 30);
        assert!(
            mesh.geometry()
                .vertices()
                .iter()
                .all(|vertex| { vertex.position().into_iter().all(|coord| coord <= 32) })
        );
        assert!(mesh.geometry().vertices().chunks_exact(4).all(|quad| {
            !quad
                .iter()
                .all(|vertex| vertex.position()[0] == shared_plane)
        }));
    }
}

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

// 世界两端仅登记合法面邻块并露出真实世界格盒边面。
#[test]
fn world_endpoints_register_only_legal_face_neighbors_and_expose_real_cell_boundaries() {
    let content = content();
    let mut scratch = RawScratch::default();
    for (coordinate, outside_index, boundary, sign) in
        [(i64::MIN, -1, 0, -1.0_f64), (i64::MAX, 32, 32, 1.0_f64)]
    {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [coordinate; 3]));
        let mut calls = HashMap::new();
        let input = RawNeighborhood::gather(key, |requested| {
            calls.insert(requested, true);
            Lookup::Known(snapshot(
                requested,
                &content,
                ChunkData::uniform(VoxelSample {
                    natural: NaturalSample::saturated(NaturalId(1)),
                    ..VoxelSample::AIR
                }),
            ))
        })
        .unwrap();
        assert_eq!(calls.len(), 4);
        assert!(input.new_sources().is_empty());
        assert_eq!(
            input.material([0; 3], &mut input.new_sources()),
            Ok(Some(NaturalId(1)))
        );
        for axis in 0..3 {
            let mut index = [15; 3];
            index[axis] = outside_index;
            assert_eq!(input.material(index, &mut input.new_sources()), Ok(None));
            index[axis] = if outside_index == -1 { 32 } else { -1 };
            assert_eq!(
                input.material(index, &mut input.new_sources()),
                Ok(Some(NaturalId(1)))
            );
        }
        let invalid = [outside_index, outside_index, 0];
        assert_eq!(
            input.material(invalid, &mut input.new_sources()),
            Err(MeshError::OutsideStencil { index: invalid })
        );
        let mesh = raw_natural_cubes(&input, &mut scratch).unwrap();
        assert_eq!(mesh.geometry().key(), key);
        assert_eq!(mesh.geometry().vertices().len(), 3 * 32 * 32 * 4);
        assert_eq!(mesh.geometry().indices().len(), 3 * 32 * 32 * 6);
        let mut faces = [0; 3];
        for quad in mesh.geometry().vertices().chunks_exact(4) {
            let normal = quad[0].normal();
            let axis = normal.iter().position(|&value| value != 0.0).unwrap();
            assert_eq!(normal[axis].to_bits(), sign.to_bits());
            assert!(quad.iter().all(|vertex| {
                vertex.position()[axis] == boundary
                    && vertex.normal().map(f64::to_bits) == normal.map(f64::to_bits)
            }));
            faces[axis] += 1;
        }
        assert_eq!(faces, [32 * 32; 3]);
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
            super::fixtures::column_changes([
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
            super::fixtures::column_changes([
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

fn check_sparse_occupancy_matches_the_root_owned_oriented_cell_boundary(
    base: [i64; 3],
    entries: Vec<([u8; 3], u16)>,
) -> proptest::test_runner::TestCaseResult {
    let content = content();
    let occupied: HashMap<[i64; 3], NaturalId> = entries
        .into_iter()
        .map(|(local, material)| {
            (
                std::array::from_fn(|axis| base[axis] + i64::from(local[axis])),
                NaturalId(material),
            )
        })
        .collect();
    let input = RawNeighborhood::gather(root(), |key| {
        let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
        for (&coords, &material) in &occupied {
            let position = WorldPos::new(root().space(), coords);
            if ChunkKey::containing(position) == key {
                data.set_natural(
                    ChunkIndex::containing(position),
                    NaturalSample::saturated(material),
                );
            }
        }
        Lookup::Known(snapshot(key, &content, data.finish()))
    })
    .unwrap();
    let mesh = raw_natural_cubes(&input, &mut RawScratch::default()).unwrap();
    // 正确对象是占据单位盒并集的有向边界，而不是提取器逐面分支的复写。
    let mut expected = BTreeSet::new();
    for (&cell, &material) in &occupied {
        if material.0 == 0 || cell.into_iter().any(|value| !(0..32).contains(&value)) {
            continue;
        }
        for normal in [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ] {
            let neighbor = std::array::from_fn(|axis| cell[axis] + normal[axis]);
            if occupied.get(&neighbor).is_none_or(|id| id.0 == 0) {
                expected.insert((cell, normal, material.0));
            }
        }
    }
    let mut actual = BTreeSet::new();
    for (face, quad) in mesh.geometry().vertices().chunks_exact(4).enumerate() {
        let normal = quad[0]
            .normal()
            .map(|value| i64::from(value > 0.0) - i64::from(value < 0.0));
        let cell = std::array::from_fn(|axis| {
            i64::from(
                quad.iter()
                    .map(|vertex| vertex.position()[axis])
                    .min()
                    .unwrap(),
            ) - i64::from(normal[axis] > 0)
        });
        let material = mesh.materials()[face * 4];
        prop_assert!(
            mesh.materials()[face * 4..face * 4 + 4]
                .iter()
                .all(|&id| id == material)
        );
        prop_assert!(actual.insert((cell, normal, material.0)), "重复格面");
    }
    prop_assert_eq!(actual, expected);
    prop_assert_eq!(
        mesh.geometry().indices().len(),
        mesh.geometry().vertices().len() / 4 * 6
    );
    prop_assert_eq!(mesh.materials().len(), mesh.geometry().vertices().len());
    Ok(())
}

proptest! {
    // 任意稀疏占据的输出恰为归属本块的有向格盒边界。
    #[test]
    fn sparse_occupancy_matches_the_root_owned_oriented_cell_boundary(
        base in prop::array::uniform3(prop::sample::select(vec![-1_i64, 14, 29])),
        entries in prop::collection::vec((prop::array::uniform3(0_u8..5), 0_u16..3), 0..128),
    ) {
        check_sparse_occupancy_matches_the_root_owned_oriented_cell_boundary(base, entries)?;
    }
}
