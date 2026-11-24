use std::collections::{BTreeSet, HashMap};

use mesh::{MeshError, RawNeighborhood, RawScratch, raw_natural_cubes};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};

use super::super::fixtures::{natural_content as content, root};
use super::fixtures::{cells, neighborhood, snapshot};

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
