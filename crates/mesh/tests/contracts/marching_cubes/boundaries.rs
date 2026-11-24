use std::num::NonZeroU16;

use mesh::{MarchingScratch, marching_cubes};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::NaturalSample;

use super::super::fixtures::root;
use super::fixtures::{
    assert_valid, coverage, cross, plane, seam_vertices, sparse, sub, triangle_positions, triangles,
};

// 内部单元按最小采样索引归属而不按物理块面裁剪或重复发布。
#[test]
fn interior_cells_belong_to_minimum_sample_indices_without_physical_chunk_clipping_or_duplicates() {
    let mut scratch = MarchingScratch::default();
    for axis in 0..3 {
        let mut neighbor_offset = [0; 3];
        neighbor_offset[axis] = 1;
        let next = root().checked_offset(neighbor_offset).unwrap();
        let mut weights = [0; 3];
        weights[axis] = 32;
        // 32.5 才是相邻 MC 单元域的共享面，32.25 仍归原 Chunk。
        for (offset, position, owner_is_next) in [
            (2064, 32.25, false),
            (2080, 32.5, false),
            (2096, 32.75, true),
        ] {
            let left_input = plane(root(), root().origin(), weights, offset, NonZeroU16::MIN);
            let right_input = plane(next, root().origin(), weights, offset, NonZeroU16::MIN);
            let left = marching_cubes(&left_input, &mut scratch).unwrap();
            let right = marching_cubes(&right_input, &mut scratch).unwrap();
            assert_valid(&left, &left_input);
            assert_valid(&right, &right_input);
            let (owner, other) = if owner_is_next {
                (&right, &left)
            } else {
                (&left, &right)
            };
            assert!(other.geometry().indices().is_empty());
            assert_eq!(owner.geometry().indices().len(), 32 * 32 * 6);
            let local_position: f64 = position - if owner_is_next { 32.0 } else { 0.0 };
            for vertex in owner.geometry().vertices() {
                assert_eq!(vertex.position()[axis].to_bits(), local_position.to_bits());
                assert_eq!(vertex.cell()[axis], if owner_is_next { 0 } else { 31 });
            }
        }
    }
}

// 三轴邻接共享面交点与法线逐位一致且三角形不重复。
#[test]
fn shared_face_intersections_and_normals_match_bits_without_duplicate_triangles() {
    let mut scratch = MarchingScratch::default();
    let left_input = plane(root(), root().origin(), [2, 3, 5], 448, NonZeroU16::MIN);
    let left = marching_cubes(&left_input, &mut scratch).unwrap();
    assert_valid(&left, &left_input);
    let left_triangles = triangles(&left, [0.0; 3]);
    assert_eq!(left_triangles.len(), left.geometry().indices().len() / 3);
    for axis in 0..3 {
        let mut offset = [0; 3];
        offset[axis] = 1;
        let key = root().checked_offset(offset).unwrap();
        let input = plane(key, root().origin(), [2, 3, 5], 448, NonZeroU16::MIN);
        let right = marching_cubes(&input, &mut scratch).unwrap();
        assert_valid(&right, &input);
        let mut shift = [0.0; 3];
        shift[axis] = 32.0;
        let a = seam_vertices(&left, axis, 32.5, [0.0; 3]);
        let b = seam_vertices(&right, axis, 0.5, shift);
        assert!(a.len() > 2, "axis={axis} 未覆盖实际跨块交线");
        assert_eq!(a, b, "axis={axis} 的共享面交点或法线不一致");
        let right_triangles = triangles(&right, shift);
        assert_eq!(right_triangles.len(), right.geometry().indices().len() / 3);
        assert!(left_triangles.is_disjoint(&right_triangles));
    }
}

// 世界两端和混合轴只裁可寻址端点并保持平面覆盖而不添加墙。
#[test]
fn world_and_mixed_axis_endpoints_clip_only_addressable_limits_without_adding_walls() {
    let mut scratch = MarchingScratch::default();
    for (coords, source_count) in [
        ([i64::MIN; 3], 8),
        ([i64::MAX; 3], 8),
        ([i64::MIN, 0, i64::MAX], 12),
    ] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let (min, max) = coverage(key);
        for axis in 0..3 {
            for sign in [-1_i32, 1] {
                let mut weights = [0; 3];
                weights[axis] = i64::from(sign) * 32;
                let input = plane(
                    key,
                    key.origin(),
                    weights,
                    i64::from(sign) * 1024,
                    NonZeroU16::MIN,
                );
                let mesh = marching_cubes(&input, &mut scratch).unwrap();
                assert_valid(&mesh, &input);
                assert_eq!(mesh.sources().len(), source_count);
                let bounds = mesh.geometry().bounds().unwrap();
                for component in 0..3 {
                    let expected_min = if component == axis {
                        16.0
                    } else {
                        min[component]
                    };
                    let expected_max = if component == axis {
                        16.0
                    } else {
                        max[component]
                    };
                    assert_eq!(bounds.min()[component].to_bits(), expected_min.to_bits());
                    assert_eq!(bounds.max()[component].to_bits(), expected_max.to_bits());
                }
                let mut area = 0.0;
                for triangle in mesh.geometry().indices().chunks_exact(3) {
                    let [a, b, c] = triangle_positions(&mesh, triangle);
                    let oriented_area = cross(sub(b, a), sub(c, a))[axis] * f64::from(sign);
                    assert!(oriented_area > 0.0);
                    area += oriented_area * 0.5;
                }
                let expected_area = (0..3)
                    .filter(|&component| component != axis)
                    .map(|component| max[component] - min[component])
                    .product::<f64>();
                assert!((area - expected_area).abs() < 1e-9);
                for vertex in mesh.geometry().vertices() {
                    assert_eq!(vertex.position()[axis].to_bits(), 16.0_f64.to_bits());
                    assert!((vertex.normal().unwrap()[axis] - f64::from(sign)).abs() < 1e-12);
                }
            }
        }
    }
}

// 世界外侧半格恒定延拓不生成无限平面方程的伪表面。
#[test]
fn constant_extension_of_world_edge_half_cells_does_not_create_infinite_plane_artifacts() {
    let mut scratch = MarchingScratch::default();
    for (coord, offset) in [(i64::MIN, 16), (i64::MAX, 2032)] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [coord; 3]));
        for axis in 0..3 {
            for sign in [-1_i32, 1] {
                let mut weights = [0; 3];
                weights[axis] = i64::from(sign) * 32;
                // 未延拓的零点位于 0.25 或 31.75，合法格心一侧没有跨阈值采样。
                let input = plane(
                    key,
                    key.origin(),
                    weights,
                    i64::from(sign) * offset,
                    NonZeroU16::MIN,
                );
                let mesh = marching_cubes(&input, &mut scratch).unwrap();
                assert_valid(&mesh, &input);
                assert!(mesh.geometry().vertices().is_empty());
                assert!(mesh.geometry().indices().is_empty());
                assert_eq!(mesh.geometry().bounds(), None);
            }
        }
    }
}

// 极远内部坐标与原点相同局部场得到完全相同的几何。
#[test]
fn distant_interior_coordinates_preserve_local_field_geometry() {
    let far = ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX - 64, 0, i64::MIN + 64]));
    let near_input = plane(root(), root().origin(), [2, 3, 5], 448, NonZeroU16::MIN);
    let far_input = plane(far, far.origin(), [2, 3, 5], 448, NonZeroU16::MIN);
    let mut scratch = MarchingScratch::default();
    let near = marching_cubes(&near_input, &mut scratch).unwrap();
    let distant = marching_cubes(&far_input, &mut scratch).unwrap();
    assert_valid(&near, &near_input);
    assert_valid(&distant, &far_input);
    assert_eq!(near.geometry().vertices(), distant.geometry().vertices());
    assert_eq!(near.geometry().indices(), distant.geometry().indices());
    assert_eq!(near.geometry().bounds(), distant.geometry().bounds());
    assert_eq!(distant.geometry().key(), far);
}

fn check_sparse_legal_densities_produce_finite_valid_nondegenerate_meshes_at_interior_and_world_endpoints(
    densities: [u8; 64],
    boundary: u8,
) -> proptest::test_runner::TestCaseResult {
    let (key, start) = match boundary {
        1 => (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
            [0; 3],
        ),
        2 => (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
            [28; 3],
        ),
        3 => (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN, 0, i64::MAX])),
            [0, 14, 28],
        ),
        _ => (root(), [14; 3]),
    };
    let input = sparse(key, start, &densities);
    let mesh = marching_cubes(&input, &mut MarchingScratch::default()).unwrap();
    assert_valid(&mesh, &input);
    if densities
        .into_iter()
        .any(|density| density < NaturalSample::SURFACE)
    {
        prop_assert!(!mesh.geometry().indices().is_empty());
    } else {
        prop_assert!(mesh.geometry().vertices().is_empty());
        prop_assert!(mesh.geometry().indices().is_empty());
    }
    Ok(())
}

proptest! {
    // 稀疏任意合法密度在内部及世界端点产生有限合法且非退化的网格。
    #[test]
    fn sparse_legal_densities_produce_finite_valid_nondegenerate_meshes_at_interior_and_world_endpoints(
        densities in prop::array::uniform::<_, 64>(any::<u8>()),
        boundary in 0_u8..4,
    ) {
        check_sparse_legal_densities_produce_finite_valid_nondegenerate_meshes_at_interior_and_world_endpoints(densities, boundary)?;
    }
}
