use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU16,
};

use mesh::{NaturalMesh, SurfaceScratch, surface_nets};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::NaturalSample;

use super::super::fixtures::root;
use super::fixtures::{assert_valid, plane, sparse};

fn cells(mesh: &NaturalMesh) -> BTreeMap<[i128; 3], &mesh::NaturalVertex> {
    mesh.geometry()
        .vertices()
        .iter()
        .map(|vertex| {
            let cell = std::array::from_fn(|axis| {
                i128::from(mesh.geometry().key().origin().coords[axis])
                    + i128::from(vertex.cell()[axis])
            });
            (cell, vertex)
        })
        .collect()
}

fn triangle_cells(mesh: &NaturalMesh) -> BTreeSet<[[i128; 3]; 3]> {
    mesh.geometry()
        .indices()
        .chunks_exact(3)
        .map(|triangle| {
            let mut keys: [[i128; 3]; 3] = std::array::from_fn(|i| {
                let vertex = mesh.geometry().vertices()[usize::try_from(triangle[i]).unwrap()];
                std::array::from_fn(|axis| {
                    i128::from(mesh.geometry().key().origin().coords[axis])
                        + i128::from(vertex.cell()[axis])
                })
            });
            keys.sort_unstable();
            keys
        })
        .collect()
}

// 跨块斜面复算相同单元的小数与法线但不重复输出三角形。
#[test]
fn adjacent_slopes_recompute_matching_cell_fractions_and_normals_without_duplicate_triangles() {
    let mut scratch = SurfaceScratch::default();
    let right = root().checked_offset([1, 0, 0]).unwrap();
    let left_mesh = surface_nets(
        &plane(root(), root().origin(), [8, 16, 24], 1792, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    let right_mesh = surface_nets(
        &plane(right, root().origin(), [8, 16, 24], 1792, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    assert_valid(&left_mesh);
    assert_valid(&right_mesh);
    let left = cells(&left_mesh);
    let right = cells(&right_mesh);
    let mut shared = 0;
    for (cell, a) in left {
        if let Some(b) = right.get(&cell) {
            assert_eq!(
                a.fraction().map(f64::to_bits),
                b.fraction().map(f64::to_bits)
            );
            assert_eq!(
                a.normal().map(|value| value.map(f64::to_bits)),
                b.normal().map(|value| value.map(f64::to_bits))
            );
            shared += 1;
        }
    }
    assert!(shared > 0);
    assert!(triangle_cells(&left_mesh).is_disjoint(&triangle_cells(&right_mesh)));
}

// 世界两端的延拓顶点落在合法物理范围而非添加外部空气封口。
#[test]
fn world_edge_extension_stays_within_physical_bounds_without_air_caps() {
    let mut scratch = SurfaceScratch::default();
    for coord in [i64::MIN, i64::MAX] {
        let root = ChunkKey::containing(WorldPos::new(SpaceId(1), [coord; 3]));
        let mesh = surface_nets(
            &plane(root, root.origin(), [0, 32, 0], 1024, NonZeroU16::MIN),
            &mut scratch,
        )
        .unwrap();
        assert_valid(&mesh);
        assert_eq!(mesh.geometry().indices().len(), 32 * 32 * 6);
        for vertex in mesh.geometry().vertices() {
            assert!(
                vertex
                    .position()
                    .into_iter()
                    .all(|value| (0.0..=32.0).contains(&value))
            );
        }
        assert_eq!(mesh.sources().len(), 8);
    }
}

// 极远世界坐标的相同局部平面得到完全相同的几何。
#[test]
fn distant_world_coordinates_preserve_local_plane_geometry() {
    let far = ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX - 64, 0, i64::MIN + 64]));
    let mut scratch = SurfaceScratch::default();
    let near_mesh = surface_nets(
        &plane(root(), root().origin(), [8, 16, 24], 1536, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    let far_mesh = surface_nets(
        &plane(far, far.origin(), [8, 16, 24], 1536, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        near_mesh.geometry().vertices(),
        far_mesh.geometry().vertices()
    );
    assert_eq!(
        near_mesh.geometry().indices(),
        far_mesh.geometry().indices()
    );
    assert_eq!(near_mesh.geometry().bounds(), far_mesh.geometry().bounds());
    assert_eq!(far_mesh.geometry().key(), far);
}

fn check_legal_densities_and_world_endpoints_produce_finite_valid_indices_and_nondegenerate_triangles(
    densities: [u8; 64],
    boundary: u8,
) -> proptest::test_runner::TestCaseResult {
    let (root, start) = match boundary {
        1 => (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
            0,
        ),
        2 => (
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
            28,
        ),
        _ => (root(), 14),
    };
    let mesh = surface_nets(
        &sparse(root, start, &densities),
        &mut SurfaceScratch::default(),
    )
    .unwrap();
    assert_valid(&mesh);
    if boundary != 0 {
        for vertex in mesh.geometry().vertices() {
            prop_assert!(
                vertex
                    .position()
                    .into_iter()
                    .all(|value| (0.0..=32.0).contains(&value))
            );
        }
    }
    if densities
        .into_iter()
        .any(|density| density < NaturalSample::SURFACE)
    {
        prop_assert!(!mesh.geometry().indices().is_empty());
    }
    Ok(())
}

proptest! {
    // 任意合法密度及世界端点都产生有限合法索引与非退化三角形。
    #[test]
    fn legal_densities_and_world_endpoints_produce_finite_valid_indices_and_nondegenerate_triangles(
        densities in prop::array::uniform::<_, 64>(any::<u8>()),
        boundary in 0_u8..3,
    ) {
        check_legal_densities_and_world_endpoints_produce_finite_valid_indices_and_nondegenerate_triangles(densities, boundary)?;
    }
}
