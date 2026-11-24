use std::{num::NonZeroU16, sync::Arc};

use mesh::{NaturalMethod, SurfaceScratch, surface_nets};
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{NaturalId, NaturalSample};

use super::super::fixtures::{root, run};
use super::fixtures::{assert_valid, cross, plane, sparse, sub, uniform};

// 完整均匀邻域没有自然曲面也不生成边界墙。
#[test]
fn complete_uniform_neighborhoods_produce_no_natural_surfaces_or_boundary_walls() {
    let mut scratch = SurfaceScratch::default();
    for sample in [NaturalSample::AIR, NaturalSample::saturated(NaturalId(1))] {
        for root in [
            root(),
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
        ] {
            let mesh = surface_nets(&uniform(root, sample), &mut scratch).unwrap();
            assert_eq!(mesh.method(), NaturalMethod::SurfaceNets);
            assert!(mesh.geometry().vertices().is_empty());
            assert!(mesh.geometry().indices().is_empty());
            assert_eq!(mesh.geometry().bounds(), None);
            assert_eq!(mesh.geometry().key(), root);
        }
    }
}

// 三轴正反平面定位与绕序一致且不产生半格偏移。
#[test]
fn axis_aligned_planes_have_matching_positions_and_winding_without_half_cell_offsets() {
    let mut scratch = SurfaceScratch::default();
    for axis in 0..3 {
        for sign in [-1_i32, 1] {
            let mut weights = [0; 3];
            weights[axis] = i64::from(sign) * 32;
            let neighborhood = plane(
                root(),
                root().origin(),
                weights,
                i64::from(sign) * 1024,
                NonZeroU16::MIN,
            );
            let mesh = surface_nets(&neighborhood, &mut scratch).unwrap();
            assert_valid(&mesh);
            assert_eq!(mesh.geometry().indices().len(), 32 * 32 * 6);
            for vertex in mesh.geometry().vertices() {
                assert_eq!(vertex.position()[axis].to_bits(), 16.0_f64.to_bits());
                let normal = vertex.normal().unwrap();
                assert!((normal[axis] - f64::from(sign)).abs() < 1e-12);
            }
            for triangle in mesh.geometry().indices().chunks_exact(3) {
                let [a, b, c] = std::array::from_fn(|i| {
                    mesh.geometry().vertices()[usize::try_from(triangle[i]).unwrap()].position()
                });
                assert!(cross(sub(b, a), sub(c, a))[axis] * f64::from(sign) > 0.0);
            }
        }
    }
}

// 阈值等于外部采样时交点仍精确且面只归采样边最小端点。
#[test]
fn threshold_endpoints_are_exact_and_faces_belong_only_to_minimum_sample_edge_endpoints() {
    let mut scratch = SurfaceScratch::default();
    let exact = surface_nets(
        &plane(root(), root().origin(), [0, 32, 0], 1056, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    for vertex in exact.geometry().vertices() {
        assert_eq!(vertex.position()[1].to_bits(), 16.5_f64.to_bits());
    }
    let lower = root().checked_offset([0, -1, 0]).unwrap();
    let lower_mesh = surface_nets(
        &plane(lower, root().origin(), [0, 32, 0], 0, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    let upper_mesh = surface_nets(
        &plane(root(), root().origin(), [0, 32, 0], 0, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(lower_mesh.geometry().indices().len(), 32 * 32 * 6);
    assert!(upper_mesh.geometry().indices().is_empty());
    for vertex in lower_mesh.geometry().vertices() {
        assert_eq!(vertex.position()[1].to_bits(), 32.0_f64.to_bits());
    }
}

// 工作缓冲复用不改写旧网格，材料变化不改变形状的任何浮点位。
#[test]
fn scratch_reuse_preserves_old_meshes_and_material_changes_preserve_geometry_bits() {
    let mut scratch = SurfaceScratch::default();
    let first = surface_nets(
        &plane(root(), root().origin(), [0, 32, 0], 1024, NonZeroU16::MIN),
        &mut scratch,
    )
    .unwrap();
    let memory = scratch.memory_usage();
    let copied = first.clone();
    assert!(Arc::ptr_eq(first.geometry(), copied.geometry()));
    let empty = surface_nets(&uniform(root(), NaturalSample::AIR), &mut scratch).unwrap();
    assert!(empty.geometry().indices().is_empty());
    let second = surface_nets(
        &plane(
            root(),
            root().origin(),
            [0, 32, 0],
            1024,
            NonZeroU16::new(2).unwrap(),
        ),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(scratch.memory_usage(), memory);
    assert_eq!(first.geometry().vertices(), second.geometry().vertices());
    assert_eq!(first.geometry().indices(), second.geometry().indices());
    for (old, new) in first
        .geometry()
        .vertices()
        .iter()
        .zip(second.geometry().vertices())
    {
        assert_eq!(
            old.position().map(f64::to_bits),
            new.position().map(f64::to_bits)
        );
        assert_eq!(
            old.fraction().map(f64::to_bits),
            new.fraction().map(f64::to_bits)
        );
        assert_eq!(
            old.normal().map(|value| value.map(f64::to_bits)),
            new.normal().map(|value| value.map(f64::to_bits))
        );
    }
    assert_eq!(copied.geometry().indices().len(), 32 * 32 * 6);
    assert!(first.memory_usage().total_bytes() > 0);
    assert_eq!(first.sources().run_id(), run());
}

// 零梯度奇点明确保留无唯一法线而不是制造默认朝向。
#[test]
fn zero_gradient_singularities_keep_normals_undefined_instead_of_inventing_a_direction() {
    let densities = std::array::from_fn(|index| {
        if (index % 4 + index / 4 % 4 + index / 16) % 2 == 0 {
            0
        } else {
            255
        }
    });
    let mesh = surface_nets(
        &sparse(root(), 14, &densities),
        &mut SurfaceScratch::default(),
    )
    .unwrap();
    assert_valid(&mesh);
    let vertex = mesh
        .geometry()
        .vertices()
        .iter()
        .find(|vertex| vertex.cell() == [15; 3])
        .unwrap();
    assert_eq!(vertex.normal(), None);
}
