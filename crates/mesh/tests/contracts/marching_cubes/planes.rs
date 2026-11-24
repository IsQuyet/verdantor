use std::{num::NonZeroU16, sync::Arc};

use mesh::{MarchingScratch, NaturalMethod, SurfaceScratch, marching_cubes, surface_nets};
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{NaturalId, NaturalSample};

use super::super::fixtures::root;
use super::fixtures::{assert_valid, cross, plane, sub, triangle_positions, uniform};

// 均匀内外场在普通和混合世界端点都不生成封口墙。
#[test]
fn uniform_inside_and_outside_fields_do_not_cap_regular_or_mixed_world_endpoints() {
    let mut scratch = MarchingScratch::default();
    for coords in [
        [0; 3],
        [i64::MIN; 3],
        [i64::MAX; 3],
        [i64::MIN, 0, i64::MAX],
    ] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        for sample in [NaturalSample::AIR, NaturalSample::saturated(NaturalId(1))] {
            let input = uniform(key, sample);
            let mesh = marching_cubes(&input, &mut scratch).unwrap();
            assert_valid(&mesh, &input);
            assert!(mesh.geometry().vertices().is_empty());
            assert!(mesh.geometry().indices().is_empty());
            assert_eq!(mesh.geometry().bounds(), None);
        }
    }
}

// 三轴正反解析平面与_surface_nets_定位及朝外绕序一致。
#[test]
fn axis_aligned_planes_match_surface_nets_positions_and_outward_winding() {
    let mut mc_scratch = MarchingScratch::default();
    let mut sn_scratch = SurfaceScratch::default();
    for axis in 0..3 {
        for sign in [-1_i32, 1] {
            let mut weights = [0; 3];
            weights[axis] = i64::from(sign) * 32;
            let input = plane(
                root(),
                root().origin(),
                weights,
                i64::from(sign) * 1024,
                NonZeroU16::MIN,
            );
            let mc = marching_cubes(&input, &mut mc_scratch).unwrap();
            let sn = surface_nets(&input, &mut sn_scratch).unwrap();
            assert_valid(&mc, &input);
            assert_eq!(sn.method(), NaturalMethod::SurfaceNets);
            for mesh in [&mc, &sn] {
                assert_eq!(mesh.geometry().indices().len(), 32 * 32 * 6);
                for vertex in mesh.geometry().vertices() {
                    assert_eq!(vertex.position()[axis].to_bits(), 16.0_f64.to_bits());
                    let normal = vertex.normal().unwrap();
                    for (component, actual) in normal.into_iter().enumerate() {
                        let expected = if component == axis {
                            f64::from(sign)
                        } else {
                            0.0
                        };
                        assert!((actual - expected).abs() < 1e-12);
                    }
                }
                for triangle in mesh.geometry().indices().chunks_exact(3) {
                    let [a, b, c] = triangle_positions(mesh, triangle);
                    assert!(cross(sub(b, a), sub(c, a))[axis] * f64::from(sign) > 0.0);
                }
            }
        }
    }
}

// 密度恰为128属于外部且端点交点保留格心半格偏移。
#[test]
fn density_128_is_outside_and_endpoint_intersections_keep_the_half_cell_offset() {
    let mut scratch = MarchingScratch::default();
    for axis in 0..3 {
        for sign in [-1_i32, 1] {
            let mut weights = [0; 3];
            weights[axis] = i64::from(sign) * 32;
            let input = plane(
                root(),
                root().origin(),
                weights,
                i64::from(sign) * 1056,
                NonZeroU16::MIN,
            );
            let endpoint = input
                .natural([16; 3], &mut input.new_sources())
                .unwrap()
                .sample;
            assert_eq!(endpoint.density(), 128);
            assert_eq!(endpoint.material(), NaturalId(0));
            assert!(!endpoint.is_inside());
            let mut inside = [16; 3];
            inside[axis] -= sign;
            assert!(
                input
                    .natural(inside, &mut input.new_sources())
                    .unwrap()
                    .sample
                    .is_inside()
            );
            let mesh = marching_cubes(&input, &mut scratch).unwrap();
            assert_valid(&mesh, &input);
            assert_eq!(mesh.geometry().indices().len(), 32 * 32 * 6);
            for vertex in mesh.geometry().vertices() {
                assert_eq!(vertex.position()[axis].to_bits(), 16.5_f64.to_bits());
                assert_eq!(vertex.cell()[axis], if sign > 0 { 15 } else { 16 });
                assert!((vertex.normal().unwrap()[axis] - f64::from(sign)).abs() < 1e-12);
            }
        }
    }
}

// 内部斜面在未饱和线性区与_surface_nets_保持同一解析平面和法线。
#[test]
fn interior_slopes_match_surface_nets_planes_and_normals_in_unsaturated_linear_regions() {
    let input = plane(root(), root().origin(), [2, 3, 5], 448, NonZeroU16::MIN);
    let mc = marching_cubes(&input, &mut MarchingScratch::default()).unwrap();
    let sn = surface_nets(&input, &mut SurfaceScratch::default()).unwrap();
    assert_valid(&mc, &input);
    let expected = [2.0, 3.0, 5.0].map(|weight| weight / 38.0_f64.sqrt());
    for mesh in [&mc, &sn] {
        assert!(!mesh.geometry().indices().is_empty());
        for vertex in mesh.geometry().vertices() {
            let position = vertex.position();
            let residual = 2.0 * position[0] + 3.0 * position[1] + 5.0 * position[2] - 224.0;
            assert!(
                residual.abs() < 1e-11,
                "position={position:?}, residual={residual}"
            );
            for (actual, expected) in vertex.normal().unwrap().into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}

// 材料变化不改变形状的任何浮点位，工作缓冲复用不改写旧结果。
#[test]
fn material_changes_preserve_geometry_bits_and_scratch_reuse_preserves_old_meshes() {
    let first_input = plane(root(), root().origin(), [2, 3, 5], 448, NonZeroU16::MIN);
    let mut scratch = MarchingScratch::default();
    let first = marching_cubes(&first_input, &mut scratch).unwrap();
    assert_valid(&first, &first_input);
    let vertices = first.geometry().vertices().to_vec();
    let indices = first.geometry().indices().to_vec();
    let bounds = first.geometry().bounds();
    let cloned = first.clone();
    assert!(Arc::ptr_eq(first.geometry(), cloned.geometry()));
    let empty_input = uniform(root(), NaturalSample::AIR);
    let empty = marching_cubes(&empty_input, &mut scratch).unwrap();
    assert_valid(&empty, &empty_input);
    assert!(empty.geometry().indices().is_empty());
    let second_input = plane(
        root(),
        root().origin(),
        [2, 3, 5],
        448,
        NonZeroU16::new(2).unwrap(),
    );
    let second = marching_cubes(&second_input, &mut scratch).unwrap();
    assert_valid(&second, &second_input);
    assert_eq!(first.geometry().vertices(), second.geometry().vertices());
    assert_eq!(first.geometry().indices(), second.geometry().indices());
    assert_eq!(first.geometry().bounds(), second.geometry().bounds());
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
    assert_eq!(first.geometry().vertices(), vertices.as_slice());
    assert_eq!(cloned.geometry().indices(), indices.as_slice());
    assert_eq!(first.geometry().bounds(), bounds);
    assert!(first.memory_usage().total_bytes() > 0);
}
