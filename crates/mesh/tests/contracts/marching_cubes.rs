//! Marching Cubes 的格心采样、规范单元归属、共享面和世界端点公共接口验证。

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU16,
    sync::Arc,
};

use content::ContentChunk;
use mesh::{
    ChunkNeighborhood, MarchingScratch, NaturalMesh, NaturalMethod, SurfaceScratch, marching_cubes,
    surface_nets,
};

use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::fixtures::{natural_content as content, root, run};

fn neighborhood(
    root: ChunkKey,
    generation: GenerationId,
    mut data: impl FnMut(ChunkKey) -> ChunkData,
) -> ChunkNeighborhood {
    let content = content();
    ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            generation,
            ContentChunk::new(Arc::clone(&content), data(key)).unwrap(),
        ))
    })
    .unwrap()
}

fn uniform(root: ChunkKey, sample: NaturalSample) -> ChunkNeighborhood {
    let mut hash = blake3::Hasher::new();
    hash.update(b"mc-test-uniform\0");
    hash.update(&sample.material().0.to_le_bytes());
    hash.update(&[sample.density()]);
    neighborhood(root, GenerationId::from_hash(hash.finalize()), |_| {
        ChunkData::uniform(VoxelSample {
            natural: sample,
            ..VoxelSample::AIR
        })
    })
}

fn plane(
    root: ChunkKey,
    anchor: WorldPos,
    weights: [i64; 3],
    offset: i64,
    material: NonZeroU16,
) -> ChunkNeighborhood {
    let mut hash = blake3::Hasher::new();
    hash.update(b"mc-test-plane\0");
    for value in anchor.coords.into_iter().chain(weights).chain([offset]) {
        hash.update(&value.to_le_bytes());
    }
    hash.update(&material.get().to_le_bytes());
    let raw = |pos: WorldPos| {
        let delta = pos.checked_delta_from(anchor).unwrap();
        128 + (0..3)
            .map(|axis| weights[axis] * (2 * delta[axis] + 1))
            .sum::<i64>()
            - offset
    };
    neighborhood(root, GenerationId::from_hash(hash.finalize()), |key| {
        let extrema: [i64; 8] = std::array::from_fn(|corner| {
            let index = std::array::from_fn(|axis| if corner & (1 << axis) == 0 { 0 } else { 31 });
            raw(key.origin().checked_offset(index).unwrap())
        });
        if extrema.into_iter().all(|value| value >= 255) {
            ChunkData::uniform(VoxelSample::AIR)
        } else if extrema.into_iter().all(|value| value <= 0) {
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::saturated(NaturalId(material.get())),
                ..VoxelSample::AIR
            })
        } else {
            ChunkData::from_fn(|index| {
                let pos = key
                    .origin()
                    .checked_offset(index.coords().map(i64::from))
                    .unwrap();
                VoxelSample {
                    natural: NaturalSample::from_density(
                        u8::try_from(raw(pos).clamp(0, 255)).unwrap(),
                        material,
                    ),
                    ..VoxelSample::AIR
                }
            })
        }
    })
}

fn sparse(root: ChunkKey, start: [u8; 3], densities: &[u8; 64]) -> ChunkNeighborhood {
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    for z in 0_u8..4 {
        for y in 0_u8..4 {
            for x in 0_u8..4 {
                let index =
                    ChunkIndex::from_coords([start[0] + x, start[1] + y, start[2] + z]).unwrap();
                let density = densities[usize::from(x) + 4 * (usize::from(y) + 4 * usize::from(z))];
                editor.set_natural(index, NaturalSample::from_density(density, NonZeroU16::MIN));
            }
        }
    }
    let data = editor.finish();
    let mut hash = blake3::Hasher::new();
    hash.update(b"mc-test-sparse\0");
    for coord in root.origin().coords {
        hash.update(&coord.to_le_bytes());
    }
    hash.update(&start);
    hash.update(densities);
    neighborhood(root, GenerationId::from_hash(hash.finalize()), |key| {
        if key == root {
            data.clone()
        } else {
            ChunkData::uniform(VoxelSample::AIR)
        }
    })
}

fn coverage(key: ChunkKey) -> ([f64; 3], [f64; 3]) {
    let min = key
        .origin()
        .coords
        .map(|coord| if coord == i64::MIN { 0.0 } else { 0.5 });
    let max = key
        .origin()
        .coords
        .map(|coord| if coord == i64::MAX - 31 { 32.0 } else { 32.5 });
    (min, max)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn triangle_positions(mesh: &NaturalMesh, triangle: &[u32]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| {
        mesh.geometry().vertices()[usize::try_from(triangle[i]).unwrap()].position()
    })
}

fn assert_valid(mesh: &NaturalMesh, input: &ChunkNeighborhood) {
    let geometry = mesh.geometry();
    assert_eq!(mesh.method(), NaturalMethod::MarchingCubes);
    assert_eq!(geometry.key(), input.key());
    assert_eq!(geometry.indices().len() % 3, 0);
    let source_count = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .filter(|&offset| input.key().checked_offset(offset).is_ok())
        .count();
    assert_eq!(mesh.sources().len(), source_count);
    assert_eq!(mesh.sources().run_id(), run());
    assert!(Arc::ptr_eq(mesh.sources().content(), input.content(),));
    let (min, max) = coverage(input.key());
    for vertex in geometry.vertices() {
        let position = vertex.position();
        assert!(position.into_iter().all(f64::is_finite));
        assert!(
            vertex
                .fraction()
                .into_iter()
                .all(|v| (0.0..=1.0).contains(&v))
        );
        for axis in 0..3 {
            assert!(
                (min[axis]..=max[axis]).contains(&position[axis]),
                "key={:?}, vertex={vertex:?}, position={position:?}",
                input.key(),
            );
            let first_cell = if min[axis] == 0.0 { -1 } else { 0 };
            assert!((first_cell..=31).contains(&vertex.cell()[axis]));
        }
        if let Some(normal) = vertex.normal() {
            assert!(normal.into_iter().all(f64::is_finite));
            let length_squared = normal.into_iter().map(|v| v * v).sum::<f64>();
            assert!((length_squared - 1.0).abs() < 1e-12);
        }
    }
    for &index in geometry.indices() {
        assert!(usize::try_from(index).unwrap() < geometry.vertices().len());
    }
    for triangle in geometry.indices().chunks_exact(3) {
        let [a, b, c] = triangle_positions(mesh, triangle);
        let area = cross(sub(b, a), sub(c, a));
        assert!(area.into_iter().map(|v| v * v).sum::<f64>() > 0.0);
    }
    if let Some(bounds) = geometry.bounds() {
        assert!(!geometry.indices().is_empty());
        for vertex in geometry.vertices() {
            for axis in 0..3 {
                assert!(
                    (bounds.min()[axis]..=bounds.max()[axis]).contains(&vertex.position()[axis])
                );
            }
        }
    } else {
        assert!(geometry.vertices().is_empty());
        assert!(geometry.indices().is_empty());
    }
}

type PositionBits = [u64; 3];

type NormalBits = Option<[u64; 3]>;

fn seam_vertices(
    mesh: &NaturalMesh,
    axis: usize,
    face: f64,
    shift: [f64; 3],
) -> BTreeMap<PositionBits, NormalBits> {
    let mut vertices = BTreeMap::new();
    for vertex in mesh.geometry().vertices() {
        if vertex.position()[axis].to_bits() != face.to_bits() {
            continue;
        }
        let position: [f64; 3] = std::array::from_fn(|i| vertex.position()[i] + shift[i]);
        let normal = vertex.normal().map(|v| v.map(f64::to_bits));
        if let Some(previous) = vertices.insert(position.map(f64::to_bits), normal) {
            assert_eq!(previous, normal, "同一共享面交点的法线不一致：{position:?}");
        }
    }
    vertices
}

fn triangles(mesh: &NaturalMesh, shift: [f64; 3]) -> BTreeSet<[PositionBits; 3]> {
    mesh.geometry()
        .indices()
        .chunks_exact(3)
        .map(|triangle| {
            let mut points = triangle_positions(mesh, triangle).map(|position| {
                std::array::from_fn(|axis| (position[axis] + shift[axis]).to_bits())
            });
            points.sort_unstable();
            points
        })
        .collect()
}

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
