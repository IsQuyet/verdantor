//! 解析平面、跨块连接、世界边界及任意合法密度的 Surface Nets 公共接口验证。

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU16,
    sync::Arc,
};

use content::ContentChunk;
use mesh::{ChunkNeighborhood, NaturalMesh, NaturalMethod, SurfaceScratch, surface_nets};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::fixtures::{natural_content as content, root, run};

fn uniform(root: ChunkKey, natural: NaturalSample) -> ChunkNeighborhood {
    let content = content();
    ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"uniform")),
            ContentChunk::new(
                Arc::clone(&content),
                ChunkData::uniform(VoxelSample {
                    natural,
                    ..VoxelSample::AIR
                }),
            )
            .unwrap(),
        ))
    })
    .unwrap()
}

fn plane(
    root: ChunkKey,
    anchor: WorldPos,
    weights: [i64; 3],
    offset: i64,
    material: NonZeroU16,
) -> ChunkNeighborhood {
    let content = content();
    let mut hash = blake3::Hasher::new();
    hash.update(b"mesh-test-plane\0");
    for coord in anchor.coords {
        hash.update(&coord.to_le_bytes());
    }
    for weight in weights {
        hash.update(&weight.to_le_bytes());
    }
    hash.update(&offset.to_le_bytes());
    hash.update(&material.get().to_le_bytes());
    let generation = GenerationId::from_hash(hash.finalize());
    let raw = |pos: WorldPos| {
        let delta = pos.checked_delta_from(anchor).unwrap();
        128 + (0..3)
            .map(|axis| weights[axis] * (2 * delta[axis] + 1))
            .sum::<i64>()
            - offset
    };
    ChunkNeighborhood::gather(root, |key| {
        let extrema: Vec<_> = (0..8)
            .map(|corner| {
                let index =
                    std::array::from_fn(|axis| if corner & (1 << axis) == 0 { 0 } else { 31 });
                raw(key.origin().checked_offset(index).unwrap())
            })
            .collect();
        let data = if extrema.iter().all(|&value| value >= 255) {
            ChunkData::uniform(VoxelSample::AIR)
        } else if extrema.iter().all(|&value| value <= 0) {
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
                let density = u8::try_from(raw(pos).clamp(0, 255)).unwrap();
                VoxelSample {
                    natural: NaturalSample::from_density(density, material),
                    ..VoxelSample::AIR
                }
            })
        };
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            generation,
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
        ))
    })
    .unwrap()
}

fn sparse(root: ChunkKey, start: u8, densities: &[u8; 64]) -> ChunkNeighborhood {
    let content = content();
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    for z in 0_u8..4 {
        for y in 0_u8..4 {
            for x in 0_u8..4 {
                let index = ChunkIndex::from_coords([start + x, start + y, start + z]).unwrap();
                let density = densities[usize::from(x) + 4 * (usize::from(y) + 4 * usize::from(z))];
                editor.set_natural(index, NaturalSample::from_density(density, NonZeroU16::MIN));
            }
        }
    }
    let data = editor.finish();
    ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run(),
            key,
            GenerationId::from_hash(blake3::hash(b"sparse")),
            ContentChunk::new(
                Arc::clone(&content),
                if key == root {
                    data.clone()
                } else {
                    ChunkData::uniform(VoxelSample::AIR)
                },
            )
            .unwrap(),
        ))
    })
    .unwrap()
}

fn assert_valid(mesh: &NaturalMesh) {
    let geometry = mesh.geometry();
    assert_eq!(geometry.indices().len() % 3, 0);
    for vertex in geometry.vertices() {
        assert!(vertex.position().into_iter().all(f64::is_finite));
        assert!(
            vertex
                .fraction()
                .into_iter()
                .all(|value| (0.0..=1.0).contains(&value))
        );
        if let Some(normal) = vertex.normal() {
            assert!(normal.into_iter().all(f64::is_finite));
            assert!(
                (normal.into_iter().map(|value| value * value).sum::<f64>() - 1.0).abs() < 1e-12
            );
        }
    }
    for triangle in geometry.indices().chunks_exact(3) {
        let [a, b, c] = std::array::from_fn(|i| {
            geometry.vertices()[usize::try_from(triangle[i]).unwrap()].position()
        });
        let area = cross(sub(b, a), sub(c, a));
        assert!(area.into_iter().map(|value| value * value).sum::<f64>() > 0.0);
    }
    if let Some(bounds) = geometry.bounds() {
        for vertex in geometry.vertices() {
            for axis in 0..3 {
                assert!(
                    (bounds.min()[axis]..=bounds.max()[axis]).contains(&vertex.position()[axis])
                );
            }
        }
    } else {
        assert!(geometry.indices().is_empty());
    }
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
