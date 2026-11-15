//! 标准网格适配只消费公开自然形状，不依赖 GPU 或测试专用形状构造器。

use std::{num::NonZeroU16, sync::Arc};

use bevy_asset::RenderAssetUsages;
use bevy_math::Vec3;
use bevy_mesh::{Mesh, PrimitiveTopology};
use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::{ChunkNeighborhood, NaturalMesh, SurfaceScratch, surface_nets};
use render::{chunk_translation, prepare_natural_mesh};
use space::{ChunkKey, Frame, SpaceError, SpaceId, WorldPos};
use voxel::{ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

#[derive(Clone, Copy)]
enum Field {
    Air,
    Plane,
    Singular,
}
fn natural(root: ChunkKey, field: Field) -> NaturalMesh {
    let pack = PackSource::parse(
        r#"{"format_version":1,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let content: Arc<CompiledContent> = Arc::new(compile(&[pack]).unwrap());
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let neighborhood = ChunkNeighborhood::gather(root, |key| {
        let data = ChunkData::from_fn(|index| {
            let pos = key
                .origin()
                .checked_offset(index.coords().map(i64::from))
                .unwrap();
            let local = pos.checked_delta_from(root.origin()).unwrap();
            let density = match field {
                Field::Air => 255,
                Field::Plane => {
                    u8::try_from((128 + (2 * local[1] + 1 - 16) * 4).clamp(0, 255)).unwrap()
                }
                Field::Singular => {
                    if local.into_iter().all(|axis| (14..18).contains(&axis))
                        && local.into_iter().sum::<i64>() % 2 == 0
                    {
                        0
                    } else {
                        255
                    }
                }
            };
            VoxelSample {
                natural: NaturalSample::from_density(density, NonZeroU16::MIN),
                ..VoxelSample::AIR
            }
        });
        Lookup::Known(ChunkSnapshot::baseline(
            run,
            key,
            GenerationId::from_hash(blake3::hash(b"render-shape-fixture")),
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
        ))
    })
    .unwrap();
    surface_nets(&neighborhood, &mut SurfaceScratch::default()).unwrap()
}
fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}
fn positions(mesh: &Mesh) -> &[[f32; 3]] {
    mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()
}
fn normals(mesh: &Mesh) -> &[[f32; 3]] {
    mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        .unwrap()
        .as_float3()
        .unwrap()
}

#[test]
fn 平面以米输出并保留绕序梯度与源材料映射() {
    let natural = natural(root(), Field::Plane);
    let asset = prepare_natural_mesh(natural.geometry()).unwrap();
    assert_eq!(asset.key(), root());
    assert_eq!(
        asset.mesh().primitive_topology(),
        PrimitiveTopology::TriangleList
    );
    assert_eq!(asset.mesh().asset_usage, RenderAssetUsages::RENDER_WORLD);
    assert_eq!(positions(asset.mesh()).len(), asset.source_vertices().len());
    assert_eq!(normals(asset.mesh()).len(), asset.source_vertices().len());
    for (&position, &source) in positions(asset.mesh()).iter().zip(asset.source_vertices()) {
        assert_eq!(position[1].to_bits(), 4.0_f32.to_bits());
        let original = natural.geometry().vertices()[usize::try_from(source).unwrap()];
        let expected = bevy_math::DVec3::from_array(original.position()) * space::CELL_EDGE_METERS;
        assert_eq!(
            position.map(f32::to_bits),
            expected.as_vec3().to_array().map(f32::to_bits)
        );
    }
    for normal in normals(asset.mesh()) {
        assert_eq!(
            normal.map(f32::to_bits),
            [0.0_f32, 1.0, 0.0].map(f32::to_bits)
        );
    }
    let indices: Vec<_> = asset.mesh().indices().unwrap().iter().collect();
    assert_eq!(indices.len(), natural.geometry().indices().len());
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| Vec3::from_array(positions(asset.mesh())[index]));
        assert!((b - a).cross(c - a).y > 0.0);
    }
}

#[test]
fn 奇点拆点使用各自实际面法线且保留原顶点对应() {
    let natural = natural(root(), Field::Singular);
    let singular = natural
        .geometry()
        .vertices()
        .iter()
        .position(|vertex| vertex.cell() == [15; 3])
        .unwrap();
    assert_eq!(natural.geometry().vertices()[singular].normal(), None);
    let asset = prepare_natural_mesh(natural.geometry()).unwrap();
    assert!(
        asset
            .source_vertices()
            .iter()
            .filter(|&&source| usize::try_from(source).unwrap() == singular)
            .count()
            > 1
    );
    let indices: Vec<_> = asset.mesh().indices().unwrap().iter().collect();
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| Vec3::from_array(positions(asset.mesh())[index]).as_dvec3());
        let face = (b - a).cross(c - a).normalize().as_vec3();
        for &index in triangle {
            let source = usize::try_from(asset.source_vertices()[index]).unwrap();
            let normal = Vec3::from_array(normals(asset.mesh())[index]);
            assert!(normal.is_finite());
            assert!((normal.length() - 1.0).abs() < 0.000_001);
            if natural.geometry().vertices()[source].normal().is_none() {
                assert!(normal.dot(face) > 0.999_999);
            }
        }
    }
}

#[test]
fn 空自然结果保持为空资源而不是制造占位三角形() {
    let natural = natural(root(), Field::Air);
    let asset = prepare_natural_mesh(natural.geometry()).unwrap();
    assert_eq!(asset.key(), root());
    assert!(positions(asset.mesh()).is_empty());
    assert!(normals(asset.mesh()).is_empty());
    assert!(asset.source_vertices().is_empty());
    assert!(asset.mesh().indices().unwrap().is_empty());
    let (mesh, mapping) = asset.into_parts();
    assert_eq!(mesh.count_vertices(), 0);
    assert!(mapping.is_empty());
}

#[test]
fn 极远世界身份不进入网格顶点且换锚点只改变放置() {
    let reference = natural(root(), Field::Plane);
    let reference = prepare_natural_mesh(reference.geometry()).unwrap();
    for coordinate in [i64::MIN + 256, i64::MAX - 256] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [coordinate; 3]));
        let natural = natural(key, Field::Plane);
        let asset = prepare_natural_mesh(natural.geometry()).unwrap();
        assert_eq!(positions(asset.mesh()), positions(reference.mesh()));
        assert_eq!(normals(asset.mesh()), normals(reference.mesh()));
        let frame = Frame::from(key);
        assert_eq!(chunk_translation(frame, key).unwrap(), Vec3::ZERO);
        let shifted = Frame::from(key.checked_offset([2, -1, 3]).unwrap());
        assert_eq!(
            chunk_translation(shifted, key).unwrap(),
            Vec3::new(-32.0, 16.0, -48.0)
        );
    }
}

#[test]
fn 放置拒绝跨空间和超出参考系范围的世界身份() {
    let frame = Frame::from(root());
    let other_space = ChunkKey::new(SpaceId(2), [0; 3]).unwrap();
    assert_eq!(
        chunk_translation(frame, other_space),
        Err(SpaceError::SpaceMismatch)
    );
    let far = ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3]));
    assert_eq!(
        chunk_translation(frame, far),
        Err(SpaceError::LocalOutOfRange)
    );
}
