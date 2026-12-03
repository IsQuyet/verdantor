//! 标准网格适配只消费公开自然形状，不依赖 GPU 或测试专用形状构造器。

use std::{num::NonZeroU16, sync::Arc};

use bevy_asset::RenderAssetUsages;
use bevy_math::Vec3;
use bevy_mesh::{Mesh, PrimitiveTopology};
use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::{
    ChunkNeighborhood, NaturalMesh, RawNaturalMesh, RawNeighborhood, RawScratch, SurfaceScratch,
    raw_natural_cubes, surface_nets,
};
use render::{chunk_translation, prepare_display_mesh, prepare_natural_mesh};
use space::{ChunkKey, Frame, SpaceError, SpaceId, WorldPos};
use terrain_display::DisplayMesh;
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

#[derive(Clone, Copy)]
enum Field {
    Air,
    Plane,
    Singular,
    RawCells,
}
fn content() -> Arc<CompiledContent> {
    let pack = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}},{"operation":"define","id":"test:sand","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    Arc::new(compile(&[pack]).unwrap())
}
fn snapshot(
    root: ChunkKey,
    key: ChunkKey,
    field: Field,
    content: &Arc<CompiledContent>,
) -> ChunkSnapshot {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let data = ChunkData::from_fn(|index| {
        let pos = key
            .origin()
            .checked_offset(index.coords().map(i64::from))
            .unwrap();
        let local = pos.checked_delta_from(root.origin()).unwrap();
        let (density, material) = match field {
            Field::Air => (255, NonZeroU16::MIN),
            Field::Plane => (
                u8::try_from((128 + (2 * local[1] + 1 - 16) * 4).clamp(0, 255)).unwrap(),
                NonZeroU16::MIN,
            ),
            Field::Singular => (
                if local.into_iter().all(|axis| (14..18).contains(&axis))
                    && local.into_iter().sum::<i64>() % 2 == 0
                {
                    0
                } else {
                    255
                },
                NonZeroU16::MIN,
            ),
            Field::RawCells => match local {
                [2, 3, 4] => (127, NonZeroU16::MIN),
                [29, 28, 27] => (32, NonZeroU16::new(2).unwrap()),
                _ => (255, NonZeroU16::MIN),
            },
        };
        VoxelSample {
            natural: NaturalSample::from_density(density, material),
            ..VoxelSample::AIR
        }
    });
    ChunkSnapshot::baseline(
        run,
        key,
        GenerationId::from_hash(blake3::hash(b"render-shape-fixture")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}
fn natural(root: ChunkKey, field: Field) -> NaturalMesh {
    let content = content();
    let neighborhood = ChunkNeighborhood::gather(root, |key| {
        Lookup::Known(snapshot(root, key, field, &content))
    })
    .unwrap();
    surface_nets(&neighborhood, &mut SurfaceScratch::default()).unwrap()
}
fn raw(root: ChunkKey, field: Field) -> RawNaturalMesh {
    let content = content();
    let neighborhood = RawNeighborhood::gather(root, |key| {
        Lookup::Known(snapshot(root, key, field, &content))
    })
    .unwrap();
    raw_natural_cubes(&neighborhood, &mut RawScratch::default()).unwrap()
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

// 平面以米输出并保留绕序梯度与源材料映射。
#[test]
fn plane_upload_uses_meters_and_preserves_winding_normals_and_source_mapping() {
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

// 奇点拆点使用各自实际面法线且保留原顶点对应。
#[test]
fn singular_vertices_split_with_face_normals_and_preserve_source_mapping() {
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

// 空自然结果生成空资源，顶点、法线、索引和源顶点映射均为空。
#[test]
fn empty_natural_geometry_produces_empty_mesh_assets() {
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

// 极远世界身份不进入网格顶点且换锚点只改变放置。
#[test]
fn extreme_world_positions_keep_local_vertices_and_reanchor_by_translation() {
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

// 原始格盒按半米整数角点上传并保留六向法线索引与实际材料映射。
#[test]
fn raw_cube_upload_preserves_half_meter_corners_normals_indices_and_materials() {
    let raw = raw(root(), Field::RawCells);
    let display = DisplayMesh::RawCubes(raw.clone());
    assert!(display.surface().is_none());
    let asset = prepare_display_mesh(&display).unwrap();
    assert_eq!(asset.key(), root());
    assert_eq!(
        asset.mesh().primitive_topology(),
        PrimitiveTopology::TriangleList
    );
    assert_eq!(asset.mesh().asset_usage, RenderAssetUsages::RENDER_WORLD);
    assert_eq!(positions(asset.mesh()).len(), 48);
    assert_eq!(normals(asset.mesh()).len(), 48);
    assert_eq!(asset.source_vertices().len(), 48);
    let indices: Vec<_> = asset.mesh().indices().unwrap().iter().collect();
    assert_eq!(indices.len(), 72);
    assert_eq!(
        indices,
        raw.geometry()
            .indices()
            .iter()
            .map(|&index| usize::try_from(index).unwrap())
            .collect::<Vec<_>>()
    );
    for (output, &source) in asset.source_vertices().iter().enumerate() {
        assert_eq!(usize::try_from(source).unwrap(), output);
        let source = usize::try_from(source).unwrap();
        let original = raw.geometry().vertices()[source];
        let position = positions(asset.mesh())[output];
        let normal = normals(asset.mesh())[output];
        let expected = original.position().map(|axis| f32::from(axis) * 0.5);
        assert_eq!(position.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(
            normal.map(f32::to_bits),
            bevy_math::DVec3::from_array(original.normal())
                .as_vec3()
                .to_array()
                .map(f32::to_bits)
        );
        let (cell, material) = match original.position()[0] {
            2 | 3 => ([2_u8, 3, 4], NaturalId(1)),
            29 | 30 => ([29_u8, 28, 27], NaturalId(2)),
            _ => panic!("格盒角点必须属于两个实际占据格"),
        };
        assert!(
            original
                .position()
                .into_iter()
                .zip(cell)
                .all(|(coordinate, start)| coordinate == start || coordinate == start + 1)
        );
        assert_eq!(raw.materials()[source], material);
    }
    for expected in [
        [-1.0_f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
    ] {
        assert_eq!(
            normals(asset.mesh())
                .iter()
                .filter(|&&normal| normal.map(f32::to_bits) == expected.map(f32::to_bits))
                .count(),
            8
        );
    }
    for triangle in indices.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| Vec3::from_array(positions(asset.mesh())[index]));
        let normal = Vec3::from_array(normals(asset.mesh())[triangle[0]]);
        assert_eq!(
            (b - a).cross(c - a).dot(normal).to_bits(),
            0.25_f32.to_bits()
        );
        let material =
            raw.materials()[usize::try_from(asset.source_vertices()[triangle[0]]).unwrap()];
        for &index in triangle {
            assert_eq!(Vec3::from_array(normals(asset.mesh())[index]), normal);
            assert_eq!(
                raw.materials()[usize::try_from(asset.source_vertices()[index]).unwrap()],
                material
            );
        }
    }
}

// 显示载荷适配曲面时仍保留奇点拆点和原材料输入映射。
#[test]
fn surface_display_adapter_preserves_singular_splits_and_source_mapping() {
    let natural = natural(root(), Field::Singular);
    let direct = prepare_natural_mesh(natural.geometry()).unwrap();
    let asset = prepare_display_mesh(&DisplayMesh::Surface(natural)).unwrap();
    assert_eq!(positions(asset.mesh()), positions(direct.mesh()));
    assert_eq!(normals(asset.mesh()), normals(direct.mesh()));
    assert_eq!(asset.source_vertices(), direct.source_vertices());
    assert_eq!(
        asset.mesh().indices().unwrap().iter().collect::<Vec<_>>(),
        direct.mesh().indices().unwrap().iter().collect::<Vec<_>>()
    );
}

// 空原始格盒保留世界归属但不制造顶点索引或材料映射。
#[test]
fn empty_raw_cubes_preserve_chunk_identity_and_empty_payload() {
    let raw = raw(root(), Field::Air);
    let asset = prepare_display_mesh(&DisplayMesh::RawCubes(raw)).unwrap();
    assert_eq!(asset.key(), root());
    assert!(positions(asset.mesh()).is_empty());
    assert!(normals(asset.mesh()).is_empty());
    assert!(asset.mesh().indices().unwrap().is_empty());
    assert!(asset.source_vertices().is_empty());
}

// 极远原始格盒仍精确保留本地半米角点且换锚点不重建。
#[test]
fn extreme_raw_cubes_preserve_local_half_meter_corners_across_reanchoring() {
    let reference = raw(root(), Field::RawCells);
    let reference = prepare_display_mesh(&DisplayMesh::RawCubes(reference)).unwrap();
    for coordinate in [i64::MIN + 256, i64::MAX - 256] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [coordinate; 3]));
        let raw = raw(key, Field::RawCells);
        let asset = prepare_display_mesh(&DisplayMesh::RawCubes(raw)).unwrap();
        assert_eq!(asset.key(), key);
        assert_eq!(positions(asset.mesh()), positions(reference.mesh()));
        assert_eq!(normals(asset.mesh()), normals(reference.mesh()));
        assert_eq!(asset.source_vertices(), reference.source_vertices());
        assert_eq!(
            chunk_translation(Frame::from(key), key).unwrap(),
            Vec3::ZERO
        );
        let shifted = Frame::from(key.checked_offset([2, -1, 3]).unwrap());
        assert_eq!(
            chunk_translation(shifted, key).unwrap(),
            Vec3::new(-32.0, 16.0, -48.0)
        );
    }
}

// 放置拒绝跨空间和超出参考系范围的世界身份。
#[test]
fn placement_rejects_foreign_spaces_and_out_of_range_positions() {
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
