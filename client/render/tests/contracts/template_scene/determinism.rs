use std::{collections::BTreeMap, fmt::Write as _, sync::Arc};

use bevy_asset::{Handle, RenderAssetUsages};
use bevy_image::Image;
use bevy_mesh::{Indices, Mesh, VertexAttributeValues};
use bevy_reflect::{PartialReflect, ReflectRef};
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{AsBindGroupShaderType, encase},
    storage::{ShaderBuffer, ShaderBufferData},
};
use content::{QuarterTurn, ShapeBox};
use mesh::NaturalMethod;
use render::{ShadingMode, TerrainMaterial};
use replica::ConfirmedView;
use space::{ChunkKey, Frame};
use terrain_display::{DisplayRecord, NaturalView};
use voxel::LiquidId;
use world_state::ColumnVersion;

use super::{
    fixtures::{CELL, Fixture, METHODS, SceneFixture, budget, key, record, state},
    geometry::{overlap_area, triangles},
};

type ByteSections = BTreeMap<String, Vec<u8>>;

// 在 RenderAssetUsages::RENDER_WORLD 的提取前读取正式资产，不能为验收留下常驻 CPU 副本。
fn canonical_words(bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .chunks_exact(4)
        .flat_map(|word| u32::from_ne_bytes(word.try_into().unwrap()).to_le_bytes())
        .collect()
}

fn canonical_indices(indices: &Indices) -> (&'static str, Vec<u8>) {
    match indices {
        Indices::U16(indices) => (
            "Uint16",
            indices
                .iter()
                .flat_map(|index| index.to_le_bytes())
                .collect(),
        ),
        Indices::U32(indices) => (
            "Uint32",
            indices
                .iter()
                .flat_map(|index| index.to_le_bytes())
                .collect(),
        ),
    }
}

fn reflected_field<'a>(value: &'a dyn PartialReflect, name: &str) -> &'a dyn PartialReflect {
    let ReflectRef::Struct(fields) = value.reflect_ref() else {
        panic!("材质的公开 Reflect 表面必须仍是结构体");
    };
    fields
        .field(name)
        .unwrap_or_else(|| panic!("材质缺少实际绑定字段 {name}"))
}

fn mesh_sections(mesh: &Mesh) -> ByteSections {
    assert_eq!(mesh.asset_usage, RenderAssetUsages::RENDER_WORLD);
    assert!(mesh.count_vertices() > 0);
    let mut sections = ByteSections::new();
    let mut layout = format!(
        "{:?}\nvertices={}\n",
        mesh.primitive_topology(),
        mesh.count_vertices()
    );
    let mut offset = 0;
    let mut formats = Vec::new();
    for (attribute, values) in mesh.attributes() {
        assert_eq!(
            values.len(),
            mesh.count_vertices(),
            "不能接受被 Bevy 截短的属性"
        );
        let native_words = match values {
            VertexAttributeValues::Float32x2(_)
            | VertexAttributeValues::Float32x3(_)
            | VertexAttributeValues::Uint32x2(_) => true,
            VertexAttributeValues::Unorm8x4(_) => false,
            _ => panic!("未登记的地形顶点属性格式：{:?}", attribute.format),
        };
        writeln!(
            layout,
            "{} {:?} {:?} offset={offset}",
            attribute.name, attribute.id, attribute.format
        )
        .unwrap();
        let size = usize::try_from(attribute.format.size()).unwrap();
        formats.push((offset..offset + size, native_words));
        offset += size;
        let bytes = values.get_bytes();
        sections.insert(
            format!("attribute/{}", attribute.name),
            if native_words {
                canonical_words(bytes)
            } else {
                bytes.to_vec()
            },
        );
    }
    assert_eq!(sections.len(), 5, "正式地形的五类属性必须全部导出");
    let (index_format, index_bytes) = canonical_indices(mesh.indices().unwrap());
    writeln!(layout, "stride={offset}\nindices={index_format}").unwrap();
    let vertices = mesh.create_packed_vertex_buffer_data();
    assert_eq!(vertices.len(), mesh.get_vertex_buffer_size());
    assert_eq!(vertices.len(), offset * mesh.count_vertices());
    let mut packed = Vec::with_capacity(vertices.len());
    for vertex in vertices.chunks_exact(offset) {
        for (range, native_words) in &formats {
            let bytes = &vertex[range.clone()];
            if *native_words {
                packed.extend(canonical_words(bytes));
            } else {
                // 归一化字节是按通道排列的，保持顺序而不按机器字节序转换。
                packed.extend_from_slice(bytes);
            }
        }
    }
    sections.insert("mesh/layout".into(), layout.into_bytes());
    sections.insert("mesh/vertices".into(), packed);
    sections.insert("mesh/indices".into(), index_bytes);
    sections
}

fn material_sections(scene: &SceneFixture, material: &TerrainMaterial) -> ByteSections {
    let mut sections = ByteSections::new();
    let mut base = encase::UniformBuffer::new(Vec::new());
    base.write::<bevy_pbr::StandardMaterialUniform>(
        &material
            .base
            .as_bind_group_shader_type(&RenderAssets::default()),
    )
    .unwrap();
    sections.insert(
        "material/base_uniform".into(),
        canonical_words(&base.into_inner()),
    );
    let uniform = reflected_field(&material.extension, "uniform");
    let ReflectRef::Struct(fields) = uniform.reflect_ref() else {
        panic!("TerrainUniform 必须公开逐字段反射");
    };
    let mut uniform_bytes = Vec::new();
    for (_, field) in fields.iter_fields() {
        uniform_bytes.extend_from_slice(&field.try_downcast_ref::<u32>().unwrap().to_le_bytes());
    }
    sections.insert("material/terrain_uniform".into(), uniform_bytes);
    for name in ["surfaces", "naturals", "hard_neighbors", "influences"] {
        let handle = reflected_field(&material.extension, name)
            .try_downcast_ref::<Handle<ShaderBuffer>>()
            .unwrap();
        let buffer = scene.buffers.get(handle).expect("实际材质绑定必须存在");
        assert_eq!(buffer.asset_usage, RenderAssetUsages::RENDER_WORLD);
        let ShaderBufferData::Initialized { data, buffer_size } = &buffer.data else {
            panic!("{name} 没有实际上传字节，不能作为验收通过");
        };
        assert!(!data.is_empty());
        assert_eq!(u64::try_from(data.len()).unwrap(), *buffer_size);
        sections.insert(format!("material/{name}"), canonical_words(data));
    }
    let handle = reflected_field(&material.extension, "image")
        .try_downcast_ref::<Handle<Image>>()
        .unwrap();
    let image = scene.images.get(handle).expect("实际纹理绑定必须存在");
    assert_eq!(image.asset_usage, RenderAssetUsages::RENDER_WORLD);
    sections.insert(
        "material/image_layout".into(),
        format!(
            "{:?}\n{:?}\n{:?}\n{:?}\n",
            image.texture_descriptor,
            image.texture_view_descriptor,
            image.data_order,
            image.sampler
        )
        .into_bytes(),
    );
    let pixels = image.data.as_ref().expect("必须在提取前读取实际纹理字节");
    assert!(!pixels.is_empty());
    sections.insert("material/image".into(), pixels.clone());
    sections
}

fn encode_sections(sections: &ByteSections) -> Vec<u8> {
    // 长度定界、名称排序、32 位字均用小端，排除 Handle、指针、票号和内存计费。
    let mut bytes = b"verdantor-gpu-payload-v1\0".to_vec();
    bytes.extend_from_slice(&u64::try_from(sections.len()).unwrap().to_le_bytes());
    for (name, data) in sections {
        bytes.extend_from_slice(&u64::try_from(name.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&u64::try_from(data.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(data);
    }
    bytes
}

fn assert_same_bytes(label: &str, expected: &[u8], actual: &[u8]) {
    let first_difference = expected
        .iter()
        .zip(actual)
        .position(|(left, right)| left != right)
        .or_else(|| (expected.len() != actual.len()).then_some(expected.len().min(actual.len())));
    assert!(
        first_difference.is_none(),
        "{label} 字节不同，首个偏移={first_difference:?}，基线长度={}，实际长度={}",
        expected.len(),
        actual.len()
    );
}

fn assert_mixed_contact(record: &DisplayRecord) {
    let content = record.sources().content();
    let block = content.block_state_id(&state(QuarterTurn::R0)).unwrap();
    let geometry = record.mesh().surface().unwrap().geometry();
    assert!(!geometry.indices().is_empty());
    assert!(!record.blocks().quads().is_empty());
    assert_eq!(record.materials().len(), geometry.vertices().len());
    assert!(
        (0..record.materials().len()).any(|vertex| {
            record
                .materials()
                .vertex(u32::try_from(vertex).unwrap())
                .unwrap()
                .iter()
                .filter(|influence| influence.weight() > 0.0)
                .count()
                == 3
        }),
        "确定场景必须包含三种正权重材料"
    );
    let cell = ShapeBox {
        min: [8.0; 3],
        max: [9.0; 3],
    };
    let cell_area: f64 = triangles(geometry)
        .map(|triangle| overlap_area(triangle, &cell))
        .sum();
    assert!(
        (cell_area - 0.875).abs() < 1e-10,
        "必须实际裁掉 Template 两根立柱"
    );
    for part in content.block_shape(block).unwrap().boxes() {
        let solid = ShapeBox {
            min: std::array::from_fn(|axis| part.min[axis] + f64::from(CELL[axis])),
            max: std::array::from_fn(|axis| part.max[axis] + f64::from(CELL[axis])),
        };
        assert!(triangles(geometry).all(|triangle| overlap_area(triangle, &solid) < 1e-12));
    }
}

struct ByteSnapshot {
    name: String,
    sections: ByteSections,
}

fn byte_snapshots(
    fixture: &Fixture,
    root: ChunkKey,
    view: &Arc<ConfirmedView>,
    method: NaturalMethod,
) -> Vec<ByteSnapshot> {
    let display = fixture.display(root, view, method);
    let current = record(&display, root);
    assert_eq!(current.mesh().mode(), NaturalView::Surface(method));
    assert_mixed_contact(current);
    let mut snapshots = Vec::new();
    for shading in [ShadingMode::Content, ShadingMode::Geometry] {
        let mut scene = SceneFixture::new(&display, shading);
        let progress = scene.advance(&display, Frame::from(root), budget());
        assert_eq!((progress.prepared, progress.installed), (1, 1));
        let entity = scene.entity(root);
        let (mesh, material) = scene.handles(entity);
        let mut sections = mesh_sections(scene.assets.get(&mesh).unwrap());
        sections.extend(material_sections(
            &scene,
            scene.materials.get(&material).unwrap(),
        ));
        snapshots.push(ByteSnapshot {
            name: format!("{method:?}-{shading:?}"),
            sections,
        });
    }
    assert!(display.shutdown().wait().unwrap().fault.is_none());
    snapshots
}

// 混合材料与接触裁剪的同一输入重复打包后，网格及材料载荷在两种曲面算法和着色模式下逐字节一致。
#[test]
fn packed_surface_payloads_are_byte_deterministic_with_mixed_materials_and_contact() {
    let fixture = Fixture::with_materials(&["test:rock", "test:sand", "test:soil"]);
    let root = key([0; 3]);
    let view = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R0),
        true,
        LiquidId(0),
    );
    for method in METHODS {
        let first = byte_snapshots(&fixture, root, &view, method);
        let second = byte_snapshots(&fixture, root, &view, method);
        for (first, second) in first.iter().zip(&second) {
            assert_eq!(first.name, second.name);
            assert_same_bytes(
                &first.name,
                &encode_sections(&first.sections),
                &encode_sections(&second.sections),
            );
        }
    }
}

// 规范载荷比较遇到字节变化、缺少末字节或多出末字节时均报告失败。
#[test]
fn canonical_payload_comparison_rejects_changed_or_missing_bytes() {
    assert!(std::panic::catch_unwind(|| assert_same_bytes("一位变化", &[0, 1], &[0, 0])).is_err());
    assert!(std::panic::catch_unwind(|| assert_same_bytes("缺少末字节", &[0, 1], &[0])).is_err());
    assert!(std::panic::catch_unwind(|| assert_same_bytes("多出末字节", &[0], &[0, 1])).is_err());
}
