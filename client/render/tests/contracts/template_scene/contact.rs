use std::sync::Arc;

use bevy_mesh::Mesh;
use content::{CompiledBlock, QuarterTurn, ShapeBox};
use mesh::CubeFace;
use render::ShadingMode;
use space::Frame;
use terrain_display::{DisplayRecord, NaturalView};
use voxel::{BlockId, ChunkIndex, LiquidId, Lookup};
use world_state::ColumnVersion;

use super::{
    fixtures::{CELL, Fixture, METHODS, SceneFixture, budget, key, record, state},
    geometry::{area, local_meters, overlap_area, positions, quad_positions, triangles},
};

#[expect(
    clippy::float_cmp,
    reason = "此夹具只有一种自然材料，完整分布必须是可精确表达的单位权重，不能以容差掩盖遗漏"
)]
fn assert_natural_contact(
    record: &DisplayRecord,
    solids: &[ShapeBox],
    hole: &ShapeBox,
    cell: &ShapeBox,
) {
    let geometry = record
        .payload()
        .unwrap()
        .mesh()
        .surface()
        .unwrap()
        .geometry();
    assert!(!geometry.indices().is_empty());
    assert_eq!(
        record.payload().unwrap().materials().len(),
        geometry.vertices().len()
    );
    for vertex in 0..record.payload().unwrap().materials().len() {
        let influences = record
            .payload()
            .unwrap()
            .materials()
            .vertex(u32::try_from(vertex).unwrap())
            .unwrap();
        assert_eq!(influences.len(), 1);
        assert_eq!(
            influences[0].material(),
            record.sources().content().natural_id("test:rock").unwrap()
        );
        assert_eq!(influences[0].weight(), 1.0);
    }
    for triangle in triangles(geometry) {
        assert!(area(triangle) > 0.0);
        assert!(
            triangle
                .iter()
                .all(|point| (point[1] - 8.625).abs() < 1e-12)
        );
        for solid in solids {
            assert!(
                overlap_area(triangle, solid) < 1e-12,
                "自然面穿入 Template：{triangle:?}"
            );
        }
    }
    let cell_area = triangles(geometry)
        .map(|t| overlap_area(t, cell))
        .sum::<f64>();
    let hole_area = triangles(geometry)
        .map(|t| overlap_area(t, hole))
        .sum::<f64>();
    assert!(
        (cell_area - 0.875).abs() < 1e-10,
        "同格应只裁掉两根立柱，实际面积 {cell_area}"
    );
    assert!(
        (hole_area - 0.125).abs() < 1e-10,
        "开口中的自然面必须完整保留"
    );
}

#[expect(
    clippy::float_cmp,
    reason = "夹具采用可精确表达的四分格坐标与二进制有理面积，外露面一致性和开口零覆盖必须严格成立"
)]
fn assert_template_surfaces(record: &DisplayRecord, block: BlockId, hole_interior: &ShapeBox) {
    let content = record.sources().content();
    let shape = content.block_shape(block).unwrap();
    let CompiledBlock::Template(template) = content.block(block).unwrap() else {
        panic!("必须解释为 Template");
    };
    assert_eq!(
        record.payload().unwrap().blocks().quads().len(),
        shape.surface_patches().len()
    );
    for patch in shape.surface_patches() {
        let face = CubeFace::ALL[2 * patch.axis + usize::from(patch.positive)];
        let [u, v] = face.axes();
        let origin: [f64; 3] = std::array::from_fn(|axis| patch.min[axis] + f64::from(CELL[axis]));
        let size = [patch.max[u] - patch.min[u], patch.max[v] - patch.min[v]];
        assert!(
            record
                .payload()
                .unwrap()
                .blocks()
                .quads()
                .iter()
                .any(|quad| {
                    quad.face() == face && quad.origin() == origin && quad.size() == size
                }),
            "场景硬几何遗漏实际外露面：{patch:?}"
        );
    }
    let mut face_areas = [0.0; 6];
    for quad in record.payload().unwrap().blocks().quads() {
        let face = CubeFace::ALL
            .iter()
            .position(|&face| face == quad.face())
            .unwrap();
        assert_eq!(quad.surface(), template.faces()[face]);
        assert_eq!(quad.period(), template.period());
        face_areas[face] += quad.size().into_iter().product::<f64>();
        for triangle in quad_positions(quad).chunks_exact(3) {
            assert_eq!(
                overlap_area([triangle[0], triangle[1], triangle[2]], hole_interior),
                0.0
            );
        }
    }
    assert_eq!(face_areas, [0.4375, 0.4375, 0.25, 0.25, 0.625, 0.625]);
}

fn assert_projected_positions(mesh: &Mesh, natural: &[[f32; 3]], hard: &[[f32; 3]]) {
    let actual = positions(mesh);
    let indices: Vec<_> = mesh.indices().unwrap().iter().collect();
    let expanded: Vec<_> = indices.iter().map(|&index| actual[index]).collect();
    assert_eq!(&expanded[..natural.len()], natural);
    assert_eq!(&expanded[natural.len()..], hard);
    assert_eq!(indices.len(), natural.len() + hard.len());
    assert!(actual.len() < expanded.len());
}

// 同格自然与template在sn和mc保留真实接触开口并以相同几何安装内容场景。
#[test]
fn natural_template_contact_preserves_openings_and_scene_geometry_in_both_methods() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let block = fixture
        .content
        .block_state_id(&state(QuarterTurn::R0))
        .unwrap();
    let view = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R0),
        true,
        LiquidId(0),
    );
    let Lookup::Known(snapshot) = view.snapshot(root) else {
        panic!("root 已确认");
    };
    let sample = snapshot
        .data()
        .data()
        .get(ChunkIndex::from_coords(CELL).unwrap());
    assert_eq!(sample.block, block);
    assert!(sample.natural.is_inside());
    let shape = fixture.content.block_shape(block).unwrap();
    let solids = shape
        .boxes()
        .iter()
        .map(|part| ShapeBox {
            min: std::array::from_fn(|axis| part.min[axis] + f64::from(CELL[axis])),
            max: std::array::from_fn(|axis| part.max[axis] + f64::from(CELL[axis])),
        })
        .collect::<Vec<_>>();
    let hole = ShapeBox {
        min: [8.25, 8.0, 8.0],
        max: [8.75, 8.75, 8.25],
    };
    let hole_interior = ShapeBox {
        min: [8.3125, 8.0625, 8.0],
        max: [8.6875, 8.6875, 8.25],
    };
    let cell = ShapeBox {
        min: [8.0; 3],
        max: [9.0; 3],
    };

    for method in METHODS {
        let display = fixture.display(root, &view, method);
        let current = record(&display, root);
        assert!(current.sources().matches(|chunk| view.snapshot(chunk)));
        assert!(Arc::ptr_eq(current.sources().content(), &fixture.content));
        assert_eq!(current.mode(), NaturalView::Surface(method));
        let payload = current.payload().unwrap();
        let geometry = payload.mesh().surface().unwrap().geometry();
        assert_natural_contact(current, &solids, &hole, &cell);
        assert_template_surfaces(current, block, &hole_interior);
        let natural_positions = triangles(geometry)
            .flatten()
            .map(local_meters)
            .collect::<Vec<_>>();
        let hard_positions = payload
            .blocks()
            .quads()
            .iter()
            .flat_map(quad_positions)
            .map(local_meters)
            .collect::<Vec<_>>();
        assert!(!natural_positions.is_empty() && !hard_positions.is_empty());
        let mut reference = None;
        for shading in [ShadingMode::Content, ShadingMode::Geometry] {
            let mut scene = SceneFixture::new(&display, shading);
            let progress = scene.advance(&display, Frame::from(root), budget());
            assert_eq!((progress.prepared, progress.installed), (1, 1));
            let entity = scene.entity(root);
            let (mesh_handle, material_handle) = scene.handles(entity);
            assert!(scene.materials.get(&material_handle).is_some());
            let mesh = scene.assets.get(&mesh_handle).unwrap();
            assert_projected_positions(mesh, &natural_positions, &hard_positions);
            if let Some((old_positions, old_normals, old_indices)) = &reference {
                assert_eq!(
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION),
                    Some(old_positions)
                );
                assert_eq!(mesh.attribute(Mesh::ATTRIBUTE_NORMAL), Some(old_normals));
                assert_eq!(
                    mesh.indices().unwrap().iter().collect::<Vec<_>>(),
                    *old_indices
                );
            } else {
                reference = Some((
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().clone(),
                    mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap().clone(),
                    mesh.indices().unwrap().iter().collect::<Vec<_>>(),
                ));
            }
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}
