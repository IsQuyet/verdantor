use std::sync::Arc;

use bevy_mesh::{Mesh, VertexAttributeValues};
use bevy_transform::components::Transform;
use content::QuarterTurn;
use mesh::NaturalMethod;
use render::{SceneProgress, ShadingMode, chunk_translation};
use space::Frame;
use terrain_display::{DisplayBudget, DisplayGroupId};
use voxel::{ChunkIndex, ColumnKind, LiquidId, Lookup};
use world_state::{ColumnVersion, CommitSeq};

use super::{
    fixtures::{CELL, Fixture, SceneFixture, await_record, budget, key, record, state},
    geometry::{positions, quad_positions},
};

// 旋转按方块来源换票保留外部旧arc而液体不重建且移除后回收template资产。
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "同一显示实例连续经历旋转、液体更新和移除，保留票号、外部旧 Arc 与资产组的跨阶段断言便于完整核查"
)]
fn template_rotation_rebuilds_preserves_old_arcs_and_ignores_liquid_changes() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let original = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R0),
        false,
        LiquidId(0),
    );
    let mut display = fixture.display(root, &original, NaturalMethod::SurfaceNets);
    let old = Arc::new(record(&display, root).clone());
    let old_quads = old.payload().unwrap().blocks().quads().to_vec();
    let old_mesh = Arc::clone(old.payload().unwrap());
    let mut scene = SceneFixture::new(&display, ShadingMode::Content);
    scene.advance(&display, Frame::from(root), budget());
    let entity = scene.entity(root);
    let (old_asset, old_material) = scene.handles(entity);
    let old_positions = positions(scene.assets.get(&old_asset).unwrap()).to_vec();
    let r0 = fixture
        .content
        .block_state_id(&state(QuarterTurn::R0))
        .unwrap();
    let r90 = fixture
        .content
        .block_state_id(&state(QuarterTurn::R90))
        .unwrap();
    assert_ne!(r0, r90);
    assert_ne!(
        fixture.content.block_shape(r0).unwrap(),
        fixture.content.block_shape(r90).unwrap()
    );
    let rotated_columns = [
        ColumnVersion::BASELINE,
        ColumnVersion::from_commit(CommitSeq::new(2)),
        ColumnVersion::BASELINE,
    ];
    let rotated = fixture.view(
        root,
        2,
        rotated_columns,
        Some(QuarterTurn::R90),
        false,
        LiquidId(0),
    );
    let Lookup::Known(initial_chunk) = original.snapshot(root) else {
        panic!("初始 root 已确认");
    };
    let Lookup::Known(rotated_chunk) = rotated.snapshot(root) else {
        panic!("旋转 root 已确认");
    };
    let index = ChunkIndex::from_coords(CELL).unwrap();
    assert_eq!(initial_chunk.data().data().get(index).block, r0);
    assert_eq!(rotated_chunk.data().data().get(index).block, r90);
    assert!(initial_chunk.same_column(rotated_chunk, ColumnKind::Natural));
    assert!(initial_chunk.same_column(rotated_chunk, ColumnKind::Liquid));
    assert!(!initial_chunk.same_column(rotated_chunk, ColumnKind::Block));
    assert!(!old.sources().matches(|chunk| rotated.snapshot(chunk)));
    assert!(
        old.payload()
            .unwrap()
            .mesh()
            .surface()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    assert!(
        old.payload()
            .unwrap()
            .mesh()
            .sources()
            .matches(|chunk| rotated.snapshot(chunk))
    );
    assert!(
        !old.payload()
            .unwrap()
            .blocks()
            .sources()
            .matches(|chunk| rotated.snapshot(chunk))
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&rotated))
        .unwrap();
    await_record(&mut display, root, &rotated);
    let current = record(&display, root);
    assert!(current.ticket().value() > old.ticket().value());
    assert!(current.sources().matches(|chunk| rotated.snapshot(chunk)));
    assert!(!current.sources().matches(|chunk| original.snapshot(chunk)));
    assert_ne!(current.payload().unwrap().blocks().quads(), old_quads);
    assert_eq!(old.payload().unwrap().blocks().quads(), old_quads);
    assert!(Arc::ptr_eq(old.payload().unwrap(), &old_mesh));
    assert!(old.sources().matches(|chunk| original.snapshot(chunk)));
    let ticket = current.ticket();
    let quads = current.payload().unwrap().blocks().quads().to_vec();
    scene.advance(&display, Frame::from(root), budget());
    let (rotated_asset, rotated_material) = scene.handles(entity);
    assert_ne!(rotated_asset, old_asset);
    assert_ne!(rotated_material, old_material);
    assert_eq!(
        positions(scene.assets.get(&old_asset).unwrap()),
        old_positions
    );
    assert_ne!(
        positions(scene.assets.get(&rotated_asset).unwrap()),
        old_positions
    );
    assert_eq!(scene.scene.stats().retired, 1);
    assert_eq!(scene.reclaim_one(&display, root).removed, 1);
    assert!(scene.assets.get(&old_asset).is_none());
    assert!(scene.materials.get(&old_material).is_none());

    let wet = fixture.view(
        root,
        3,
        [
            rotated_columns[0],
            rotated_columns[1],
            ColumnVersion::from_commit(CommitSeq::new(3)),
        ],
        Some(QuarterTurn::R90),
        false,
        LiquidId(1),
    );
    let Lookup::Known(wet_chunk) = wet.snapshot(root) else {
        panic!("液体更新 root 已确认");
    };
    assert!(rotated_chunk.same_column(wet_chunk, ColumnKind::Natural));
    assert!(rotated_chunk.same_column(wet_chunk, ColumnKind::Block));
    assert!(!rotated_chunk.same_column(wet_chunk, ColumnKind::Liquid));
    assert_eq!(
        wet_chunk
            .data()
            .data()
            .get(ChunkIndex::from_coords([2, 20, 2]).unwrap())
            .liquid,
        LiquidId(1)
    );
    assert!(
        record(&display, root)
            .sources()
            .matches(|chunk| wet.snapshot(chunk))
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&wet))
        .unwrap();
    let progress = display
        .advance(DisplayBudget {
            results: 8,
            requests: 8,
        })
        .unwrap();
    assert_eq!(progress.submitted, 0);
    assert_eq!(display.stats().in_flight, 0);
    assert_eq!(record(&display, root).ticket(), ticket);
    assert_eq!(
        record(&display, root).payload().unwrap().blocks().quads(),
        quads
    );
    assert_eq!(
        scene.advance(&display, Frame::from(root), budget()),
        SceneProgress::default()
    );
    assert_eq!(
        scene.handles(entity),
        (rotated_asset.clone(), rotated_material.clone())
    );

    let removed = fixture.view(
        root,
        4,
        [
            rotated_columns[0],
            ColumnVersion::from_commit(CommitSeq::new(4)),
            ColumnVersion::from_commit(CommitSeq::new(3)),
        ],
        None,
        false,
        LiquidId(1),
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&removed))
        .unwrap();
    await_record(&mut display, root, &removed);
    assert!(
        record(&display, root)
            .payload()
            .unwrap()
            .blocks()
            .quads()
            .is_empty()
    );
    assert!(record(&display, root).ticket().value() > ticket.value());
    assert_eq!(
        scene
            .advance(&display, Frame::from(root), budget())
            .installed,
        1
    );
    assert!(scene.world.get_entity(entity).is_err());
    assert_eq!(scene.scene.stats().retired, 1);
    assert!(scene.assets.get(&rotated_asset).is_some());
    assert_eq!(scene.reclaim_one(&display, root).removed, 1);
    assert!(scene.assets.get(&rotated_asset).is_none());
    assert!(scene.materials.get(&rotated_material).is_none());
    assert_eq!(
        (
            scene.assets.len(),
            scene.materials.len(),
            scene.buffers.len(),
            scene.images.len()
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(
        (
            scene.scene.stats().visible_meshes,
            scene.scene.stats().asset_bytes,
            scene.resources.content_count()
        ),
        (0, 0, 0)
    );
    assert_eq!(old.payload().unwrap().blocks().quads(), old_quads);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 同一远坐标root换frame只更新transform且真实template网格uv保持世界周期。
#[test]
#[expect(
    clippy::float_cmp,
    reason = "参考系的整数格差乘半米尺度可精确表达，重定位结果必须严格等于预期坐标"
)]
fn far_template_reanchoring_only_changes_transforms_and_preserves_world_uv_phase() {
    let fixture = Fixture::new();
    let root = key([
        7 * (1_i64 << 50) + 5,
        -(1_i64 << 49) + 3,
        (1_i64 << 50) + 11,
    ]);
    let view = fixture.view(
        root,
        1,
        [ColumnVersion::BASELINE; 3],
        Some(QuarterTurn::R90),
        false,
        LiquidId(0),
    );
    let display = fixture.display(root, &view, NaturalMethod::MarchingCubes);
    let mut scene = SceneFixture::new(&display, ShadingMode::Content);
    let frame = Frame::from(root);
    scene.advance(&display, frame, budget());
    let entity = scene.entity(root);
    let handles = scene.handles(entity);
    let ticket = record(&display, root).ticket();
    let before = *scene.world.get::<Transform>(entity).unwrap();
    let mesh = scene.assets.get(&handles.0).unwrap();
    let old_positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap().clone();
    let old_uvs = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap().clone();
    let VertexAttributeValues::Float32x2(uvs) = &old_uvs else {
        panic!("真实 UV 必须为 float2");
    };
    let expanded: Vec<_> = mesh
        .indices()
        .unwrap()
        .iter()
        .map(|index| uvs[index])
        .collect();
    let quads = record(&display, root).payload().unwrap().blocks().quads();
    assert_eq!(expanded.len(), quads.len() * 6);
    assert!(!uvs.is_empty());
    assert!(uvs.len() < expanded.len());
    for (quad, actual) in quads.iter().zip(expanded.chunks_exact(6)) {
        let texture_axes = quad.axes();
        for (point, uv) in quad_positions(quad).into_iter().zip(actual) {
            for component in 0..2 {
                let axis = texture_axes[component];
                let residue = (i128::from(root.origin().coords[axis]) * 3).rem_euclid(7);
                let expected =
                    f64::from(u32::try_from(residue).unwrap()) / 7.0 + point[axis] * 3.0 / 7.0;
                assert!(
                    (f64::from(uv[component]) - expected).abs() < 0.000_002,
                    "远坐标 UV 相位不符：{uv:?}, {expected}"
                );
            }
        }
        assert!(
            (f64::from(actual[1][0] - actual[0][0]) - quad.size()[0] * 3.0 / 7.0).abs() < 0.000_002
        );
        assert!(
            (f64::from(actual[2][1] - actual[1][1]) - quad.size()[1] * 3.0 / 7.0).abs() < 0.000_002
        );
    }
    let shifted = Frame::from(root.checked_offset([2, -1, 1]).unwrap());
    assert_eq!(
        scene.advance(&display, shifted, budget()),
        SceneProgress::default()
    );
    assert_eq!(scene.entity(root), entity);
    assert_eq!(scene.handles(entity), handles);
    assert_eq!(record(&display, root).ticket(), ticket);
    let after = scene.world.get::<Transform>(entity).unwrap();
    assert_ne!(before.translation, after.translation);
    assert_eq!(after.translation, chunk_translation(shifted, root).unwrap());
    assert_eq!(after.translation.to_array(), [-32.0, 16.0, -16.0]);
    assert_eq!(after.rotation, before.rotation);
    assert_eq!(after.scale, before.scale);
    let mesh = scene.assets.get(&handles.0).unwrap();
    assert_eq!(
        mesh.attribute(Mesh::ATTRIBUTE_POSITION),
        Some(&old_positions)
    );
    assert_eq!(mesh.attribute(Mesh::ATTRIBUTE_UV_0), Some(&old_uvs));
    assert_eq!(
        (
            scene.assets.len(),
            scene.materials.len(),
            scene.resources.content_count()
        ),
        (1, 1, 1)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
