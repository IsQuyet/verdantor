use std::{collections::HashSet, sync::Arc};

use content::{ContentChunk, QuarterTurn};
use mesh::{
    ContactScratch, InteractionGeometry, InteractionScratch, MeshError, NaturalMethod,
    contact_surface,
};
use space::ChunkKey;
use voxel::{ChunkIndex, Lookup, NaturalSample};
use world_state::{BrickChanges, ChunkSnapshot, ColumnVersion};

use super::{
    super::fixtures::{Placed, root},
    oracle::assert_surface_contract,
    scene::{Scene, block_id, extract},
};

// 自然面和硬形状共用单次冻结的输入，模板保留实际旋转和状态身份。
#[test]
fn interaction_geometry_reuses_contact_surface_and_compiled_shape() {
    let key = root();
    let placed = Placed {
        cell: [15; 3],
        kind: "wall",
        turn: QuarterTurn::R90,
    };
    let scene = Scene::new(key, [0, 8, 0], 248, vec![placed]);
    let mut visited = HashSet::new();
    let result = InteractionGeometry::build(
        key,
        |source| {
            assert!(visited.insert(source));
            Lookup::Known(scene.snapshots[&source].clone())
        },
        &mut InteractionScratch::default(),
        32 * 1024 * 1024,
    )
    .unwrap();
    assert_eq!(visited.len(), 27);
    let cell = ChunkIndex::from_coords([15; 3]).unwrap();
    let id = block_id(&scene.content, placed);
    assert_eq!(result.block(cell), id);
    assert!(std::ptr::eq(
        result.hard_shape(cell).unwrap(),
        scene.content.block_shape(id).unwrap()
    ));
    assert!(result.hard_shape(ChunkIndex::new(0).unwrap()).is_none());
    let input = scene.natural(key);
    let before = extract(&input, NaturalMethod::SurfaceNets);
    let clipped = contact_surface(
        &input,
        &scene.blocks(key),
        &before,
        &mut ContactScratch::default(),
        usize::MAX,
    )
    .unwrap();
    assert_surface_contract(&before, &clipped, &scene.boxes(), [0.0, 1.0, 0.0]);
    assert_eq!(result.natural().method(), clipped.method());
    assert_eq!(
        result.natural().geometry().vertices(),
        clipped.geometry().vertices()
    );
    assert_eq!(
        result.natural().geometry().indices(),
        clipped.geometry().indices()
    );
    assert!(
        result
            .natural()
            .sources()
            .matches(|source| Lookup::Known(&scene.snapshots[&source]))
    );
}

// 形状相同可沿用接触载荷；裁剪没有查询的根区块方块依然是硬形状的依赖。
#[test]
fn interaction_rebind_reuses_surface_but_checks_the_whole_hard_column() {
    let key = root();
    let scene = Scene::new(key, [0, 8, 0], 248, vec![]);
    let original = &scene.snapshots[&key];
    let geometry = InteractionGeometry::build(
        key,
        |source| Lookup::Known(scene.snapshots[&source].clone()),
        &mut InteractionScratch::default(),
        usize::MAX,
    )
    .unwrap();
    let at = original.changed_at().next().unwrap();
    let with_data = |data| {
        ChunkSnapshot::new(
            key,
            original.generation(),
            data,
            [ColumnVersion::from_commit(at.seq()); 3],
            at,
            BrickChanges::uniform(at.seq()),
        )
        .unwrap()
    };
    let formal = with_data(original.data().clone());
    let rebound = geometry
        .rebound(|source| {
            Lookup::Known(if source == key {
                &formal
            } else {
                &scene.snapshots[&source]
            })
        })
        .unwrap();
    assert_eq!(rebound.hard_source().revision_id(), formal.revision_id());
    assert!(Arc::ptr_eq(
        rebound.natural().geometry(),
        geometry.natural().geometry()
    ));

    let mut builder = original.data().data().edit();
    let cell = ChunkIndex::new(0).unwrap();
    builder.set_block(cell, block_id(&scene.content, Placed::new([0; 3], "wall")));
    let changed = with_data(ContentChunk::new(scene.content.clone(), builder.finish()).unwrap());
    let lookup = |source| {
        Lookup::Known(if source == key {
            &changed
        } else {
            &scene.snapshots[&source]
        })
    };
    assert!(geometry.natural().sources().rebound(lookup).is_some());
    assert!(geometry.rebound(lookup).is_none());
    assert!(geometry.reuse_shape(lookup).is_none());
}

// 改自然材质和同形硬状态只重绑来源，实心几何变更仍要求构建新载荷。
#[test]
fn shape_reuse_keeps_new_material_and_same_shape_block_identity() {
    let key = root();
    let placed = Placed::new([15; 3], "solid");
    let scene = Scene::new(key, [0, 8, 0], 248, vec![placed]);
    let original = &scene.snapshots[&key];
    let geometry = InteractionGeometry::build(
        key,
        |source| Lookup::Known(scene.snapshots[&source].clone()),
        &mut InteractionScratch::default(),
        usize::MAX,
    )
    .unwrap();
    let block = ChunkIndex::from_coords([15; 3]).unwrap();
    let alternate = block_id(&scene.content, Placed::new([15; 3], "solid_alternate"));
    assert_ne!(geometry.block(block), alternate);
    let material_cell = ChunkIndex::from_coords([16, 14, 16]).unwrap();
    let sample = original.data().data().get(material_cell).natural;
    assert!(sample.is_inside());
    let sand = scene.content.natural_id("test:sand").unwrap();
    let mut edit = original.data().data().edit();
    edit.set_natural(
        material_cell,
        NaturalSample::new(sand, sample.density()).unwrap(),
    );
    edit.set_block(block, alternate);
    let point = original.changed_at().next().unwrap();
    let current = ChunkSnapshot::new(
        key,
        original.generation(),
        ContentChunk::new(Arc::clone(&scene.content), edit.finish()).unwrap(),
        [ColumnVersion::from_commit(point.seq()); 3],
        point,
        BrickChanges::uniform(point.seq()),
    )
    .unwrap();
    let lookup = |source| {
        Lookup::Known(if source == key {
            &current
        } else {
            &scene.snapshots[&source]
        })
    };
    assert!(geometry.rebound(lookup).is_none());
    let reused = geometry.reuse_shape(lookup).unwrap();
    assert!(Arc::ptr_eq(
        reused.natural().geometry(),
        geometry.natural().geometry()
    ));
    assert_eq!(reused.block(block), alternate);
    assert!(reused.natural().sources().matches(lookup));
}

// 曲面落在相邻块的空材料格。窗口框只减去部分面积，裁剪碎片保留原采样边。
#[test]
fn clipped_seam_face_retains_its_actual_inside_and_outside_samples() {
    let key = root();
    let scene = Scene::new(
        key,
        [8, 0, 0],
        518,
        vec![Placed::new([32, 15, 15], "window")],
    );
    let lookup = |source| Lookup::Known(scene.snapshots[&source].clone());
    let mut scratch = InteractionScratch::default();
    let original = extract(&scene.natural(key), NaturalMethod::SurfaceNets);
    let result = InteractionGeometry::build(key, lookup, &mut scratch, usize::MAX).unwrap();
    let mesh = result.natural().geometry();
    assert!(mesh.indices().len() > original.geometry().indices().len());
    let origin = key.origin().coords;
    for (ordinal, indices) in mesh.indices().chunks_exact(3).enumerate() {
        let [inside, outside] = result
            .natural_face(u32::try_from(ordinal).unwrap())
            .and_then(|face| face.samples(key))
            .unwrap();
        assert_eq!(inside.coords[0] - origin[0], 31);
        assert_eq!(outside, inside.checked_offset([1, 0, 0]).unwrap());
        assert_ne!(ChunkKey::containing(inside), ChunkKey::containing(outside));
        for (point, expected) in [(inside, true), (outside, false)] {
            let sample = scene.snapshots[&ChunkKey::containing(point)]
                .data()
                .data()
                .get(ChunkIndex::containing(point))
                .natural;
            assert_eq!(sample.is_inside(), expected);
        }
        let start = std::array::from_fn::<_, 2, _>(|i| {
            f64::from(i32::try_from(inside.coords[i + 1] - origin[i + 1]).unwrap())
        });
        for &index in indices {
            let [x, y, z] = mesh.vertices()[usize::try_from(index).unwrap()].position();
            assert!((x - 32.375).abs() < 1e-9);
            for (value, min) in [y, z].into_iter().zip(start) {
                assert!((min - 1e-9..=min + 1.0 + 1e-9).contains(&value));
            }
        }
    }
    let triangles = mesh.indices().len() / 3;
    assert!(
        result
            .natural_face(u32::try_from(triangles).unwrap())
            .is_none()
    );
    let geometry_bytes = result.natural().memory_usage().total_bytes()
        + result.hard_source().memory_usage().total_bytes();
    assert!(result.retained_bytes() >= geometry_bytes + 4 * triangles);
    assert!(matches!(
        InteractionGeometry::build(key, lookup, &mut scratch, geometry_bytes),
        Err(MeshError::OutputBytes { .. })
    ));
}

// 负向外法线的跨阈值边仍按内部、外部返回，不把最小端点当成编辑目标。
#[test]
fn face_samples_keep_the_inside_first_for_negative_orientation() {
    let key = root();
    let scene = Scene::new(key, [-8, 0, 0], -518, vec![]);
    let result = InteractionGeometry::build(
        key,
        |source| Lookup::Known(scene.snapshots[&source].clone()),
        &mut InteractionScratch::default(),
        usize::MAX,
    )
    .unwrap();
    let [inside, outside] = result.natural_face(0).unwrap().samples(key).unwrap();
    assert_eq!(inside.coords[0] - key.origin().coords[0], 32);
    assert_eq!(outside, inside.checked_offset([-1, 0, 0]).unwrap());
}

// 合法邻域缺失与载荷超限均拒绝交付半份交互几何。
#[test]
fn interaction_geometry_rejects_missing_sources_and_output_overflow() {
    let key = root();
    let scene = Scene::new(key, [0, 8, 0], 248, vec![]);
    let mut scratch = InteractionScratch::default();
    let missing = key.checked_offset([-1, -1, -1]).unwrap();
    let lookup = |source| Lookup::Known(scene.snapshots[&source].clone());
    assert!(matches!(InteractionGeometry::build(key, |source| {
        if source == missing { Lookup::NotResident } else { lookup(source) }
    }, &mut scratch, usize::MAX), Err(MeshError::MissingChunk { key }) if key == missing));
    let limit = scene.snapshots[&key].memory_usage().total_bytes();
    assert!(
        matches!(InteractionGeometry::build(key, lookup, &mut scratch, limit),
        Err(MeshError::OutputBytes { required, limit: reported }) if reported == limit && required > limit)
    );
}
