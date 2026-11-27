use std::{collections::HashSet, sync::Arc};

use content::{ContentChunk, QuarterTurn};
use mesh::{InteractionGeometry, InteractionScratch, MeshError, NaturalMethod};
use voxel::{ChunkIndex, Lookup};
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
    let before = extract(&scene.natural(key), NaturalMethod::SurfaceNets);
    assert_surface_contract(&before, result.natural(), &scene.boxes(), [0.0, 1.0, 0.0]);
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
