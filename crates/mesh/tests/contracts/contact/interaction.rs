use std::collections::HashSet;

use content::QuarterTurn;
use mesh::{InteractionGeometry, InteractionScratch, MeshError, NaturalMethod};
use voxel::{ChunkIndex, Lookup};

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
