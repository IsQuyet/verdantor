use std::sync::Arc;

use content::ContentChunk;
use mesh::{
    BlockNeighborhood, ChunkNeighborhood, ContactScratch, MeshError, NaturalMethod, contact_surface,
};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, StateError};

use super::super::fixtures::{Placed, column_changes, root};
use super::oracle::triangles;
use super::scene::{METHODS, Scene, extract, run};

// 无实体与仅盒包围范围相交时复用原geometry同时绑定方块来源。
#[test]
fn absent_or_disjoint_solids_reuse_geometry_and_bind_block_sources() {
    for placed in [vec![], vec![Placed::new([15, 0, 15], "wall")]] {
        let scene = Scene::new(root(), [0, 8, 0], 248, placed);
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
            assert!(
                after
                    .sources()
                    .matches(|key| Lookup::Known(&scene.snapshots[&key]))
            );
            let corner = root().checked_offset([1; 3]).unwrap();
            let baseline = &scene.snapshots[&corner];
            let changed = ChunkSnapshot::new(
                corner,
                baseline.generation(),
                baseline.data().clone(),
                [
                    ColumnVersion::BASELINE,
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                ],
                CommitPoint::new(run(), CommitSeq::new(1)),
                column_changes([
                    ColumnVersion::BASELINE,
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                ]),
            )
            .unwrap();
            assert!(
                after
                    .sources()
                    .matches(|key| Lookup::Known(if key == corner {
                        &changed
                    } else {
                        &scene.snapshots[&key]
                    }))
            );
            assert!(
                before
                    .sources()
                    .matches(|key| Lookup::Known(if key == corner {
                        &changed
                    } else {
                        &scene.snapshots[&key]
                    }))
            );
        }
    }
}

// 候选盒只交三角包围盒但不交实际面时仍共享几何。
#[test]
fn boxes_overlapping_only_triangle_bounds_reuse_geometry() {
    let scene = Scene::new(root(), [8, 8, 8], 760, vec![Placed::new([15; 3], "wall")]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let boxes = scene.boxes();
    for method in METHODS {
        let before = extract(&natural, method);
        assert!(
            triangles(&before)
                .iter()
                .any(|triangle| boxes.iter().any(|solid| {
                    (0..3).all(|axis| {
                        let lower = triangle
                            .iter()
                            .map(|point| point[axis])
                            .min_by(f64::total_cmp)
                            .unwrap();
                        let upper = triangle
                            .iter()
                            .map(|point| point[axis])
                            .max_by(f64::total_cmp)
                            .unwrap();
                        lower <= solid.max[axis] && upper >= solid.min[axis]
                    })
                })),
            "测试必须真正经过包围盒宽阶段：{method:?}"
        );
        let after = contact_surface(
            &natural,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
    }
}

// 输入冻结且合并来源识别两列变化而忽略液体列。
#[test]
fn frozen_input_and_combined_sources_detect_natural_and_block_changes_but_ignore_liquids() {
    let mut scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], "window")]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let mut scratch = ContactScratch::default();
    let old = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
    let key = root();
    let baseline = scene.snapshots[&key].clone();
    for column in 0..3 {
        let mut versions = [ColumnVersion::BASELINE; 3];
        versions[column] = ColumnVersion::from_commit(CommitSeq::new(1));
        scene.snapshots.insert(
            key,
            ChunkSnapshot::new(
                key,
                baseline.generation(),
                baseline.data().clone(),
                versions,
                CommitPoint::new(run(), CommitSeq::new(1)),
                column_changes(versions),
            )
            .unwrap(),
        );
        assert_eq!(
            old.sources()
                .matches(|key| Lookup::Known(&scene.snapshots[&key])),
            column == 2
        );
    }
    let old_root = scene.snapshots[&root()].clone();
    scene.snapshots.insert(
        root(),
        ChunkSnapshot::baseline(
            run(),
            root(),
            old_root.generation(),
            ContentChunk::new(
                Arc::clone(&scene.content),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        ),
    );
    let again = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
    assert_eq!(again.geometry().vertices(), old.geometry().vertices());
    assert_eq!(again.geometry().indices(), old.geometry().indices());
}

// 缺失邻居错误归属和自然版本混用均拒绝。
#[test]
fn missing_neighbors_wrong_owners_and_mixed_natural_versions_are_rejected() {
    let scene = Scene::new(root(), [0, 8, 0], 248, vec![]);
    let missing = root().checked_offset([1; 3]).unwrap();
    assert!(matches!(BlockNeighborhood::gather(root(), |key| {
        if key == missing { Lookup::NotResident } else { Lookup::Known(scene.snapshots[&key].clone()) }
    }), Err(MeshError::MissingChunk { key }) if key == missing));
    let natural = scene.natural(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let blocks = scene.blocks(root());
    let changed_input = ChunkNeighborhood::gather(root(), |key| {
        let baseline = &scene.snapshots[&key];
        Lookup::Known(
            ChunkSnapshot::new(
                key,
                baseline.generation(),
                baseline.data().clone(),
                [
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ],
                CommitPoint::new(run(), CommitSeq::new(1)),
                column_changes([
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]),
            )
            .unwrap(),
        )
    })
    .unwrap();
    assert!(matches!(
        contact_surface(
            &changed_input,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX
        ),
        Err(MeshError::Source {
            error: StateError::SourceConflict,
            ..
        })
    ));
    let other_scene = Scene::new(
        root().checked_offset([1, 0, 0]).unwrap(),
        [0, 8, 0],
        248,
        vec![],
    );
    assert!(matches!(
        contact_surface(
            &natural,
            &other_scene.blocks(other_scene.root),
            &before,
            &mut ContactScratch::default(),
            usize::MAX
        ),
        Err(MeshError::WrongChunk { .. })
    ));
}

// 无裁剪仍记录候选空气 Brick，邻块内部未查询 Brick 不成为方块依赖。
#[test]
fn contact_records_sampled_air_bricks_without_whole_neighbor_block_dependencies() {
    let scene = Scene::new(root(), [0, 8, 0], 248, vec![]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let neighbor = root().checked_offset([1, 0, 0]).unwrap();
    let baseline = &scene.snapshots[&neighbor];
    for method in METHODS {
        let before = extract(&natural, method);
        let after = contact_surface(
            &natural,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
        for (position, expected) in [([0, 1, 1], false), ([1, 1, 1], true)] {
            let position = voxel::BrickPosition::from_coords(position).unwrap();
            let history = baseline
                .brick_changes()
                .advanced(CommitSeq::new(1), [0, 1 << position.linear(), 0])
                .unwrap();
            let replacement = ChunkSnapshot::new(
                neighbor,
                baseline.generation(),
                baseline.data().clone(),
                [
                    ColumnVersion::BASELINE,
                    ColumnVersion::from_commit(CommitSeq::new(1)),
                    ColumnVersion::BASELINE,
                ],
                CommitPoint::new(run(), CommitSeq::new(1)),
                history,
            )
            .unwrap();
            assert_eq!(
                after
                    .sources()
                    .matches(|requested| Lookup::Known(if requested == neighbor {
                        &replacement
                    } else {
                        &scene.snapshots[&requested]
                    })),
                expected,
                "{method:?} {position:?}"
            );
        }
    }
}
