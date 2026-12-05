use std::sync::Arc;

use bevy_mesh::Mesh;
use mesh::CubeFace;
use render::SceneBudget;
use space::Frame;
use terrain_display::{DisplayBudget, DisplayGroupId};
use voxel::{LiquidId, Lookup};
use world_state::{ColumnVersion, CommitSeq};

use super::fixtures::{
    Fixture, MODES, SceneFixture, assert_natural_empty, await_record, confirmed_view, key, record,
    scene_budget,
};

// 完整27块确认副本的cube_only结果跨自然模式保持几何并安装真实场景网格。
#[test]
fn cube_only_geometry_survives_natural_mode_changes_and_installs_scene_meshes() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let view = confirmed_view(
        root,
        &fixture.content,
        1,
        [ColumnVersion::BASELINE; 3],
        &[[8, 8, 8]],
        LiquidId(0),
    );
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                assert!(matches!(
                    view.snapshot(root.checked_offset([x, y, z]).unwrap()),
                    Lookup::Known(_)
                ));
            }
        }
    }

    let mut display = fixture.display(root, &view);
    let mut reference_quads = None;
    for mode in MODES {
        display.set_mode(mode).unwrap();
        await_record(&mut display, root, &view);
        let current = record(&display, root);
        assert_natural_empty(current.payload().unwrap().mesh());
        assert_eq!(current.payload().unwrap().blocks().quads().len(), 6);
        let cube = fixture
            .content
            .cube(fixture.content.block_id("test:cube").unwrap())
            .unwrap();
        for (index, (face, quad)) in CubeFace::ALL
            .into_iter()
            .zip(current.payload().unwrap().blocks().quads())
            .enumerate()
        {
            assert_eq!(quad.face(), face);
            assert_eq!(quad.surface(), cube.faces()[index]);
        }
        if let Some(reference) = &reference_quads {
            assert_eq!(current.payload().unwrap().blocks().quads(), reference);
        } else {
            reference_quads = Some(current.payload().unwrap().blocks().quads().to_vec());
        }
    }

    let mut scene = SceneFixture::new(&display);
    let progress = scene
        .advance(&display, Frame::from(root), scene_budget())
        .unwrap();
    assert_eq!((progress.prepared, progress.installed), (1, 1));
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    let entity = scene.entity(root);
    let handle = scene.mesh_handle(entity);
    let gpu_mesh = scene.assets.get(&handle).unwrap();
    assert_indexed_cube(
        gpu_mesh,
        record(&display, root).payload().unwrap().blocks().quads(),
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

fn assert_indexed_cube(gpu_mesh: &Mesh, quads: &[mesh::BlockQuad]) {
    let positions = gpu_mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap();
    let normals = gpu_mesh
        .attribute(Mesh::ATTRIBUTE_NORMAL)
        .unwrap()
        .as_float3()
        .unwrap();
    assert_eq!(positions.len(), 24);
    let indices: Vec<_> = gpu_mesh.indices().unwrap().iter().collect();
    assert_eq!(indices.len(), 36);
    for (quad, corners) in quads.iter().zip(indices.chunks_exact(6)) {
        let [u, v] = quad.axes();
        let [width, height] = quad.size();
        for (&index, [du, dv]) in corners.iter().zip([
            [0.0, 0.0],
            [width, 0.0],
            [width, height],
            [0.0, 0.0],
            [width, height],
            [0.0, height],
        ]) {
            let mut point = quad.origin();
            point[u] += du;
            point[v] += dv;
            let expected = (bevy_math::DVec3::from_array(point) * 0.5)
                .as_vec3()
                .to_array();
            assert_eq!(
                positions[index].map(f32::to_bits),
                expected.map(f32::to_bits)
            );
            let expected = bevy_math::IVec3::from_array(quad.face().normal())
                .as_vec3()
                .to_array();
            assert_eq!(normals[index].map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

// 方块列变化触发cube重建而液体列变化仍可复用同一结果。
#[test]
fn block_column_changes_rebuild_cubes_while_liquid_changes_reuse_results() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let baseline = [ColumnVersion::BASELINE; 3];
    let original = confirmed_view(
        root,
        &fixture.content,
        1,
        baseline,
        &[[8, 8, 8]],
        LiquidId(0),
    );
    let mut display = fixture.display(root, &original);
    let old = record(&display, root).clone();
    let old_quads = old.payload().unwrap().blocks().quads().to_vec();

    let block_changed = confirmed_view(
        root,
        &fixture.content,
        2,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
        &[[9, 8, 8]],
        LiquidId(0),
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&block_changed))
        .unwrap();
    await_record(&mut display, root, &block_changed);
    let changed = record(&display, root);
    assert!(changed.ticket().value() > old.ticket().value());
    assert_ne!(changed.payload().unwrap().blocks().quads(), old_quads);
    assert!(changed.sources().matches(|key| block_changed.snapshot(key)));

    let liquid_changed = confirmed_view(
        root,
        &fixture.content,
        3,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::from_commit(CommitSeq::new(3)),
        ],
        &[[9, 8, 8]],
        LiquidId(1),
    );
    let ticket = changed.ticket();
    let quads = changed.payload().unwrap().blocks().quads().to_vec();
    display
        .set_targets(
            DisplayGroupId(0),
            root,
            &[root],
            Arc::clone(&liquid_changed),
        )
        .unwrap();
    assert_eq!(record(&display, root).ticket(), ticket);
    display
        .advance(DisplayBudget {
            results: 8,
            requests: 8,
        })
        .unwrap();
    assert_eq!(display.stats().in_flight, 0);
    assert_eq!(record(&display, root).ticket(), ticket);
    assert_eq!(
        record(&display, root).payload().unwrap().blocks().quads(),
        quads
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 移除方块后撤销实体并按移除预算回收cube网格资产。
#[test]
fn removed_blocks_retire_entities_and_reclaim_cube_assets_within_budget() {
    let fixture = Fixture::new();
    let root = key([0; 3]);
    let original = confirmed_view(
        root,
        &fixture.content,
        1,
        [ColumnVersion::BASELINE; 3],
        &[[8, 8, 8]],
        LiquidId(0),
    );
    let mut display = fixture.display(root, &original);
    let mut scene = SceneFixture::new(&display);
    scene
        .advance(&display, Frame::from(root), scene_budget())
        .unwrap();
    let entity = scene.entity(root);
    let mesh = scene.mesh_handle(entity);
    assert!(scene.assets.get(&mesh).is_some());

    let removed = confirmed_view(
        root,
        &fixture.content,
        2,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(2)),
            ColumnVersion::BASELINE,
        ],
        &[],
        LiquidId(0),
    );
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&removed))
        .unwrap();
    await_record(&mut display, root, &removed);
    let progress = scene
        .advance(&display, Frame::from(root), scene_budget())
        .unwrap();
    assert_eq!(progress.installed, 1);
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&mesh).is_some());
    assert_eq!(scene.scene.stats().retired, 1);
    let progress = scene
        .advance(
            &display,
            Frame::from(root),
            SceneBudget {
                removals: 1,
                ..scene_budget()
            },
        )
        .unwrap();
    assert_eq!(progress.removed, 1);
    assert!(scene.assets.get(&mesh).is_none());
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
