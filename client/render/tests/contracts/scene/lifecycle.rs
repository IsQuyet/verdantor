use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy_camera::primitives::Aabb;
use bevy_math::Vec3;
use bevy_mesh::Mesh;
use bevy_pbr::MeshMaterial3d;
use bevy_transform::components::Transform;
use render::{
    SceneBudget, SceneError, SceneProgress, SceneStats, TerrainMaterial, chunk_translation,
};
use replica::ViewChangeScope;
use space::Frame;
use terrain_display::{DisplayBudget, DisplayGroupId, NaturalDisplay};
use voxel::Lookup;
use world_state::ContextStatus;

use super::fixtures::{
    Fixture, MODES, SceneFixture, await_meshes, budget, display_limits, key, record, run,
    upload_bytes,
};

// 换参考系只更新标准实体变换而不改变票号和网格资源。
#[test]
fn reanchoring_updates_transforms_and_preserves_tickets_and_mesh_assets() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 2);
    let original_frame = Frame::from(key(0));
    let first = scene.advance(&display, original_frame, budget()).unwrap();
    assert_eq!((first.prepared, first.installed), (1, 1));
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let ticket = record(&display, key(0)).ticket();
    let before = scene.world.get::<Transform>(entity).unwrap().translation;
    let material_handle = scene
        .world
        .get::<MeshMaterial3d<TerrainMaterial>>(entity)
        .unwrap()
        .0
        .clone();
    assert!(scene.materials.get(&material_handle).is_some());

    let shifted = Frame::from(key(2));
    let progress = scene.advance(&display, shifted, budget()).unwrap();

    assert_eq!(progress, SceneProgress::default());
    assert_eq!(record(&display, key(0)).ticket(), ticket);
    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(scene.handle(entity), handle);
    assert_eq!(scene.assets.len(), 1);
    let after = scene.world.get::<Transform>(entity).unwrap().translation;
    assert_ne!(before, after);
    assert_eq!(after, chunk_translation(shifted, key(0)).unwrap());
    assert_eq!(
        scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(entity)
            .unwrap()
            .0,
        material_handle
    );
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.resources.content_count(), 1);
}

// 同区域新几何在三种模式都原子更换资产组并移除旧包围盒。
#[test]
fn new_geometry_atomically_replaces_asset_groups_and_removes_old_bounds() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let mut scene = SceneFixture::new(&display, 2);
        let frame = Frame::from(key(0));
        scene.advance(&display, frame, budget()).unwrap();
        let entity = scene.entity(key(0));
        let handle = scene.handle(entity);
        let ticket = record(&display, key(0)).ticket();
        let old_positions = scene
            .assets
            .get(&handle)
            .unwrap()
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .clone();
        scene
            .world
            .entity_mut(entity)
            .insert(Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0)));
        let old_material = scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(entity)
            .unwrap()
            .0
            .clone();
        let changed = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&changed))
            .unwrap();
        await_meshes(&mut display, &[key(0)]);

        let progress = scene.advance(&display, frame, budget()).unwrap();

        assert_eq!(record(&display, key(0)).mode(), mode);
        assert_ne!(record(&display, key(0)).ticket(), ticket);
        assert_eq!((progress.prepared, progress.installed), (1, 1));
        assert_eq!(scene.entity(key(0)), entity);
        let current_handle = scene.handle(entity);
        assert_ne!(current_handle, handle);
        assert_eq!(scene.assets.len(), 2);
        assert_eq!(scene.materials.len(), 2);
        assert_eq!(scene.buffers.len(), 5);
        assert_eq!(scene.scene.stats().retired, 1);
        assert_eq!(scene.resources.content_count(), 1);
        assert!(scene.world.get::<Aabb>(entity).is_none());
        assert_eq!(
            scene
                .assets
                .get(&handle)
                .unwrap()
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap(),
            &old_positions
        );
        assert_ne!(
            scene
                .assets
                .get(&current_handle)
                .unwrap()
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap(),
            &old_positions
        );
        let current_material = scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(entity)
            .unwrap()
            .0
            .clone();
        assert_ne!(current_material, old_material);
        assert!(scene.materials.get(&old_material).is_some());
        let reclaimed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..SceneBudget::default()
                },
            )
            .unwrap();
        assert_eq!(reclaimed.removed, 1);
        assert!(scene.assets.get(&handle).is_none());
        assert!(scene.materials.get(&old_material).is_none());
        assert!(scene.assets.get(&current_handle).is_some());
        assert!(scene.materials.get(&current_material).is_some());
        assert_eq!(scene.buffers.len(), 4);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式撤销目标都立即撤实体但资源计费直到显式释放。
#[test]
fn target_removal_retires_entities_and_charges_assets_until_reclaimed() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let mut scene = SceneFixture::new(&display, 1);
        let frame = Frame::from(key(0));
        scene.advance(&display, frame, budget()).unwrap();
        let entity = scene.entity(key(0));
        let handle = scene.handle(entity);
        let bytes = scene.scene.stats().asset_bytes;
        assert!(bytes > 0);
        assert_eq!(bytes, upload_bytes(&display, key(0)));
        display.remove_group(DisplayGroupId(0)).unwrap();

        let progress = scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap();

        assert_eq!(progress, SceneProgress::default());
        assert!(scene.world.get_entity(entity).is_err());
        assert!(scene.assets.get(&handle).is_some());
        assert_eq!(
            scene.scene.stats(),
            SceneStats {
                visible_meshes: 0,
                meshes: 1,
                asset_bytes: bytes,
                retired: 1,
                pending: false,
                packing: 0,
                packing_reports: 0,
                prepared: 0,
                preparation_bytes: 0,
                blocked: 0,
            }
        );
        let reclaimed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..SceneBudget::default()
                },
            )
            .unwrap();
        assert_eq!(reclaimed.removed, 1);
        assert!(scene.assets.get(&handle).is_none());
        assert_eq!(scene.assets.len(), 0);
        assert_eq!(
            (scene.scene.stats().meshes, scene.scene.stats().asset_bytes),
            (0, 0)
        );
        assert_eq!(scene.scene.stats().retired, 0);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 列版本前进保留旧实体而生成上下文变化立即撤下旧实体。
#[test]
fn column_advances_keep_entities_and_context_changes_retire_them_immediately() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let old_record = record(&display, key(0)).clone();
    let newer_columns = fixture.view(12, 2, 1);
    assert!(
        !old_record
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .matches(|key| newer_columns.snapshot(key))
    );
    assert_eq!(
        old_record
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .context_status(|key| newer_columns.snapshot(key)),
        ContextStatus::Compatible
    );
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0)],
            Arc::clone(&newer_columns),
        )
        .unwrap();

    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();

    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(record(&display, key(0)).ticket(), old_record.ticket());
    assert_eq!(scene.scene.stats().retired, 0);
    let new_generation = fixture.view(12, 3, 2);
    assert_eq!(
        old_record
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .context_status(|key| new_generation.snapshot(key)),
        ContextStatus::Changed
    );
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0)],
            Arc::clone(&new_generation),
        )
        .unwrap();

    let progress = scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();

    assert_eq!(progress, SceneProgress::default());
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
}

// scene 全扫复核自己仍持有的旧 manifest，CPU 已安装新结果后旧实体仍须及时失效。
#[test]
fn scene_rechecks_retained_sources_after_cpu_record_has_advanced() {
    let fixture = Fixture::new();
    let first = fixture.view(8, 1, 1);
    let mut display = fixture.display(&first, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let first_ticket = record(&display, key(0)).ticket();
    let next = fixture.view(12, 2, 1);
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &next,
            &ViewChangeScope::Keys([key(0)].into()),
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while record(&display, key(0)).ticket() == first_ticket {
        display
            .advance(DisplayBudget {
                results: 8,
                requests: 8,
            })
            .unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    let redefined = fixture.view(12, 3, 2);
    display
        .apply_view_changes(DisplayGroupId(0), &redefined, &ViewChangeScope::Reset)
        .unwrap();
    assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();
    assert!(scene.world.get_entity(entity).is_err());
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
}

// 场景票号生命周期归属原显示实例，同一世界运行的其他实例访问会报告 WrongDisplay 并保持已有场景。
#[test]
fn scene_rejects_another_display_instance_in_the_same_world_run() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0)]);
    let other = NaturalDisplay::new(run(), Arc::clone(&fixture.pool), display_limits());
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let stats = scene.scene.stats();

    let result = scene.advance(&other, frame, SceneBudget::default());

    assert_eq!(result, Err(SceneError::WrongDisplay));
    assert_eq!(scene.scene.stats(), stats);
    assert!(scene.world.get_entity(entity).is_ok());
    assert_eq!(scene.assets.len(), 1);
}

// 换参考系存在不可表达区域时不提交任何部分重定位。
#[test]
fn failed_reanchoring_preserves_all_entity_transforms() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0), key(1)]);
    let before_frame = Frame::from(key(0));
    let invalid_frame = Frame::from(key((1_i64 << 26) + 1));
    for round in 0..64 {
        let mut scene = SceneFixture::new(&display, 2);
        scene.advance(&display, before_frame, budget()).unwrap();
        let entities = [scene.entity(key(0)), scene.entity(key(1))];
        let before =
            entities.map(|entity| scene.world.get::<Transform>(entity).unwrap().translation);
        let result = scene.advance(&display, invalid_frame, SceneBudget::default());
        assert_eq!(
            result,
            Err(SceneError::Space(space::SpaceError::LocalOutOfRange))
        );
        scene
            .advance(&display, before_frame, SceneBudget::default())
            .unwrap();
        for (entity, position) in entities.into_iter().zip(before) {
            assert_eq!(
                scene.world.get::<Transform>(entity).unwrap().translation,
                position,
                "第 {round} 次目录排列在失败后留下了部分新参考系变换"
            );
        }
    }
}

#[test]
fn scene_keeps_uninstalled_input_and_rebuilds_a_taken_payload_for_a_new_scene() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let root = key(0);
    let frame = Frame::from(root);
    let mut display = fixture.display(&view, &[root]);
    let original = record(&display, root).ticket();
    let mut scene = SceneFixture::new(&display, 1);
    let budget = budget();
    let dispatched = scene
        .advance_effects(&display, frame, budget)
        .unwrap()
        .apply(&mut display);
    assert_eq!(dispatched.installed, 0);
    crate::support::wait_packing_reports(|| scene.scene.stats());
    let blocked = scene
        .advance_effects(
            &display,
            frame,
            SceneBudget {
                upload_bytes: 0,
                ..budget
            },
        )
        .unwrap()
        .apply(&mut display);
    assert_eq!(blocked.installed, 0);
    assert!(record(&display, root).payload().is_some());
    scene
        .advance_effects(&display, frame, budget)
        .unwrap()
        .apply(&mut display);
    crate::support::wait_packing_reports(|| scene.scene.stats());
    let installed = scene
        .advance_effects(&display, frame, budget)
        .unwrap()
        .apply(&mut display);
    assert_eq!(installed.installed, 1);
    assert!(record(&display, root).payload().is_none());
    let entity = scene.entity(root);
    let original_asset = scene.assets.get(&scene.handle(entity)).unwrap().clone();
    drop(scene);

    let mut replacement = SceneFixture::new(&display, 1);
    let requested = replacement
        .advance_effects(&display, frame, budget)
        .unwrap()
        .apply(&mut display);
    assert_eq!(requested.installed, 0);
    assert_eq!(
        display
            .advance(DisplayBudget {
                requests: 1,
                results: 0
            })
            .unwrap()
            .submitted,
        1
    );
    await_meshes(&mut display, &[root]);
    let rebuilt = record(&display, root);
    assert!(rebuilt.ticket().value() > original.value());
    assert!(rebuilt.payload().is_some());
    replacement
        .advance_effects(&display, frame, budget)
        .unwrap()
        .apply(&mut display);
    crate::support::wait_packing_reports(|| replacement.scene.stats());
    let installed = replacement
        .advance_effects(&display, frame, budget)
        .unwrap()
        .apply(&mut display);
    assert_eq!(installed.installed, 1);
    assert!(record(&display, root).payload().is_none());
    let entity = replacement.entity(root);
    let rebuilt_asset = replacement.assets.get(&replacement.handle(entity)).unwrap();
    assert_eq!(
        rebuilt_asset.get_index_buffer_bytes(),
        original_asset.get_index_buffer_bytes()
    );
    assert_eq!(
        rebuilt_asset.attributes().count(),
        original_asset.attributes().count()
    );
    for (attribute, data) in original_asset.attributes() {
        assert_eq!(rebuilt_asset.attribute(attribute.id), Some(data));
    }
}
