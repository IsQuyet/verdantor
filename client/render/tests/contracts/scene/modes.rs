use std::sync::Arc;

use bevy_mesh::Mesh;
use render::{SceneBudget, SceneProgress};
use space::Frame;
use terrain_display::DisplayGroupId;
use world_state::ContextStatus;

use super::fixtures::{
    Fixture, MODES, SceneFixture, await_meshes, budget, key, prepared_geometry, record,
    subset_view, upload_bytes,
};

// 三种模式切换立即撤下旧实体并丢弃旧载荷的准备结果。
#[test]
fn mode_changes_retire_old_entities_and_discard_prepared_payloads() {
    for [old_mode, new_mode] in [
        [MODES[0], MODES[1]],
        [MODES[1], MODES[2]],
        [MODES[2], MODES[0]],
    ] {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let roots = [key(0), key(1)];
        let mut display = fixture.display_mode(&view, &roots, old_mode);
        let mut scene = SceneFixture::new(&display, 2);
        let frame = Frame::from(key(0));
        let required = upload_bytes(&display, key(0));
        assert_eq!(upload_bytes(&display, key(1)), required);
        let first = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert!(scene.scene.stats().pending);
        let old_entity = scene.entity(key(0));
        let old_handle = scene.handle(old_entity);
        display.set_mode(new_mode).unwrap();
        scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap();
        let stats = scene.scene.stats();
        assert_eq!(stats.visible_meshes, 0);
        assert_eq!(stats.retired, 1);
        assert_eq!((stats.meshes, stats.asset_bytes), (1, required));
        assert!(!stats.pending);
        assert!(scene.world.get_entity(old_entity).is_err());
        assert!(scene.assets.get(&old_handle).is_some());
        await_meshes(&mut display, &roots);
        let installed = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    removals: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!(
            (installed.removed, installed.prepared, installed.installed),
            (1, 2, 2)
        );
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.scene.stats().retired, 0);
        assert!(!scene.scene.stats().pending);
        assert!(scene.assets.get(&old_handle).is_none());
        assert_eq!(scene.assets.len(), 2);
        for root in roots {
            let current = record(&display, root);
            assert_eq!(current.mode(), new_mode);
            let expected = prepared_geometry(current);
            let entity = scene.entity(root);
            let handle = scene.handle(entity);
            let actual = scene.assets.get(&handle).unwrap();
            assert_eq!(
                actual.attribute(Mesh::ATTRIBUTE_POSITION),
                expected.mesh().attribute(Mesh::ATTRIBUTE_POSITION)
            );
            assert_eq!(
                actual.attribute(Mesh::ATTRIBUTE_NORMAL),
                expected.mesh().attribute(Mesh::ATTRIBUTE_NORMAL)
            );
            assert_eq!(
                actual.indices().unwrap().iter().collect::<Vec<_>>(),
                expected
                    .mesh()
                    .indices()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>()
            );
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式都先安装仍适用的准备结果，再追上更新的 CPU 结果。
#[test]
fn compatible_prepared_results_install_before_newer_cpu_results_in_all_modes() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let roots = [key(0), key(1)];
        let mut display = fixture.display_mode(&view, &roots, mode);
        let old = record(&display, key(1)).clone();
        let expected_old = prepared_geometry(&old);
        let required = upload_bytes(&display, key(0));
        assert_eq!(upload_bytes(&display, key(1)), required);
        let frame = Frame::from(key(0));
        let mut scene = SceneFixture::new(&display, 2);
        let first = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert!(scene.scene.stats().pending);
        let updated = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &roots, Arc::clone(&updated))
            .unwrap();
        await_meshes(&mut display, &roots);
        let current = record(&display, key(1)).clone();
        assert!(current.ticket().value() > old.ticket().value());
        let old_sources = old.payload().unwrap().mesh().sources();
        assert_eq!(
            old_sources.context_status(|key| updated.snapshot(key)),
            ContextStatus::Compatible
        );
        assert!(!old_sources.matches(|key| updated.snapshot(key)));
        let expected_new = prepared_geometry(&current);
        assert_ne!(
            expected_old.mesh().attribute(Mesh::ATTRIBUTE_POSITION),
            expected_new.mesh().attribute(Mesh::ATTRIBUTE_POSITION)
        );
        // GPU 还没显示过较新票号。先安装已准备的适用结果，不因 CPU 已追新而反复丢弃上传工作。
        let adopted = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    updates: 1,
                    ..budget()
                },
            )
            .unwrap();
        assert_eq!((adopted.prepared, adopted.installed), (0, 1));
        assert!(!scene.scene.stats().pending);
        let entity = scene.entity(key(1));
        let handle = scene.handle(entity);
        for attribute in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
            assert_eq!(
                scene.assets.get(&handle).unwrap().attribute(attribute),
                expected_old.mesh().attribute(attribute)
            );
        }
        let catch_up = SceneBudget {
            removals: 2,
            ..budget()
        };
        let [first, second] =
            [catch_up; 2].map(|budget| scene.advance(&display, frame, budget).unwrap());
        assert_eq!(
            (
                first.prepared + second.prepared,
                first.installed + second.installed
            ),
            (2, 2)
        );
        let current_entity = scene.entity(key(1));
        let current_handle = scene.handle(current_entity);
        assert_ne!(current_handle, handle);
        assert!(scene.world.get_entity(entity).is_err());
        for attribute in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
            assert_eq!(
                scene
                    .assets
                    .get(&current_handle)
                    .unwrap()
                    .attribute(attribute),
                expected_new.mesh().attribute(attribute)
            );
        }
        assert_eq!(
            scene.advance(&display, frame, budget()).unwrap(),
            SceneProgress::default()
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 来源暂时不完整时可以保留已经显示的旧资产，但不能继续安装先前准备的结果。
#[test]
fn missing_inputs_drop_pending_assets_until_the_view_is_complete() {
    for mode in MODES {
        let fixture = Fixture::new();
        let full = fixture.view(8, 1, 1);
        let roots = [key(0), key(1)];
        let mut display = fixture.display_mode(&full, &roots, mode);
        let mut scene = SceneFixture::new(&display, 2);
        let required = upload_bytes(&display, key(0));
        let first = scene
            .advance(
                &display,
                Frame::from(key(0)),
                SceneBudget {
                    updates: 2,
                    upload_bytes: required,
                    removals: 0,
                },
            )
            .unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert!(scene.scene.stats().pending);
        let original = scene.entity(key(0));
        let partial = subset_view(&fixture, &full, key(2));
        display
            .set_targets(DisplayGroupId(0), key(0), &roots, Arc::clone(&partial))
            .unwrap();
        let progress = scene
            .advance(&display, Frame::from(key(0)), budget())
            .unwrap();
        assert_eq!(progress, SceneProgress::default());
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().visible_meshes, 1);
        assert_eq!(scene.entity(key(0)), original);
        display
            .set_targets(DisplayGroupId(0), key(0), &roots, Arc::clone(&full))
            .unwrap();
        let restored = scene
            .advance(&display, Frame::from(key(0)), budget())
            .unwrap();
        assert_eq!((restored.prepared, restored.installed), (1, 1));
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.entity(key(0)), original);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}
