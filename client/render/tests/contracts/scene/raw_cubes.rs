use std::sync::Arc;

use render::{NaturalScene, SceneBudget, SceneLimits, SceneProgress, ShadingMode};
use space::Frame;
use terrain_display::{DisplayGroupId, NaturalView};

use super::fixtures::{
    Fixture, SceneFixture, await_meshes, budget, count, key, record, upload_bytes,
};

// 原始格盒撤销目标会丢弃其准备结果且重订阅必须重新准备。
#[test]
fn raw_cube_target_removal_discards_preparation_and_resubscription_prepares_again() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let roots = [key(0), key(1)];
    let mut display = fixture.display_mode(&view, &roots, NaturalView::RawCubes);
    let required = upload_bytes(&display, key(0));
    let mut scene = SceneFixture::new(&display, 2);
    let frame = Frame::from(key(0));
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
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&view))
        .unwrap();

    assert_eq!(
        scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap(),
        SceneProgress::default()
    );
    assert!(!scene.scene.stats().pending);
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    assert_eq!(scene.scene.stats().retired, 0);
    assert_eq!(scene.assets.len(), 1);
    assert_eq!(scene.handle(entity), handle);
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0), key(1)],
            Arc::clone(&view),
        )
        .unwrap();
    await_meshes(&mut display, &roots);
    let next = scene.advance(&display, frame, budget()).unwrap();
    assert_eq!((next.prepared, next.installed), (1, 1));
    assert_eq!(scene.entity(key(0)), entity);
    assert_eq!(scene.scene.stats().visible_meshes, 2);
    assert_eq!(scene.assets.len(), 2);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒生成上下文变化会撤实体并丢弃尚未上传的准备结果。
#[test]
fn raw_cube_context_changes_retire_entities_and_discard_pending_uploads() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let roots = [key(0), key(1)];
    let mut display = fixture.display_mode(&view, &roots, NaturalView::RawCubes);
    let required = upload_bytes(&display, key(0));
    let mut scene = SceneFixture::new(&display, 2);
    let frame = Frame::from(key(0));
    scene
        .advance(
            &display,
            frame,
            SceneBudget {
                upload_bytes: required,
                ..budget()
            },
        )
        .unwrap();
    assert!(scene.scene.stats().pending);
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let redefined = fixture.view(12, 2, 2);
    display
        .set_targets(
            DisplayGroupId(0),
            key(0),
            &[key(0), key(1)],
            Arc::clone(&redefined),
        )
        .unwrap();

    scene
        .advance(&display, frame, SceneBudget::default())
        .unwrap();

    assert!(!scene.scene.stats().pending);
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
    assert_eq!(scene.scene.stats().asset_bytes, required);
    await_meshes(&mut display, &roots);
    let next = scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..budget()
            },
        )
        .unwrap();
    assert_eq!((next.removed, next.prepared, next.installed), (1, 2, 2));
    assert!(scene.assets.get(&handle).is_none());
    assert_eq!(scene.scene.stats().visible_meshes, 2);
    assert_eq!(scene.scene.stats().retired, 0);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒场景字节容量包含待回收资源且不足时不逐帧重算。
#[test]
fn raw_cube_scene_byte_limits_include_retired_assets_and_block_repeated_work() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display_mode(&view, &[key(0), key(1)], NaturalView::RawCubes);
    let required = upload_bytes(&display, key(0));
    assert_eq!(upload_bytes(&display, key(1)), required);
    let mut scene = SceneFixture::new(&display, 2);
    scene.scene = NaturalScene::new(
        &display,
        ShadingMode::Geometry,
        SceneLimits {
            max_meshes: count(2),
            max_asset_bytes: count(required),
            max_prepared_bytes: count(2 * required),
        },
    );
    let frame = Frame::from(key(0));
    let first = scene.advance(&display, frame, budget()).unwrap();
    assert_eq!((first.prepared, first.installed), (2, 1));
    assert_eq!(scene.scene.stats().blocked, 1);
    assert_eq!(scene.scene.stats().asset_bytes, required);
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    display
        .set_targets(DisplayGroupId(0), key(1), &[key(1)], Arc::clone(&view))
        .unwrap();
    scene.advance(&display, frame, budget()).unwrap();
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.scene.stats().asset_bytes, required);
    assert_eq!(scene.scene.stats().retired, 1);
    for _ in 0..4 {
        assert_eq!(
            scene.advance(&display, frame, budget()).unwrap(),
            SceneProgress::default()
        );
    }
    let next = scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..budget()
            },
        )
        .unwrap();
    assert_eq!((next.removed, next.prepared, next.installed), (1, 1, 1));
    assert!(scene.assets.get(&handle).is_none());
    assert_eq!(scene.scene.stats().asset_bytes, required);
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    assert_eq!(scene.scene.stats().retired, 0);
    assert_eq!(scene.scene.stats().blocked, 0);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒已知空结果不分配占位资源并按预算回收此前非空资源。
#[test]
fn known_empty_raw_cubes_retire_nonempty_assets_and_reclaim_within_budget() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display_mode(&view, &[key(0)], NaturalView::RawCubes);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    scene.advance(&display, frame, budget()).unwrap();
    let entity = scene.entity(key(0));
    let handle = scene.handle(entity);
    let bytes = scene.scene.stats().asset_bytes;
    let empty = fixture.view(0, 2, 1);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&empty))
        .unwrap();
    await_meshes(&mut display, &[key(0)]);
    assert!(
        record(&display, key(0))
            .payload()
            .unwrap()
            .mesh()
            .raw_cubes()
            .unwrap()
            .geometry()
            .indices()
            .is_empty()
    );
    let installed = scene.advance(&display, frame, budget()).unwrap();
    assert_eq!(
        (
            installed.prepared,
            installed.installed,
            installed.uploaded_bytes
        ),
        (1, 1, 0)
    );
    assert!(scene.world.get_entity(entity).is_err());
    assert!(scene.assets.get(&handle).is_some());
    assert_eq!(scene.assets.len(), 1);
    assert_eq!(scene.scene.stats().visible_meshes, 0);
    assert_eq!(scene.scene.stats().retired, 1);
    assert_eq!(scene.scene.stats().asset_bytes, bytes);
    assert_eq!(
        scene.advance(&display, frame, budget()).unwrap(),
        SceneProgress::default()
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
    assert_eq!(scene.assets.len(), 0);
    assert_eq!(
        (scene.scene.stats().meshes, scene.scene.stats().asset_bytes),
        (0, 0)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
