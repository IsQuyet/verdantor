use std::sync::Arc;

use bevy_mesh::Mesh3d;
use bevy_pbr::MeshMaterial3d;
use render::{NaturalScene, SceneBudget, SceneLimits, SceneProgress, ShadingMode, TerrainMaterial};
use space::Frame;
use terrain_display::DisplayGroupId;

use super::fixtures::{
    Fixture, MODES, SceneFixture, await_meshes, budget, count, key, upload_bytes,
};

// 周转区满时停止派活；旧目标作废只在实际回报消费后释放预留。
#[test]
fn preparation_window_holds_capacity_until_an_invalid_result_is_consumed() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let roots = [key(0), key(1)];
    let mut display = fixture.display(&view, &roots);
    let bytes = upload_bytes(&display, roots[0]);
    assert_eq!(upload_bytes(&display, roots[1]), bytes);
    let frame = Frame::from(roots[0]);
    let mut scene = SceneFixture::new(&display, 2);
    scene.scene = NaturalScene::new(
        &display,
        ShadingMode::Geometry,
        SceneLimits {
            max_meshes: count(2),
            max_asset_bytes: count(2 * bytes),
            max_prepared_bytes: count(bytes),
        },
    );
    let dispatched = scene.advance_frame(&display, frame, budget()).unwrap();
    assert_eq!(dispatched, SceneProgress::default());
    assert_eq!(scene.scene.stats().packing, 1);
    assert_eq!(scene.scene.stats().preparation_bytes, bytes);
    crate::support::wait_packing_reports(|| scene.scene.stats());
    display
        .set_targets(DisplayGroupId(0), roots[1], &roots[1..], Arc::clone(&view))
        .unwrap();
    scene
        .advance_frame(&display, frame, SceneBudget::default())
        .unwrap();
    assert_eq!(scene.scene.stats().packing_reports, 1);
    assert_eq!(scene.scene.stats().preparation_bytes, bytes);
    assert!(scene.assets.is_empty());

    let discarded = scene.advance_frame(&display, frame, budget()).unwrap();
    assert_eq!(discarded.installed, 0);
    assert_eq!(scene.scene.stats().packing, 1);
    crate::support::wait_packing_reports(|| scene.scene.stats());
    let adopted = scene.advance_frame(&display, frame, budget()).unwrap();
    assert_eq!(adopted.installed, 1);
    assert_eq!(adopted.uploaded_bytes, bytes);
    assert_eq!(scene.scene.stats().preparation_bytes, 0);
    assert_eq!(scene.scene.stats().visible_meshes, 1);
    let _ = scene.entity(roots[1]);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 重开时即使场景还未安装任何资产，也要消费旧世界已经排队的打包回报。
#[test]
fn retirement_waits_for_packing_reports_even_without_installed_assets() {
    use bevy_ecs::{prelude::Commands, world::CommandQueue};
    use render::SceneAssets;

    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let display = fixture.display(&view, &[key(0)]);
    let mut scene = SceneFixture::new(&display, 1);
    let frame = Frame::from(key(0));
    let dispatched = scene.advance_frame(&display, frame, budget()).unwrap();
    assert_eq!(dispatched.installed, 0);
    assert_eq!(scene.scene.stats().packing, 1);
    crate::support::wait_packing_reports(|| scene.scene.stats());
    let mut queue = CommandQueue::default();
    let mut commands = Commands::new(&mut queue, &scene.world);
    let mut retirement = scene.scene.begin_retirement(&mut commands);
    let mut assets = SceneAssets {
        meshes: &mut scene.assets,
        materials: &mut scene.materials,
        buffers: &mut scene.buffers,
        images: &mut scene.images,
    };
    assert!(
        !retirement
            .advance(&mut assets, &mut scene.resources, &mut commands, 0)
            .unwrap()
    );
    assert!(
        retirement
            .advance(&mut assets, &mut scene.resources, &mut commands, 1)
            .unwrap()
    );
    assert!(assets.meshes.is_empty());
    assert!(assets.buffers.is_empty());
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 三种模式的单资源槽都只准备一次且须回收旧资源才能继续。
#[test]
fn single_asset_slot_blocks_repeated_preparation_until_old_assets_are_reclaimed() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0), key(1)], mode);
        let mut scene = SceneFixture::new(&display, 1);
        let frame = Frame::from(key(0));
        let first = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((first.prepared, first.installed), (2, 1));
        assert_eq!(scene.scene.stats().blocked, 1);
        let old_entity = scene.entity(key(0));
        let old_handle = scene.handle(old_entity);
        for _ in 0..4 {
            assert_eq!(
                scene.advance(&display, frame, budget()).unwrap(),
                SceneProgress::default()
            );
        }

        display
            .set_targets(DisplayGroupId(0), key(1), &[key(1)], Arc::clone(&view))
            .unwrap();
        let retired = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!(retired, SceneProgress::default());
        assert!(scene.world.get_entity(old_entity).is_err());
        assert!(scene.assets.get(&old_handle).is_some());
        let stats = scene.scene.stats();
        assert_eq!(
            (
                stats.visible_meshes,
                stats.meshes,
                stats.retired,
                stats.blocked
            ),
            (0, 1, 1, 1)
        );
        for _ in 0..4 {
            assert_eq!(
                scene.advance(&display, frame, budget()).unwrap(),
                SceneProgress::default()
            );
        }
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
        assert!(scene.assets.get(&old_handle).is_none());
        assert_eq!(scene.scene.stats().meshes, 0);

        let installed = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((installed.prepared, installed.installed), (1, 1));
        let new_entity = scene.entity(key(1));
        assert!(scene.world.get::<Mesh3d>(new_entity).is_some());
        assert_eq!(scene.scene.stats().blocked, 0);
        assert_eq!(scene.assets.len(), 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式上传额度不足都不逐帧重算而在额度增大后继续。
#[test]
fn insufficient_upload_budget_blocks_until_the_budget_increases() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let display = fixture.display_mode(&view, &[key(0)], mode);
        let required = upload_bytes(&display, key(0));
        assert!(required > 0);
        let mut scene = SceneFixture::new(&display, 1);
        let frame = Frame::from(key(0));
        let insufficient = SceneBudget {
            upload_bytes: required - 1,
            ..budget()
        };
        let first = scene.advance(&display, frame, insufficient).unwrap();
        assert_eq!((first.prepared, first.installed), (1, 0));
        assert_eq!(scene.scene.stats().blocked, 1);
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.assets.len(), 0);
        for _ in 0..4 {
            assert_eq!(
                scene.advance(&display, frame, insufficient).unwrap(),
                SceneProgress::default()
            );
        }

        let progress = scene
            .advance(
                &display,
                frame,
                SceneBudget {
                    upload_bytes: required,
                    ..budget()
                },
            )
            .unwrap();

        assert_eq!((progress.prepared, progress.installed), (1, 1));
        assert_eq!(progress.uploaded_bytes, required);
        assert_eq!(scene.scene.stats().asset_bytes, required);
        assert_eq!(scene.scene.stats().blocked, 0);
        assert_eq!(scene.assets.len(), 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三种模式的当帧剩余额度不足都保留一个准备结果跨帧采用。
#[test]
fn remaining_frame_budget_keeps_one_prepared_result_for_the_next_frame() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let display = fixture.display_mode(&view, &[key(0), key(1)], mode);
        let required = upload_bytes(&display, key(0));
        assert!(required > 0);
        assert_eq!(upload_bytes(&display, key(1)), required);
        let mut scene = SceneFixture::new(&display, 2);
        let frame = Frame::from(key(0));
        let one_mesh_per_frame = SceneBudget {
            upload_bytes: required,
            ..budget()
        };

        let first = scene.advance(&display, frame, one_mesh_per_frame).unwrap();

        assert_eq!((first.prepared, first.installed), (2, 1));
        assert_eq!(first.uploaded_bytes, required);
        assert!(scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().blocked, 0);
        assert_eq!(scene.assets.len(), 1);
        scene
            .advance(&display, frame, SceneBudget::default())
            .unwrap();
        assert!(scene.scene.stats().pending);

        let next = scene.advance(&display, frame, one_mesh_per_frame).unwrap();

        assert_eq!((next.prepared, next.installed), (0, 1));
        assert_eq!(next.uploaded_bytes, required);
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().visible_meshes, 2);
        assert_eq!(scene.assets.len(), 2);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 单资产槽替换先撤旧再按预算回收且不会永久等待双份容量。
#[test]
fn single_asset_slot_replacement_retires_then_reclaims_before_installing() {
    for mode in MODES {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let frame = Frame::from(key(0));
        let mut scene = SceneFixture::new(&display, 1);
        scene.advance(&display, frame, budget()).unwrap();
        let old_entity = scene.entity(key(0));
        let old_mesh = scene.handle(old_entity);
        let old_material = scene
            .world
            .get::<MeshMaterial3d<TerrainMaterial>>(old_entity)
            .unwrap()
            .0
            .clone();
        let updated = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&updated))
            .unwrap();
        await_meshes(&mut display, &[key(0)]);
        let new_bytes = upload_bytes(&display, key(0));
        let waiting = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((waiting.prepared, waiting.installed), (1, 0));
        assert!(scene.world.get_entity(old_entity).is_err());
        assert!(scene.scene.stats().pending);
        assert_eq!(
            (
                scene.scene.stats().visible_meshes,
                scene.scene.stats().meshes,
                scene.scene.stats().retired
            ),
            (0, 1, 1)
        );
        for _ in 0..3 {
            assert_eq!(
                scene.advance(&display, frame, budget()).unwrap(),
                SceneProgress::default()
            );
        }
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
            (installed.prepared, installed.removed, installed.installed),
            (0, 1, 1)
        );
        assert!(!scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().asset_bytes, new_bytes);
        assert!(scene.assets.get(&old_mesh).is_none());
        assert!(scene.materials.get(&old_material).is_none());
        assert_eq!(
            (
                scene.assets.len(),
                scene.materials.len(),
                scene.buffers.len(),
                scene.images.len()
            ),
            (1, 1, 4, 1)
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 字节容量只够一组时也能回收同key旧组后安装而不要求双份字节。
#[test]
fn single_group_byte_capacity_reclaims_the_old_group_before_installing() {
    for mode in [MODES[0], MODES[1]] {
        let fixture = Fixture::new();
        let view = fixture.view(8, 1, 1);
        let mut display = fixture.display_mode(&view, &[key(0)], mode);
        let bytes = upload_bytes(&display, key(0));
        let mut scene = SceneFixture::new(&display, 2);
        scene.scene = NaturalScene::new(
            &display,
            ShadingMode::Geometry,
            SceneLimits {
                max_meshes: count(2),
                max_asset_bytes: count(bytes),
                max_prepared_bytes: count(bytes),
            },
        );
        let frame = Frame::from(key(0));
        scene.advance(&display, frame, budget()).unwrap();
        let old_entity = scene.entity(key(0));
        let old = scene.handle(old_entity);
        let updated = fixture.view(12, 2, 1);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&updated))
            .unwrap();
        await_meshes(&mut display, &[key(0)]);
        assert_eq!(upload_bytes(&display, key(0)), bytes);
        let waiting = scene.advance(&display, frame, budget()).unwrap();
        assert_eq!((waiting.prepared, waiting.installed), (1, 0));
        assert!(scene.scene.stats().pending);
        assert_eq!(scene.scene.stats().asset_bytes, bytes);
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
            (installed.prepared, installed.removed, installed.installed),
            (0, 1, 1)
        );
        assert_eq!(scene.scene.stats().asset_bytes, bytes);
        assert!(scene.assets.get(&old).is_none());
        assert_eq!(scene.scene.stats().meshes, 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 已撤旧的替换pending取消后整组资源及共享来源都能回收。
#[test]
fn cancelled_pending_replacement_reclaims_asset_groups_and_shared_sources() {
    let fixture = Fixture::new();
    let view = fixture.view(8, 1, 1);
    let mut display = fixture.display(&view, &[key(0)]);
    let frame = Frame::from(key(0));
    let mut scene = SceneFixture::new(&display, 1);
    scene.advance(&display, frame, budget()).unwrap();
    let updated = fixture.view(12, 2, 1);
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&updated))
        .unwrap();
    await_meshes(&mut display, &[key(0)]);
    scene.advance(&display, frame, budget()).unwrap();
    assert!(scene.scene.stats().pending);
    display.remove_group(DisplayGroupId(0)).unwrap();
    scene
        .advance(
            &display,
            frame,
            SceneBudget {
                removals: 1,
                ..SceneBudget::default()
            },
        )
        .unwrap();
    assert!(!scene.scene.stats().pending);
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
            scene.resources.content_count(),
            scene.resources.asset_bytes()
        ),
        (0, 0)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
