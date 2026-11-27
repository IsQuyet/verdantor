use std::{
    ffi::OsString,
    path::PathBuf,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{prelude::*, window::PrimaryWindow};
use host::ServerExitReason;
use mesh::NaturalMethod;
use render::{DisplayMesh, NaturalChunk, NaturalScene, NaturalView, ShadingMode};
use replica::{ClientSession, GroupId};
use space::{ChunkKey, ChunkRange, SpaceId};

use crate::{
    camera::FlyCamera,
    config::{ContentInput, Options, ViewDistance, window_title},
    runtime::ClientRuntime,
    startup::start_with_step_terrain,
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::*,
    waiting::WaitGuard,
};

// App 正常结束后将任务域关闭凭证交给池外调用者完成等待。
#[test]
fn normal_app_drop_transfers_shutdown_receipt_outside_the_pool() {
    let (runtime, completed) = empty_runtime(false);
    let mut app = App::new();
    app.insert_resource(runtime);
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none());
    assert!(report.smoke_complete);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
}

// 会话和场景均缺席时跳过在位世界的工作，应用仍处理正常退出。
#[test]
fn a_frame_without_a_world_keeps_exit_available() {
    let (runtime, completed) = empty_runtime(false);
    let mut app = App::new();
    app.insert_resource(runtime)
        .init_resource::<ButtonInput<KeyCode>>();
    app.world_mut().spawn((
        Window {
            focused: true,
            ..default()
        },
        PrimaryWindow,
    ));
    crate::runtime::install(&mut app);
    app.add_systems(
        Update,
        (|| panic!("缺少会话时仍推进了世界导航")).in_set(crate::runtime::ClientWork::Navigate),
    );

    app.update();
    assert!(app.should_exit().is_none());
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Escape);
    app.update();
    assert_eq!(app.should_exit(), Some(AppExit::Success));

    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none());
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
}

// 应用展开后仍能在资源析构之外取得并等待关闭凭证。
#[test]
fn app_unwinding_preserves_the_shutdown_receipt_for_external_waiting() {
    let (runtime, completed) = empty_runtime(true);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut app = App::new();
        app.insert_resource(runtime);
        panic!("模拟应用层故障");
    }));
    assert!(outcome.is_err());
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
}

fn assert_mesher_title(app: &mut App, mode: NaturalView) {
    let mut windows = app
        .world_mut()
        .query_filtered::<&Window, With<PrimaryWindow>>();
    let tool = crate::edit_tool::EditTool::Cell.label();
    assert_eq!(
        windows.single(app.world()).unwrap().title,
        format!("{} — {tool}", window_title(mode))
    );
}

// 正式系统按热键切换三种真实显示载荷，并保持已确认世界的身份。
#[test]
fn hotkeys_switch_real_display_payloads_and_preserve_the_confirmed_world() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let parsed = Options::parse(["--mesher", "cubes"].map(OsString::from))
        .unwrap()
        .unwrap();
    let options = lifecycle_options(parsed.mesher);
    assert_eq!(options.shading, ShadingMode::Content);
    assert_eq!(options.view_distance.radius(), 1);
    assert_eq!(options.view_distance.display_chunks(), 27);
    assert_eq!(options.view_distance.input_chunks(), 125);
    let (mut app, host, completed) = headless_options(&options);
    await_position(&mut app, [0; 3]);
    await_mode(&mut app, NaturalView::RawCubes);
    assert_scene_assets(&mut app, NaturalView::RawCubes);
    let confirmed = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    let released_view = Arc::downgrade(&confirmed);
    let released_content = Arc::downgrade(confirmed.chunks().next().unwrap().data().content());
    // 从 cubes 启动，覆盖三种模式之间全部六个有向切换。
    for (key, mode) in [
        (
            KeyCode::Digit1,
            NaturalView::Surface(NaturalMethod::SurfaceNets),
        ),
        (
            KeyCode::Digit2,
            NaturalView::Surface(NaturalMethod::MarchingCubes),
        ),
        (KeyCode::Digit3, NaturalView::RawCubes),
        (
            KeyCode::Digit2,
            NaturalView::Surface(NaturalMethod::MarchingCubes),
        ),
        (
            KeyCode::Digit1,
            NaturalView::Surface(NaturalMethod::SurfaceNets),
        ),
        (KeyCode::Digit3, NaturalView::RawCubes),
    ] {
        let old_groups = scene_groups(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.release(key);
            input.clear();
        }
        assert_eq!(
            app.world()
                .resource::<ClientRuntime>()
                .display()
                .unwrap()
                .mode(),
            mode
        );
        assert_mesher_title(&mut app, mode);
        assert!(
            old_groups
                .iter()
                .all(|group| app.world().get_entity(group.entity).is_err())
        );
        await_mode(&mut app, mode);
        assert_scene_assets(&mut app, mode);
        for group in old_groups {
            assert_reclaimed_group(app.world(), &group);
        }
        let current = app
            .world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed();
        assert!(Arc::ptr_eq(&confirmed, current));
    }
    host.request_stop();
    drop((confirmed, app));
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(released_view.upgrade().is_none());
    assert!(released_content.upgrade().is_none());
}

// 正式冒烟装配发生断开即失败，保留原会话身份并完整移交关闭凭证。
#[test]
fn smoke_disconnect_exits_before_accepting_a_replacement_session() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse(["--smoke-frames", "1"].map(OsString::from))
        .unwrap()
        .unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    let (mut app, host, completed) = headless_options(&options);
    let original = app.world().resource::<ClientSession>().id();
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    app.update();
    assert_eq!(app.world().resource::<ClientSession>().id(), original);
    assert!(app.should_exit().is_some_and(|exit| exit.is_error()));
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.as_ref().unwrap().contains("连续会话中断"));
    assert!(!report.smoke_complete);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 已知空范围允许计帧，无窗口测试不能伪造 GPU 回读成功。
#[test]
fn known_empty_range_reaches_capture_without_faking_gpu_readback() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse(
        [
            "--smoke-frames",
            "1",
            "--diagnostics",
            "--view-distance",
            "16",
        ]
        .map(OsString::from),
    )
    .unwrap()
    .unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    let (mut app, host, completed) = headless_options(&options);
    let mut cameras = app
        .world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>();
    cameras.single_mut(app.world_mut()).unwrap().translation = Vec3::new(0.0, 256.0, 0.0);
    let mut wait = WaitGuard::new("已知空范围截图阶段", LIFECYCLE_WAIT);
    loop {
        app.update();
        let mut captures = app
            .world_mut()
            .query::<&bevy::render::view::screenshot::Screenshot>();
        let count = captures.iter(app.world()).count();
        if wait.check(Instant::now(), wait_state(&app, count == 1), || {
            let world = app.world();
            format!(
                "captures={count} flow={:?}",
                world.resource::<ClientRuntime>().flow_snapshot(
                    world.resource::<ClientSession>(),
                    world.get_resource::<NaturalScene>(),
                ),
            )
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    let display = app
        .world()
        .resource::<ClientRuntime>()
        .display()
        .unwrap()
        .stats();
    assert_eq!(display.meshes, options.view_distance.display_chunks());
    assert_eq!(
        (display.in_flight, display.waiting, display.blocked),
        (0, 0, 0)
    );
    let scene = app.world().resource::<NaturalScene>().stats();
    assert_eq!(scene.visible_meshes, 0);
    assert_eq!(scene.asset_bytes, 0);
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(!report.smoke_complete, "没有 GPU 回读不能宣称图形冒烟通过");
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 相机移动时正式客户端沿同一订阅使用确认数据供给新场景，并回收离开范围的资源。
#[test]
fn camera_movement_updates_scenes_from_confirmed_data_in_the_same_subscription() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut app, host, completed) = headless(NaturalView::default());
    await_position(&mut app, [0; 3]);
    await_mode(&mut app, NaturalView::default());
    let (first, released_content) = {
        let session = app.world().resource::<ClientSession>();
        let confirmed = session.replica(GroupId(0)).unwrap().confirmed();
        (
            confirmed.subscription(),
            Arc::downgrade(confirmed.chunks().next().unwrap().data().content()),
        )
    };
    let old_groups = scene_groups(&mut app);
    let mut cameras = app
        .world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>();
    cameras.single_mut(app.world_mut()).unwrap().translation.x = 64.0;
    await_position(&mut app, [4, 0, 0]);
    await_mode(&mut app, NaturalView::default());
    let second = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .subscription();
    assert_eq!(first, second);
    let display_range = ChunkRange::around(
        ChunkKey::new(SpaceId(1), [4, 0, 0]).unwrap(),
        u64::try_from(
            app.world()
                .resource::<ClientRuntime>()
                .view_distance()
                .radius(),
        )
        .unwrap(),
    );
    let mut chunks = app.world_mut().query::<&NaturalChunk>();
    assert!(
        chunks
            .iter(app.world())
            .all(|chunk| display_range.contains(chunk.0))
    );
    let departed: Vec<_> = old_groups
        .into_iter()
        .filter(|group| !display_range.contains(group.key))
        .collect();
    assert!(!departed.is_empty());
    for group in departed {
        assert_reclaimed_group(app.world(), &group);
    }
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(released_content.upgrade().is_none());
}

fn confirmed_display_ticket(world: &World, key: ChunkKey) -> Option<render::DisplayTicket> {
    let display = world.resource::<ClientRuntime>().display()?;
    let confirmed = world
        .resource::<ClientSession>()
        .replica(GroupId(0))?
        .confirmed();
    let voxel::Lookup::Known(record) = display.displayed(key) else {
        return None;
    };
    let nonempty = match record.mesh().as_ref() {
        DisplayMesh::Surface(mesh) => !mesh.geometry().indices().is_empty(),
        DisplayMesh::RawCubes(mesh) => !mesh.geometry().indices().is_empty(),
    };
    (nonempty
        && record.sources().matches(|key| confirmed.snapshot(key))
        && display.issue(key).is_none())
    .then(|| record.ticket())
}

// 静止客户端实际丢弃后进入缺失等待，相同来源补齐保留显示票号并完成交接。
#[test]
fn stationary_discard_and_refill_reuse_the_confirmed_display() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let options = lifecycle_options(NaturalView::default());
    let (_, integrated) = start_with_step_terrain(&options).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    let discarded = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    await_client_checkpoint(&mut app, "中心区块的同源非空显示", |world| {
        confirmed_display_ticket(world, discarded).is_some()
    });
    let ticket = confirmed_display_ticket(app.world(), discarded).unwrap();
    assert_eq!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .discard(GroupId(0), vec![discarded]),
        Ok(1),
    );
    app.update();
    {
        let session = app.world().resource::<ClientSession>();
        let view = session.replica(GroupId(0)).unwrap().confirmed();
        assert!(matches!(
            view.snapshot(discarded),
            voxel::Lookup::NotResident
        ));
        let display = app.world().resource::<ClientRuntime>().display().unwrap();
        let voxel::Lookup::Known(record) = display.displayed(discarded) else {
            panic!("来源暂缺时保留可解释的旧显示");
        };
        assert_eq!(record.ticket(), ticket);
        assert_eq!(
            display.issue(discarded),
            Some(render::DisplayIssue::MissingInput { key: discarded })
        );
    }
    await_client_checkpoint(&mut app, "中心区块同源回填", |world| {
        confirmed_display_ticket(world, discarded).is_some()
    });
    assert_eq!(
        confirmed_display_ticket(app.world(), discarded),
        Some(ticket)
    );
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
