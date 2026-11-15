use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use host::{ServerExitReason, ServerHandle};
use mesh::NaturalMethod;
use rayon::ThreadPoolBuilder;
use render::{DisplayLimits, NaturalChunk, NaturalDisplay, NaturalScene, SceneLimits};
use replica::{ClientSession, GroupId, install_client};
use space::{ChunkKey, Frame, SpaceId};
use world_state::{RunEpoch, WorldId, WorldRun};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::Options,
    runtime::{ClientRuntime, ShutdownReport},
    startup::{Integrated, start},
};

fn empty_runtime() -> (ClientRuntime, mpsc::Receiver<ShutdownReport>) {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let display = NaturalDisplay::new(
        run,
        Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
        DisplayLimits {
            max_targets: NonZeroUsize::MIN,
            max_in_flight: NonZeroUsize::MIN,
            max_input_bytes: NonZeroUsize::MIN,
            max_meshes: NonZeroUsize::MIN,
            max_mesh_bytes: NonZeroUsize::MIN,
        },
    );
    ClientRuntime::new(display, None)
}

#[test]
fn 正常_app结束将任务域关闭凭证移交池外等待() {
    let (runtime, completed) = empty_runtime();
    let mut app = App::new();
    app.insert_resource(runtime);
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none());
    assert!(report.smoke_complete);
    assert!(report.shutdown.wait().unwrap().fault.is_none());
}

#[test]
fn 应用展开后仍能取回关闭凭证而不在资源析构里等待() {
    let (runtime, completed) = empty_runtime();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut app = App::new();
        app.insert_resource(runtime);
        panic!("模拟应用层故障");
    }));
    assert!(outcome.is_err());
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.shutdown.wait().unwrap().fault.is_none());
}

fn headless() -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    let options = Options {
        packs: vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base")],
        smoke_frames: None,
        mesher: mesh::NaturalMethod::default(),
    };
    let Integrated {
        session,
        display,
        host,
        threads,
    } = start(&options).unwrap();
    let bevy_workers = bevy::tasks::IoTaskPool::get().thread_num()
        + bevy::tasks::AsyncComputeTaskPool::get().thread_num()
        + bevy::tasks::ComputeTaskPool::get().thread_num();
    assert_eq!(bevy_workers, threads.bevy);
    let scene = NaturalScene::new(
        &display,
        Handle::<StandardMaterial>::default(),
        SceneLimits {
            max_meshes: NonZeroUsize::try_from(crate::config::DISPLAY_CHUNKS).unwrap(),
            max_mesh_bytes: NonZeroUsize::try_from(128_usize * 1024 * 1024).unwrap(),
        },
    );
    let (runtime, completed) = ClientRuntime::new(display, None);
    let mut app = App::new();
    app.insert_resource(runtime);
    app.insert_resource(scene);
    app.insert_resource(Assets::<Mesh>::default());
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(CameraFrame(Frame::from(
        ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
    )));
    app.world_mut().spawn((FlyCamera, Transform::default()));
    install_client(&mut app, session).unwrap();
    crate::runtime::install(&mut app);
    (app, host, completed)
}

fn await_position(app: &mut App, serial: u64, minimum_x: i64) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        app.update();
        let session = app.world().resource::<ClientSession>();
        let replica = session.replica(GroupId(0)).unwrap();
        let confirmed = replica.confirmed().subscription().serial().get() == serial
            && replica.confirmed().len() == crate::config::INPUT_CHUNKS;
        let mut query = app.world_mut().query::<&NaturalChunk>();
        if confirmed
            && query
                .iter(app.world())
                .any(|chunk| chunk.0.coords()[0] >= minimum_x)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "正式客户端系统没有完成区域移动和场景提交"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn await_method(app: &mut App, method: NaturalMethod) {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        app.update();
        let mut query = app.world_mut().query::<(&NaturalChunk, &Mesh3d)>();
        let world = app.world();
        let display = world.resource::<ClientRuntime>().display().unwrap();
        let assets = world.resource::<Assets<Mesh>>();
        let ready = world
            .resource::<NaturalScene<StandardMaterial>>()
            .stats()
            .visible_meshes
            > 0
            && query.iter(world).all(|(chunk, handle)| {
                let voxel::Lookup::Known(record) = display.displayed(chunk.0) else {
                    return false;
                };
                if record.mesh().method() != method {
                    return false;
                }
                let expected = render::prepare_natural_mesh(record.mesh().geometry()).unwrap();
                assets.get(&handle.0).is_some_and(|actual| {
                    actual.attribute(Mesh::ATTRIBUTE_POSITION)
                        == expected.mesh().attribute(Mesh::ATTRIBUTE_POSITION)
                })
            });
        if ready {
            break;
        }
        assert!(Instant::now() < deadline, "正式系统未完成提取方式切换");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn 正式系统按热键切换同一确认世界且立即撤下旧方式实体() {
    let (mut app, host, completed) = headless();
    await_position(&mut app, 1, 0);
    let confirmed = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    for (key, method) in [
        (KeyCode::Digit2, NaturalMethod::MarchingCubes),
        (KeyCode::Digit1, NaturalMethod::SurfaceNets),
    ] {
        let mut query = app
            .world_mut()
            .query_filtered::<Entity, With<NaturalChunk>>();
        let old_entities: Vec<_> = query.iter(app.world()).collect();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            app.world()
                .resource::<ClientRuntime>()
                .display()
                .unwrap()
                .method(),
            method
        );
        assert!(
            old_entities
                .into_iter()
                .all(|entity| app.world().get_entity(entity).is_err())
        );
        await_method(&mut app, method);
        let current = app
            .world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed();
        assert!(Arc::ptr_eq(&confirmed, current));
    }
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(report.shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

#[test]
fn 正式客户端系统通过确认数据随相机移动供给和替换场景() {
    let (mut app, host, completed) = headless();
    await_position(&mut app, 1, 0);
    let first = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .subscription();
    let mut cameras = app
        .world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>();
    cameras.single_mut(app.world_mut()).unwrap().translation.x = 64.0;
    await_position(&mut app, 2, 4);
    let second = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .subscription();
    assert_ne!(first, second);
    let mut chunks = app.world_mut().query::<&NaturalChunk>();
    assert!(
        chunks
            .iter(app.world())
            .all(|chunk| (2..=6).contains(&chunk.0.coords()[0]))
    );
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(report.shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
