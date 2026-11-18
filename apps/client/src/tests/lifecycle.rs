use std::{
    collections::HashSet,
    ffi::OsString,
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

use bevy::{
    asset::Asset,
    prelude::*,
    reflect::structs::Struct,
    render::{render_resource::WgpuLimits, storage::ShaderBuffer},
    window::PrimaryWindow,
};
use host::{ServerExitReason, ServerHandle};
use mesh::NaturalMethod;
use rayon::ThreadPoolBuilder;
use render::{
    ContentGpuAssets, ContentGpuLimits, DisplayLimits, DisplayMesh, NaturalChunk, NaturalDisplay,
    NaturalScene, NaturalView, SceneLimits, ShadingMode, TerrainMaterial, TerrainResources,
    prepare_terrain_mesh,
};
use replica::{ClientSession, GroupId, install_client};
use space::{ChunkKey, Frame, SpaceId};
use world_state::{RunEpoch, WorldId, WorldRun};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::{
        CONTENT_GPU_BYTES, CONTENT_GPU_VERSIONS, ContentInput, Options, SCENE_ASSET_BYTES,
        window_title,
    },
    runtime::{ClientRuntime, ShutdownReport},
    startup::{Integrated, start},
};

// 正式客户端共用进程级 Bevy 工作池。重型集成用例逐个占用这份环境，
// 避免同时装配多个完整客户端争抢同一池而误触单阶段等待上限。
static APPLICATION_RUN: Mutex<()> = Mutex::new(());

fn empty_runtime(diagnostics: bool) -> (ClientRuntime, mpsc::Receiver<ShutdownReport>) {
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
            max_build_bytes: NonZeroUsize::MIN,
            max_meshes: NonZeroUsize::MIN,
            max_mesh_bytes: NonZeroUsize::MIN,
        },
    );
    let mut options = Options::parse([]).unwrap().unwrap();
    options.diagnostics = diagnostics;
    ClientRuntime::new(display, &options)
}

#[test]
fn 正常_app结束将任务域关闭凭证移交池外等待() {
    let (runtime, completed) = empty_runtime(false);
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
    let (runtime, completed) = empty_runtime(true);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut app = App::new();
        app.insert_resource(runtime);
        panic!("模拟应用层故障");
    }));
    assert!(outcome.is_err());
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.shutdown.wait().unwrap().fault.is_none());
}

fn gpu_limits() -> ContentGpuLimits {
    // Headless 只验证资源计划与生命周期，不创建或冒充实际 RenderDevice。
    ContentGpuLimits::new(
        NonZeroUsize::new(CONTENT_GPU_BYTES).unwrap(),
        NonZeroUsize::new(CONTENT_GPU_VERSIONS).unwrap(),
        &WgpuLimits::default(),
    )
    .unwrap()
}

fn headless(mesher: NaturalView) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    let options = Options {
        content: ContentInput::Packs(vec![
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
        ]),
        smoke_frames: None,
        // 快速生命周期回归显式使用32m，不借用产品的128m默认值。
        view_distance: crate::config::ViewDistance::new(32.0).unwrap(),
        mesher,
        shading: ShadingMode::Content,
        ..Options::parse([]).unwrap().unwrap()
    };
    headless_options(&options)
}

fn headless_options(options: &Options) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    let Integrated {
        session,
        display,
        host,
        threads,
    } = start(options).unwrap();
    let bevy_workers = bevy::tasks::IoTaskPool::get().thread_num()
        + bevy::tasks::AsyncComputeTaskPool::get().thread_num()
        + bevy::tasks::ComputeTaskPool::get().thread_num();
    assert_eq!(bevy_workers, threads.bevy);
    let scene = NaturalScene::new(
        &display,
        options.shading,
        SceneLimits {
            max_meshes: NonZeroUsize::new(options.view_distance.display_chunks()).unwrap(),
            max_asset_bytes: NonZeroUsize::new(SCENE_ASSET_BYTES).unwrap(),
        },
    );
    let (runtime, completed) = ClientRuntime::new(display, options);
    let mut app = App::new();
    app.insert_resource(runtime);
    app.insert_resource(scene);
    app.insert_resource(Assets::<Mesh>::default());
    app.insert_resource(Assets::<TerrainMaterial>::default());
    app.insert_resource(Assets::<ShaderBuffer>::default());
    app.insert_resource(Assets::<Image>::default());
    app.insert_resource(TerrainResources::new(gpu_limits()));
    app.insert_resource(ButtonInput::<KeyCode>::default());
    app.insert_resource(CameraFrame(Frame::from(
        ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
    )));
    app.world_mut().spawn((FlyCamera, Transform::default()));
    app.world_mut().spawn((
        Window {
            title: window_title(options.mesher),
            ..default()
        },
        PrimaryWindow,
    ));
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
            && replica.confirmed().len()
                == app
                    .world()
                    .resource::<ClientRuntime>()
                    .view_distance()
                    .input_chunks();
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

fn await_mode(app: &mut App, mode: NaturalView) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        app.update();
        let mut query = app
            .world_mut()
            .query::<(&NaturalChunk, &Mesh3d, &MeshMaterial3d<TerrainMaterial>)>();
        let world = app.world();
        let display = world.resource::<ClientRuntime>().display().unwrap();
        let meshes = world.resource::<Assets<Mesh>>();
        let materials = world.resource::<Assets<TerrainMaterial>>();
        let confirmed = world
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed();
        let nonempty = confirmed
            .chunks()
            .filter(|snapshot| match display.displayed(snapshot.key()) {
                voxel::Lookup::Known(record) => match record.mesh().as_ref() {
                    DisplayMesh::Surface(surface) => !surface.geometry().indices().is_empty(),
                    DisplayMesh::RawCubes(raw) => !raw.geometry().indices().is_empty(),
                },
                voxel::Lookup::NotResident => false,
            })
            .count();
        let cpu = display.stats();
        let scene = world.resource::<NaturalScene>().stats();
        let ready = cpu.meshes
            == world
                .resource::<ClientRuntime>()
                .view_distance()
                .display_chunks()
            && cpu.in_flight == 0
            && cpu.waiting == 0
            && cpu.blocked == 0
            && nonempty > 0
            && scene.visible_meshes == nonempty
            && scene.meshes == nonempty
            && scene.retired == 0
            && !scene.pending
            && scene.blocked == 0
            && query.iter(world).count() == nonempty
            && query.iter(world).all(|(chunk, mesh, material)| {
                matches!(
                    display.displayed(chunk.0),
                    voxel::Lookup::Known(record) if record.mesh().mode() == mode
                ) && meshes.get(&mesh.0).is_some()
                    && materials.get(&material.0).is_some()
            });
        if ready {
            assert_scene_assets(app, mode);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "正式系统未完成显示模式切换和资产组回收"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn terrain_binding<'a, A: Asset>(material: &'a TerrainMaterial, name: &str) -> &'a Handle<A> {
    // 只在测试中检查已绑定的私有资源，不为测试扩大生产接口。
    material
        .extension
        .field(name)
        .unwrap()
        .try_downcast_ref::<Handle<A>>()
        .unwrap()
}

#[expect(
    clippy::too_many_lines,
    reason = "同一正式资产组需联合核对冻结来源、几何、材质绑定与逻辑计费"
)]
fn assert_scene_assets(app: &mut App, mode: NaturalView) {
    let mut query = app
        .world_mut()
        .query::<(&NaturalChunk, &Mesh3d, &MeshMaterial3d<TerrainMaterial>)>();
    let world = app.world();
    let display = world.resource::<ClientRuntime>().display().unwrap();
    let meshes = world.resource::<Assets<Mesh>>();
    let materials = world.resource::<Assets<TerrainMaterial>>();
    let buffers = world.resource::<Assets<ShaderBuffer>>();
    let images = world.resource::<Assets<Image>>();
    let resources = world.resource::<TerrainResources>();
    let confirmed = world
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed();
    let content = confirmed.chunks().next().unwrap().data().content();
    let mut expected_images = Assets::<Image>::default();
    let mut expected_buffers = Assets::<ShaderBuffer>::default();
    let expected_content = Arc::new(
        ContentGpuAssets::plan(Arc::clone(content), ShadingMode::Content, &gpu_limits())
            .unwrap()
            .install(&mut expected_images, &mut expected_buffers),
    );
    assert_eq!(resources.content_count(), 1);
    assert_eq!(resources.asset_bytes(), expected_content.asset_bytes());
    assert!(resources.asset_bytes() <= CONTENT_GPU_BYTES);
    assert_eq!(images.len(), 1);
    let actual_image = images.iter().next().unwrap().1;
    let expected_image = expected_images.iter().next().unwrap().1;
    assert_eq!(
        actual_image.texture_descriptor.size,
        expected_image.texture_descriptor.size
    );
    assert_eq!(
        actual_image.texture_descriptor.mip_level_count,
        expected_image.texture_descriptor.mip_level_count
    );
    assert_eq!(
        actual_image.texture_descriptor.format,
        expected_image.texture_descriptor.format
    );
    assert_eq!(actual_image.data, expected_image.data);

    let (_, _, first_material) = query.iter(world).next().unwrap();
    let first_material = materials.get(&first_material.0).unwrap();
    let shared_image = terrain_binding::<Image>(first_material, "image");
    assert!(images.get(shared_image).is_some());
    let shared_buffers = ["surfaces", "naturals", "hard_neighbors"]
        .map(|name| (name, terrain_binding::<ShaderBuffer>(first_material, name)));
    let mut buffer_ids = HashSet::new();
    let mut actual_tables: Vec<_> = shared_buffers
        .iter()
        .map(|(_, handle)| {
            assert!(buffer_ids.insert(handle.id()));
            buffers.get(*handle).unwrap().cast_slice::<u8>().unwrap()
        })
        .collect();
    let mut expected_tables: Vec<_> = expected_buffers
        .iter()
        .map(|(_, buffer)| buffer.cast_slice::<u8>().unwrap())
        .collect();
    actual_tables.sort_unstable();
    expected_tables.sort_unstable();
    assert_eq!(actual_tables, expected_tables);

    let mut asset_bytes = 0;
    for (chunk, mesh, material) in query.iter(world) {
        let voxel::Lookup::Known(record) = display.displayed(chunk.0) else {
            panic!("场景实体没有对应的显示载荷");
        };
        let payload = record.mesh();
        assert!(Arc::ptr_eq(payload.sources().content(), content));
        assert!(payload.sources().matches(|key| confirmed.snapshot(key)));
        match (mode, payload.as_ref()) {
            (NaturalView::Surface(method), DisplayMesh::Surface(surface)) => {
                assert_eq!(surface.method(), method);
                assert!(payload.raw_cubes().is_none());
                assert_eq!(
                    surface.geometry().vertices().len(),
                    record.materials().len()
                );
            }
            (NaturalView::RawCubes, DisplayMesh::RawCubes(raw)) => {
                assert!(payload.surface().is_none());
                assert_eq!(raw.geometry().vertices().len(), raw.materials().len());
                assert_eq!(raw.materials().len(), record.materials().len());
            }
            _ => panic!("显示模式与真实载荷不符：{mode:?}，{payload:?}"),
        }
        let expected =
            prepare_terrain_mesh(record, Arc::clone(&expected_content), SCENE_ASSET_BYTES).unwrap();
        let actual = meshes.get(&mesh.0).unwrap();
        assert_eq!(expected.key(), chunk.0);
        assert_eq!(
            actual.primitive_topology(),
            expected.mesh().primitive_topology()
        );
        assert_eq!(
            actual.attributes().count(),
            expected.mesh().attributes().count()
        );
        for (attribute, values) in expected.mesh().attributes() {
            assert_eq!(
                actual.attribute(attribute.id),
                Some(values),
                "{mode:?} 的 {attribute:?} 与真实材质网格不符"
            );
        }
        assert_eq!(
            actual.get_index_buffer_bytes(),
            expected.mesh().get_index_buffer_bytes()
        );
        asset_bytes += expected.asset_bytes();
        let material = materials.get(&material.0).unwrap();
        assert_eq!(terrain_binding::<Image>(material, "image"), shared_image);
        for (name, shared) in shared_buffers {
            assert_eq!(terrain_binding::<ShaderBuffer>(material, name), shared);
        }
        let influences = terrain_binding::<ShaderBuffer>(material, "influences");
        assert!(
            buffer_ids.insert(influences.id()),
            "每个不可变资产组必须绑定自己的权重 buffer"
        );
        assert!(
            !buffers
                .get(influences)
                .unwrap()
                .cast_slice::<u8>()
                .unwrap()
                .is_empty()
        );
    }
    let stats = world.resource::<NaturalScene>().stats();
    assert_eq!(meshes.len(), stats.meshes);
    assert_eq!(materials.len(), stats.meshes);
    assert_eq!(buffers.len(), buffer_ids.len());
    assert_eq!(stats.asset_bytes, asset_bytes);
    assert!(stats.asset_bytes <= SCENE_ASSET_BYTES);
}

struct SceneAssetGroup {
    key: ChunkKey,
    entity: Entity,
    mesh: Handle<Mesh>,
    material: Handle<TerrainMaterial>,
    influences: Handle<ShaderBuffer>,
}

fn scene_groups(app: &mut App) -> Vec<SceneAssetGroup> {
    let mut query = app.world_mut().query::<(
        Entity,
        &NaturalChunk,
        &Mesh3d,
        &MeshMaterial3d<TerrainMaterial>,
    )>();
    let world = app.world();
    let materials = world.resource::<Assets<TerrainMaterial>>();
    query
        .iter(world)
        .map(|(entity, chunk, mesh, material)| SceneAssetGroup {
            key: chunk.0,
            entity,
            mesh: mesh.0.clone(),
            material: material.0.clone(),
            influences: terrain_binding::<ShaderBuffer>(
                materials.get(&material.0).unwrap(),
                "influences",
            )
            .clone(),
        })
        .collect()
}

fn assert_reclaimed_group(world: &World, group: &SceneAssetGroup) {
    assert!(world.get_entity(group.entity).is_err());
    assert!(world.resource::<Assets<Mesh>>().get(&group.mesh).is_none());
    assert!(
        world
            .resource::<Assets<TerrainMaterial>>()
            .get(&group.material)
            .is_none()
    );
    assert!(
        world
            .resource::<Assets<ShaderBuffer>>()
            .get(&group.influences)
            .is_none()
    );
}

#[test]
fn 正式系统按热键互切三种真实载荷且不替换确认世界() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let options = Options::parse(["--mesher", "cubes"].map(OsString::from))
        .unwrap()
        .unwrap();
    assert_eq!(options.shading, ShadingMode::Content);
    let (mut app, host, completed) = headless(options.mesher);
    await_position(&mut app, 1, 0);
    await_mode(&mut app, NaturalView::RawCubes);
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
        let mut windows = app
            .world_mut()
            .query_filtered::<&Window, With<PrimaryWindow>>();
        assert_eq!(
            windows.single(app.world()).unwrap().title,
            window_title(mode)
        );
        assert!(
            old_groups
                .iter()
                .all(|group| app.world().get_entity(group.entity).is_err())
        );
        await_mode(&mut app, mode);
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
    drop(confirmed);
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(report.shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(released_view.upgrade().is_none());
    assert!(released_content.upgrade().is_none());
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
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        app.update();
        let mut captures = app
            .world_mut()
            .query::<&bevy::render::view::screenshot::Screenshot>();
        if captures.iter(app.world()).count() == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "完整空范围未能进入独立的截图验收阶段"
        );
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
    assert!(report.shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

#[test]
fn 正式客户端系统通过确认数据随相机移动供给和替换场景() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut app, host, completed) = headless(NaturalView::default());
    await_position(&mut app, 1, 0);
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
    await_position(&mut app, 2, 4);
    await_mode(&mut app, NaturalView::default());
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
    let departed: Vec<_> = old_groups
        .into_iter()
        .filter(|group| group.key.coords()[0] < 2)
        .collect();
    assert!(!departed.is_empty());
    for group in departed {
        assert_reclaimed_group(app.world(), &group);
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
    assert!(released_content.upgrade().is_none());
}
