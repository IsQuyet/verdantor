use std::{
    collections::HashSet,
    ffi::OsString,
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use bevy::{
    asset::Asset, prelude::*, reflect::structs::Struct, render::storage::ShaderBuffer,
    window::PrimaryWindow,
};
use host::{ServerExitReason, ServerHandle};
use mesh::NaturalMethod;
use rayon::ThreadPoolBuilder;
use render::{
    ContentGpuAssets, DisplayLimits, DisplayMesh, NaturalChunk, NaturalDisplay, NaturalScene,
    NaturalView, ShadingMode, TerrainMaterial, TerrainResources, prepare_terrain_mesh,
};
use replica::{ClientSession, GroupId, SyncState};
use space::{CELL_EDGE_METERS, CHUNK_EDGE_U8, ChunkKey, ChunkRange, SpaceId};
use world_state::{RunEpoch, WorldId, WorldRun};

use crate::{
    camera::FlyCamera,
    config::{
        CONTENT_GPU_BYTES, ContentInput, Options, SCENE_ASSET_BYTES, ViewDistance,
        required_input_halo_chunks, window_title,
    },
    runtime::{ClientRuntime, ShutdownReport},
    startup::{start, start_with_step_terrain},
};

use super::{
    headless::{
        APPLICATION_RUN, MemoryInventory, gpu_limits, headless_integrated, settled_memory_inventory,
    },
    waiting::{WaitGuard, WaitState},
};

const LIFECYCLE_WAIT: Duration = Duration::from_secs(30);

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

fn headless(mesher: NaturalView) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    headless_options(&lifecycle_options(mesher))
}

fn lifecycle_options(mesher: NaturalView) -> Options {
    Options {
        content: ContentInput::Packs(vec![
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
        ]),
        smoke_frames: None,
        // 一层显示范围覆盖跨块移动与回填；输入仍由正式边带合同完整扩展。
        view_distance: ViewDistance::new(f64::from(CHUNK_EDGE_U8) * CELL_EDGE_METERS).unwrap(),
        mesher,
        shading: ShadingMode::Content,
        ..Options::parse([]).unwrap().unwrap()
    }
}

fn headless_options(options: &Options) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    headless_integrated(App::new(), options, start(options).unwrap().1)
}

#[track_caller]
fn await_position(app: &mut App, center: [i64; 3]) {
    let radius = u64::try_from(
        app.world()
            .resource::<ClientRuntime>()
            .view_distance()
            .radius(),
    )
    .unwrap()
    .checked_add(u64::from(required_input_halo_chunks()))
    .unwrap();
    let center_key = ChunkKey::new(SpaceId(1), center).unwrap();
    let keys: Vec<_> = ChunkRange::around(center_key, radius).keys().collect();
    let mut wait = WaitGuard::new("区域确认与场景出现", LIFECYCLE_WAIT);
    loop {
        app.update();
        let mut query = app.world_mut().query::<&NaturalChunk>();
        let world = app.world();
        let session = world.resource::<ClientSession>();
        let replica = session.replica(GroupId(0)).unwrap();
        let view = replica.confirmed();
        let missing = keys
            .iter()
            .filter(|&&key| !matches!(view.snapshot(key), voxel::Lookup::Known(_)))
            .count();
        // 同一订阅允许分批进入，必须等待目标三轴目录完整，不能将旧视图同数量误判为移动完成。
        let confirmed = view.subscription() == replica.subscription()
            && replica.state() == SyncState::Following
            && view.len() == keys.len()
            && missing == 0;
        let visible = query.iter(world).count();
        let position_visible = query
            .iter(world)
            .any(|chunk| chunk.0.coords()[0] >= center[0]);
        if wait.check(Instant::now(), wait_state(app, confirmed && position_visible), || {
            format!(
                "center={center:?} expected={} confirmed={} missing={missing} state={:?} subscription={:?} adopted={:?} visible={visible} position_visible={position_visible} flow={:?}",
                keys.len(),
                view.len(),
                replica.state(),
                replica.subscription(),
                view.subscription(),
                world.resource::<ClientRuntime>().flow_snapshot(session, world.get_resource::<NaturalScene>()),
            )
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

#[track_caller]
fn await_mode(app: &mut App, mode: NaturalView) {
    let mut wait = WaitGuard::new("显示模式与资产回收", LIFECYCLE_WAIT);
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
        if wait.check(Instant::now(), wait_state(app, ready), || {
            format!(
                "mode={mode:?} nonempty={nonempty} cpu={cpu:?} scene={scene:?} flow={:?}",
                world.resource::<ClientRuntime>().flow_snapshot(
                    world.resource::<ClientSession>(),
                    Some(world.resource::<NaturalScene>()),
                ),
            )
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

#[track_caller]
fn await_client_checkpoint(app: &mut App, label: &'static str, ready: impl Fn(&World) -> bool) {
    let mut wait = WaitGuard::new(label, LIFECYCLE_WAIT);
    loop {
        let world = app.world();
        if wait.check(Instant::now(), wait_state(app, ready(world)), || {
            world.resource::<ClientRuntime>().flow_snapshot(
                world.resource::<ClientSession>(),
                world.get_resource::<NaturalScene>(),
            )
        }) {
            return;
        }
        app.update();
        thread::sleep(Duration::from_millis(1));
    }
}

fn wait_state(app: &App, ready: bool) -> WaitState {
    if let Some(exit) = app.should_exit() {
        return WaitState::Failed(format!("应用已退出：{exit:?}"));
    }
    let session = app.world().resource::<ClientSession>();
    if let replica::ConnectionStatus::Failed(fault) = session.status() {
        return WaitState::Failed(format!("连接故障：{fault:?}"));
    }
    match app.world().resource::<ClientRuntime>().display() {
        None => WaitState::Failed("显示域已退出".to_owned()),
        Some(display) => match display.fault() {
            Some(fault) => WaitState::Failed(format!("显示域故障：{fault:?}")),
            None if ready => WaitState::Ready,
            None => WaitState::Pending,
        },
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

// 同一运行中真正换会话，从空确认重建且复用来源未变的全部网格和场景资产。
#[test]
fn reconnecting_on_the_same_host_preserves_unchanged_meshes_and_assets() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (mut app, host, completed) = headless_options(&options);
    await_position(&mut app, [0; 3]);
    await_mode(&mut app, options.mesher);
    let old_session = app.world().resource::<ClientSession>().id();
    let old_view = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    let old_assets = scene_groups(&mut app);
    let before = app
        .world()
        .resource::<ClientRuntime>()
        .diagnostics()
        .unwrap()
        .work_totals();
    let ticks = host.completed_ticks();
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    app.update();
    let next = app.world().resource::<ClientSession>();
    assert_ne!(next.id(), old_session);
    assert_eq!(next.status(), replica::ConnectionStatus::Online);
    assert!(next.replica(GroupId(0)).unwrap().confirmed().at().is_none());
    assert_eq!(
        app.world()
            .resource::<ClientRuntime>()
            .display()
            .unwrap()
            .stats()
            .targets,
        options.view_distance.display_chunks()
    );
    assert!(
        app.world_mut()
            .query_filtered::<&Window, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap()
            .title
            .contains("正在重新连接")
    );
    assert!(app.should_exit().is_none());
    await_position(&mut app, [0; 3]);
    await_mode(&mut app, options.mesher);
    let session = app.world().resource::<ClientSession>();
    let view = session.replica(GroupId(0)).unwrap().confirmed();
    assert_eq!(view.subscription().session(), session.id());
    assert_eq!(view.at().unwrap().run(), old_view.at().unwrap().run());
    assert!(!Arc::ptr_eq(view, &old_view));
    let after = app
        .world()
        .resource::<ClientRuntime>()
        .diagnostics()
        .unwrap()
        .work_totals();
    assert_eq!(after.mesh_submitted, before.mesh_submitted);
    assert_eq!(after.mesh_installed, before.mesh_installed);
    assert_eq!(after.scene_installed, before.scene_installed);
    let current = scene_groups(&mut app);
    assert_eq!(current.len(), old_assets.len());
    for old in &old_assets {
        let same = current.iter().find(|group| group.key == old.key).unwrap();
        assert_eq!(same.entity, old.entity);
        assert_eq!(same.mesh, old.mesh);
        assert_eq!(same.material, old.material);
        assert_eq!(same.influences, old.influences);
    }
    assert!(host.completed_ticks() > ticks);
    assert!(
        !app.world_mut()
            .query_filtered::<&Window, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap()
            .title
            .contains("正在重新连接")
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

// 断开期间移动相机，新会话立即重提当前位置，旧投影保留到新确认到达。
#[test]
fn reconnecting_requests_the_current_camera_instead_of_the_old_center() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (mut app, host, completed) = headless_options(&options);
    await_position(&mut app, [0; 3]);
    let previous = app.world().resource::<ClientSession>().id();
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap()
        .translation = Vec3::new(32.0, 0.0, 0.0);
    app.update();
    let session = app.world().resource::<ClientSession>();
    assert_ne!(session.id(), previous);
    let flow = app
        .world()
        .resource::<ClientRuntime>()
        .flow_snapshot(session, Some(app.world().resource::<NaturalScene>()))
        .unwrap();
    assert_eq!(flow.center, Some([2, 0, 0]));
    assert_eq!(flow.display_targets, options.view_distance.display_chunks());
    assert!(
        session
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .at()
            .is_none()
    );
    await_position(&mut app, [2, 0, 0]);
    await_mode(&mut app, options.mesher);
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

// 真实宿主在未收到 Installed 时触发 TimedOut，正式应用随后在同一运行内恢复确认和显示。
#[test]
fn a_host_batch_timeout_reconnects_the_formal_client_without_restarting_the_world() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (integrated, receipt) =
        super::support::short_batch_integrated(&options, Duration::from_secs(2));
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    app.update();
    let original = app.world().resource::<ClientSession>().id();
    let run = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .run_id();
    let guard = Instant::now() + Duration::from_secs(15);
    while receipt.end().is_none() {
        assert!(Instant::now() < guard, "宿主未观察到批次超期");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(
        receipt.end(),
        Some(replication::ConnectionEnd::Disconnected(
            replication::DisconnectReason::TimedOut
        ))
    ));
    // 此时客户端仍持旧资源；先让正式 Receive 观察终态，再由下一帧恢复系统替换。
    assert_eq!(app.world().resource::<ClientSession>().id(), original);
    await_client_checkpoint(
        &mut app,
        "宿主超期后采用新会话的确认投影",
        |world| {
            let session = world.resource::<ClientSession>();
            let runtime = world.resource::<ClientRuntime>();
            session.id() != original
                && runtime
                    .flow_snapshot(session, world.get_resource::<NaturalScene>())
                    .is_some_and(|flow| {
                        flow.applied_projection_session.as_ref() == Some(&flow.current_session)
                            && flow.recovery_stage == crate::developer_tools::RecoveryStage::Online
                            && flow.scene_nonempty_groups != 0
                    })
        },
    );
    let session = app.world().resource::<ClientSession>();
    assert_ne!(session.id(), original);
    let view = session.replica(GroupId(0)).unwrap().confirmed();
    assert_eq!(view.subscription().session(), session.id());
    assert_eq!(view.at().unwrap().run(), run);
    assert!(app.should_exit().is_none());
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

// 宿主结束以明确故障关闭应用，回执先于接收驱动发现断开时同样成立。
#[test]
fn a_stopped_host_ends_the_client_with_an_explicit_fault() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut app, host, completed) = headless(NaturalView::RawCubes);
    host.request_stop();
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    app.update();
    assert!(app.should_exit().is_some_and(|exit| exit.is_error()));
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.as_ref().unwrap().contains("宿主已结束"));
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
}

// 诊断跟随真实恢复阶段，当前新会话与等待交接的旧投影在同一快照中清晰区分。
#[test]
fn reconnection_flow_reports_current_and_projected_sessions_through_the_handoff() {
    use crate::developer_tools::RecoveryStage;

    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (mut app, host, completed) = headless_options(&options);
    let sample = |app: &App| {
        app.world()
            .resource::<ClientRuntime>()
            .flow_snapshot(
                app.world().resource::<ClientSession>(),
                Some(app.world().resource::<NaturalScene>()),
            )
            .unwrap()
    };
    await_position(&mut app, [0; 3]);
    let original = sample(&app);
    assert_eq!(original.recovery_stage, RecoveryStage::Online);
    assert_eq!(
        original.applied_projection_session.as_ref(),
        Some(&original.current_session)
    );
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    let waiting = sample(&app);
    assert_eq!(waiting.recovery_stage, RecoveryStage::WaitingForSlot);
    assert_eq!(waiting.current_session, original.current_session);
    app.update();
    let accepted = sample(&app);
    assert_eq!(
        accepted.recovery_stage,
        RecoveryStage::WaitingForConfirmation
    );
    assert_ne!(accepted.current_session, original.current_session);
    assert_eq!(
        accepted.applied_projection_session.as_ref(),
        Some(&original.current_session)
    );
    assert_eq!(accepted.requested_subscription, Some(1));
    assert_eq!(accepted.adopted_subscription, None);
    let json = serde_json::to_value(&accepted).unwrap();
    assert_eq!(json["current_session"], accepted.current_session);
    assert_eq!(json["recovery_stage"], "WaitingForConfirmation");
    await_position(&mut app, [0; 3]);
    let complete = sample(&app);
    assert_eq!(complete.recovery_stage, RecoveryStage::Online);
    assert_eq!(complete.current_session, accepted.current_session);
    assert_eq!(
        complete.applied_projection_session.as_ref(),
        Some(&complete.current_session)
    );
    assert_eq!(complete.adopted_subscription, Some(1));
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

fn await_memory_inventory(app: &mut App) -> Result<MemoryInventory, String> {
    // 独立盘点容许大数据集收敛，不修改已有功能测试的30s期限。
    let deadline = Instant::now() + Duration::from_mins(5);
    loop {
        app.update();
        if let Some(inventory) = settled_memory_inventory(app) {
            return Ok(inventory);
        }
        if app.should_exit().is_some_and(|exit| exit.is_error()) || Instant::now() >= deadline {
            return Err(format!(
                "无头盘点未收敛：display={:?} scene={:?}",
                app.world()
                    .resource::<ClientRuntime>()
                    .display()
                    .map(NaturalDisplay::stats),
                app.world().resource::<NaturalScene>().stats(),
            ));
        }
        thread::sleep(Duration::from_millis(1));
    }
}

fn memory_inventory_json(inventory: &MemoryInventory, elapsed: Duration) -> serde_json::Value {
    let parts = inventory.parts;
    serde_json::json!({
        "kind": "headless_memory_inventory",
        "schema_version": 1,
        "mode": "mc",
        "meters": 128,
        "center": [0, 1, 1],
        "render_device": false,
        "paced_realtime_test": false,
        "scope": "converged reachable CPU payload; not RSS, VRAM or throughput",
        "elapsed_seconds": elapsed.as_secs_f64(),
        "records": inventory.records,
        "nonempty": inventory.nonempty,
        "vertices": inventory.vertices,
        "indices": inventory.indices,
        "cpu_display_total_bytes": inventory.cached_bytes,
        "cpu_scene_asset_plan_bytes_not_vram": inventory.cpu_asset_plan_bytes,
        "gpu_memory": null,
        "parts_bytes": {
            "inline": parts.inline_bytes,
            "natural_vertices": parts.natural_vertices_bytes,
            "natural_indices": parts.natural_indices_bytes,
            "raw_cube_materials": parts.raw_materials_bytes,
            "material_mixtures": parts.material_mixtures_bytes,
            "block_geometry": parts.block_geometry_bytes,
            "source_manifests": parts.sources_bytes,
            "other_structures": parts.structure_bytes,
        },
    })
}

fn sampled_nanoseconds(values: &[u64]) -> serde_json::Value {
    if values.is_empty() {
        return serde_json::Value::Null;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let percentile = |percent: usize| sorted[(sorted.len() * percent).div_ceil(100) - 1];
    serde_json::json!({
        "count": sorted.len(),
        "mean_ns": u64::try_from(sorted.iter().map(|&value| u128::from(value)).sum::<u128>() / sorted.len() as u128).unwrap(),
        "p50_ns": percentile(50), "p95_ns": percentile(95),
        "p99_ns": percentile(99), "max_ns": sorted.last(),
    })
}

// 固定墙钟时隙，不用 update+sleep(1ms) 冒充实时帧率，也不在超期后突发补帧。
#[test]
#[ignore = "显式运行128m MC固定节奏无头采样，成功仅表示测量完成，不表示性能达标"]
#[expect(
    clippy::too_many_lines,
    reason = "同一应用的四段时隙采样与池外关闭保留在一个测试作用域，避免失败清理顺序分散"
)]
fn headless_128m_mc_paced_flow() {
    use crate::developer_tools::{CpuMetric, Telemetry, WorkTotals, WorkWindow};

    let parameter = |name: &str, default: u64| -> u64 {
        match std::env::var(name) {
            Ok(value) => value
                .parse()
                .unwrap_or_else(|_| panic!("{name} 不是有效正整数")),
            Err(std::env::VarError::NotPresent) => default,
            Err(error) => panic!("{name} 无法读取：{error}"),
        }
    };
    let hz = parameter("VERDANTOR_FLOW_HZ", 60);
    let seconds = parameter("VERDANTOR_FLOW_SECONDS", 10);
    assert!([30, 60].contains(&hz), "VERDANTOR_FLOW_HZ 只接受30或60");
    assert!(
        (1..=120).contains(&seconds),
        "VERDANTOR_FLOW_SECONDS 必须为1..=120"
    );
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options =
        Options::parse(["--view-distance", "128", "--mesher", "mc"].map(OsString::from))
            .unwrap()
            .unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    let (mut app, host, completed) = headless_options(&options);
    assert!(
        !app.world()
            .contains_resource::<bevy::render::renderer::RenderDevice>()
    );
    assert!(!app.is_plugin_added::<bevy::winit::WinitPlugin>());
    let phase_names = ["cold_start", "stationary_warmup", "moving", "park_catch_up"];
    let mut durations: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut main_spans: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut scene_spans: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
    let mut missed = [0_u64; 4];
    let mut overruns = [0_u64; 4];
    let mut first: [Option<(Duration, WorkTotals)>; 4] = std::array::from_fn(|_| None);
    let mut last = first.clone();
    let mut observations = Vec::new();
    let total_slots = 4 * seconds * hz;
    let phase_slots = seconds * hz;
    let total_time = Duration::from_secs(4 * seconds);
    let interval = Duration::from_secs_f64(1.0 / f64::from(u32::try_from(hz).unwrap()));
    let started = Instant::now();
    let mut slot = 0;
    while slot < total_slots {
        let deadline = started + Duration::from_nanos(slot * 1_000_000_000 / hz);
        if let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            thread::sleep(remaining);
        }
        let at = started.elapsed();
        if at >= total_time {
            break;
        }
        let phase = usize::try_from(at.as_secs() / seconds).unwrap();
        let moving = at
            .saturating_sub(Duration::from_secs(2 * seconds))
            .min(Duration::from_secs(seconds));
        // 与正式默认相机一致的12m/s。位置直接由墙钟决定，掉帧不会偷偷放慢轨迹。
        #[expect(
            clippy::cast_possible_truncation,
            reason = "采样轨迹最多1440m，转f32仅用于正式局部相机坐标"
        )]
        let translation = Vec3::new(12.0 + (moving.as_secs_f64() * 12.0) as f32, 18.0, 26.0);
        app.world_mut()
            .query_filtered::<&mut Transform, With<FlyCamera>>()
            .single_mut(app.world_mut())
            .unwrap()
            .translation = translation;
        let work_started = Instant::now();
        app.update();
        let work_elapsed = work_started.elapsed();
        durations[phase].push(u64::try_from(work_elapsed.as_nanos()).unwrap());
        overruns[phase] += u64::from(work_elapsed > interval);
        let world = app.world();
        let cpu = world.resource::<Telemetry>().cpu.back().unwrap();
        if let Some(span) = cpu.spans[CpuMetric::MainSchedule.index()] {
            main_spans[phase].push(u64::try_from(span.as_nanos()).unwrap());
        }
        if let Some(span) = cpu.spans[CpuMetric::ScenePrepare.index()] {
            scene_spans[phase].push(u64::try_from(span.as_nanos()).unwrap());
        }
        let observation_started = started.elapsed();
        if last[phase].as_ref().is_none_or(|(previous, _)| {
            observation_started.saturating_sub(*previous) >= Duration::from_millis(250)
        }) {
            let flow = world
                .resource::<ClientRuntime>()
                .flow_snapshot(
                    world.resource::<ClientSession>(),
                    Some(world.resource::<NaturalScene>()),
                )
                .unwrap();
            let observation_at = started.elapsed();
            if first[phase].is_none() {
                first[phase] = Some((observation_at, flow.totals.clone()));
            }
            last[phase] = Some((observation_at, flow.totals.clone()));
            // 源帧开始只用于轨迹与阶段，累计计数必须绑定 update 后的实际观测时刻。
            observations.push(serde_json::json!({"observed_at_ns": observation_at.as_nanos(), "frame_started_at_ns": at.as_nanos(), "phase": phase_names[phase], "source_frame": cpu.id, "flow": flow}));
        }
        let future_slot =
            u64::try_from(started.elapsed().as_nanos() * u128::from(hz) / 1_000_000_000 + 1)
                .unwrap();
        let next = future_slot.max(slot + 1).min(total_slots);
        for skipped in slot + 1..next {
            missed[usize::try_from(skipped / phase_slots).unwrap()] += 1;
        }
        slot = next;
    }
    let elapsed = started.elapsed();
    // 不让判定或报告错误跳过正式关闭，等待仍在ECS之外。
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    let display_end = report.display_shutdown.unwrap().wait().unwrap();
    let host_end = host.shutdown().wait().unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(display_end.fault.is_none());
    assert!(matches!(host_end.reason, ServerExitReason::Stopped));
    let phases: Vec<_> = (0..4)
        .map(|phase| {
            let window = first[phase].as_ref().zip(last[phase].as_ref()).and_then(
                |((before_at, before), (at, now))| {
                    WorkWindow::between(*before_at, before, *at, now)
                },
            );
            serde_json::json!({
                "phase": phase_names[phase], "planned_seconds": seconds,
                "completed_frames": durations[phase].len(), "missed_slots": missed[phase],
                "updates_exceeding_frame_budget": overruns[phase],
                "app_update_wall": sampled_nanoseconds(&durations[phase]),
                "main_schedule_wall": sampled_nanoseconds(&main_spans[phase]),
                "scene_prepare_wall": sampled_nanoseconds(&scene_spans[phase]),
                "work_window": window,
            })
        })
        .collect();
    println!(
        "DEVTOOLS_PACED_FLOW {}",
        serde_json::json!({
            "schema_version": 1, "kind": "paced_headless_flow", "mode": "mc", "meters": 128,
            "target_hz": hz, "speed_meters_per_second": 12, "elapsed_seconds": elapsed.as_secs_f64(),
            "render_device": false, "gpu_time": null, "vram": null,
            "scope": "real host/replica/display/CPU scene-asset pipeline; no GPU/present; completion is not a performance pass",
            "phases": phases, "observations": observations,
        })
    );
}

// 真实流水的静态内存账单，不是实时吞吐或 GPU 测量。没有窗口插件和 RenderDevice。
#[test]
#[ignore = "显式运行128m MC无头内存盘点，不属于常规快速回归"]
fn headless_128m_mc_memory_inventory() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options =
        Options::parse(["--view-distance", "128", "--mesher", "mc"].map(OsString::from))
            .unwrap()
            .unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    let (mut app, host, completed) = headless_options(&options);
    app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap()
        .translation = Vec3::new(12.0, 18.0, 26.0);
    assert!(
        !app.world()
            .contains_resource::<bevy::render::renderer::RenderDevice>()
    );
    assert!(!app.is_plugin_added::<bevy::winit::WinitPlugin>());
    let started = Instant::now();
    let inventory = await_memory_inventory(&mut app);
    let elapsed = started.elapsed();
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    let display_end = report.display_shutdown.unwrap().wait().unwrap();
    let host_end = host.shutdown().wait().unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    assert!(display_end.fault.is_none());
    assert!(matches!(host_end.reason, ServerExitReason::Stopped));
    let inventory = inventory.unwrap();
    assert_eq!(inventory.records, 4913);
    assert_eq!(inventory.confirmed_chunks, 6859);
    assert_eq!(
        inventory.parts.memory_usage().total_bytes(),
        inventory.cached_bytes
    );
    let json = memory_inventory_json(&inventory, elapsed);
    println!(
        "DEVTOOLS_MEMORY_INVENTORY {}",
        serde_json::to_string(&json).unwrap()
    );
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
