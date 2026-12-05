use std::{
    collections::HashSet,
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use bevy::{asset::Asset, prelude::*, reflect::structs::Struct, render::storage::ShaderBuffer};
use host::ServerHandle;
use rayon::ThreadPoolBuilder;
use render::{
    ContentGpuAssets, NaturalChunk, NaturalScene, ShadingMode, TerrainMaterial, TerrainResources,
    prepare_terrain_mesh,
};
use replica::{ClientSession, GroupId, SyncState};
use space::{CELL_EDGE_METERS, CHUNK_EDGE_U8, ChunkKey, ChunkRange, SpaceId};
use terrain_display::{DisplayLimits, DisplayMesh, NaturalDisplay, NaturalView};
use world_state::{RunEpoch, WorldId, WorldRun};

use crate::{
    config::{
        CONTENT_GPU_BYTES, ContentInput, Options, SCENE_ASSET_BYTES, ViewDistance,
        required_input_halo_chunks,
    },
    runtime::{ClientRuntime, ShutdownReport},
    startup::start,
};

use super::{
    headless::{gpu_limits, headless_integrated},
    lifecycle_reference::rebuild_reference_display,
    waiting::{WaitGuard, WaitState},
};

pub(super) const LIFECYCLE_WAIT: Duration = Duration::from_secs(30);

pub(super) fn empty_runtime(diagnostics: bool) -> (ClientRuntime, mpsc::Receiver<ShutdownReport>) {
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

pub(super) fn headless(mesher: NaturalView) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    headless_options(&lifecycle_options(mesher))
}

pub(super) fn lifecycle_options(mesher: NaturalView) -> Options {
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

pub(super) fn install_mesher_selection(app: &mut App) {
    app.insert_resource(devtools::MeshSelection::new(
        crate::config::MESHERS.map(|choice| (choice.name, choice.mode)),
    ));
}

pub(super) fn headless_options(
    options: &Options,
) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    headless_integrated(App::new(), options, start(options).unwrap().1)
}

#[track_caller]
pub(super) fn await_position(app: &mut App, center: [i64; 3]) {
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
pub(super) fn await_mode(app: &mut App, mode: NaturalView) {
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
                voxel::Lookup::Known(record) => !record.is_empty(),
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
            && scene.preparation_idle()
            && scene.blocked == 0
            && query.iter(world).count() == nonempty
            && query.iter(world).all(|(chunk, mesh, material)| {
                matches!(
                    display.displayed(chunk.0),
                    voxel::Lookup::Known(record) if record.mode() == mode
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
pub(super) fn await_client_checkpoint(
    app: &mut App,
    label: &'static str,
    ready: impl Fn(&World) -> bool,
) {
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

pub(super) fn wait_state(app: &App, ready: bool) -> WaitState {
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
pub(super) fn assert_scene_assets(app: &mut App, mode: NaturalView) {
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

    let reference = rebuild_reference_display(world.resource::<ClientSession>(), display, mode);
    let mut asset_bytes = 0;
    for (chunk, mesh, material) in query.iter(world) {
        let voxel::Lookup::Known(record) = display.displayed(chunk.0) else {
            panic!("场景实体没有对应的显示载荷");
        };
        assert_eq!(record.mode(), mode);
        assert!(record.payload().is_none());
        assert!(record.sources().matches(|key| confirmed.snapshot(key)));
        let voxel::Lookup::Known(reference_record) = reference.displayed(chunk.0) else {
            panic!("冻结输入没有产生参考网格");
        };
        let reference_payload = reference_record.payload().unwrap();
        let payload = reference_payload.mesh();
        assert!(Arc::ptr_eq(payload.sources().content(), content));
        assert!(payload.sources().matches(|key| confirmed.snapshot(key)));
        match (mode, payload) {
            (NaturalView::Surface(method), DisplayMesh::Surface(surface)) => {
                assert_eq!(surface.method(), method);
                assert!(payload.raw_cubes().is_none());
                assert_eq!(
                    surface.geometry().vertices().len(),
                    reference_payload.materials().len()
                );
            }
            (NaturalView::RawCubes, DisplayMesh::RawCubes(raw)) => {
                assert!(payload.surface().is_none());
                assert_eq!(raw.geometry().vertices().len(), raw.materials().len());
                assert_eq!(raw.materials().len(), reference_payload.materials().len());
            }
            _ => panic!("显示模式与真实载荷不符：{mode:?}，{payload:?}"),
        }
        let expected = prepare_terrain_mesh(
            reference_record,
            Arc::clone(&expected_content),
            SCENE_ASSET_BYTES,
        )
        .unwrap();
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

pub(super) struct SceneAssetGroup {
    pub key: ChunkKey,
    pub entity: Entity,
    pub mesh: Handle<Mesh>,
    pub material: Handle<TerrainMaterial>,
    pub influences: Handle<ShaderBuffer>,
}

pub(super) fn scene_groups(app: &mut App) -> Vec<SceneAssetGroup> {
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

pub(super) fn assert_reclaimed_group(world: &World, group: &SceneAssetGroup) {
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
