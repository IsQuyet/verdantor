use std::{
    num::NonZeroUsize,
    sync::{Mutex, mpsc},
};

use bevy::{
    prelude::*,
    render::{render_resource::WgpuLimits, storage::ShaderBuffer},
    window::PrimaryWindow,
};
use host::ServerHandle;
use render::{ContentGpuLimits, NaturalScene, SceneLimits, TerrainMaterial, TerrainResources};
use replica::{ClientSession, GroupId, install_client};
use space::{ChunkKey, Frame, SpaceId};
use terrain_display::{DisplayMemoryBreakdown, DisplayMesh};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::{CONTENT_GPU_BYTES, CONTENT_GPU_VERSIONS, Options, SCENE_ASSET_BYTES, window_title},
    runtime::{ClientRuntime, ShutdownReport},
    startup::Integrated,
};

// 共用进程级 Bevy 工作池的完整客户端用例串行使用同一环境。
pub(super) static APPLICATION_RUN: Mutex<()> = Mutex::new(());

pub(super) fn gpu_limits() -> ContentGpuLimits {
    // 无头夹具只验证资源计划与生命周期，不创建实际 RenderDevice。
    ContentGpuLimits::new(
        NonZeroUsize::new(CONTENT_GPU_BYTES).unwrap(),
        NonZeroUsize::new(CONTENT_GPU_VERSIONS).unwrap(),
        &WgpuLimits::default(),
    )
    .unwrap()
}

/// 复用真实运行层；调用方可在内容加载前向传入的 App 安装日志和剖析入口。
pub(super) fn headless_integrated(
    mut app: App,
    options: &Options,
    integrated: Integrated,
) -> (App, ServerHandle, mpsc::Receiver<ShutdownReport>) {
    let Integrated {
        connection,
        connector,
        display,
        host,
        threads,
    } = integrated;
    let crate::connection::ConnectedClient { session, receipt } = connection;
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
            max_prepared_bytes: NonZeroUsize::new(crate::config::UPLOAD_BYTES).unwrap(),
        },
    );
    let (runtime, completed) = ClientRuntime::new_connected(display, options, connector, receipt);
    app.insert_resource(runtime);
    app.insert_resource(scene);
    app.insert_resource(Assets::<Mesh>::default());
    app.insert_resource(Assets::<TerrainMaterial>::default());
    app.insert_resource(Assets::<ShaderBuffer>::default());
    app.insert_resource(Assets::<Image>::default());
    app.insert_resource(TerrainResources::new(gpu_limits()));
    app.insert_resource(ButtonInput::<KeyCode>::default());
    if options.walk {
        app.init_resource::<Time>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.init_resource::<bevy::input::mouse::AccumulatedMouseMotion>();
        crate::camera::install(&mut app);
    } else {
        app.insert_resource(CameraFrame(Frame::from(
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
        )));
        app.world_mut().spawn((FlyCamera, Transform::default()));
    }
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

#[derive(Debug)]
pub(super) struct MemoryInventory {
    pub(super) parts: DisplayMemoryBreakdown,
    pub(super) vertices: usize,
    pub(super) indices: usize,
    pub(super) records: usize,
    pub(super) nonempty: usize,
    pub(super) cached_bytes: usize,
    pub(super) confirmed_chunks: usize,
    pub(super) cpu_asset_plan_bytes: usize,
}

/// 只读取当前来源完整匹配的几何、原计费和场景库存，不重新提取或打包。
pub(super) fn settled_memory_inventory(app: &App) -> Option<MemoryInventory> {
    let world = app.world();
    let runtime = world.resource::<ClientRuntime>();
    let display = runtime.display()?;
    let replica = world.resource::<ClientSession>().replica(GroupId(0))?;
    let confirmed = replica.confirmed();
    let cpu = display.stats();
    if confirmed.subscription() != replica.subscription()
        || confirmed.len() != runtime.view_distance().input_chunks()
        || cpu.meshes != runtime.view_distance().display_chunks()
        || cpu.in_flight != 0
        || cpu.waiting != 0
        || cpu.blocked != 0
    {
        return None;
    }
    let mut inventory = MemoryInventory {
        parts: DisplayMemoryBreakdown::default(),
        vertices: 0,
        indices: 0,
        records: 0,
        nonempty: 0,
        cached_bytes: cpu.mesh_bytes,
        confirmed_chunks: confirmed.len(),
        cpu_asset_plan_bytes: 0,
    };
    for snapshot in confirmed.chunks() {
        let voxel::Lookup::Known(record) = display.displayed(snapshot.key()) else {
            continue;
        };
        if !record.sources().matches(|key| confirmed.snapshot(key)) {
            return None;
        }
        inventory.parts += record.memory_breakdown();
        inventory.records += 1;
        let (vertices, indices) = match record.mesh().as_ref() {
            DisplayMesh::Surface(mesh) => (
                mesh.geometry().vertices().len(),
                mesh.geometry().indices().len(),
            ),
            DisplayMesh::RawCubes(mesh) => (
                mesh.geometry().vertices().len(),
                mesh.geometry().indices().len(),
            ),
        };
        inventory.vertices += vertices;
        inventory.indices += indices;
        inventory.nonempty += usize::from(indices != 0 || !record.blocks().quads().is_empty());
    }
    let scene = world.resource::<NaturalScene>().stats();
    if inventory.records != runtime.view_distance().display_chunks()
        || scene.meshes != inventory.nonempty
        || scene.visible_meshes != inventory.nonempty
        || scene.retired != 0
        || !scene.preparation_idle()
        || scene.blocked != 0
    {
        return None;
    }
    inventory.cpu_asset_plan_bytes = scene.asset_bytes;
    Some(inventory)
}
