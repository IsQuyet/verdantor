use std::time::Instant;

use bevy::{
    app::App,
    asset::{AssetId, Assets},
    ecs::{
        prelude::Commands,
        system::{ResMut, SystemState},
    },
    image::Image,
    mesh::Mesh,
    pbr::PreparedMaterial,
    render::{
        RenderApp, erased_render_asset::ErasedRenderAssets, mesh::RenderMesh,
        render_asset::RenderAssets, storage::ShaderBuffer,
    },
};
use render::{NaturalScene, SceneAssets, SceneRetirement, TerrainMaterial, TerrainResources};

use super::{
    harness::{GPU_WAIT, GpuHarness},
    natural::run_blend_acceptance,
    view::{active_assets, key},
};

// 退役先隐藏旧地形，释放强句柄并经真实渲染调度卸载后才允许完成。
#[test]
#[ignore = "需要实际 GPU，显式执行场景退役验收"]
fn scene_retires_after_last_render_handle_and_gpu_work_complete() {
    let mut harness = GpuHarness::new();
    let root = key([0, 0, 0]);
    run_blend_acceptance(&mut harness, root);
    let (_, mesh, material) = active_assets(&mut harness.app, root);
    let (mesh_id, material_id) = (mesh.id(), material.id());
    assert!(prepared(&harness.app, mesh_id, material_id));
    let mut retiring = begin(&mut harness.app);
    assert!(!advance(&mut harness.app, &mut retiring, 0));
    assert!(
        harness
            .app
            .world()
            .resource::<Assets<Mesh>>()
            .contains(mesh_id)
    );
    harness.capture_when("旧地形隐藏", |image| {
        image
            .pixels
            .chunks_exact(4)
            .all(|pixel| pixel[..3] == [0; 3])
    });

    assert!(!advance(&mut harness.app, &mut retiring, 1));
    let deadline = Instant::now() + GPU_WAIT;
    while harness
        .app
        .world()
        .resource::<Assets<Mesh>>()
        .contains(mesh_id)
    {
        assert!(Instant::now() < deadline, "旧网格未按回收预算移除");
        assert!(!advance(&mut harness.app, &mut retiring, 1));
        harness.app.update();
    }
    harness.render_updates(3);
    assert!(prepared(&harness.app, mesh_id, material_id));
    assert!(!advance(&mut harness.app, &mut retiring, 1));
    drop((mesh, material));

    while !advance(&mut harness.app, &mut retiring, 1) {
        assert!(Instant::now() < deadline, "旧场景未收到 GPU 退役确认");
        harness.app.update();
        harness.assert_no_pipeline_errors();
    }
    let world = harness.app.sub_app(RenderApp).world();
    assert!(
        world
            .resource::<RenderAssets<RenderMesh>>()
            .get(mesh_id)
            .is_none()
    );
    assert!(
        world
            .resource::<ErasedRenderAssets<PreparedMaterial>>()
            .get(material_id.untyped())
            .is_none()
    );
}

fn prepared(app: &App, mesh: AssetId<Mesh>, material: AssetId<TerrainMaterial>) -> bool {
    let world = app.sub_app(RenderApp).world();
    world
        .resource::<RenderAssets<RenderMesh>>()
        .get(mesh)
        .is_some()
        && world
            .resource::<ErasedRenderAssets<PreparedMaterial>>()
            .get(material.untyped())
            .is_some()
}

fn begin(app: &mut App) -> SceneRetirement {
    let world = app.world_mut();
    let scene = world.remove_resource::<NaturalScene>().unwrap();
    let mut state = SystemState::<Commands>::new(world);
    let mut commands = state.get_mut(world).unwrap();
    let retirement = scene.begin_retirement(&mut commands);
    state.apply(world);
    retirement
}

fn advance(app: &mut App, retirement: &mut SceneRetirement, budget: usize) -> bool {
    let world = app.world_mut();
    let mut state = SystemState::<(
        Commands,
        ResMut<TerrainResources>,
        ResMut<Assets<Mesh>>,
        ResMut<Assets<TerrainMaterial>>,
        ResMut<Assets<ShaderBuffer>>,
        ResMut<Assets<Image>>,
    )>::new(world);
    let (mut commands, mut resources, mut meshes, mut materials, mut buffers, mut images) =
        state.get_mut(world).unwrap();
    let complete = retirement
        .advance(
            &mut SceneAssets {
                meshes: &mut meshes,
                materials: &mut materials,
                buffers: &mut buffers,
                images: &mut images,
            },
            &mut resources,
            &mut commands,
            budget,
        )
        .unwrap();
    state.apply(world);
    complete
}
