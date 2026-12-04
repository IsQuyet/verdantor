use std::{
    collections::HashSet,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    asset::Assets,
    camera::{OrthographicProjection, Projection, ScalingMode},
    core_pipeline::core_3d::Opaque3d,
    light::DirectionalLight,
    math::{Quat, Vec3},
    mesh::{Indices, Mesh, Mesh3d},
    pbr::MeshMaterial3d,
    prelude::Transform,
    render::{
        RenderApp,
        mesh::{RenderMesh, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_phase::ViewBinnedRenderPhases,
        render_resource::IndexFormat,
    },
};
use content::CompiledContent;
use render::TerrainMaterial;
use space::Frame;
use terrain_display::{DisplayGroupId, NaturalDisplay};

use super::{
    content::{tri_material_content, tri_materials},
    harness::{GPU_WAIT, GpuHarness, Pixel, find_pixel},
    view::{
        InsideMaterials, Plane, active_assets, advance_scene, await_display, confirmed_view, key,
        scene_budget,
    },
};

fn assert_mixed_index_format_pixels(harness: &mut GpuHarness, left: Pixel, right: Pixel) {
    harness.capture_when("U16 与 U32 地形同时绘制", |image| {
        find_pixel(image, left, 2, |[red, green, blue, _]| {
            red > 24 && green > 24 && blue > 24
        })
        .is_some()
            && find_pixel(image, right, 2, |[red, green, blue, _]| {
                red > 24 && green > 24 && blue > 24
            })
            .is_some()
    });
}

fn confirm_batch_set_slab_ids(
    harness: &GpuHarness,
    narrow_slab: bevy::render::mesh::allocator::MeshSlabId,
    wide_slab: bevy::render::mesh::allocator::MeshSlabId,
) {
    let render_world = harness.app.sub_app(RenderApp).world();
    let opaque = render_world.resource::<ViewBinnedRenderPhases<Opaque3d>>();
    let opaque_slabs: HashSet<_> = opaque
        .values()
        .flat_map(|phase| {
            phase
                .multidrawable_meshes
                .keys()
                .map(|key| key.slabs.index_slab_id)
                .chain(
                    phase
                        .batchable_meshes
                        .keys()
                        .map(|(key, _)| key.slabs.index_slab_id),
                )
                .chain(
                    phase
                        .unbatchable_meshes
                        .keys()
                        .map(|(key, _)| key.slabs.index_slab_id),
                )
        })
        .flatten()
        .collect();
    assert!(opaque_slabs.contains(&narrow_slab));
    assert!(opaque_slabs.contains(&wide_slab));

    let shadows = render_world.resource::<ViewBinnedRenderPhases<bevy::pbr::Shadow>>();
    let shadow_slabs: HashSet<_> = shadows
        .values()
        .flat_map(|phase| {
            phase
                .multidrawable_meshes
                .keys()
                .map(|key| key.slabs.index_slab_id)
                .chain(
                    phase
                        .batchable_meshes
                        .keys()
                        .map(|(key, _)| key.slabs.index_slab_id),
                )
                .chain(
                    phase
                        .unbatchable_meshes
                        .keys()
                        .map(|(key, _)| key.slabs.index_slab_id),
                )
        })
        .flatten()
        .collect();
    assert!(shadow_slabs.contains(&narrow_slab));
    assert!(shadow_slabs.contains(&wide_slab));
}

fn assert_allocated_index_formats(
    harness: &GpuHarness,
    narrow_mesh: &bevy::asset::Handle<Mesh>,
    wide_mesh: &bevy::asset::Handle<Mesh>,
) -> (
    bevy::render::mesh::allocator::MeshSlabId,
    bevy::render::mesh::allocator::MeshSlabId,
) {
    let narrow_id = narrow_mesh.id();
    let wide_id = wide_mesh.id();
    let render_world = harness.app.sub_app(RenderApp).world();
    let render_meshes = render_world.resource::<RenderAssets<RenderMesh>>();
    assert_eq!(
        render_meshes.get(narrow_id).unwrap().index_format(),
        Some(IndexFormat::Uint16)
    );
    assert_eq!(
        render_meshes.get(wide_id).unwrap().index_format(),
        Some(IndexFormat::Uint32)
    );
    let allocator = render_world.resource::<MeshAllocator>();
    let narrow_slice = allocator
        .mesh_index_slice(&narrow_id)
        .expect("U16 地形必须实际分配索引 slab");
    let wide_slice = allocator
        .mesh_index_slice(&wide_id)
        .expect("U32 地形必须实际分配索引 slab");
    assert!(narrow_slice.range.start < narrow_slice.range.end);
    assert!(wide_slice.range.start < wide_slice.range.end);
    let narrow_slab = allocator
        .mesh_slabs(&narrow_id)
        .unwrap()
        .index_slab_id
        .unwrap();
    let wide_slab = allocator
        .mesh_slabs(&wide_id)
        .unwrap()
        .index_slab_id
        .unwrap();
    assert_ne!(narrow_slab, wide_slab);
    (narrow_slab, wide_slab)
}

fn known_mixed_view(
    root: space::ChunkKey,
    content: &Arc<CompiledContent>,
) -> Arc<replica::ConfirmedView> {
    confirmed_view(
        root,
        content,
        1,
        1,
        Plane::PositiveY,
        InsideMaterials::ByWorldX(tri_materials(content)),
        &[],
    )
}

// 同帧真实 U16/U32 资产都分配并绘制，且两种索引 slab 在不透明 phase 中分别入队。
#[test]
#[ignore = "需要独立实际 GPU 窗口，验收混合索引格式绘制"]
fn renders_u16_and_u32_terrain_meshes_together() {
    let mut harness = GpuHarness::new();
    let root = key([0, 0, 0]);
    let content = tri_material_content(false);
    let view = known_mixed_view(root, &content);
    harness
        .app
        .world_mut()
        .resource_mut::<NaturalDisplay>()
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&view))
        .unwrap();
    await_display(&mut harness.app, root, &view);
    let deadline = Instant::now() + GPU_WAIT;
    loop {
        let progress = advance_scene(&mut harness.app, Frame::from(root), scene_budget());
        if progress.installed != 0 {
            assert_eq!(progress.installed, 1, "确认自然网格必须完成 GPU 资产安装");
            break;
        }
        assert!(Instant::now() < deadline, "确认自然网格的打包与安装超时");
        thread::sleep(Duration::from_millis(1));
    }

    let (_, narrow_mesh, material) = active_assets(&mut harness.app, root);
    let mut wide_asset = harness
        .app
        .world()
        .resource::<Assets<Mesh>>()
        .get(&narrow_mesh)
        .expect("已安装自然网格资产必须保留")
        .clone();
    let logical_indices: Vec<_> = wide_asset
        .indices()
        .unwrap()
        .iter()
        .map(|index| u32::try_from(index).expect("逻辑索引必须能由 u32 表示"))
        .collect();
    wide_asset.insert_indices(Indices::U32(logical_indices));
    let wide_mesh = harness
        .app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(wide_asset);
    harness.app.world_mut().spawn((
        Mesh3d(wide_mesh.clone()),
        MeshMaterial3d(material.clone()),
        Transform::from_xyz(16.0, 0.0, 0.0),
    ));

    harness
        .app
        .world_mut()
        .resource_mut::<Assets<TerrainMaterial>>()
        .get_mut(&material)
        .expect("自然网格材质必须仍存在")
        .base
        .unlit = false;
    harness.app.world_mut().spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 30_000.0,
            ..Default::default()
        },
        Transform::from_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_4)),
    ));

    harness
        .app
        .world_mut()
        .entity_mut(harness.camera)
        .insert(Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::Fixed {
                width: 36.0,
                height: 16.0,
            },
            ..OrthographicProjection::default_3d()
        }));
    harness.set_camera(Vec3::new(16.0, 10.0, 8.0), Vec3::new(16.0, 4.0, 8.0));
    harness.render_updates(6);

    let (narrow_slab, wide_slab) =
        assert_allocated_index_formats(&harness, &narrow_mesh, &wide_mesh);
    confirm_batch_set_slab_ids(&harness, narrow_slab, wide_slab);

    let left = harness.projected_pixel(Vec3::new(1.0, 4.0, 8.0));
    let right = harness.projected_pixel(Vec3::new(17.0, 4.0, 8.0));
    assert_mixed_index_format_pixels(&mut harness, left, right);
}
