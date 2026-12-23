use std::time::Duration;

use bevy::ecs::system::SystemState;
use bevy::light::NotShadowCaster;
use bevy::render::mesh::RenderMesh;
use bevy::render::render_asset::RenderAssets;
use mesher::SurfaceVertex;
use voxel::NaturalId;
use world::LightChunkUpdate;

use crate::camera::{CameraState, FlyCamera, ViewConfig};
use crate::material::SharedTerrainMaterial;
use crate::mesh_pack::{MeshPackScratch, PackedTerrainMesh, pack_terrain_mesh};

use super::gpu_cache::lod_overlaps;
use super::pack_install::pack_with_tls;
use super::view_stream::{INTERACTIVE_MAX_PENDING_INSTALL, streaming_in_flight_limits};
use super::*;

fn sample_geometry() -> Arc<SurfaceGeometry> {
    let v = |pos: [f32; 3]| SurfaceVertex {
        position: pos,
        normal: [0.0, 1.0, 0.0],
        materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    Arc::new(SurfaceGeometry {
        vertices: vec![v([0.0, 0.0, 0.0]), v([1.0, 0.0, 0.0]), v([0.0, 0.0, 1.0])],
        indices: vec![0, 1, 2],
        enclosed_underground: false,
    })
}

fn sample_packed() -> PackedTerrainMesh {
    let geom = sample_geometry();
    let mut scratch = MeshPackScratch::default();
    pack_terrain_mesh(&geom, &mut scratch).expect("测试三角形必能成功打包")
}

fn step_ecs(world: &mut World, sync: &mut WorldSyncState, mat: &SharedTerrainMaterial) {
    let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(world);
    let (mut commands, mut meshes) = state.get_mut(world).unwrap();
    let now = Instant::now() + std::time::Duration::from_secs(60);
    sync.flush_pending_despawns(&mut commands, &mut meshes, now);
    sync.install_ready_meshes(
        &mut commands,
        &mut meshes,
        mat,
        ChunkCoord::default(),
        ChunkCoord::default(),
        now,
    );
    state.apply(world);
}

#[test]
fn refinement_holds_parent_until_all_children_pack_then_swaps_atomically() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    let anc = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    sync.apply_world_event(WorldEvent::MeshReady {
        coord: anc,
        geometry: sample_geometry(),
    });
    sync.remove_pending_pack(anc);
    sync.insert_in_flight_pack(anc, 1);
    sync.apply_pack_done(PackDone {
        coord: anc,
        ticket: 1,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);

    assert_eq!(sync.visible_mesh_count(), 1);
    assert_eq!(sync.lod_mesh_counts(), [0, 0, 1, 0, 0]);
    let anc_entity = sync.installed[&anc].entity;
    assert_eq!(
        world.entity(anc_entity).get::<Transform>().unwrap().scale,
        Vec3::splat(4.0)
    );
    assert!(!world.entity(anc_entity).contains::<NotShadowCaster>());

    // 细化为 3 个 L1 子块：通过权威 MeshSwapBatch 交接，在最后一个子块完成打包前，粗祖先保持可见且先打包好的子块不提前安装。
    let children = [
        LodCoord::new(1, ChunkCoord::new(0, 0, 0)),
        LodCoord::new(1, ChunkCoord::new(1, 0, 0)),
        LodCoord::new(1, ChunkCoord::new(0, 0, 1)),
    ];
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: children
            .into_iter()
            .map(|c| (c, sample_geometry()))
            .collect(),
        unload: vec![anc],
    }));
    assert_eq!(sync.superseded_count(), 1);
    assert_eq!(sync.installed.len(), 1);

    for (idx, c) in children[..2].iter().copied().enumerate() {
        sync.remove_pending_pack(c);
        let ticket = (idx + 2) as u64;
        sync.insert_in_flight_pack(c, ticket);
        sync.apply_pack_done(PackDone {
            coord: c,
            ticket,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
    }
    // children[2] 仍在 pending_pack 中。
    step_ecs(&mut world, &mut sync, &mat);
    assert!(world.get_entity(anc_entity).is_ok());
    assert_eq!(sync.installed.len(), 1);
    assert!(sync.installed.contains_key(&anc));
    assert_eq!(sync.superseded_count(), 1);

    // 最后一个子块完成打包：同一帧原子安装全部子块并即时销毁粗祖先（零白洞、零 Z-fighting）。
    sync.remove_pending_pack(children[2]);
    sync.insert_in_flight_pack(children[2], 4);
    sync.apply_pack_done(PackDone {
        coord: children[2],
        ticket: 4,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);

    assert!(world.get_entity(anc_entity).is_err());
    assert_eq!(sync.superseded_count(), 0);
    assert_eq!(sync.lod_mesh_counts(), [0, 3, 0, 0, 0]);
    assert_eq!(world.resource::<Assets<Mesh>>().len(), 3);
}

#[test]
fn coarsening_and_out_of_range_unloads_never_leak_entities_or_holes() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    let c0 = LodCoord::new(0, ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::new(0, ChunkCoord::new(1, 0, 0));
    let far = LodCoord::new(3, ChunkCoord::new(5, 0, 0));
    for (idx, coord) in [c0, c1, far].into_iter().enumerate() {
        let ticket = (idx + 1) as u64;
        sync.insert_in_flight_pack(coord, ticket);
        sync.apply_pack_done(PackDone {
            coord,
            ticket,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
    }
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.lod_mesh_counts(), [2, 0, 0, 1, 0]);

    // 粗化替换 c0/c1 -> anc (L1) 通过 MeshSwapBatch 交接，同时远景 far 离开视距立即进入常规卸载队列。
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(anc, sample_geometry())],
        unload: vec![c0, c1],
    }));
    sync.apply_world_event(WorldEvent::MeshUnloaded(far));
    assert_eq!(sync.superseded_count(), 2);
    assert_eq!(sync.pending_despawn_count(), 1);

    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.pending_despawn_count(), 0);
    assert_eq!(sync.superseded_count(), 2);

    sync.remove_pending_pack(anc);
    sync.insert_in_flight_pack(anc, 10);
    sync.apply_pack_done(PackDone {
        coord: anc,
        ticket: 10,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);

    assert_eq!(sync.superseded_count(), 0);
    assert_eq!(sync.pending_despawn_count(), 0);
    assert_eq!(sync.lod_mesh_counts(), [0, 1, 0, 0, 0]);
    assert_eq!(world.resource::<Assets<Mesh>>().len(), 1);
}

#[test]
fn immediate_edit_replaces_mesh_and_invalidates_stale_async_pack() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 0,
            ..StreamerConfig::default()
        },
    );

    let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    sync.insert_in_flight_pack(coord, 1);
    sync.apply_pack_done(PackDone {
        coord,
        ticket: 1,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.total_triangles, 1);

    // 模拟存在在途旧异步打包票据 99。
    sync.insert_in_flight_pack(coord, 99);
    let v = |pos: [f32; 3]| SurfaceVertex {
        position: pos,
        normal: [0.0, 1.0, 0.0],
        materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    let edited_geom = Arc::new(SurfaceGeometry {
        vertices: vec![
            v([0.0, 0.0, 0.0]),
            v([1.0, 0.0, 0.0]),
            v([1.0, 0.0, 1.0]),
            v([0.0, 0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        enclosed_underground: false,
    });

    let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(&mut world);
    let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
    sync.apply_edit_meshes_immediately(
        &mut streamer,
        &[(coord, edited_geom)],
        &mut commands,
        &mut meshes,
        &mat,
        ChunkCoord::default(),
    );
    state.apply(&mut world);

    assert_eq!(sync.total_triangles, 2);
    assert!(sync.in_flight_pack.is_empty());

    // 滞后的旧异步打包结果到达必须被丢弃，不能覆写编辑结果。
    sync.apply_pack_done(PackDone {
        coord,
        ticket: 99,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    assert_eq!(sync.total_triangles, 2);
    assert!(sync.pending_install.is_empty());
}

#[test]
fn runtime_view_config_lod_max_syncs_world_streamer_without_reset() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 4,
            ..StreamerConfig::default()
        },
    );
    let mut sync = WorldSyncState::new(false);
    let focus = ChunkCoord::new(0, 0, 0);
    let cam_pos = [8.0, 15.5, 8.0];
    let cam_fwd = [0.0, 0.0, -1.0];
    let fov = std::f32::consts::FRAC_PI_4;

    sync.sync_streamer_view(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 4,
            lod_quality: LodQuality::Medium,
        },
        focus,
        cam_pos,
        cam_fwd,
        fov,
        720.0,
    );
    assert_eq!(streamer.max_lod(), 4);
    assert_eq!(streamer.lod_quality(), LodQuality::Medium);
    assert_eq!(sync.last_lod_max, Some(4));
    assert_eq!(sync.last_focus, Some(focus));

    sync.sync_streamer_view(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 1,
            lod_quality: LodQuality::High,
        },
        focus,
        cam_pos,
        cam_fwd,
        fov,
        720.0,
    );
    assert_eq!(streamer.max_lod(), 1);
    assert_eq!(streamer.lod_quality(), LodQuality::High);
    assert_eq!(sync.last_lod_max, Some(1));

    sync.sync_streamer_view(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 2,
            lod_quality: LodQuality::Low,
        },
        focus,
        cam_pos,
        cam_fwd,
        fov,
        720.0,
    );
    assert_eq!(streamer.max_lod(), 2);
    assert_eq!(streamer.lod_quality(), LodQuality::Low);
    assert_eq!(sync.last_lod_max, Some(2));

    // 原地 360° 转向（即使已超过 33ms 节拍）不得触发 update_view。
    let t0 = sync
        .last_view_sync_at
        .expect("view sync timestamp recorded");
    let before_rot = sync.last_view;
    for (i, fwd) in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        .into_iter()
        .enumerate()
    {
        sync.sync_streamer_view_at(
            &mut streamer,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 2,
                lod_quality: LodQuality::Low,
            },
            focus,
            cam_pos,
            fwd,
            fov,
            720.0,
            t0 + Duration::from_millis(50 * (i as u64 + 1)),
        );
        assert_eq!(sync.last_view, before_rot);
    }

    // 小于 1.5m 的微抖动（例如 0.2m root_jitter）即使已超过 33ms 也不触发 update_view。
    let jitter_pos = [cam_pos[0] + 1.0, cam_pos[1], cam_pos[2]];
    sync.sync_streamer_view_at(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 2,
            lod_quality: LodQuality::Low,
        },
        focus,
        jitter_pos,
        cam_fwd,
        fov,
        720.0,
        t0 + Duration::from_millis(100),
    );
    assert_eq!(sync.last_view, before_rot);

    // 位移达到 1.5m 但间隔不足 33ms 时受 30Hz 节拍限流，暂不触发。
    let shifted_pos = [cam_pos[0] + 1.5, cam_pos[1], cam_pos[2]];
    sync.sync_streamer_view_at(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 2,
            lod_quality: LodQuality::Low,
        },
        focus,
        shifted_pos,
        cam_fwd,
        fov,
        720.0,
        t0 + Duration::from_millis(16),
    );
    assert_eq!(sync.last_view, before_rot);

    // 位移 >= 1.5m 且间隔 >= 33ms 时立即触发增量视图同步。
    let t1 = t0 + Duration::from_millis(33);
    sync.sync_streamer_view_at(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 2,
            lod_quality: LodQuality::Low,
        },
        focus,
        shifted_pos,
        cam_fwd,
        fov,
        720.0,
        t1,
    );
    assert_eq!(sync.last_view.map(|v| v.camera_pos), Some(shifted_pos));

    // 瞬移 >= 16m 即使在 1ms 内也必须绕过 33ms 限频立即生效。
    let teleport_pos = [shifted_pos[0] + 16.0, shifted_pos[1], shifted_pos[2]];
    sync.sync_streamer_view_at(
        &mut streamer,
        ViewConfig {
            radius_chunks: 2,
            lod_max: 2,
            lod_quality: LodQuality::Low,
        },
        focus,
        teleport_pos,
        cam_fwd,
        fov,
        720.0,
        t1 + Duration::from_millis(1),
    );
    assert_eq!(sync.last_view.map(|v| v.camera_pos), Some(teleport_pos));
}

#[test]
fn window_resize_and_borderless_keep_sse_view_and_lod_tree_invariant() {
    use bevy::app::TaskPoolPlugin;
    use bevy::camera::{Camera3d, RenderTarget};
    use bevy::window::{MonitorSelection, PrimaryWindow, WindowMode, WindowResolution};
    use world::LodTree;

    use crate::camera::{RenderScalePresenter, sync_camera_render_pipeline};
    use crate::settings::{RenderScale, scaled_3d_size};

    let mut app = App::new();
    app.add_plugins(TaskPoolPlugin::default())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<RenderScalePresenter>()
        .insert_resource(SharedTerrainMaterial(Handle::default()))
        .insert_resource(CameraState::new(false))
        .insert_resource(ViewConfig {
            radius_chunks: 2,
            lod_max: 4,
            lod_quality: LodQuality::Medium,
        })
        .insert_resource(WorldSyncState::new(false))
        .add_systems(
            Update,
            sync_camera_render_pipeline.before(drive_world_streaming),
        )
        .add_systems(Update, drive_world_streaming);

    let streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 4,
            ..StreamerConfig::default()
        },
    );
    app.insert_non_send(StreamerHost::from_streamer(streamer));

    let window_entity = app
        .world_mut()
        .spawn((
            PrimaryWindow,
            Window {
                resolution: WindowResolution::new(1280, 720),
                ..default()
            },
        ))
        .id();
    let cam_entity = app
        .world_mut()
        .spawn((
            FlyCamera,
            Camera3d::default(),
            Transform::from_xyz(8.0, 15.5, 8.0),
            Projection::Perspective(PerspectiveProjection::default()),
        ))
        .id();

    app.update();
    let baseline_view = app
        .world()
        .resource::<WorldSyncState>()
        .last_view
        .expect("首帧后必须记录 LodViewParams");
    assert_eq!(baseline_view.viewport_height_px, SSE_REFERENCE_HEIGHT_PX);

    let mut tree = LodTree::default();
    let initial_diff = tree.update(
        baseline_view,
        world::LodContentBounds::default(),
        |_, _, _| world::RegionClass::MaybeSurface,
    );
    assert!(!initial_diff.is_empty());

    for (w, h, mode, scale) in [
        (2560, 1334, WindowMode::Windowed, RenderScale::Scale85),
        (3840, 2160, WindowMode::Windowed, RenderScale::Scale50),
        (
            2560,
            1440,
            WindowMode::BorderlessFullscreen(MonitorSelection::Current),
            RenderScale::Scale75,
        ),
        (
            2560,
            1440,
            WindowMode::BorderlessFullscreen(MonitorSelection::Current),
            RenderScale::Scale100,
        ),
    ] {
        app.world_mut().resource_mut::<RenderScalePresenter>().scale = scale;
        {
            let mut win = app.world_mut().entity_mut(window_entity);
            let mut win = win.get_mut::<Window>().unwrap();
            win.mode = mode;
            win.resolution.set_physical_resolution(w, h);
        }
        app.update();

        if scale == RenderScale::Scale100 {
            assert!(
                app.world()
                    .entity(cam_entity)
                    .get::<RenderTarget>()
                    .unwrap()
                    .as_image()
                    .is_none()
            );
        } else {
            let target_handle = app
                .world()
                .entity(cam_entity)
                .get::<RenderTarget>()
                .unwrap()
                .as_image()
                .cloned()
                .expect("scaled 3D must target offscreen image");
            let img = app
                .world()
                .resource::<Assets<Image>>()
                .get(&target_handle)
                .unwrap();
            assert_eq!((img.width(), img.height()), scaled_3d_size((w, h), scale));
        }

        let current_view = app
            .world()
            .resource::<WorldSyncState>()
            .last_view
            .expect("view params present");
        assert_eq!(current_view, baseline_view);
        assert_eq!(current_view.viewport_height_px, 720.0);

        let diff = tree.update(
            current_view,
            world::LodContentBounds::default(),
            |_, _, _| world::RegionClass::MaybeSurface,
        );
        assert!(
            diff.is_empty(),
            "窗口/渲染缩放切换到 {w}x{h} ({}%) 不得触发 LodTree 变更: {diff:?}",
            scale.percent()
        );
    }
}

#[test]
fn zero_skylight_chunks_skip_shadow_casting_and_restore_on_in_place_edit() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(true);

    let dark_coord = ChunkCoord::new(0, -3, 0);
    let coord = LodCoord::l0(dark_coord);
    sync.l0_skylight.insert(dark_coord, false);
    sync.insert_pending_install(
        coord,
        PendingInstallItem::Fresh {
            packed: Box::new(sample_packed()),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut world, &mut sync, &mat);
    let entity = sync.installed[&coord].entity;
    assert!(
        world.entity(entity).contains::<NotShadowCaster>(),
        "零天光地下 L0 块必须挂 NotShadowCaster"
    );

    // 模拟玩家挖穿洞顶后天光进入：仅通过解耦光照切片更新即可原位移除 NotShadowCaster，无需重建网格。
    let lit_tile = LightChunkUpdate {
        coord: dark_coord,
        has_skylight: true,
        data: world::LightTileData::Uniform {
            rgba: [0, 0, 0, 153],
            valid: 255,
        },
    };
    {
        let mut state: SystemState<Commands> = SystemState::new(&mut world);
        let mut commands = state.get_mut(&mut world).unwrap();
        sync.apply_light_tile_state(&lit_tile, &mut commands, None);
        state.apply(&mut world);
    }
    assert!(
        !world.entity(entity).contains::<NotShadowCaster>(),
        "受天光照射后光照元数据更新必须立即原位移除 NotShadowCaster"
    );

    // 再次封顶至零天光后，仅通过光照切片即可恢复 NotShadowCaster。
    let dark_tile = LightChunkUpdate {
        coord: dark_coord,
        has_skylight: false,
        data: world::LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        },
    };
    {
        let mut state: SystemState<Commands> = SystemState::new(&mut world);
        let mut commands = state.get_mut(&mut world).unwrap();
        sync.apply_light_tile_state(&dark_tile, &mut commands, None);
        state.apply(&mut world);
    }
    assert!(
        world.entity(entity).contains::<NotShadowCaster>(),
        "重新封闭为零天光后必须恢复 NotShadowCaster"
    );

    // L1 地下封闭洞穴块同样直接凭 enclosed_underground 免投射太阳阴影。
    let l1_coord = LodCoord::new(1, ChunkCoord::new(0, -2, 0));
    let mut l1_geom = (*sample_geometry()).clone();
    l1_geom.enclosed_underground = true;
    let mut scratch = MeshPackScratch::default();
    let l1_packed = pack_terrain_mesh(&l1_geom, &mut scratch).unwrap();
    assert!(l1_packed.enclosed_underground);
    sync.insert_pending_install(
        l1_coord,
        PendingInstallItem::Fresh {
            packed: Box::new(l1_packed),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut world, &mut sync, &mat);
    assert!(
        world
            .entity(sync.installed[&l1_coord].entity)
            .contains::<NotShadowCaster>(),
        "L1 地下封闭洞穴块必须挂 NotShadowCaster"
    );

    // 暴露在地表的 L2 粗块与 L0/L1 一样参与阴影投射，封闭地下 L2 则跳过阴影投射（阴影与 LOD 层级解耦）。
    let l2_exposed = LodCoord::new(2, ChunkCoord::new(1, 0, 0));
    sync.insert_pending_install(
        l2_exposed,
        PendingInstallItem::Fresh {
            packed: Box::new(sample_packed()),
            source_geom: Weak::new(),
        },
    );
    let l2_enclosed = LodCoord::new(2, ChunkCoord::new(1, -2, 0));
    let mut l2_enc_geom = (*sample_geometry()).clone();
    l2_enc_geom.enclosed_underground = true;
    let l2_enc_packed = pack_terrain_mesh(&l2_enc_geom, &mut scratch).unwrap();
    sync.insert_pending_install(
        l2_enclosed,
        PendingInstallItem::Fresh {
            packed: Box::new(l2_enc_packed),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut world, &mut sync, &mat);
    assert!(
        !world
            .entity(sync.installed[&l2_exposed].entity)
            .contains::<NotShadowCaster>(),
        "地表暴露 L2 块必须参与阴影投射"
    );
    assert!(
        world
            .entity(sync.installed[&l2_enclosed].entity)
            .contains::<NotShadowCaster>(),
        "封闭地下 L2 块必须挂 NotShadowCaster"
    );
}

#[test]
fn gpu_lru_parks_hidden_restores_same_arc_invalidates_new_arc_and_clears() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    let coord = LodCoord::new(1, ChunkCoord::new(2, 0, -1));
    let cached_arc = sample_geometry();
    let mut scratch = MeshPackScratch::default();
    let packed = pack_terrain_mesh(&cached_arc, &mut scratch).unwrap();

    sync.insert_in_flight_pack(coord, 1);
    sync.apply_pack_done(PackDone {
        coord,
        ticket: 1,
        packed: Some(packed),
        source_geom: Arc::downgrade(&cached_arc),
    });
    step_ecs(&mut world, &mut sync, &mat);
    let orig_entity = sync.installed[&coord].entity;
    assert_eq!(sync.visible_mesh_count(), 1);
    let packed_bytes = sync.installed[&coord].gpu_bytes;
    assert_eq!(sync.resident_gpu_bytes(), packed_bytes);

    // 卸载时上游仍持有强引用 -> 隐藏泊入 GPU LRU，不销毁实体与网格；resident_gpu_bytes 必须仍计入。
    sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.visible_mesh_count(), 0);
    assert_eq!(sync.gpu_lru.entries.len(), 1);
    assert_eq!(sync.resident_gpu_bytes(), packed_bytes);
    assert_eq!(
        *world.entity(orig_entity).get::<Visibility>().unwrap(),
        Visibility::Hidden
    );

    // 上游折返返回同一 Arc -> 直接 O(1) 恢复原实体并切回 Visibility::Inherited（零打包）。
    sync.apply_world_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&cached_arc),
    });
    assert!(sync.pending_pack.is_empty(), "GPU LRU 命中不得重新入队打包");
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.installed[&coord].entity, orig_entity);
    assert_eq!(sync.gpu_lru_restores_total, 1);
    assert_eq!(
        *world.entity(orig_entity).get::<Visibility>().unwrap(),
        Visibility::Inherited
    );

    // 再次泊入后，上游发来新编辑后的不同 Arc -> 淘汰旧缓存实体并走新打包路径。
    sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
    step_ecs(&mut world, &mut sync, &mat);
    let edited_arc = sample_geometry();
    sync.apply_world_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&edited_arc),
    });
    assert!(sync.pending_pack.contains_key(&coord));
    step_ecs(&mut world, &mut sync, &mat);
    assert!(
        world.get_entity(orig_entity).is_err(),
        "新 Arc 到达后旧缓存实体必须销毁"
    );

    // 再次安装并泊入后执行 clear_all -> 零 TerrainChunk 实体与 Mesh 资产残留。
    let packed2 = pack_terrain_mesh(&edited_arc, &mut scratch).unwrap();
    sync.remove_pending_pack(coord);
    sync.insert_in_flight_pack(coord, 2);
    sync.apply_pack_done(PackDone {
        coord,
        ticket: 2,
        packed: Some(packed2),
        source_geom: Arc::downgrade(&edited_arc),
    });
    step_ecs(&mut world, &mut sync, &mat);
    sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.gpu_lru.entries.len(), 1);

    {
        type ClearParams<'w, 's> = (
            Commands<'w, 's>,
            ResMut<'w, Assets<Mesh>>,
            Query<'w, 's, Entity, With<TerrainChunk>>,
        );
        let mut state: SystemState<ClearParams> = SystemState::new(&mut world);
        let (mut commands, mut meshes, terrain_q) = state.get_mut(&mut world).unwrap();
        sync.clear_all(&mut commands, &mut meshes, &terrain_q);
        state.apply(&mut world);
    }
    assert!(sync.gpu_lru.entries.is_empty());
    assert_eq!(world.resource::<Assets<Mesh>>().len(), 0);
    let mut q = world.query_filtered::<Entity, With<TerrainChunk>>();
    assert_eq!(q.iter(&world).count(), 0);
}

#[test]
fn edit_during_refinement_shares_superseded_swap_rule_without_parent_child_overlap() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );

    // 1. 安装 L1 粗父块。
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    sync.insert_in_flight_pack(anc, 1);
    sync.apply_pack_done(PackDone {
        coord: anc,
        ticket: 1,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    let anc_entity = sync.installed[&anc].entity;

    // 2. 开始细化为 2 个 L0 子块：通过权威 MeshSwapBatch 入队打包，粗父块保持在屏等待。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(c0, sample_geometry()), (c1, sample_geometry())],
        unload: vec![anc],
    }));
    assert_eq!(sync.superseded_count(), 1);
    assert_eq!(sync.installed.len(), 1);

    // 3. 在兄弟块 c1 仍在 pending_pack 时，即时编辑 c0：
    //    必须与流式安装共用换挡规则——不得提前安装 c0 导致父子同屏重叠！
    let v = |pos: [f32; 3]| SurfaceVertex {
        position: pos,
        normal: [0.0, 1.0, 0.0],
        materials: [NaturalId(1), NaturalId(0), NaturalId(0), NaturalId(0)],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    let edited_c0 = Arc::new(SurfaceGeometry {
        vertices: vec![
            v([0.0, 0.0, 0.0]),
            v([1.0, 0.0, 0.0]),
            v([0.0, 0.0, 1.0]),
            v([1.0, 0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 1, 3, 2],
        enclosed_underground: false,
    });
    {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(&mut world);
        let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
        sync.apply_edit_meshes_immediately(
            &mut streamer,
            &[(c0, edited_c0)],
            &mut commands,
            &mut meshes,
            &mat,
            ChunkCoord::default(),
        );
        state.apply(&mut world);
    }
    assert!(
        !sync.installed.contains_key(&c0),
        "兄弟块未打包完成前，编辑子块不得提前安装造成父子 Z-fighting"
    );
    assert!(sync.pending_install.contains_key(&c0));
    assert!(world.get_entity(anc_entity).is_ok());

    // 4. 兄弟块 c1 完成打包：整组（含编辑后的 2-tri c0）原子替换并退役粗父块。
    sync.remove_pending_pack(c1);
    sync.insert_in_flight_pack(c1, 2);
    sync.apply_pack_done(PackDone {
        coord: c1,
        ticket: 2,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);

    assert!(world.get_entity(anc_entity).is_err());
    assert_eq!(sync.superseded_count(), 0);
    assert!(sync.installed.contains_key(&c0));
    assert!(sync.installed.contains_key(&c1));
    assert_eq!(
        sync.installed[&c0].triangles, 2,
        "原子替换后必须使用编辑后的新几何"
    );
}

#[test]
fn streaming_in_flight_limits_scale_with_worker_count_and_respect_backpressure() {
    assert_eq!(streaming_in_flight_limits(1, false, 0), (2, 2));
    assert_eq!(streaming_in_flight_limits(6, false, 0), (6, 6));
    assert_eq!(streaming_in_flight_limits(16, false, 0), (16, 16));
    assert_eq!(
        streaming_in_flight_limits(6, false, INTERACTIVE_MAX_PENDING_INSTALL),
        (6, 0)
    );
    assert_eq!(streaming_in_flight_limits(1, true, 0), (64, 64));
    assert_eq!(streaming_in_flight_limits(6, true, 0), (96, 96));
    assert_eq!(streaming_in_flight_limits(20, true, 0), (256, 256));
}

#[test]
fn cpu_mesh_cache_bytes_reports_real_streamer_mesh_lru_bytes() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );
    let mut events = Vec::new();
    let origin = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(origin, 2);
    streamer.wait_until_idle(&mut events);

    let mut sync = WorldSyncState::new(false);
    sync.last_stats = streamer.stats();
    assert_eq!(
        sync.cpu_mesh_cache_bytes(),
        sync.last_stats.mesh_cache_bytes
    );

    // 向 +X 移动使部分边缘网格离开当前 Render Cut 并落入 CPU MeshLruCache，验证直接上报真实字节数。
    events.clear();
    streamer.update_focus(ChunkCoord::new(4, 0, 0), 2);
    streamer.wait_until_idle(&mut events);
    sync.last_stats = streamer.stats();
    assert!(sync.last_stats.mesh_cache_bytes > 0);
    assert_eq!(
        sync.cpu_mesh_cache_bytes(),
        sync.last_stats.mesh_cache_bytes
    );
}

#[test]
fn mesh_inventory_skips_traversal_when_no_consumer_and_collects_on_demand() {
    use bevy::render::MainWorld;

    let mut main_world = World::new();
    main_world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let packed = sample_packed();
    let expected_gpu_bytes = packed.stats.gpu_bytes;
    sync.insert_pending_install(
        coord,
        PendingInstallItem::Fresh {
            packed: Box::new(packed),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut main_world, &mut sync, &mat);
    assert_eq!(sync.resident_gpu_bytes(), expected_gpu_bytes);

    // 再安装一块进入待替换批次暂留与一块泊入 gpu_lru：resident_gpu_bytes 必须严格覆盖全部驻留网格。
    let sup_coord = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let sup_packed = sample_packed();
    let sup_bytes = sup_packed.stats.gpu_bytes;
    sync.insert_pending_install(
        sup_coord,
        PendingInstallItem::Fresh {
            packed: Box::new(sup_packed),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut main_world, &mut sync, &mat);
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
        unload: vec![sup_coord],
    }));
    assert_eq!(sync.superseded_count(), 1);

    let lru_coord = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
    let lru_arc = sample_geometry();
    let mut scratch = MeshPackScratch::default();
    let lru_packed = pack_terrain_mesh(&lru_arc, &mut scratch).unwrap();
    let lru_bytes = lru_packed.stats.gpu_bytes;
    sync.insert_in_flight_pack(lru_coord, 99);
    sync.apply_pack_done(PackDone {
        coord: lru_coord,
        ticket: 99,
        packed: Some(lru_packed),
        source_geom: Arc::downgrade(&lru_arc),
    });
    step_ecs(&mut main_world, &mut sync, &mat);
    sync.apply_world_event(WorldEvent::MeshUnloaded(lru_coord));
    step_ecs(&mut main_world, &mut sync, &mat);
    assert_eq!(sync.gpu_lru.entries.len(), 1);
    assert_eq!(
        sync.resident_gpu_bytes(),
        expected_gpu_bytes + sup_bytes + lru_bytes
    );

    let telemetry = Arc::new(RenderTelemetry::default());
    let mut mw = MainWorld::default();
    *mw = main_world;
    let mut render_world = World::new();
    render_world.insert_resource(mw);
    render_world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
    render_world.init_resource::<ExtractedTerrainMeshes>();
    render_world.insert_resource(RenderAssets::<RenderMesh>::default());

    let mut extract_sched = Schedule::new(ExtractSchedule);
    extract_sched.add_systems(extract_terrain_meshes);
    let mut render_sched = Render::base_schedule();
    render_sched.add_systems(collect_render_metrics);

    // 1. 无活跃消费者（HUD 隐藏 + 非基准 + 非录制）：连续多帧执行零次全量地形网格盘点遍历，且 fresh 为 false。
    for _ in 0..5 {
        extract_sched.run(&mut render_world);
        render_sched.run(&mut render_world);
        let extracted = render_world.resource::<ExtractedTerrainMeshes>();
        assert!(!extracted.collect_inventory);
        assert!(extracted.meshes.is_empty());
        assert!(!telemetry.gpu_geom_bytes_is_fresh());
    }
    assert_eq!(telemetry.mesh_inventory_passes(), 0);

    // 2. HUD 打开时：按需执行地形网格提取并置位 gpu_geom_bytes_fresh=true。
    telemetry.set_hud_inventory_active(true);
    extract_sched.run(&mut render_world);
    render_sched.run(&mut render_world);
    {
        let extracted = render_world.resource::<ExtractedTerrainMeshes>();
        assert!(extracted.collect_inventory);
        assert_eq!(extracted.meshes.len(), 3);
    }
    assert_eq!(telemetry.mesh_inventory_passes(), 1);
    assert!(telemetry.gpu_geom_bytes_is_fresh());

    // 3. HUD 再次隐藏：立即使 gpu_geom_bytes_fresh=false，开启基准继续盘点，基准结束后停止盘点并清 fresh。
    telemetry.set_hud_inventory_active(false);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());
    telemetry.set_bench_inventory_active(true);
    extract_sched.run(&mut render_world);
    render_sched.run(&mut render_world);
    assert_eq!(telemetry.mesh_inventory_passes(), 2);
    assert!(telemetry.gpu_geom_bytes_is_fresh());

    telemetry.set_bench_inventory_active(false);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());
    extract_sched.run(&mut render_world);
    render_sched.run(&mut render_world);
    assert_eq!(telemetry.mesh_inventory_passes(), 2);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());
    assert!(
        render_world
            .resource::<ExtractedTerrainMeshes>()
            .meshes
            .is_empty()
    );
}

#[test]
fn resident_gpu_bytes_conserves_across_restored_and_pending_despawn_backlog() {
    use crate::mesh_pack::mesh_gpu_bytes;

    let live_ecs_bytes = |world: &mut World| -> usize {
        let mut q = world.query_filtered::<&Mesh3d, With<TerrainChunk>>();
        let mesh_ids: Vec<_> = q.iter(world).map(|m| m.0.id()).collect();
        let meshes = world.resource::<Assets<Mesh>>();
        mesh_ids
            .into_iter()
            .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
            .sum()
    };

    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut scratch = MeshPackScratch::default();

    // 1. 安装 4 个带 Arc 的区块并卸载入 gpu_lru，再同时命中返回使其跨帧滞留于 pending_install(Restored)。
    let arcs: Vec<_> = (0..4).map(|_| sample_geometry()).collect();
    for (i, arc) in arcs.iter().enumerate() {
        let coord = LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0));
        let packed = pack_terrain_mesh(arc, &mut scratch).unwrap();
        sync.insert_in_flight_pack(coord, (i + 1) as u64);
        sync.apply_pack_done(PackDone {
            coord,
            ticket: (i + 1) as u64,
            packed: Some(packed),
            source_geom: Arc::downgrade(arc),
        });
    }
    // 单帧预算 3 个：先分 2 帧安装全部 4 个。
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
    assert_eq!(sync.installed.len(), 4);

    for i in 0..4 {
        sync.apply_world_event(WorldEvent::MeshUnloaded(LodCoord::new(
            1,
            ChunkCoord::new(i, 0, 0),
        )));
    }
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.gpu_lru.entries.len(), 4);
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));

    for (i, arc) in arcs.iter().enumerate() {
        sync.apply_world_event(WorldEvent::MeshReady {
            coord: LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0)),
            geometry: Arc::clone(arc),
        });
    }
    assert_eq!(sync.pending_install.len(), 4);
    // 预算 3 个 -> 第 1 帧恢复 3 个，剩 1 个 Restored 跨帧滞留于 pending_install。
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.pending_install.len(), 1);
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
    step_ecs(&mut world, &mut sync, &mat);
    assert!(sync.pending_install.is_empty());
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));

    // 2. 安装 15 个无弱引用快并全部卸载，制造 >12 个 pending_despawn 跨帧积压。
    for i in 0..15 {
        let coord = LodCoord::l0(ChunkCoord::new(i, 0, 1));
        sync.insert_pending_install(
            coord,
            PendingInstallItem::Fresh {
                packed: Box::new(sample_packed()),
                source_geom: Weak::new(),
            },
        );
    }
    for _ in 0..5 {
        step_ecs(&mut world, &mut sync, &mat);
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
    }
    assert!(sync.pending_install.is_empty());

    for i in 0..15 {
        sync.apply_world_event(WorldEvent::MeshUnloaded(LodCoord::l0(ChunkCoord::new(
            i, 0, 1,
        ))));
    }
    assert_eq!(sync.pending_despawn_count(), 15);
    // 第 1 帧受 INTERACTIVE_DESPAWN_CAP=12 限制保留 >=3 个跨帧积压实体，守恒值必须仍与存活实体精确相等。
    step_ecs(&mut world, &mut sync, &mat);
    assert!(sync.pending_despawn_count() >= 3);
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));

    // 排空剩余 pending_despawn 后继续精确相等。
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.pending_despawn_count(), 0);
    assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(&mut world));
}

#[test]
fn clear_all_removes_only_tracked_terrain_meshes_and_preserves_unrelated_meshes() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut scratch = MeshPackScratch::default();

    // 非地形 Mesh 资产与非地形实体（模拟 Gizmo / 预览网格）。
    let non_terrain_handle = world
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::from(Cuboid::default()));
    let non_terrain_entity = world
        .spawn((Transform::default(), Mesh3d(non_terrain_handle.clone())))
        .id();

    let mut terrain_handles = Vec::new();

    // 1. installed
    let c_inst = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    sync.insert_pending_install(
        c_inst,
        PendingInstallItem::Fresh {
            packed: Box::new(sample_packed()),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut world, &mut sync, &mat);
    terrain_handles.push(sync.installed[&c_inst].mesh.clone());

    // 2. 待替换批次暂留
    let c_sup = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    sync.insert_pending_install(
        c_sup,
        PendingInstallItem::Fresh {
            packed: Box::new(sample_packed()),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut world, &mut sync, &mat);
    terrain_handles.push(sync.installed[&c_sup].mesh.clone());
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
        unload: vec![c_sup],
    }));
    assert!(sync.is_pending_swap_unload(c_sup));

    // 3. gpu_lru
    let c_lru = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
    let arc_lru = sample_geometry();
    let packed_lru = pack_terrain_mesh(&arc_lru, &mut scratch).unwrap();
    sync.insert_in_flight_pack(c_lru, 10);
    sync.apply_pack_done(PackDone {
        coord: c_lru,
        ticket: 10,
        packed: Some(packed_lru),
        source_geom: Arc::downgrade(&arc_lru),
    });
    step_ecs(&mut world, &mut sync, &mat);
    terrain_handles.push(sync.installed[&c_lru].mesh.clone());
    sync.apply_world_event(WorldEvent::MeshUnloaded(c_lru));
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(sync.gpu_lru.entries.len(), 1);

    // 4. pending_install (Restored)
    let c_restored = LodCoord::new(1, ChunkCoord::new(2, 0, 0));
    let arc_restored = sample_geometry();
    let packed_restored = pack_terrain_mesh(&arc_restored, &mut scratch).unwrap();
    sync.insert_in_flight_pack(c_restored, 11);
    sync.apply_pack_done(PackDone {
        coord: c_restored,
        ticket: 11,
        packed: Some(packed_restored),
        source_geom: Arc::downgrade(&arc_restored),
    });
    step_ecs(&mut world, &mut sync, &mat);
    terrain_handles.push(sync.installed[&c_restored].mesh.clone());
    sync.apply_world_event(WorldEvent::MeshUnloaded(c_restored));
    step_ecs(&mut world, &mut sync, &mat);
    sync.apply_world_event(WorldEvent::MeshReady {
        coord: c_restored,
        geometry: Arc::clone(&arc_restored),
    });
    assert!(matches!(
        sync.pending_install.get(&c_restored),
        Some(PendingInstallItem::Restored(_))
    ));

    // 5. pending_despawn
    let c_despawn = LodCoord::l0(ChunkCoord::new(0, 0, 2));
    sync.insert_pending_install(
        c_despawn,
        PendingInstallItem::Fresh {
            packed: Box::new(sample_packed()),
            source_geom: Weak::new(),
        },
    );
    step_ecs(&mut world, &mut sync, &mat);
    terrain_handles.push(sync.installed[&c_despawn].mesh.clone());
    sync.apply_world_event(WorldEvent::MeshUnloaded(c_despawn));
    assert_eq!(sync.pending_despawn.len(), 1);
    assert!(sync.resident_gpu_bytes() > 0);

    {
        type ClearParams<'w, 's> = (
            Commands<'w, 's>,
            ResMut<'w, Assets<Mesh>>,
            Query<'w, 's, Entity, With<TerrainChunk>>,
        );
        let mut state: SystemState<ClearParams> = SystemState::new(&mut world);
        let (mut commands, mut meshes, terrain_q) = state.get_mut(&mut world).unwrap();
        sync.clear_all(&mut commands, &mut meshes, &terrain_q);
        state.apply(&mut world);
    }

    let meshes = world.resource::<Assets<Mesh>>();
    for h in &terrain_handles {
        assert!(meshes.get(h).is_none(), "地形网格资产必须全部释放");
    }
    assert!(
        meshes.get(&non_terrain_handle).is_some(),
        "非地形网格资产在 clear_all 后必须完整保留"
    );
    assert_eq!(meshes.len(), 1);
    assert!(world.get_entity(non_terrain_entity).is_ok());
    assert_eq!(
        world
            .query_filtered::<Entity, With<TerrainChunk>>()
            .iter(&world)
            .count(),
        0
    );
    assert_eq!(sync.resident_gpu_bytes(), 0);
    assert!(sync.installed.is_empty());
    assert!(sync.pending_swaps.is_empty());
    assert!(sync.coord_to_swap.is_empty());
    assert_eq!(sync.superseded_count(), 0);
    assert!(sync.gpu_lru.entries.is_empty());
    assert!(sync.pending_install.is_empty());
    assert!(sync.pending_despawn.is_empty());
}

#[test]
fn cross_neighbor_transition_spec_swap_commits_atomically_same_frame() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    // 1. 初始安装两个相邻 L1 粗块：anc (0,0,0) 与跨邻块 nb (1,0,0)。
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    for (idx, coord) in [anc, nb].into_iter().enumerate() {
        let ticket = (idx + 1) as u64;
        sync.insert_in_flight_pack(coord, ticket);
        sync.apply_pack_done(PackDone {
            coord,
            ticket,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
    }
    step_ecs(&mut world, &mut sync, &mat);
    let orig_anc_entity = sync.installed[&anc].entity;
    let orig_nb_entity = sync.installed[&nb].entity;

    // 2. 权威流式器发出单一原子换挡批次：细化 anc -> c0，并同步更新跨邻块 nb 的过渡面网格。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(c0, sample_geometry()), (nb, sample_geometry())],
        unload: vec![anc],
    }));

    // 仅 nb 先打包完成，c0 仍在 pending_pack：跨邻块 nb 不得提前热替，anc 不得提前销毁（零单边缝）。
    sync.remove_pending_pack(nb);
    sync.insert_in_flight_pack(nb, 10);
    sync.apply_pack_done(PackDone {
        coord: nb,
        ticket: 10,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert_eq!(
        sync.installed[&nb].entity, orig_nb_entity,
        "跨邻块过渡面网格必须与被细化子块同帧原子提交，不得抢跑制造 1 帧边界缝"
    );
    assert!(sync.installed.contains_key(&anc));
    assert!(!sync.installed.contains_key(&c0));

    // c0 打包完成：同帧一次性提交 c0 + 新 nb 并退役 anc。
    sync.remove_pending_pack(c0);
    sync.insert_in_flight_pack(c0, 11);
    sync.apply_pack_done(PackDone {
        coord: c0,
        ticket: 11,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert!(world.get_entity(orig_anc_entity).is_err());
    assert!(sync.installed.contains_key(&c0));
    assert_ne!(sync.installed[&nb].entity, orig_nb_entity);
    assert_eq!(sync.superseded_count(), 0);
    assert!(sync.pending_swaps.is_empty());
}

#[test]
fn chained_and_reversed_swap_batches_compose_cleanly_without_overlap_or_leak() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    // 安装初始 L2 祖块 A（保留强引用以验证快速折返零重打包）。
    let a = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    let a_geom = sample_geometry();
    let mut scratch = MeshPackScratch::default();
    let a_packed = pack_terrain_mesh(&a_geom, &mut scratch).unwrap();
    sync.insert_in_flight_pack(a, 1);
    sync.apply_pack_done(PackDone {
        coord: a,
        ticket: 1,
        packed: Some(a_packed),
        source_geom: Arc::downgrade(&a_geom),
    });
    step_ecs(&mut world, &mut sync, &mat);
    let orig_a_entity = sync.installed[&a].entity;

    // 1. 快速折返：A -> {B0, B1} 尚未打包完成时，立即逆转 {B0, B1} -> A（同一 Arc）。
    let b0 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let b1 = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(b0, sample_geometry()), (b1, sample_geometry())],
        unload: vec![a],
    }));
    assert_eq!(sync.superseded_count(), 1);
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(a, Arc::clone(&a_geom))],
        unload: vec![b0, b1],
    }));
    assert!(
        sync.pending_swaps.is_empty() && sync.pending_pack.is_empty(),
        "快速折返同一 Arc 必须直接抵消换挡批次且零重打包"
    );
    assert_eq!(sync.installed[&a].entity, orig_a_entity);
    assert_eq!(sync.superseded_count(), 0);

    // 2. 级联细化：A -> {B0, B1} 尚未打包完成时，B0 继续细化为 {C0, C1} -> 合并为净原子替换 A -> {B1, C0, C1}。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(b0, sample_geometry()), (b1, sample_geometry())],
        unload: vec![a],
    }));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(c0, sample_geometry()), (c1, sample_geometry())],
        unload: vec![b0],
    }));
    assert!(!sync.pending_pack.contains_key(&b0));
    assert_eq!(sync.pending_swaps.len(), 1);
    assert_eq!(sync.superseded_count(), 1);

    for (idx, coord) in [b1, c0, c1].into_iter().enumerate() {
        let ticket = (idx + 20) as u64;
        sync.remove_pending_pack(coord);
        sync.insert_in_flight_pack(coord, ticket);
        sync.apply_pack_done(PackDone {
            coord,
            ticket,
            packed: Some(sample_packed()),
            source_geom: Weak::new(),
        });
    }
    step_ecs(&mut world, &mut sync, &mat);
    assert!(!sync.installed.contains_key(&a));
    assert!(!sync.installed.contains_key(&b0));
    assert!(sync.installed.contains_key(&b1));
    assert!(sync.installed.contains_key(&c0));
    assert!(sync.installed.contains_key(&c1));
    assert!(sync.pending_swaps.is_empty());
    assert_eq!(sync.superseded_count(), 0);
}

#[test]
fn independent_child_mesh_ready_and_edit_inherit_pending_ancestor_unload_swap() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );

    // 1. 安装 L1 父块 P。
    let parent = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    sync.insert_in_flight_pack(parent, 1);
    sync.apply_pack_done(PackDone {
        coord: parent,
        ticket: 1,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert!(sync.installed.contains_key(&parent));

    // 2. 局部细化：仅 C0 替换 P（P 留在待退役批次，等待 C0 打包）。
    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let c1 = LodCoord::l0(ChunkCoord::new(1, 0, 0));
    let c2 = LodCoord::l0(ChunkCoord::new(0, 0, 1));
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(c0, sample_geometry())],
        unload: vec![parent],
    }));

    // 3. 视野扩展后世界层对已退役 P 下的另一子块 C1 发独立 MeshReady：
    //    必须自动并入 P 的未提交换挡批次，即使 C1 先打包完也不得与 P 同屏重叠。
    sync.apply_world_event(WorldEvent::MeshReady {
        coord: c1,
        geometry: sample_geometry(),
    });
    sync.remove_pending_pack(c1);
    sync.insert_in_flight_pack(c1, 2);
    sync.apply_pack_done(PackDone {
        coord: c1,
        ticket: 2,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert!(
        sync.installed.contains_key(&parent) && !sync.installed.contains_key(&c1),
        "C1 必须等待所属父块 P 换挡批次一起提交，不得与 P 同屏重叠"
    );

    // 4. 在 P 仍未退役时，另一子块 C2 经即时编辑直达 apply_edit_meshes_immediately：
    //    不得被 has_installed_ancestor 吞掉，而应并入 P 的换挡批次，随 C0 就绪后同帧原子上屏。
    {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(&mut world);
        let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
        sync.apply_edit_meshes_immediately(
            &mut streamer,
            &[(c2, sample_geometry())],
            &mut commands,
            &mut meshes,
            &mat,
            ChunkCoord::default(),
        );
        state.apply(&mut world);
    }
    assert!(
        sync.installed.contains_key(&parent) && !sync.installed.contains_key(&c2),
        "C0 未打包前 C2 必须挂在 P 的换挡批次内等待，不得提前安装也不得被静默丢弃"
    );

    // 5. C0 完成打包：单帧原子安装 C0/C1/C2 并退役 P（零重叠、零永久缺失）。
    sync.remove_pending_pack(c0);
    sync.insert_in_flight_pack(c0, 3);
    sync.apply_pack_done(PackDone {
        coord: c0,
        ticket: 3,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert!(!sync.installed.contains_key(&parent));
    assert!(sync.installed.contains_key(&c0));
    assert!(sync.installed.contains_key(&c1));
    assert!(sync.installed.contains_key(&c2));
    assert!(sync.pending_swaps.is_empty());
    assert_eq!(sync.superseded_count(), 0);
}

#[test]
fn empty_swap_install_slot_counts_as_queued_in_probe_and_demand_snapshot() {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    let c0 = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let anc = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let nb = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    sync.insert_in_flight_pack(c0, 1);
    sync.apply_pack_done(PackDone {
        coord: c0,
        ticket: 1,
        packed: Some(sample_packed()),
        source_geom: Weak::new(),
    });
    step_ecs(&mut world, &mut sync, &mat);

    // 粗化批次：anc 为空几何（SwapInstallSlot::Empty），但同批邻块 nb 仍在等待打包，故 c0 暂留屏幕。
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![
            (anc, Arc::new(SurfaceGeometry::default())),
            (nb, sample_geometry()),
        ],
        unload: vec![c0],
    }));

    assert_eq!(
        sync.probe_spatial_point([8.0, 8.0, 8.0], None),
        SpatialProbeStatus::ValidParentFallback,
        "空几何粗化槽等待同批邻块打包期间，旧细块合法在屏，必须分类为 ValidParentFallback"
    );
    let snap = sync.spatial_demand_snapshot(None);
    assert_eq!(
        snap.undelivered_target_chunks, 2,
        "pending_pack(nb) + SwapInstallSlot::Empty(anc) 必须均计入未交付排队数"
    );
}

#[test]
fn interleaved_refinement_and_single_channel_edits_have_no_overlap_holes_or_byte_drift() {
    use crate::mesh_pack::mesh_gpu_bytes;

    let live_ecs_bytes = |world: &mut World| -> usize {
        let mut q = world.query_filtered::<&Mesh3d, With<TerrainChunk>>();
        let mesh_ids: Vec<_> = q.iter(world).map(|m| m.0.id()).collect();
        let meshes = world.resource::<Assets<Mesh>>();
        mesh_ids
            .into_iter()
            .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
            .sum()
    };

    let assert_no_overlap_and_conserved = |world: &mut World, sync: &WorldSyncState| {
        let live_coords: Vec<LodCoord> = sync.installed.keys().copied().collect();
        for &node in &live_coords {
            let mut cur = node;
            while cur.level < MAX_LOD_LEVEL {
                cur = cur.parent();
                assert!(
                    !live_coords.contains(&cur),
                    "细化/编辑交错期间不得出现父子重叠: child={node:?}, parent={cur:?}"
                );
            }
        }
        assert_eq!(sync.resident_gpu_bytes(), live_ecs_bytes(world));
    };

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 1,
        },
    )
    .with_content(Arc::clone(&content));

    // 1. 先在粗视距下稳态安装 L1 地形（确认 anc 作为 L1 已安装）。
    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let coarse_view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 2,
    };
    streamer.update_view(coarse_view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    for ev in events.drain(..) {
        sync.apply_world_event(ev);
    }
    let mut ticket = 1_u64;
    while let Some((&coord, _)) = sync.pending_pack.iter().next() {
        let geom = sync.remove_pending_pack(coord).unwrap();
        let packed = pack_with_tls(&geom);
        sync.insert_in_flight_pack(coord, ticket);
        sync.apply_pack_done(PackDone {
            coord,
            ticket,
            packed,
            source_geom: Arc::downgrade(&geom),
        });
        ticket += 1;
    }
    while !sync.pending_install.is_empty() {
        step_ecs(&mut world, &mut sync, &mat);
        assert_no_overlap_and_conserved(&mut world, &sync);
    }
    assert!(
        sync.installed.contains_key(&anc),
        "粗视距下应先安装 L1 节点"
    );
    let coarse_l0_count = sync.installed_by_level[0];

    // 2. 切入近距触发连续 L1 -> L0 细化，并在打包交错途中对已交付 L0 块执行即时本地编辑。
    let fine_view = LodViewParams {
        camera_pos: [40.0, 16.0, 8.0],
        viewport_height_px: 180.0,
        ..coarse_view
    };
    streamer.update_view(fine_view);
    let edited_lod = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let mut edited_arc: Option<Arc<SurfaceGeometry>> = None;
    let settle_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < settle_deadline {
        events.clear();
        streamer.poll_with_budget(&mut events, None);
        for ev in events.drain(..) {
            sync.apply_world_event(ev);
        }

        // 每次仅打包少量队列，刻意拉长多帧细化换挡窗口并插入即时编辑。
        let batch: Vec<LodCoord> = sync.pending_pack.keys().copied().take(2).collect();
        for coord in batch {
            if let Some(geom) = sync.remove_pending_pack(coord) {
                let packed = pack_with_tls(&geom);
                sync.insert_in_flight_pack(coord, ticket);
                sync.apply_pack_done(PackDone {
                    coord,
                    ticket,
                    packed,
                    source_geom: Arc::downgrade(&geom),
                });
                ticket += 1;
            }
        }

        if edited_arc.is_none()
            && sync.installed.contains_key(&edited_lod)
            && streamer.chunk(edited_lod.coord).is_some()
        {
            let outcome = streamer.edit_block([4, 16, 4], brick);
            assert_eq!(outcome.modified_voxels, 1);
            edited_arc = outcome
                .updated_meshes
                .iter()
                .find(|(c, _)| *c == edited_lod)
                .map(|(_, g)| Arc::clone(g));
            assert!(edited_arc.is_some(), "编辑区块必须出现在 updated_meshes 中");

            // 先断言 poll() 不重复发射已由 updated_meshes 返回的 MeshReady，再消费单通道更新。
            let mut poll_check = Vec::new();
            streamer.poll(&mut poll_check);
            assert!(
                !poll_check.iter().any(|ev| matches!(
                    ev,
                    WorldEvent::MeshReady { coord, .. }
                        if outcome.updated_meshes.iter().any(|(c, _)| c == coord)
                )),
                "单通道交付后 poll() 不得重复发射 MeshReady"
            );
            for ev in poll_check {
                sync.apply_world_event(ev);
            }

            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &outcome.updated_meshes,
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
            assert_no_overlap_and_conserved(&mut world, &sync);
        }

        step_ecs(&mut world, &mut sync, &mat);
        assert_no_overlap_and_conserved(&mut world, &sync);

        sync.streamer_idle = streamer.is_idle();
        if sync.is_settled() {
            break;
        }
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    let _edited_arc = edited_arc.expect("细化过程中应完成一次即时编辑");
    assert!(sync.is_settled(), "连续细化与编辑交错后必须完全收敛");
    assert_eq!(sync.superseded_count(), 0);
    assert!(!sync.installed.contains_key(&anc), "粗祖先细化后必须退役");
    assert!(sync.installed_by_level[0] > coarse_l0_count);
    assert_eq!(
        sync.installed_by_level[0],
        streamer.collider().len(),
        "收敛后已安装 L0 网格数必须与非空 L0 碰撞体严格一致（零遗漏、零空洞）"
    );
    for &coord in streamer.chunks().keys() {
        if streamer.collider().contains(coord) {
            assert!(
                sync.installed.contains_key(&LodCoord::l0(coord)),
                "非空期望 L0 块 {coord:?} 不得遗漏空洞"
            );
        }
    }
    let installed_edited = sync.installed[&edited_lod]
        .source_geom
        .upgrade()
        .expect("编辑块源几何应保持一致");
    let collider_edited = streamer
        .collider()
        .get(edited_lod.coord)
        .expect("编辑块应存在于共享碰撞体中")
        .geometry();
    assert!(
        Arc::ptr_eq(&installed_edited, collider_edited),
        "收敛后客户端与服务端共享几何必须严格一致（无陈旧网格覆写）"
    );
    let edited_lp = voxel::LocalPos::from_world_voxel(4, 16, 4);
    assert_eq!(
        streamer
            .chunk(edited_lod.coord)
            .unwrap()
            .get(edited_lp.index())
            .block,
        brick
    );
}

fn assert_ecs_visible_no_overlap_and_bytes_conserved(world: &mut World, sync: &WorldSyncState) {
    use crate::mesh_pack::mesh_gpu_bytes;

    let mut entity_coords: HashMap<Entity, LodCoord> = HashMap::new();
    for (&coord, chunk) in &sync.installed {
        entity_coords.insert(chunk.entity, coord);
    }
    for (&coord, entry) in &sync.gpu_lru.entries {
        entity_coords.insert(entry.chunk.entity, coord);
    }
    for old in &sync.pending_despawn {
        entity_coords.insert(old.entity, old.coord);
    }

    let mut q =
        world.query_filtered::<(Entity, Option<&Visibility>, &Mesh3d), With<TerrainChunk>>();
    let mut visible_coords = Vec::new();
    let mut live_mesh_ids = Vec::new();
    for (entity, vis, mesh3d) in q.iter(world) {
        live_mesh_ids.push(mesh3d.0.id());
        if !matches!(vis, Some(Visibility::Hidden)) {
            let coord = *entity_coords
                .get(&entity)
                .expect("可见 TerrainChunk 必须可追溯到 WorldSyncState 协调节点");
            visible_coords.push(coord);
        }
    }
    for (i, &a) in visible_coords.iter().enumerate() {
        for &b in &visible_coords[i + 1..] {
            assert!(
                !lod_overlaps(a, b),
                "ECS 同帧可见实体出现重叠: a={a:?}, b={b:?}"
            );
        }
    }

    let meshes = world.resource::<Assets<Mesh>>();
    let live_bytes: usize = live_mesh_ids
        .into_iter()
        .map(|id| mesh_gpu_bytes(meshes.get(id).expect("live mesh asset")))
        .sum();
    assert_eq!(sync.resident_gpu_bytes(), live_bytes);
}

#[test]
fn staged_edit_before_siblings_ready_defers_delivery_without_overlap_while_parent_pending_install()
{
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 1,
        },
    )
    .with_content(Arc::clone(&content));

    let anc = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let coarse_view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 45.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 2,
    };
    streamer.update_view(coarse_view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    for ev in events.drain(..) {
        sync.apply_world_event(ev);
    }
    let mut ticket = 1_u64;
    while let Some((&coord, _)) = sync.pending_pack.iter().next() {
        let geom = sync.remove_pending_pack(coord).unwrap();
        let packed = pack_with_tls(&geom);
        sync.insert_in_flight_pack(coord, ticket);
        sync.apply_pack_done(PackDone {
            coord,
            ticket,
            packed,
            source_geom: Arc::downgrade(&geom),
        });
        ticket += 1;
    }
    // 故意先让父块 anc 滞留在客户端 pending_install（尚未安装到 ECS）。
    assert!(sync.pending_install.contains_key(&anc));

    let fine_view = LodViewParams {
        camera_pos: [40.0, 16.0, 8.0],
        viewport_height_px: 180.0,
        ..coarse_view
    };
    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(fine_view);

    // 在兄弟尚未齐备时编辑子块：updated_meshes 不得提前返回暂存子块，也不得抢装造成重叠。
    let target_lod = LodCoord::l0(ChunkCoord::new(2, 0, 0));
    let outcome = streamer.edit_block([2 * 32 + 4, 16, 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        outcome.updated_meshes.is_empty(),
        "兄弟未齐时暂存子块绝不能通过 updated_meshes 提前交付"
    );
    {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(&mut world);
        let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
        sync.apply_edit_meshes_immediately(
            &mut streamer,
            &outcome.updated_meshes,
            &mut commands,
            &mut meshes,
            &mat,
            ChunkCoord::default(),
        );
        state.apply(&mut world);
    }
    assert!(!sync.installed.contains_key(&target_lod));
    step_ecs(&mut world, &mut sync, &mat);
    assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);

    // 放开流式上限补齐剩余兄弟：target_lod 只通过 poll() 唯一交付一次且全程逐帧零重叠。
    streamer.set_in_flight_limits(16, 16);
    let mut target_mesh_ready_count = 0_usize;
    let settle_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < settle_deadline {
        events.clear();
        streamer.poll_with_budget(&mut events, None);
        for ev in events.drain(..) {
            match &ev {
                WorldEvent::MeshReady { coord, .. } if *coord == target_lod => {
                    target_mesh_ready_count += 1;
                }
                WorldEvent::MeshSwap(batch)
                    if batch.install.iter().any(|(coord, _)| *coord == target_lod) =>
                {
                    target_mesh_ready_count += 1;
                }
                _ => {}
            }
            sync.apply_world_event(ev);
        }
        while let Some((&coord, _)) = sync.pending_pack.iter().next() {
            let geom = sync.remove_pending_pack(coord).unwrap();
            let packed = pack_with_tls(&geom);
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed,
                source_geom: Arc::downgrade(&geom),
            });
            ticket += 1;
        }
        step_ecs(&mut world, &mut sync, &mat);
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
        sync.streamer_idle = streamer.is_idle();
        if sync.is_settled() {
            break;
        }
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert!(sync.is_settled());
    assert_eq!(
        target_mesh_ready_count, 1,
        "暂存子块释放后必须仅交付唯一一次 MeshReady"
    );
    assert!(!sync.installed.contains_key(&anc));
    assert!(sync.installed.contains_key(&target_lod));
}

#[test]
fn edit_completing_refinement_with_seven_empty_siblings_hides_or_despawns_parent_same_frame() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let target_c0 = ChunkCoord::new(2, 2, 0);
    let target_lod = LodCoord::l0(target_c0);
    let anc = LodCoord::new(1, ChunkCoord::new(1, 1, 0));

    let cases = [(true, false), (false, false), (true, true), (false, true)];
    for (round, (keep_parent_arc, carve_to_empty)) in cases.into_iter().enumerate() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_seven_empty_siblings_{}_{}_{nanos}",
            std::process::id(),
            round
        )));
        std::fs::create_dir_all(&dir.0).unwrap();

        // 设定 y=30m 平坦地表（base_height=60 体素），使 (1,1,-1) (y=16..32m) 属于真实地表 L0 需求块，
        // 且 anc=L1(1,1,0) (y=32..64m) 的 L1 构网 Halo 触及地表带（挖空后仍保持裂分为 L0 切面，不依赖相机强制 L0 球），
        // 同时其 8 个 L0 子块自身 Halo 均严格高于 y=30m，因此 7 个兄弟为空、target_c0 挖空后亦严格为空几何。
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 60,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        });
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, world::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut seed_chunk = generator.generate_chunk(target_c0);
        let lp = voxel::LocalPos::from_world_voxel(2 * 32 + 4, 2 * 32 + 4, 4);
        let mut editor = seed_chunk.edit();
        editor.set_block(lp.index(), brick);
        seed_chunk = editor.finish();
        storage.mark_dirty(target_c0, Arc::new(seed_chunk));
        storage.flush().unwrap();

        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_in_flight_gen: 16,
                max_in_flight_mesh: 16,
                unload_hysteresis: 0,
                max_lod: 1,
            },
            Arc::clone(&storage),
        )
        .with_content(Arc::clone(&content));

        // 1. 直接在粗视距加载：anc 作为非空 L1 交付并安装到客户端，且不提前生成任何 L0 块。
        let coarse_view = LodViewParams {
            camera_pos: [8.0, 40.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 1.0,
            max_lod: 1,
            quality: LodQuality::Low,
            root_radius: 2,
        };
        streamer.update_view(coarse_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        let mut anc_arc = None;
        for e in ev.drain(..) {
            if let WorldEvent::MeshReady {
                coord,
                ref geometry,
            } = e
                && coord == anc
            {
                anc_arc = Some(Arc::clone(geometry));
            }
            sync.apply_world_event(e);
        }
        let anc_arc = anc_arc.expect("粗视距下应交付非空 L1 父块");
        assert!(!anc_arc.is_empty());
        let mut ticket = 1_u64;
        while let Some((&coord, _)) = sync.pending_pack.iter().next() {
            let geom = sync.remove_pending_pack(coord).unwrap();
            let packed = pack_with_tls(&geom);
            sync.insert_in_flight_pack(coord, ticket);
            sync.apply_pack_done(PackDone {
                coord,
                ticket,
                packed,
                source_geom: if coord == anc && !keep_parent_arc {
                    Weak::new()
                } else {
                    Arc::downgrade(&geom)
                },
            });
            ticket += 1;
        }
        while !sync.pending_install.is_empty() {
            step_ecs(&mut world, &mut sync, &mat);
        }
        if !keep_parent_arc {
            drop(anc_arc);
        }
        assert!(sync.installed.contains_key(&anc));
        let anc_entity = sync.installed[&anc].entity;

        // 2. 切入细化视图并让 7 个空兄弟及其 26 邻域（dist_sq <= 9）先就绪短路进 staged_meshes，
        //    而 target_c0=(2,2,0) 因邻块 (1,1,-1) (dist_sq = 12) 尚未生成而停留在 needs_mesh。
        //    焦点保持在 (3,3,1) 且使相邻 L1(0,1,0)/L1(1,1,-1) 位于相机近域半径内，确保挖空折叠后不触发邻块回粗挡住 anc 细化。
        let fine_view = LodViewParams {
            camera_pos: [48.0, 56.0, 16.0],
            viewport_height_px: 1440.0,
            root_radius: 3,
            ..coarse_view
        };
        streamer.set_in_flight_limits(1, 64);
        streamer.update_view(fine_view);
        let seven_siblings_meshed_ready = |s: &WorldStreamer| {
            anc.children()
                .into_iter()
                .filter(|&c| c != target_lod)
                .all(|c| {
                    for dz in -1_i64..=1 {
                        for dy in -1_i64..=1 {
                            for dx in -1_i64..=1 {
                                let nb =
                                    ChunkCoord::new(c.coord.x + dx, c.coord.y + dy, c.coord.z + dz);
                                if s.is_desired_l0(nb) && s.chunk(nb).is_none() {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                })
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while !seven_siblings_meshed_ready(&streamer) || streamer.stats().in_flight_mesh > 0 {
            assert!(Instant::now() < deadline, "7 个空兄弟构网就绪轮询超时");
            ev.clear();
            streamer.poll_with_budget(&mut ev, None);
            for e in ev.drain(..) {
                sync.apply_world_event(e);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(streamer.chunk(ChunkCoord::new(1, 1, -1)).is_none());
        assert!(streamer.chunk(target_c0).is_some());
        // 模拟本帧 ClientStep::Stream 刚执行完毕（下一帧 Stream 尚未到来）。
        step_ecs(&mut world, &mut sync, &mat);
        assert!(
            sync.installed.contains_key(&anc),
            "编辑前父块 anc 仍应处于已安装可见态"
        );

        // 3. 同帧编辑唯一非空子块（加砖或挖空至空几何）触发 release_refinement(anc)，
        //    并立即调用 apply_edit_meshes_immediately。
        let outcome = if carve_to_empty {
            streamer.edit_block([2 * 32 + 4, 2 * 32 + 4, 4], world::BLOCK_AIR)
        } else {
            streamer.edit_block([2 * 32 + 4, 2 * 32 + 8, 4], brick)
        };
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && g.is_empty() == carve_to_empty)
        );
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &outcome.updated_meshes,
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }

        // 4. 严苛断言当帧（下帧 Stream 运行前）ECS 可见性绝无父子重叠、粗父块已隐藏/销毁且字节守恒。
        assert_eq!(sync.installed.contains_key(&target_lod), !carve_to_empty);
        assert!(!sync.installed.contains_key(&anc));
        if keep_parent_arc {
            assert!(sync.gpu_lru.contains_entity(anc, anc_entity));
            assert_eq!(
                *world.entity(anc_entity).get::<Visibility>().unwrap(),
                Visibility::Hidden
            );
        } else {
            assert!(world.get_entity(anc_entity).is_err());
        }
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);

        streamer.shutdown_discard();
        drop(storage);
    }
}

#[test]
fn first_brick_in_empty_sky_4000m_and_cleared_high_sky_packs_and_installs_same_frame() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let sky_view = LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    let orig = target_c0.origin_voxel().unwrap();

    // 1. +4000m 纯空天：零多余 L0 块，首砖当帧同步 GPU 打包并安装上屏。
    {
        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default())
            .with_content(Arc::clone(&content));
        streamer.update_view(sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        for e in ev.drain(..) {
            sync.apply_world_event(e);
        }
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.installed.is_empty());
        assert!(sync.pending_swaps.is_empty() && sync.pending_pack.is_empty());
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        assert!(
            outcome
                .updated_meshes
                .iter()
                .any(|(c, g)| *c == target_lod && !g.is_empty())
        );
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &outcome.updated_meshes,
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }
        assert!(
            sync.installed.contains_key(&target_lod),
            "+4000m 纯空首砖必须在编辑当帧完成客户端 GPU 打包并安装上屏"
        );
        assert!(sync.pending_swaps.is_empty());
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
    }

    // 2. 已清空高空 270 历史脏块后放首砖：同样零多余 L0 块，当帧 GPU 打包上屏无上限截断。
    {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "verdantor_client_cleared_sky_{}_{nanos}",
            std::process::id()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();
        let storage = Arc::new(
            WorldStorage::create_new(&dir.0, world::WorldMeta::with_seed(generator.config().seed))
                .unwrap(),
        );
        let mut brick_chunk = voxel::ChunkData::uniform(voxel::VoxelSample::AIR);
        {
            let mut ed = brick_chunk.edit();
            ed.set_block(voxel::LocalPos::new(4, 4, 4).unwrap().index(), brick);
            brick_chunk = ed.finish_compacted();
        }
        let brick_arc = Arc::new(brick_chunk);
        let air_arc = Arc::new(voxel::ChunkData::uniform(voxel::VoxelSample::AIR));
        let mut coords = Vec::with_capacity(270);
        for cz in 0..5_i64 {
            for cy in 250..256_i64 {
                for cx in 0..9_i64 {
                    coords.push(ChunkCoord::new(cx, cy, cz));
                }
            }
        }
        let dirty_batch: Vec<_> = coords
            .iter()
            .map(|&c| (c, Arc::clone(&brick_arc)))
            .collect();
        storage.mark_dirty_batch(&dirty_batch);
        storage.flush().unwrap();
        let clear_batch: Vec<_> = coords.iter().map(|&c| (c, Arc::clone(&air_arc))).collect();
        storage.mark_dirty_batch(&clear_batch);
        storage.flush().unwrap();

        let mut world = World::new();
        world.insert_resource(Assets::<Mesh>::default());
        let mat = SharedTerrainMaterial(Handle::default());
        let mut sync = WorldSyncState::new(false);
        let mut streamer =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
                .with_content(Arc::clone(&content));
        streamer.update_view(sky_view);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        for e in ev.drain(..) {
            sync.apply_world_event(e);
        }
        step_ecs(&mut world, &mut sync, &mat);
        assert!(sync.installed.is_empty());
        assert_eq!(streamer.stats().loaded_chunks, 0);

        let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
        assert_eq!(outcome.modified_voxels, 1);
        {
            let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> =
                SystemState::new(&mut world);
            let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
            sync.apply_edit_meshes_immediately(
                &mut streamer,
                &outcome.updated_meshes,
                &mut commands,
                &mut meshes,
                &mat,
                ChunkCoord::default(),
            );
            state.apply(&mut world);
        }
        assert!(
            sync.installed.contains_key(&target_lod),
            "已清空高空 270 历史脏块后放首砖必须在编辑当帧上屏"
        );
        assert!(sync.pending_swaps.is_empty());
        assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
        streamer.shutdown_discard();
        drop(storage);
    }
}

#[test]
fn empty_ancestor_first_brick_during_in_flight_pending_swap_waits_conservatively_then_commits_atomically()
 {
    let mut world = World::new();
    world.insert_resource(Assets::<Mesh>::default());
    let mat = SharedTerrainMaterial(Handle::default());
    let mut sync = WorldSyncState::new(false);

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut streamer =
        WorldStreamer::new(generator, StreamerConfig::default()).with_content(content);

    // 1. 客户端屏幕安装旧非空粗祖先 old_anc = L2(0, 62, 0)（覆盖 L0 y=248..252），模拟正在异步打包中的换挡批次：
    //    installs = { L1_empty(0,125,0): Empty, L1_other(1,125,0): Packing }, unloads = { old_anc }。
    let old_anc = LodCoord::new(2, ChunkCoord::new(0, 62, 0));
    let empty_l1 = LodCoord::new(1, ChunkCoord::new(0, 125, 0));
    let other_l1 = LodCoord::new(1, ChunkCoord::new(1, 125, 0));
    let target_c0 = ChunkCoord::new(0, 250, 0);
    let target_lod = LodCoord::l0(target_c0);
    assert!(empty_l1.has_ancestor(old_anc));
    assert!(target_lod.has_ancestor(empty_l1));

    let old_geom = sample_geometry();
    sync.apply_world_event(WorldEvent::MeshReady {
        coord: old_anc,
        geometry: Arc::clone(&old_geom),
    });
    sync.remove_pending_pack(old_anc);
    sync.insert_in_flight_pack(old_anc, 1);
    sync.apply_pack_done(PackDone {
        coord: old_anc,
        ticket: 1,
        packed: Some(sample_packed()),
        source_geom: Arc::downgrade(&old_geom),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert!(sync.installed.contains_key(&old_anc));

    let other_geom = sample_geometry();
    sync.apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![
            (empty_l1, Arc::new(SurfaceGeometry::default())),
            (other_l1, Arc::clone(&other_geom)),
        ],
        unload: vec![old_anc],
    }));
    assert_eq!(sync.pending_swaps.len(), 1);
    assert!(sync.pending_pack.contains_key(&other_l1));

    // 2. 在 other_l1 仍处异步打包瞬态窗口时，空祖先 empty_l1 退场并由首砖同步交付 target_lod：
    //    客户端必须将 target_lod 保守并入在途 pending_swap，不抢装、不重叠。
    let sky_view = LodViewParams {
        camera_pos: [8.0, 4_000.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: MAX_LOD_LEVEL,
        quality: LodQuality::Medium,
        root_radius: 4,
    };
    streamer.update_view(sky_view);
    let mut ev = Vec::new();
    streamer.wait_until_idle(&mut ev);
    // 暂停后台异步构网派发，确保测试确定性维持 other_l1 的客户端在途打包瞬态窗口（不依赖线程时序）。
    streamer.set_in_flight_limits(1, 0);

    sync.apply_world_event(WorldEvent::MeshUnloaded(empty_l1));
    let orig = target_c0.origin_voxel().unwrap();
    let outcome = streamer.edit_block([orig[0] + 4, orig[1] + 4, orig[2] + 4], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        outcome
            .updated_meshes
            .iter()
            .any(|(c, g)| *c == target_lod && !g.is_empty())
    );
    {
        let mut state: SystemState<(Commands, ResMut<Assets<Mesh>>)> = SystemState::new(&mut world);
        let (mut commands, mut meshes) = state.get_mut(&mut world).unwrap();
        sync.apply_edit_meshes_immediately(
            &mut streamer,
            &outcome.updated_meshes,
            &mut commands,
            &mut meshes,
            &mat,
            ChunkCoord::default(),
        );
        state.apply(&mut world);
    }

    // 当帧瞬态窗口：other_l1 仍在打包，old_anc 必须继续在屏，target_lod 绝不抢装重叠。
    assert_eq!(sync.pending_swaps.len(), 1);
    assert!(sync.installed.contains_key(&old_anc));
    assert!(
        !sync.installed.contains_key(&target_lod),
        "撞上在途 pending_swaps 瞬态窗口时，首砖必须保守等待整批原子提交"
    );
    assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);

    // 3. other_l1 完成异步打包后：同帧原子退役 old_anc 并同时安装 target_lod 与 other_l1。
    sync.remove_pending_pack(other_l1);
    sync.insert_in_flight_pack(other_l1, 2);
    sync.apply_pack_done(PackDone {
        coord: other_l1,
        ticket: 2,
        packed: Some(sample_packed()),
        source_geom: Arc::downgrade(&other_geom),
    });
    step_ecs(&mut world, &mut sync, &mat);
    assert!(sync.pending_swaps.is_empty());
    assert!(!sync.installed.contains_key(&old_anc));
    assert!(sync.installed.contains_key(&target_lod));
    assert!(sync.installed.contains_key(&other_l1));
    assert_ecs_visible_no_overlap_and_bytes_conserved(&mut world, &sync);
}
