use std::sync::Weak;
use std::time::Duration;

use bevy::app::TaskPoolPlugin;
use bevy::camera::{Camera3d, RenderTarget};
use bevy::window::{MonitorSelection, PrimaryWindow, WindowMode, WindowResolution};
use content::ContentRegistry;
use voxel::{ChunkCoord, LodCoord, RegionClass};
use world::VoxelWorld;
use worldgen::{TerrainConfig, TerrainGenerator};

use crate::camera::{
    CameraState, FlyCamera, RenderScalePresenter, ViewConfig, sync_camera_render_pipeline,
};
use crate::config::{RenderScale, scaled_3d_size};
use crate::lighting::{LightChunkUpdate, LightTileData};
use crate::lod_tree::{DEFAULT_FOV_Y_RAD, LodContentBounds, LodQuality, LodTree, LodViewParams};
use crate::material::SharedTerrainMaterial;
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::visual_streamer::{VisualEvent, VisualStreamer, VisualStreamerConfig};

use super::super::view_stream::{INTERACTIVE_MAX_PENDING_INSTALL, streaming_in_flight_limits};
use super::super::*;
use super::harness::{SyncHarness, sample_geometry, sample_packed, sample_packed_arc};

#[test]
fn projection_and_lod_settings_bypass_movement_throttle() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let vworld = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(generator, content, VisualStreamerConfig::default());
    let mut sync = WorldSyncState::new(false);
    let start = Instant::now();
    let base = LodViewParams {
        root_radius: 1,
        max_lod: 2,
        ..LodViewParams::default()
    };
    let wide = LodViewParams {
        fov_y_rad: 1.2,
        ..base
    };
    let custom_sse = LodViewParams {
        sse_threshold_override: Some(0.0055),
        ..wide
    };
    let high = LodViewParams {
        quality: LodQuality::High,
        sse_threshold_override: None,
        ..custom_sse
    };
    let shallow = LodViewParams { max_lod: 1, ..high };
    let expanded = LodViewParams {
        root_radius: 2,
        ..shallow
    };
    for (i, view) in [base, wide, custom_sse, high, shallow, expanded]
        .into_iter()
        .enumerate()
    {
        let now = start + Duration::from_millis(i as u64);
        sync.sync_streamer_view_at(&vworld, &mut streamer, view.focus_chunk(), view, now);
        assert_eq!(sync.last_view_sync_at, Some(now));
        assert_eq!(sync.last_view, Some(view));
        assert_eq!(streamer.max_lod(), view.max_lod);
        assert_eq!(streamer.lod_quality(), view.quality);
    }

    let invalid = LodViewParams {
        fov_y_rad: f32::INFINITY,
        sse_threshold_override: Some(f32::NAN),
        ..expanded
    };
    sync.sync_streamer_view_at(
        &vworld,
        &mut streamer,
        invalid.focus_chunk(),
        invalid,
        start + Duration::from_millis(6),
    );
    assert_eq!(
        sync.last_view,
        Some(LodViewParams {
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            sse_threshold_override: None,
            ..expanded
        })
    );
    assert_eq!(
        sync.last_view.unwrap().effective_sse_threshold(),
        LodQuality::High.sse_threshold(),
        "非有限覆盖应退回当前 quality (High) 预设而非覆写为全局 Medium"
    );
}

#[test]
fn streaming_throttles_motion_but_refreshes_teleports_and_l0_chunk_crossings() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let vworld = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(generator, content, VisualStreamerConfig::default());
    let mut sync = WorldSyncState::new(false);
    let start = Instant::now();
    let mut move_to = |ms, x, max_lod| {
        let view = LodViewParams {
            camera_pos: [x, 15.5, 8.0],
            max_lod,
            root_radius: 1,
            ..LodViewParams::default()
        };
        sync.sync_streamer_view_at(
            &vworld,
            &mut streamer,
            view.focus_chunk(),
            view,
            start + Duration::from_millis(ms),
        );
        sync.last_view.unwrap().camera_pos[0]
    };
    assert_eq!(move_to(0, 8.0, 2), 8.0);
    assert_eq!(move_to(16, 9.5, 2), 8.0);
    assert_eq!(move_to(33, 9.0, 2), 8.0);
    assert_eq!(move_to(34, 9.5, 2), 9.5);
    assert_eq!(move_to(35, 25.5, 2), 25.5);
    assert_eq!(move_to(36, f32::NAN, 2), 25.5);
    assert_eq!(move_to(37, 31.9, 0), 31.9);
    assert_eq!(move_to(38, 32.1, 0), 32.1);
}

fn streaming_app() -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins(TaskPoolPlugin::default())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<RenderScalePresenter>()
        .insert_resource(SharedTerrainMaterial(Handle::default()))
        .insert_resource(crate::arena::SharedTerrainArena::default())
        .insert_resource(CameraState::new(false))
        .insert_resource(ViewConfig {
            radius_chunks: 1,
            lod_max: 1,
            lod_quality: LodQuality::Low,
            sse_threshold_override: None,
        })
        .insert_resource(WorldSyncState::new(false))
        .add_systems(
            Update,
            sync_camera_render_pipeline.before(drive_world_streaming),
        )
        .add_systems(Update, drive_world_streaming);

    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let vworld = VoxelWorld::new(generator, content.emissive_rules());
    let streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 1,
            ..VisualStreamerConfig::default()
        },
    );
    app.insert_non_send(ActiveVoxelWorld(Some(vworld)));
    app.insert_non_send(VisualHost::from_streamer(streamer));

    let cam_entity = app
        .world_mut()
        .spawn((
            FlyCamera,
            Camera3d::default(),
            Transform::from_xyz(8.0, 15.5, 8.0),
            Projection::Perspective(PerspectiveProjection::default()),
        ))
        .id();

    (app, cam_entity)
}

#[test]
fn rotating_camera_or_changing_only_width_never_resends_view() {
    use std::f32::consts::{FRAC_PI_2, PI};

    let (mut app, camera) = streaming_app();
    let window = app
        .world_mut()
        .spawn((
            PrimaryWindow,
            Window {
                resolution: WindowResolution::new(1280, 720),
                ..default()
            },
        ))
        .id();
    app.update();
    let sync = app.world().resource::<WorldSyncState>();
    let base = sync.last_view.unwrap();
    let sent = sync.last_view_sync_at.unwrap();
    let mut tree = LodTree::default();
    let classify = |_, _, _| RegionClass::MaybeSurface;
    let content = LodContentBounds::unbounded();
    tree.update(base, content, classify);
    let desired = tree.desired().clone();
    for rotation in [
        Quat::from_rotation_y(FRAC_PI_2),
        Quat::from_rotation_y(PI),
        Quat::from_rotation_z(FRAC_PI_2),
        Quat::from_rotation_x(FRAC_PI_2),
        Quat::from_rotation_y(FRAC_PI_2) * Quat::from_rotation_x(FRAC_PI_2),
        Quat::from_euler(EulerRot::YXZ, 1.7, -0.4, 0.8),
    ] {
        app.world_mut()
            .get_mut::<Transform>(camera)
            .unwrap()
            .rotation = rotation;
        app.update();
        let sync = app.world().resource::<WorldSyncState>();
        assert_eq!(sync.last_view_sync_at, Some(sent), "{rotation:?}");
        assert_eq!(sync.last_view, Some(base));
        assert!(
            tree.update(sync.last_view.unwrap(), content, classify)
                .is_empty()
        );
        assert_eq!(tree.desired(), &desired);
    }

    app.world_mut()
        .get_mut::<Window>(window)
        .unwrap()
        .resolution
        .set_physical_resolution(2560, 720);
    app.update();
    assert_eq!(
        app.world().resource::<WorldSyncState>().last_view_sync_at,
        Some(sent)
    );
}

#[test]
fn window_resize_and_render_scale_keep_lod_cut_invariant() {
    let (mut app, cam_entity) = streaming_app();
    // 无主窗口时也能产出归一化 SSE 视图参数。
    app.update();
    let headless_view = app
        .world()
        .resource::<WorldSyncState>()
        .last_view
        .expect("无头首帧后必须记录 LodViewParams");
    let headless_sync_at = app
        .world()
        .resource::<WorldSyncState>()
        .last_view_sync_at
        .expect("无头首帧后必须记录同步时刻");

    // 挂载主窗口并切换多种物理分辨率与 RenderScale：3D 离屏目标尺寸跟随 RenderScale，
    // 但归一化 SSE 视图参数与 LodTree 切面全程保持绝对不变，不触发冗余视图重发。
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
    app.update();
    let baseline_view = app
        .world()
        .resource::<WorldSyncState>()
        .last_view
        .expect("主窗口存在后必须记录 LodViewParams");
    assert_eq!(baseline_view, headless_view);
    assert_eq!(
        app.world().resource::<WorldSyncState>().last_view_sync_at,
        Some(headless_sync_at)
    );

    let mut tree = LodTree::default();
    let tree_view = |v: LodViewParams| LodViewParams {
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 2,
        ..v
    };
    let content = LodContentBounds::default();
    let classify = |_, _, _| RegionClass::MaybeSurface;
    let initial_diff = tree.update(tree_view(baseline_view), content, classify);
    assert!(!initial_diff.is_empty());
    let expected_desired = tree.desired().clone();

    for (w, h, mode, scale) in [
        (2560, 1334, WindowMode::Windowed, RenderScale::Scale85),
        (3840, 2160, WindowMode::Windowed, RenderScale::Scale50),
        (800, 300, WindowMode::Windowed, RenderScale::Scale50),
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

        let expected_size = scaled_3d_size((w, h), scale);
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
            assert_eq!((img.width(), img.height()), expected_size);
        }

        let sync = app.world().resource::<WorldSyncState>();
        let current_view = sync.last_view.expect("view params present");
        assert_eq!(current_view, baseline_view);
        assert_eq!(sync.last_view_sync_at, Some(headless_sync_at));
        assert!(
            tree.update(tree_view(current_view), content, classify)
                .is_empty()
        );
        assert_eq!(tree.desired(), &expected_desired);
    }

    // 望远镜拉近（缩小 fov_y）或精细调整 sse_threshold_override 必须立即生效并刷新切面。
    if let Projection::Perspective(ref mut p) =
        *app.world_mut().get_mut::<Projection>(cam_entity).unwrap()
    {
        p.fov = 0.25;
    }
    app.update();
    let zoomed_view = app.world().resource::<WorldSyncState>().last_view.unwrap();
    assert!((zoomed_view.fov_y_rad - 0.25).abs() < 1e-6);
    assert!(
        !tree
            .update(tree_view(zoomed_view), content, classify)
            .is_empty()
    );

    app.world_mut()
        .resource_mut::<ViewConfig>()
        .sse_threshold_override = Some(0.004);
    app.update();
    let custom_view = app.world().resource::<WorldSyncState>().last_view.unwrap();
    assert_eq!(custom_view.sse_threshold_override, Some(0.004));
}

#[test]
fn zero_skylight_chunks_skip_shadow_casting_and_restore_on_in_place_edit() {
    let mut h = SyncHarness::new(true);

    let dark_coord = ChunkCoord::new(0, -3, 0);
    let coord = LodCoord::l0(dark_coord);
    h.sync.l0_skylight.insert(dark_coord, false);
    h.install_fresh(coord, sample_packed());
    h.step_ecs();
    assert_eq!(h.world.entities().len(), h.baseline_entities);
    assert!(!h.sync.installed[&coord].casts_shadow);
    assert!(
        !h.sync.installed[&coord].slot_gpu.casts_shadow(),
        "零天光地下 L0 块必须清零槽位阴影标志"
    );

    // 模拟玩家挖穿洞顶后天光进入：仅通过解耦光照切片更新即可原位开启槽位阴影标志，无需重建网格。
    let lit_tile = LightChunkUpdate {
        coord: dark_coord,
        has_skylight: true,
        data: LightTileData::Uniform {
            rgba: [0, 0, 0, 153],
            valid: 255,
        },
    };
    h.apply_light_tile(&lit_tile);
    assert!(h.sync.installed[&coord].casts_shadow);
    assert!(
        h.sync.installed[&coord].slot_gpu.casts_shadow(),
        "受天光照射后光照元数据更新必须立即原位开启槽位阴影标志"
    );

    // 再次封顶至零天光后，仅通过光照切片即可关闭槽位阴影标志。
    let dark_tile = LightChunkUpdate {
        coord: dark_coord,
        has_skylight: false,
        data: LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        },
    };
    h.apply_light_tile(&dark_tile);
    assert!(!h.sync.installed[&coord].casts_shadow);
    assert!(
        !h.sync.installed[&coord].slot_gpu.casts_shadow(),
        "重新封闭为零天光后必须关闭槽位阴影标志"
    );

    // L1–L4 粗 LOD 统一默认投射太阳阴影（不再按程序化 2D 高度特判免阴影）。
    for level in 1..=4 {
        let lod_coord = LodCoord::new(level, ChunkCoord::new(1, -2, 0));
        h.install_fresh(lod_coord, sample_packed());
        h.step_ecs();
        assert!(h.sync.installed[&lod_coord].casts_shadow);
        assert!(
            h.sync.installed[&lod_coord].slot_gpu.casts_shadow(),
            "L{level} 粗块必须默认开启槽位太阳阴影标志"
        );
    }
    assert_eq!(h.world.entities().len(), h.baseline_entities);
}

#[test]
fn streaming_in_flight_limits_scale_with_worker_count_and_respect_backpressure() {
    assert_eq!(streaming_in_flight_limits(1, false, 0), (2, 2));
    assert_eq!(streaming_in_flight_limits(6, false, 0), (6, 6));
    assert_eq!(streaming_in_flight_limits(16, false, 0), (16, 16));
    assert_eq!(
        streaming_in_flight_limits(6, false, INTERACTIVE_MAX_PENDING_INSTALL),
        (6, 2)
    );
    assert_eq!(streaming_in_flight_limits(1, true, 0), (64, 64));
    assert_eq!(streaming_in_flight_limits(6, true, 0), (96, 96));
    assert_eq!(streaming_in_flight_limits(20, true, 0), (256, 256));
}

#[test]
fn rebase_is_o1_zero_slot_writes_and_preserves_aabb_and_motion_vector_consistency_at_huge_coords() {
    let mut app = App::new();
    let arena = crate::arena::SharedTerrainArena::default();
    let mut sync = WorldSyncState::new(false);
    // 起点设在亿级米坐标（10^8 区块 = 1.6e9 米），验证大坐标整数差值下 AABB 与重基准零精度损失。
    let base_anchor = ChunkCoord::new(100_000_000, -50_000, 200_000_000);
    let mut cam_state = CameraState::new(false);
    cam_state.anchor = base_anchor;

    let installed_coord = LodCoord::l0(base_anchor);
    let neighbor_coord = LodCoord::new(
        1,
        ChunkCoord::new(base_anchor.x >> 1, 0, base_anchor.z >> 1),
    );
    let l0_inst = installed_coord.coord;
    let l0_nb = ChunkCoord::new(
        neighbor_coord.coord.x << 1,
        neighbor_coord.coord.y << 1,
        neighbor_coord.coord.z << 1,
    );
    let aabb_min = Vec3::new(-0.5, 0.0, -0.5);
    let aabb_max = Vec3::new(16.5, 16.0, 16.5);
    let (slot_inst, alloc_inst, slot_gpu_inst) = arena.with_bridge(|b| {
        b.upload_chunk(
            vec![0_u8; 48],
            vec![0_u8; 8],
            3,
            3,
            false,
            l0_inst,
            aabb_min,
            aabb_max,
            0,
            true,
        )
    });
    let (slot_nb, alloc_nb, slot_gpu_nb) = arena.with_bridge(|b| {
        b.upload_chunk(
            vec![0_u8; 48],
            vec![0_u8; 8],
            3,
            3,
            false,
            l0_nb,
            aabb_min,
            aabb_max,
            1,
            true,
        )
    });
    sync.installed.insert(
        installed_coord,
        InstalledChunk {
            slot_id: slot_inst,
            alloc: alloc_inst,
            slot_gpu: slot_gpu_inst,
            source_mesh: Weak::new(),
            input_vertices: 0,
            output_vertices: 0,
            triangles: 0,
            gpu_bytes: alloc_inst.gpu_bytes(),
            casts_shadow: true,
            installed_frame_seq: 0,
            hiz_occluded_streak: 0,
        },
    );
    sync.installed.insert(
        neighbor_coord,
        InstalledChunk {
            slot_id: slot_nb,
            alloc: alloc_nb,
            slot_gpu: slot_gpu_nb,
            source_mesh: Weak::new(),
            input_vertices: 0,
            output_vertices: 0,
            triangles: 0,
            gpu_bytes: alloc_nb.gpu_bytes(),
            casts_shadow: true,
            installed_frame_seq: 0,
            hiz_occluded_streak: 0,
        },
    );
    // 清空初始上传的脏槽位：验证后续 O(1) rebase 产生零槽位改写。
    arena.with_bridge(|b| {
        let _ = b.slots.take_dirty();
    });

    let cam_ent = app
        .world_mut()
        .spawn((
            FlyCamera,
            Transform::from_translation(Vec3::new(1200.0, 0.0, 0.0)),
        ))
        .id();
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let streamer = VisualStreamer::new(generator, content, VisualStreamerConfig::default());
    app.insert_non_send(VisualHost::from_streamer(streamer))
        .insert_resource(cam_state)
        .insert_resource(arena.clone())
        .insert_resource(sync)
        .add_systems(Update, rebase_world_origin);

    // 记录重基准前的绘制世界坐标与相机局部坐标。
    let mut pre_draws = Vec::new();
    app.world()
        .resource::<WorldSyncState>()
        .write_extracted_draws(base_anchor, &mut pre_draws);
    let pre_inst = pre_draws.iter().find(|d| d.slot_id == slot_inst).unwrap();
    assert_eq!(pre_inst.world_min, aabb_min);
    assert_eq!(pre_inst.world_max, aabb_max);

    // 触发 O(1) 重基准：主世界中只有唯一带 Transform 的 FlyCamera 实体，零地形实体。
    app.update();
    assert_eq!(
        app.world_mut()
            .query::<&Transform>()
            .iter(app.world())
            .count(),
        1
    );

    let cam_state = app.world().resource::<CameraState>();
    let shift_x = (cam_state.anchor.x - base_anchor.x) as f32 * CHUNK_SIZE_METERS;
    assert!(shift_x > 1000.0);
    let cam_x_after = app.world().get::<Transform>(cam_ent).unwrap().translation.x;
    assert!((cam_x_after - (1200.0 - shift_x)).abs() < 1e-4);

    // 验证重基准后 AABB 与上一帧位置加回 shift 后的运动矢量位置完全一致（无任何大坐标精度损失）。
    let mut post_draws = Vec::new();
    app.world()
        .resource::<WorldSyncState>()
        .write_extracted_draws(cam_state.anchor, &mut post_draws);
    let post_inst = post_draws.iter().find(|d| d.slot_id == slot_inst).unwrap();
    assert_eq!(post_inst.world_min, pre_inst.world_min - Vec3::X * shift_x);
    assert_eq!(post_inst.world_max, pre_inst.world_max - Vec3::X * shift_x);
    assert_eq!(
        post_inst.world_min + Vec3::X * shift_x,
        pre_inst.world_min,
        "Prepass 加上 rebase_shift 后必须精确还原上一帧世界坐标"
    );

    // 验证 O(1) 特性：Arena 槽位表脏列表必须严格为空，且 delta 准确携带新锚点与重基准偏移。
    arena.with_bridge(|b| {
        assert!(
            b.slots.take_dirty().is_empty(),
            "O(1) 重基准不得遍历或脏标任何地形槽位"
        );
        let delta = b.drain_frame_delta();
        assert_eq!(delta.anchor, cam_state.anchor);
        assert_eq!(delta.rebase_shift, Vec3::new(shift_x, 0.0, 0.0));
        let frame_u = crate::arena::TerrainFrameUniform::from_anchor_and_shift(
            delta.anchor,
            delta.rebase_shift,
        );
        assert_eq!(
            crate::arena::TerrainSlotGpu::join_i64_coord(frame_u.anchor_lo, frame_u.anchor_hi),
            cam_state.anchor
        );
    });
}

#[test]
fn light_unload_and_gpu_lru_restore_resync_casts_shadow_and_slot_flags() {
    let mut h = SyncHarness::new(false);
    let coord = LodCoord::l0(ChunkCoord::new(3, -1, 0));
    let arc = sample_packed_arc();
    h.ready_arc(coord, Arc::clone(&arc));
    h.step_ecs();

    // 1. 置为零天光（关闭阴影）。
    h.apply_light_tile(&LightChunkUpdate {
        coord: coord.coord,
        has_skylight: false,
        data: LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        },
    });
    h.step_ecs();
    assert!(!h.sync.installed[&coord].casts_shadow);
    assert!(!h.sync.installed[&coord].slot_gpu.casts_shadow());

    // 2. LightUnloaded 移除 l0_skylight 记录后，默认恢复天光投射阴影并同步 Arena 脏槽位。
    let arena = h.arena();
    arena.with_bridge(|b| {
        let _ = b.slots.take_dirty();
    });
    h.sync
        .apply_stream_event(VisualEvent::LightUnloaded(coord.coord), Some(&arena), None);
    assert!(h.sync.installed[&coord].casts_shadow);
    assert!(h.sync.installed[&coord].slot_gpu.casts_shadow());
    let slot_id = h.sync.installed[&coord].slot_id;
    arena.with_bridge(|b| {
        let dirty = b.slots.take_dirty();
        assert!(
            dirty
                .iter()
                .any(|&(id, s)| id == slot_id && s.casts_shadow())
        );
    });

    // 3. 泊入 GPU LRU 期间光照转为零天光 -> 恢复时必须同步关闭阴影与槽位标记并置位 FLAG_ACTIVE。
    h.apply_event(VisualEvent::MeshUnloaded(coord));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    assert!(!h.sync.gpu_lru.entries[&coord].chunk.slot_gpu.is_active());
    h.apply_light_tile(&LightChunkUpdate {
        coord: coord.coord,
        has_skylight: false,
        data: LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        },
    });
    h.ready_arc(coord, Arc::clone(&arc));
    h.step_ecs();
    assert!(!h.sync.installed[&coord].casts_shadow);
    assert!(h.sync.installed[&coord].slot_gpu.is_active());
    assert!(!h.sync.installed[&coord].slot_gpu.casts_shadow());
    assert_eq!(h.world.entities().len(), h.baseline_entities);
}

#[test]
fn rotating_camera_updates_scheduling_frustum_without_resending_view() {
    use std::f32::consts::{FRAC_PI_2, PI};

    let (mut app, camera) = streaming_app();
    app.world_mut().spawn((
        PrimaryWindow,
        Window {
            resolution: WindowResolution::new(1280, 720),
            ..default()
        },
    ));
    app.update();

    let base_view = app.world().resource::<WorldSyncState>().last_view.unwrap();
    let base_sent = app
        .world()
        .resource::<WorldSyncState>()
        .last_view_sync_at
        .unwrap();
    let base_frustum = app
        .world()
        .resource::<WorldSyncState>()
        .scheduling_frustum
        .expect("首帧后应提取调度视锥");
    assert_eq!(
        app.world()
            .non_send::<VisualHost>()
            .streamer
            .as_ref()
            .unwrap()
            .scheduling_frustum(),
        Some(base_frustum)
    );

    for yaw in [FRAC_PI_2, PI] {
        app.world_mut()
            .get_mut::<Transform>(camera)
            .unwrap()
            .rotation = Quat::from_rotation_y(yaw);
        app.update();

        let sync = app.world().resource::<WorldSyncState>();
        assert_eq!(sync.last_view, Some(base_view));
        assert_eq!(sync.last_view_sync_at, Some(base_sent));
        let updated_frustum = sync.scheduling_frustum.expect("旋转后应持有新视锥");
        assert_ne!(updated_frustum.forward, base_frustum.forward);
        assert_eq!(
            app.world()
                .non_send::<VisualHost>()
                .streamer
                .as_ref()
                .unwrap()
                .scheduling_frustum(),
            Some(updated_frustum)
        );
    }
}

#[test]
fn install_ready_meshes_prioritizes_in_frustum_coarse_layers_then_converges() {
    use std::f32::consts::FRAC_PI_4;

    use crate::visual_streamer::SchedulingFrustum;

    let mut h = SyncHarness::new(false);
    let frustum = SchedulingFrustum::from_perspective(
        ChunkCoord::default(),
        [8.0, 16.0, 8.0],
        Quat::IDENTITY,
        FRAC_PI_4,
        16.0 / 9.0,
        0.25,
        2000.0,
    )
    .expect("valid frustum");
    h.sync.scheduling_frustum = Some(frustum);

    let out_l3 = LodCoord::new(3, ChunkCoord::new(0, 0, 5));
    let out_l0 = LodCoord::l0(ChunkCoord::new(0, 0, 5));
    let in_l0 = LodCoord::l0(ChunkCoord::new(0, 0, -2));
    let in_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -2));
    let in_l2 = LodCoord::new(2, ChunkCoord::new(0, 0, -2));
    let in_l3 = LodCoord::new(3, ChunkCoord::new(0, 0, -3));

    assert_eq!(frustum.tier_for_lod(out_l3), 1);
    assert_eq!(frustum.tier_for_lod(out_l0), 1);
    for lod in [in_l0, in_l1, in_l2, in_l3] {
        assert_eq!(frustum.tier_for_lod(lod), 0, "{lod:?} 应命中视锥");
    }

    for lod in [out_l3, out_l0, in_l0, in_l1, in_l2, in_l3] {
        h.ready_sample(lod);
    }
    assert_eq!(h.sync.pending_install.len(), 6);

    // 交互每帧 3 块预算：第 1 帧必须优先安装视锥内最高粗层 (L3, L2, L1)。
    h.step_ecs();
    for expected in [in_l3, in_l2, in_l1] {
        assert!(
            h.sync.is_chunk_installed(expected),
            "第 1 帧应先安装视锥内粗层 {expected:?}"
        );
    }
    for deferred in [in_l0, out_l3, out_l0] {
        assert!(
            !h.sync.is_chunk_installed(deferred),
            "{deferred:?} 应延后到第 2 帧安装"
        );
    }

    // 第 2 帧：剩余视锥内 L0 与视锥外节点全部完成安装并清空 pending_install。
    h.step_ecs();
    assert!(h.sync.pending_install.is_empty());
    for lod in [out_l3, out_l0, in_l0, in_l1, in_l2, in_l3] {
        assert!(h.sync.is_chunk_installed(lod));
    }
}

#[test]
fn hiz_occlusion_feedback_enforces_streak_aba_guard_unload_clear_and_in_place_wakeup() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let vworld = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 4,
            ..VisualStreamerConfig::default()
        },
    );
    let arena = crate::arena::SharedTerrainArena::default();
    let mut sync = WorldSyncState::new(false);

    // 相机在 [8, 15.5, 8]，coarse = L1(4, 0, 0) (x ∈ [128, 160), d_min = 120m >= 64m)，默认会被细分为 L0。
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 4,
    };
    let t0 = Instant::now();
    sync.sync_streamer_view_at(&vworld, &mut streamer, view.focus_chunk(), view, t0);
    let coarse = LodCoord::new(1, ChunkCoord::new(4, 0, 0));
    assert!(
        streamer.is_lod_split_for_test(coarse),
        "未抑制前远距 L1(4,0,0) 应处于细分状态"
    );

    let install_coarse = |sync: &mut WorldSyncState, installed_seq: u64| -> (u32, u32, u32) {
        sync.frame_seq = installed_seq;
        sync.install_meshes_for_test(&[(coarse, sample_geometry())], &arena);
        let slot_id = sync.installed[&coarse].slot_id;
        let word_idx = (slot_id >> 4) as usize;
        assert_eq!(word_idx, 0);
        let shift = (slot_id & 15) * 2;
        (slot_id, 0b01_u32 << shift, 0b11_u32 << shift)
    };
    let word_out_of_frustum = 0_u32; // frustum=0, hiz=0

    // 1. Slot ABA 守卫：installed_frame_seq = 10，前 3 帧 (10, 11, 12) 不得累计遮挡计数。
    let (_slot_id, word_occluded, word_visible) = install_coarse(&mut sync, 10);
    for seq in 10..=12 {
        assert!(!sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded]));
        assert_eq!(sync.installed[&coarse].hiz_occluded_streak, 0);
        assert!(!sync.is_hiz_suppressed(coarse));
    }

    // 2. 连续 3 帧遮挡 (13, 14, 15) 尚不足 4 帧阈值，不抑制。
    for seq in 13..=15 {
        assert!(!sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded]));
        assert!(!sync.is_hiz_suppressed(coarse));
    }
    assert_eq!(sync.installed[&coarse].hiz_occluded_streak, 3);

    // 转出视锥重置连击计数。
    assert!(!sync.apply_hiz_visibility_feedback(0, 16, &[word_out_of_frustum]));
    assert_eq!(sync.installed[&coarse].hiz_occluded_streak, 0);
    assert!(!sync.is_hiz_suppressed(coarse));

    // 3. 重新连续 4 帧遮挡 (17, 18, 19, 20)：第 4 帧进入 hiz_suppressed_coarse。
    for seq in 17..=20 {
        let _ = sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded]);
    }
    assert!(sync.is_hiz_suppressed(coarse));
    // 相机原地静止 (< 1.5m & < 33ms) 即可同步抑制策略到 VisualStreamer 并收拢细分。
    sync.sync_streamer_view_at(
        &vworld,
        &mut streamer,
        view.focus_chunk(),
        view,
        t0 + Duration::from_millis(1),
    );
    assert!(streamer.is_hiz_suppressed(coarse));
    assert!(!streamer.is_lod_split_for_test(coarse));

    // 转出视锥 (21)：重置 streak 但保持已抑制状态。
    assert!(!sync.apply_hiz_visibility_feedback(0, 21, &[word_out_of_frustum]));
    assert_eq!(sync.installed[&coarse].hiz_occluded_streak, 0);
    assert!(sync.is_hiz_suppressed(coarse));

    // 4. 原地转头重新可见 (hiz=1)：立即解除抑制并穿透 1.5m/33ms 节流当帧触发 update_view 恢复细化。
    assert!(sync.apply_hiz_visibility_feedback(0, 22, &[word_visible]));
    assert!(!sync.is_hiz_suppressed(coarse));
    let t_wakeup = t0 + Duration::from_millis(2);
    sync.sync_streamer_view_at(&vworld, &mut streamer, view.focus_chunk(), view, t_wakeup);
    assert_eq!(sync.last_view_sync_at, Some(t_wakeup));
    assert!(!streamer.is_hiz_suppressed(coarse));
    assert!(
        streamer.is_lod_split_for_test(coarse),
        "原地转头恢复可见必须穿透 1.5m/33ms 节流当帧恢复子树细分"
    );

    // 5. notify_world_edits 对 affected_lods 及祖先清除抑制并同步恢复细化。
    for seq in 23..=26 {
        let _ = sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded]);
    }
    assert!(sync.is_hiz_suppressed(coarse));
    sync.sync_streamer_view_at(
        &vworld,
        &mut streamer,
        view.focus_chunk(),
        view,
        t0 + Duration::from_millis(3),
    );
    assert!(streamer.is_hiz_suppressed(coarse));
    let edit_report = world::WorldEditReport {
        modified_voxels: 1,
        affected_lods: vec![coarse],
        world_rev: 1,
        ..Default::default()
    };
    let _ = streamer.notify_world_edits(&vworld, &edit_report);
    assert!(!streamer.is_hiz_suppressed(coarse));
    assert!(streamer.is_lod_split_for_test(coarse));
    sync.sync_streamer_view_at(
        &vworld,
        &mut streamer,
        view.focus_chunk(),
        view,
        t0 + Duration::from_millis(4),
    );
    assert!(!sync.is_hiz_suppressed(coarse));

    // 6. 静止期受抑制粗节点经历原位替换（如 TransitionSpec 更新重装）：清抑制必须立即置位唤醒，
    // 即使相机未移动（< 1.5m / < 33ms）且随后才转头收到 hiz=1，也不得永久卡死在未细化状态。
    for seq in 27..=30 {
        let _ = sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded]);
    }
    assert!(sync.is_hiz_suppressed(coarse));
    sync.sync_streamer_view_at(
        &vworld,
        &mut streamer,
        view.focus_chunk(),
        view,
        t0 + Duration::from_millis(5),
    );
    assert!(streamer.is_hiz_suppressed(coarse));
    assert!(!streamer.is_lod_split_for_test(coarse));

    let (_replaced_slot, word_occluded_replaced, word_visible_replaced) =
        install_coarse(&mut sync, 31);
    assert!(!sync.is_hiz_suppressed(coarse));
    let t_replace_wake = t0 + Duration::from_millis(6);
    sync.sync_streamer_view_at(
        &vworld,
        &mut streamer,
        view.focus_chunk(),
        view,
        t_replace_wake,
    );
    assert_eq!(sync.last_view_sync_at, Some(t_replace_wake));
    assert!(!streamer.is_hiz_suppressed(coarse));
    assert!(
        streamer.is_lod_split_for_test(coarse),
        "静止期原位替换清抑制后必须穿透 1.5m/33ms 节流唤醒细化，避免卡死"
    );
    // 随后收到新槽位 hiz=1 亦保持正常细分状态（不误回退）。
    let _ = sync.apply_hiz_visibility_feedback(0, 35, &[word_visible_replaced]);
    assert!(streamer.is_lod_split_for_test(coarse));

    // 7. 卸载同步清除抑制；clear_all 同步清空抑制与邮箱旧纪元快照。
    for seq in 36..=39 {
        let _ = sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded_replaced]);
    }
    assert!(sync.is_hiz_suppressed(coarse));
    sync.apply_stream_event(VisualEvent::MeshUnloaded(coarse), Some(&arena), None);
    assert!(!sync.is_hiz_suppressed(coarse));

    let (_slot2, word_occluded2, _) = install_coarse(&mut sync, 40);
    for seq in 43..=46 {
        let _ = sync.apply_hiz_visibility_feedback(0, seq, &[word_occluded2]);
    }
    assert!(sync.is_hiz_suppressed(coarse));
    arena.publish_hiz_visibility_feedback(0, 47, vec![word_occluded2]);
    sync.clear_all(&arena);
    assert!(!sync.is_hiz_suppressed(coarse));
    assert_eq!(sync.world_epoch(), 1);
    assert!(arena.take_hiz_visibility_feedback(1, 0).is_none());
}
