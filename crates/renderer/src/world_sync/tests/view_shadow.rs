use std::time::Duration;

use bevy::app::TaskPoolPlugin;
use bevy::camera::{Camera3d, RenderTarget};
use bevy::window::{MonitorSelection, PrimaryWindow, WindowMode, WindowResolution};
use world::{LightChunkUpdate, LodTree, NodeEval};

use crate::camera::{
    CameraState, FlyCamera, RenderScalePresenter, ViewConfig, sync_camera_render_pipeline,
};
use crate::config::{RenderScale, scaled_3d_size};
use crate::material::SharedTerrainMaterial;

use super::super::view_stream::{INTERACTIVE_MAX_PENDING_INSTALL, streaming_in_flight_limits};
use super::super::*;
use super::harness::{SyncHarness, sample_enclosed_packed, sample_geometry, sample_packed};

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
    let cam_up = [0.0, 1.0, 0.0];
    let fov = std::f32::consts::FRAC_PI_4;
    let aspect = 16.0 / 9.0;

    let cfg = |lod_max, lod_quality| ViewConfig {
        radius_chunks: 2,
        lod_max,
        lod_quality,
    };

    sync.sync_streamer_view(
        &mut streamer,
        cfg(4, LodQuality::Medium),
        focus,
        cam_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
    );
    assert_eq!(streamer.max_lod(), 4);
    assert_eq!(streamer.lod_quality(), LodQuality::Medium);
    assert_eq!(sync.last_lod_max, Some(4));
    assert_eq!(sync.last_focus, Some(focus));

    sync.sync_streamer_view(
        &mut streamer,
        cfg(1, LodQuality::High),
        focus,
        cam_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
    );
    assert_eq!(streamer.max_lod(), 1);
    assert_eq!(streamer.lod_quality(), LodQuality::High);
    assert_eq!(sync.last_lod_max, Some(1));

    let low_cfg = cfg(2, LodQuality::Low);
    sync.sync_streamer_view(
        &mut streamer,
        low_cfg,
        focus,
        cam_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
    );
    assert_eq!(streamer.max_lod(), 2);
    assert_eq!(streamer.lod_quality(), LodQuality::Low);
    assert_eq!(sync.last_lod_max, Some(2));

    // 1. 微小瞄准晃动（5° < 8°）即使已超过 33ms 节拍也零开销跳过。
    let t0 = sync
        .last_view_sync_at
        .expect("view sync timestamp recorded");
    let before_rot = sync.last_view;
    let small_turn_5deg = [5.0_f32.to_radians().sin(), 0.0, -5.0_f32.to_radians().cos()];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        cam_pos,
        small_turn_5deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t0 + Duration::from_millis(50),
    );
    assert_eq!(sync.last_view, before_rot, "< 8° 晃动必须跳过");

    // 2. 常规转头（15° >= 8° 且 < 45°）：间隔不足 33ms 时受节流保护，满 33ms 后触发。
    let turn_15deg = [
        15.0_f32.to_radians().sin(),
        0.0,
        -15.0_f32.to_radians().cos(),
    ];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        cam_pos,
        turn_15deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t0 + Duration::from_millis(16),
    );
    assert_eq!(sync.last_view, before_rot, "15° 转头未满 33ms 应暂缓");

    let t_turn = t0 + Duration::from_millis(33);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        cam_pos,
        turn_15deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t_turn,
    );
    let actual_turn_15 = sync
        .last_view
        .map(|v| v.camera_forward)
        .expect("15° 转头满 33ms 后必须记录视图");
    assert!(
        (actual_turn_15[0] - turn_15deg[0]).abs() < 1e-6
            && (actual_turn_15[1] - turn_15deg[1]).abs() < 1e-6
            && (actual_turn_15[2] - turn_15deg[2]).abs() < 1e-6,
        "15° 转头满 33ms 后必须触发同步: actual={actual_turn_15:?}, expected={turn_15deg:?}"
    );

    // 3. 猛转 >= 45°（如 60° / 90°）即使 1ms 内也立即触发。
    let turn_90deg = [1.0, 0.0, 0.0];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        cam_pos,
        turn_90deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t_turn + Duration::from_millis(1),
    );
    assert_eq!(
        sync.last_view.map(|v| v.camera_forward),
        Some(turn_90deg),
        ">= 45° 猛转必须绕过 33ms 节流立即刷新"
    );

    // 重置回 cam_fwd 以便继续后续位移测试。
    let t_reset = t_turn + Duration::from_millis(2);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        cam_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
        t_reset,
    );
    let before_move = sync.last_view;

    // 小于 1.5m 的微抖动（例如 1.0m）即使已超过 33ms 也不触发 update_view。
    let jitter_pos = [cam_pos[0] + 1.0, cam_pos[1], cam_pos[2]];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        jitter_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
        t_reset + Duration::from_millis(100),
    );
    assert_eq!(sync.last_view, before_move);

    // 位移达到 1.5m 但间隔不足 33ms 时受 30Hz 节拍限流，暂不触发。
    let shifted_pos = [cam_pos[0] + 1.5, cam_pos[1], cam_pos[2]];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        shifted_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
        t_reset + Duration::from_millis(16),
    );
    assert_eq!(sync.last_view, before_move);

    // 位移 >= 1.5m 且间隔 >= 33ms 时立即触发增量视图同步。
    let t1 = t_reset + Duration::from_millis(33);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        shifted_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
        t1,
    );
    assert_eq!(sync.last_view.map(|v| v.camera_pos), Some(shifted_pos));

    // 瞬移 >= 16m 即使在 1ms 内也必须绕过 33ms 限频立即生效。
    let teleport_pos = [shifted_pos[0] + 16.0, shifted_pos[1], shifted_pos[2]];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
        t1 + Duration::from_millis(1),
    );
    assert_eq!(sync.last_view.map(|v| v.camera_pos), Some(teleport_pos));

    // 4. 非有限 camera_pos 不得污染 last_view；非有限 camera_forward 安全回退为全向 [0,0,0]。
    let valid_before_nan = sync.last_view;
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        [f32::NAN, 15.5, 8.0],
        cam_fwd,
        cam_up,
        fov,
        aspect,
        720.0,
        t1 + Duration::from_millis(100),
    );
    assert_eq!(
        sync.last_view, valid_before_nan,
        "非有限 camera_pos 必须安全忽略"
    );

    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        [f32::NAN, 0.0, -1.0],
        cam_up,
        fov,
        aspect,
        720.0,
        t1 + Duration::from_millis(150),
    );
    assert_eq!(
        sync.last_view.map(|v| v.camera_forward),
        Some([0.0, 0.0, 0.0]),
        "非有限 camera_forward 必须安全退化为全向零向量"
    );

    // 5. 近天顶仰角（pitch = 1.54）水平旋转 yaw 90°：forward 仅偏 ~2.5°，但 camera_up 旋转近 90°，必须立即刷新视锥。
    let pitch = 1.54_f32;
    let (sp, cp) = pitch.sin_cos();
    let fwd_yaw0 = [0.0, sp, -cp];
    let up_yaw0 = [0.0, cp, sp];
    let t_zenith = t1 + Duration::from_millis(200);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        fwd_yaw0,
        up_yaw0,
        fov,
        aspect,
        720.0,
        t_zenith,
    );
    let fwd_yaw90 = [cp, sp, 0.0];
    let up_yaw90 = [-sp, cp, 0.0];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        fwd_yaw90,
        up_yaw90,
        fov,
        aspect,
        720.0,
        t_zenith + Duration::from_millis(1),
    );
    let after_zenith = sync.last_view.expect("天顶转头后视图必须更新");
    assert!(
        (after_zenith.camera_up[0] - up_yaw90[0]).abs() < 1e-4,
        "近天顶水平转头 90° 时必须由 camera_up 触发立即刷新: {:?}",
        after_zenith.camera_up
    );

    // 6. 恰好 45° 边界（从 -Z 到 [FRAC_1_SQRT_2, 0, -FRAC_1_SQRT_2]）必须在 1ms 内立即触发 big_turn。
    let t_before_45 = t_zenith + Duration::from_millis(2);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        [0.0, 0.0, -1.0],
        cam_up,
        fov,
        aspect,
        720.0,
        t_before_45,
    );
    let exact_45deg = [
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        -std::f32::consts::FRAC_1_SQRT_2,
    ];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        exact_45deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t_before_45 + Duration::from_millis(1),
    );
    let after_45 = sync
        .last_view
        .map(|v| v.camera_forward)
        .expect("恰好 45° 旋转后视图必须存在");
    assert!(
        (after_45[0] - exact_45deg[0]).abs() < 1e-5 && (after_45[2] - exact_45deg[2]).abs() < 1e-5,
        "恰好 45° 旋转必须触发 big_turn 立即刷新: actual={after_45:?}"
    );

    // 7. pitch = 45° 下 yaw 旋转 10°（forward 与 up 两轴单独夹角各约 7.07°，但完整 3D 姿态角为 10° >= 8°），
    //    在满 33ms 节流间隔后必须触发 regular_turn。
    let (sp45, cp45) = (
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    );
    let p45_fwd0 = [0.0, sp45, -cp45];
    let p45_up0 = [0.0, cp45, sp45];
    let t_p45 = t_before_45 + Duration::from_millis(60);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        p45_fwd0,
        p45_up0,
        fov,
        aspect,
        720.0,
        t_p45,
    );
    let (sy10, cy10) = 10.0_f32.to_radians().sin_cos();
    let p45_fwd_y10 = [sy10 * cp45, sp45, -cy10 * cp45];
    let p45_up_y10 = [-sy10 * sp45, cp45, cy10 * sp45];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        p45_fwd_y10,
        p45_up_y10,
        fov,
        aspect,
        720.0,
        t_p45 + Duration::from_millis(33),
    );
    let after_p45_y10 = sync
        .last_view
        .map(|v| v.camera_forward)
        .expect("pitch=45° 下 yaw 10° 后视图必须存在");
    assert!(
        (after_p45_y10[0] - p45_fwd_y10[0]).abs() < 1e-5,
        "pitch=45° 下 yaw 10°（单轴夹角 ~7.07°）必须按完整 3D 姿态角触发 regular_turn: actual={after_p45_y10:?}"
    );

    // 8. 先回到 -Z 基线，验证微小晃动 7° 仍零开销跳过，而恰好 8° 在满 33ms 后触发 regular_turn。
    let t_base_8 = t_p45 + Duration::from_millis(100);
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        [0.0, 0.0, -1.0],
        cam_up,
        fov,
        aspect,
        720.0,
        t_base_8,
    );
    let before_7 = sync.last_view;
    let jitter_7deg = [7.0_f32.to_radians().sin(), 0.0, -7.0_f32.to_radians().cos()];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        jitter_7deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t_base_8 + Duration::from_millis(50),
    );
    assert_eq!(sync.last_view, before_7, "7° 微小晃动必须保持零开销跳过");

    let exact_8deg = [8.0_f32.to_radians().sin(), 0.0, -8.0_f32.to_radians().cos()];
    sync.sync_streamer_view_at(
        &mut streamer,
        low_cfg,
        focus,
        teleport_pos,
        exact_8deg,
        cam_up,
        fov,
        aspect,
        720.0,
        t_base_8 + Duration::from_millis(50),
    );
    let after_8 = sync
        .last_view
        .map(|v| v.camera_forward)
        .expect("恰好 8° 旋转后视图必须存在");
    assert!(
        (after_8[0] - exact_8deg[0]).abs() < 1e-5 && (after_8[2] - exact_8deg[2]).abs() < 1e-5,
        "恰好 8° 旋转在满 33ms 后必须触发 regular_turn: actual={after_8:?}"
    );
}

#[test]
fn window_resize_and_render_scale_drive_real_viewport_height_and_aspect_ratio() {
    let mut app = App::new();
    app.add_plugins(TaskPoolPlugin::default())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<RenderScalePresenter>()
        .insert_resource(SharedTerrainMaterial(Handle::default()))
        .insert_resource(crate::arena::SharedTerrainArena::default())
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

    let cam_entity = app
        .world_mut()
        .spawn((
            FlyCamera,
            Camera3d::default(),
            Transform::from_xyz(8.0, 15.5, 8.0),
            Projection::Perspective(PerspectiveProjection::default()),
        ))
        .id();

    // 1. 无主窗口（无头路径）必须回退 DEFAULT_SSE_VIEWPORT_HEIGHT_PX (720.0) 与 16/9 宽高比。
    app.update();
    let headless_view = app
        .world()
        .resource::<WorldSyncState>()
        .last_view
        .expect("无头首帧后必须记录 LodViewParams");
    assert_eq!(headless_view.viewport_height_px, SSE_REFERENCE_HEIGHT_PX);
    assert!((headless_view.aspect_ratio - (16.0 / 9.0)).abs() < 1e-4);

    // 2. 注入主窗口后，真实传递 3D 渲染像素高度（含 RenderScalePresenter 缩放）与实时宽高比。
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
    assert_eq!(baseline_view.viewport_height_px, 720.0);
    assert!((baseline_view.aspect_ratio - (1280.0 / 720.0)).abs() < 1e-4);

    let mut tree = LodTree::default();
    let initial_diff = tree.update(
        baseline_view,
        world::LodContentBounds::default(),
        |_, _, _| NodeEval::from_class(world::RegionClass::MaybeSurface),
    );
    assert!(!initial_diff.is_empty());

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

        let current_view = app
            .world()
            .resource::<WorldSyncState>()
            .last_view
            .expect("view params present");
        assert_eq!(current_view.viewport_height_px, expected_size.1 as f32);
        let expected_aspect = expected_size.0 as f32 / expected_size.1.max(1) as f32;
        assert!(
            (current_view.aspect_ratio - expected_aspect).abs() < 1e-4,
            "aspect_ratio 应等于实际 3D 渲染宽高比 {expected_aspect}，实得 {}",
            current_view.aspect_ratio
        );

        let _ = tree.update(
            current_view,
            world::LodContentBounds::default(),
            |_, _, _| NodeEval::from_class(world::RegionClass::MaybeSurface),
        );
    }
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
        data: world::LightTileData::Uniform {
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
        data: world::LightTileData::Uniform {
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

    // L1 地下封闭洞穴块同样直接凭 enclosed_underground 免投射太阳阴影。
    let l1_coord = LodCoord::new(1, ChunkCoord::new(0, -2, 0));
    let l1_packed = sample_enclosed_packed();
    assert!(l1_packed.enclosed_underground);
    h.install_fresh(l1_coord, l1_packed);
    h.step_ecs();
    assert!(!h.sync.installed[&l1_coord].casts_shadow);
    assert!(
        !h.sync.installed[&l1_coord].slot_gpu.casts_shadow(),
        "L1 地下封闭洞穴块必须关闭槽位阴影标志"
    );

    // 暴露在地表的 L2 粗块与 L0/L1 一样参与阴影投射，封闭地下 L2 则跳过阴影投射（阴影与 LOD 层级解耦）。
    let l2_exposed = LodCoord::new(2, ChunkCoord::new(1, 0, 0));
    h.install_fresh(l2_exposed, sample_packed());
    let l2_enclosed = LodCoord::new(2, ChunkCoord::new(1, -2, 0));
    h.install_fresh(l2_enclosed, sample_enclosed_packed());
    h.step_ecs();
    assert!(
        h.sync.installed[&l2_exposed].slot_gpu.casts_shadow(),
        "地表暴露 L2 块必须参与阴影投射"
    );
    assert!(
        !h.sync.installed[&l2_enclosed].slot_gpu.casts_shadow(),
        "封闭地下 L2 块必须跳过阴影投射"
    );
    assert_eq!(h.world.entities().len(), h.baseline_entities);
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
            enclosed_underground: false,
            source_geom: Weak::new(),
            input_vertices: 0,
            output_vertices: 0,
            triangles: 0,
            gpu_bytes: alloc_inst.gpu_bytes(),
            casts_shadow: true,
        },
    );
    sync.installed.insert(
        neighbor_coord,
        InstalledChunk {
            slot_id: slot_nb,
            alloc: alloc_nb,
            slot_gpu: slot_gpu_nb,
            enclosed_underground: false,
            source_geom: Weak::new(),
            input_vertices: 0,
            output_vertices: 0,
            triangles: 0,
            gpu_bytes: alloc_nb.gpu_bytes(),
            casts_shadow: true,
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
    let streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig::default(),
    );
    app.insert_non_send(StreamerHost::from_streamer(streamer))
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
    let arc = sample_geometry();
    h.finish_pack_arc(coord, &arc);
    h.step_ecs();

    // 1. 置为零天光（关闭阴影）。
    h.apply_light_tile(&LightChunkUpdate {
        coord: coord.coord,
        has_skylight: false,
        data: world::LightTileData::Uniform {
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
        .apply_stream_event(WorldEvent::LightUnloaded(coord.coord), Some(&arena), None);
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
    h.apply_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    assert!(!h.sync.gpu_lru.entries[&coord].chunk.slot_gpu.is_active());
    h.apply_light_tile(&LightChunkUpdate {
        coord: coord.coord,
        has_skylight: false,
        data: world::LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        },
    });
    h.apply_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&arc),
    });
    h.step_ecs();
    assert!(!h.sync.installed[&coord].casts_shadow);
    assert!(h.sync.installed[&coord].slot_gpu.is_active());
    assert!(!h.sync.installed[&coord].slot_gpu.casts_shadow());
    assert_eq!(h.world.entities().len(), h.baseline_entities);
}
