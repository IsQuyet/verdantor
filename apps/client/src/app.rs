//! 客户端应用装配、世界运行态、持久化退出、数据路径锁与文件日志模块。

pub(crate) mod data_paths;
pub(crate) mod file_log;
pub(crate) mod persist;
pub(crate) mod runtime;

use std::process::ExitCode;
use std::sync::Arc;

use bevy::app::{TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy};
use bevy::light::GlobalAmbientLight;
use bevy::log::LogPlugin;
use bevy::prelude::*;
use bevy::window::{MonitorSelection, PresentMode, WindowMode, WindowPosition, WindowResolution};
use bevy_framepace::{FramepacePlugin, FramepaceSettings};
use content::core_pack::load_base_content;
use renderer::camera::{CameraPlugin, CameraState, RenderScalePresenter, ViewConfig};
use renderer::day_night::{DayNightPlugin, TimeOfDay, sample_lighting};
use renderer::material::TerrainPlugin;
use renderer::pbr_atlas::DEFAULT_MAX_TEXTURE_SIZE;
use renderer::world_sync::{ActiveVoxelWorld, VisualHost, WorldSyncPlugin, WorldSyncState};
use renderer::{ThreadBudget, active_thread_budget};
use simulation::{SafeSpawnQuery, find_safe_spawn};
use voxel::MAX_LOD_LEVEL;
use worldgen::{TerrainConfig, TerrainGenerator, TerrainPreset};

use crate::CliOptions;
use crate::app::data_paths::LocalDataPaths;
use crate::app::persist::PersistExitPlugin;
use crate::app::runtime::WorldRuntime;
use crate::camera::{ClientCameraPlugin, DEFAULT_LOOK_SENSITIVITY};
use crate::diagnostics::{
    DiagnosticsPlugin, ReproPose, default_world_seed, install_panic_diagnostic_hook,
};
use crate::interaction::editing::{EditState, EditingPlugin};
use crate::interaction::player::{PlayerPlugin, PlayerState};
use crate::settings::{
    CliOverrideFlags, DisplayMode, SettingsPlugin, UserSettings, max_fps_to_framepace_limiter,
};
use crate::ui::dock::DockUiPlugin;
use crate::ui::hud::HudPlugin;
use crate::ui::inventory::{InventoryUiPlugin, PlayerInventory};
use crate::ui::menu::{GameMode, MenuPlugin, PauseMenuState, interactive_winit_settings};
use crate::ui::radial::RadialUiPlugin;
use crate::ui::title::{BaseContentRegistry, TitlePlugin};

#[inline]
fn build_task_pool_options(budget: ThreadBudget) -> TaskPoolOptions {
    let fixed = |n: usize| TaskPoolThreadAssignmentPolicy {
        min_threads: n,
        max_threads: n,
        percent: 1.0,
        on_thread_spawn: None,
        on_thread_destroy: None,
    };
    let total = budget.bevy_io + budget.bevy_async_compute + budget.bevy_compute;
    TaskPoolOptions {
        min_total_threads: total,
        max_total_threads: total,
        io: fixed(budget.bevy_io),
        async_compute: fixed(budget.bevy_async_compute),
        compute: fixed(budget.bevy_compute),
    }
}

#[inline]
pub(crate) const fn resolve_present_mode(vsync: Option<bool>) -> PresentMode {
    let enabled = match vsync {
        Some(explicit) => explicit,
        None => true,
    };
    if enabled {
        PresentMode::AutoVsync
    } else {
        PresentMode::AutoNoVsync
    }
}

pub(crate) struct ResolvedInteractiveStartup {
    pub(crate) effective: UserSettings,
    pub(crate) persisted: UserSettings,
    pub(crate) cli_overrides: CliOverrideFlags,
    pub(crate) view_lod_max: u8,
    pub(crate) present_mode: PresentMode,
    pub(crate) window_mode: WindowMode,
    pub(crate) window_resolution: WindowResolution,
    pub(crate) window_position: WindowPosition,
    pub(crate) window_visible: bool,
}

pub(crate) fn resolve_interactive_startup(
    opts: &CliOptions,
    disk: &UserSettings,
) -> ResolvedInteractiveStartup {
    let view_lod_max = opts.lod_max.unwrap_or(disk.lod_max).min(MAX_LOD_LEVEL);
    let lod_quality = opts.lod_quality.unwrap_or(disk.lod_quality);
    let effective_vsync = opts.vsync.unwrap_or(disk.vsync);
    let present_mode = resolve_present_mode(Some(effective_vsync));
    let (display_mode, target_w, target_h) = match opts.resolution {
        Some((w, h)) => (DisplayMode::Windowed, w, h),
        None => (disk.display_mode, disk.window_width, disk.window_height),
    };
    let effective = UserSettings {
        display_mode,
        window_width: target_w,
        window_height: target_h,
        render_scale: opts.render_scale.unwrap_or(disk.render_scale),
        anti_aliasing: opts.anti_aliasing.unwrap_or(disk.anti_aliasing),
        vsync: effective_vsync,
        max_fps: opts.max_fps.unwrap_or(disk.max_fps),
        sensitivity_scale: disk.sensitivity_scale,
        lod_max: opts
            .lod_max
            .map_or(disk.lod_max, |l| l.clamp(1, MAX_LOD_LEVEL)),
        lod_quality,
        time_mode: disk.time_mode,
    }
    .clamped();
    let (window_mode, window_position, window_visible) = match display_mode {
        // Windowed 模式首帧先隐藏，待 PostStartup 按显示器安全尺寸与物理像素居中后再显现，避免闪窗。
        DisplayMode::Windowed => (WindowMode::Windowed, WindowPosition::Automatic, false),
        DisplayMode::Borderless => (
            WindowMode::BorderlessFullscreen(MonitorSelection::Primary),
            WindowPosition::Automatic,
            true,
        ),
    };
    let window_resolution = WindowResolution::new(
        effective.window_width.min(1280),
        effective.window_height.min(720),
    );
    let cli_overrides = CliOverrideFlags {
        display_or_resolution: opts.resolution.is_some(),
        render_scale: opts.render_scale.is_some(),
        anti_aliasing: opts.anti_aliasing.is_some(),
        vsync: opts.vsync.is_some(),
        max_fps: opts.max_fps.is_some(),
        lod_max: opts.lod_max.is_some(),
        lod_quality: opts.lod_quality.is_some(),
    };
    ResolvedInteractiveStartup {
        effective,
        persisted: disk.clone(),
        cli_overrides,
        view_lod_max,
        present_mode,
        window_mode,
        window_resolution,
        window_position,
        window_visible,
    }
}

fn resolve_initial_spawn_pose(
    repro_pose: Option<ReproPose>,
    is_repro: bool,
    initial_seed: u64,
    initial_preset: TerrainPreset,
) -> ([f32; 3], f32, f32) {
    if let Some(pose) = repro_pose {
        return (pose.pos, pose.yaw, pose.pitch);
    }
    if is_repro {
        let generator =
            TerrainGenerator::new(TerrainConfig::with_preset(initial_seed, initial_preset));
        let spawn = find_safe_spawn(&generator, SafeSpawnQuery::default());
        return (
            spawn.eye_pos,
            CameraState::DEFAULT_YAW,
            CameraState::DEFAULT_PITCH,
        );
    }
    (
        CameraState::DEFAULT_SPAWN_POS,
        CameraState::DEFAULT_YAW,
        CameraState::DEFAULT_PITCH,
    )
}

/// 装配并运行客户端交互游玩主循环。
pub(crate) fn run(opts: CliOptions) -> ExitCode {
    let (base_registry, content_warning) = match load_base_content(opts.pack_dir.as_deref()) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let content = Arc::new(base_registry.clone());
    let is_repro = opts.repro_pose.is_some() || opts.seed.is_some() || opts.world_preset.is_some();
    let data_paths = match LocalDataPaths::resolve_for_startup(opts.data_dir.as_deref()) {
        Ok(paths) => paths,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    let _instance_lock = match data_paths.lock_instance() {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    install_panic_diagnostic_hook(Some(&data_paths));

    let mut startup_warnings = Vec::new();
    if let Some(msg) = content_warning {
        eprintln!("verdantor: warning: {msg}");
        startup_warnings.push(msg);
    }

    let loaded_settings =
        UserSettings::load_or_default_from_path_with_warnings(&data_paths.settings_path());
    for msg in &loaded_settings.warnings {
        eprintln!("verdantor: warning: {msg}");
    }
    startup_warnings.extend(loaded_settings.warnings);
    let resolved = resolve_interactive_startup(&opts, &loaded_settings.settings);
    let initial_seed = opts.seed.unwrap_or_else(default_world_seed);
    let initial_preset = opts.world_preset.unwrap_or_default();
    let (spawn_pos, spawn_yaw, spawn_pitch) =
        resolve_initial_spawn_pose(opts.repro_pose, is_repro, initial_seed, initial_preset);
    let mut cam_state = CameraState::from_pose(true, spawn_pos, spawn_yaw, spawn_pitch);
    cam_state.look_sensitivity = DEFAULT_LOOK_SENSITIVITY * resolved.effective.sensitivity_scale;
    let initial_game_mode = if is_repro {
        GameMode::Paused
    } else {
        GameMode::Title
    };
    let winit_settings = interactive_winit_settings(initial_game_mode);
    let lod_max = resolved.view_lod_max;
    let lod_quality = resolved.effective.lod_quality;
    let render_scale = resolved.effective.render_scale;
    let anti_aliasing = resolved.effective.anti_aliasing;
    let framepace_limiter = max_fps_to_framepace_limiter(resolved.effective.max_fps);
    let time_mode = resolved.effective.time_mode;

    let view_config = ViewConfig {
        radius_chunks: opts.radius_chunks,
        lod_max,
        lod_quality,
        sse_threshold_override: opts.sse_threshold,
    };

    let mut app = App::new();
    let mut initial_time = TimeOfDay::new(time_mode);
    initial_time.paused = true;
    let thread_budget = active_thread_budget();
    // 提前注入 LocalDataPaths，使 DefaultPlugins 中的 LogPlugin::custom_layer 能解析 logs_dir()。
    app.insert_resource(data_paths.clone());
    app.add_plugins(
        DefaultPlugins
            .set(renderer::terrain_render_plugin())
            .set(LogPlugin {
                custom_layer: file_log::build_log_layer,
                ..default()
            })
            .set(TaskPoolPlugin {
                task_pool_options: build_task_pool_options(thread_budget),
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: view_config.window_title(),
                    mode: resolved.window_mode,
                    position: resolved.window_position,
                    resolution: resolved.window_resolution,
                    present_mode: resolved.present_mode,
                    visible: resolved.window_visible,
                    // 保持默认三缓冲流水并行，禁止设置 Some(1) 破坏 PipelinedRenderingPlugin 吞吐。
                    desired_maximum_frame_latency: None,
                    ..default()
                }),
                ..default()
            }),
    )
    .add_plugins(FramepacePlugin)
    .insert_resource(FramepaceSettings {
        limiter: framepace_limiter,
    })
    .insert_resource(winit_settings)
    .insert_resource(RenderScalePresenter::new(render_scale).with_anti_aliasing(anti_aliasing))
    .insert_resource(initial_time);
    // LogPlugin 在 DefaultPlugins::build 中完成全局 tracing 订阅者初始化，此处同步写入日志系统。
    for msg in &startup_warnings {
        warn!("{msg}");
    }
    let initial_player = if is_repro {
        PlayerState::from_meta(spawn_pos, false)
    } else {
        PlayerState::default()
    };
    let mut world_runtime = WorldRuntime::new_with_preset(initial_seed, initial_preset);

    let mut menu_state = PauseMenuState::for_mode(initial_game_mode);
    menu_state.sensitivity_scale = resolved.effective.sensitivity_scale;

    app.insert_resource(ClearColor(sample_lighting(initial_time.phase).sky_color))
        .insert_resource(GlobalAmbientLight {
            brightness: 0.0,
            ..default()
        })
        .insert_resource(BaseContentRegistry(Arc::new(base_registry)))
        .insert_resource(view_config)
        .insert_resource(cam_state)
        .insert_resource(initial_player)
        .insert_resource(PlayerInventory::default())
        .insert_resource(EditState::from_registry(Arc::clone(&content)))
        .insert_resource(menu_state)
        .add_plugins((
            TerrainPlugin {
                content: Arc::clone(&content),
                max_texture_size: DEFAULT_MAX_TEXTURE_SIZE,
                force_texture_size: opts.texture_size,
            },
            WorldSyncPlugin {
                burst_load_budget: false,
            },
            CameraPlugin,
            ClientCameraPlugin,
            DayNightPlugin,
            PlayerPlugin,
            EditingPlugin,
            DiagnosticsPlugin,
        ))
        .add_plugins((
            HudPlugin {
                enabled: !opts.no_hud,
            },
            SettingsPlugin {
                initial: resolved.effective,
                persisted: Some(resolved.persisted),
                cli_overrides: resolved.cli_overrides,
                data_paths,
                needs_backup_before_save: loaded_settings.had_invalid_content,
            },
            MenuPlugin,
            TitlePlugin,
            DockUiPlugin,
            RadialUiPlugin,
            InventoryUiPlugin,
            PersistExitPlugin,
        ));

    if is_repro {
        let mut active_world = app
            .world_mut()
            .remove_non_send::<ActiveVoxelWorld>()
            .unwrap();
        let mut visual_host = app.world_mut().remove_non_send::<VisualHost>().unwrap();
        let mut sync_state = app.world_mut().remove_resource::<WorldSyncState>().unwrap();
        if let Err(err) = world_runtime.attach_world(
            &mut active_world,
            &mut visual_host,
            &mut sync_state,
            None,
            None,
            initial_seed,
            initial_preset,
            lod_max,
            &content,
        ) {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
        app.insert_non_send(active_world);
        app.insert_non_send(visual_host);
        app.insert_resource(sync_state);
    }
    app.insert_resource(world_runtime);

    match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(_) => ExitCode::FAILURE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_initial_spawn_pose_respects_repro_pose_and_safe_spawn() {
        let seed = 0xCAFE_1234_u64;
        let preset = TerrainPreset::EpicOverworld;
        let expected_safe = find_safe_spawn(
            &TerrainGenerator::new(TerrainConfig::with_preset(seed, preset)),
            SafeSpawnQuery::default(),
        );

        let (pos_cli, yaw_cli, pitch_cli) = resolve_initial_spawn_pose(None, true, seed, preset);
        assert_eq!(pos_cli, expected_safe.eye_pos);
        assert_eq!(yaw_cli, CameraState::DEFAULT_YAW);
        assert_eq!(pitch_cli, CameraState::DEFAULT_PITCH);

        let explicit = ReproPose {
            pos: [10.0, 250.0, -30.0],
            yaw: 1.25,
            pitch: -0.5,
        };
        let (pos_repro, yaw_repro, pitch_repro) =
            resolve_initial_spawn_pose(Some(explicit), true, seed, preset);
        assert_eq!(pos_repro, explicit.pos);
        assert_eq!(yaw_repro, explicit.yaw);
        assert_eq!(pitch_repro, explicit.pitch);

        let (pos_title, yaw_title, pitch_title) =
            resolve_initial_spawn_pose(None, false, seed, preset);
        assert_eq!(pos_title, CameraState::DEFAULT_SPAWN_POS);
        assert_eq!(yaw_title, CameraState::DEFAULT_YAW);
        assert_eq!(pitch_title, CameraState::DEFAULT_PITCH);
    }
}
