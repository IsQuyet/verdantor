mod data_paths;
mod diagnostics;
mod dock_ui;
mod editing;
mod file_log;
mod hud;
mod inventory_ui;
mod menu;
mod persist;
mod player;
mod radial_ui;
mod settings;
mod title;
mod world_runtime;

use std::env;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use bevy::app::TaskPoolPlugin;
use bevy::light::GlobalAmbientLight;
use bevy::log::LogPlugin;
use bevy::prelude::*;
use bevy::window::{MonitorSelection, PresentMode, WindowMode, WindowPosition, WindowResolution};
use bevy_framepace::{FramepacePlugin, FramepaceSettings};
use content::core_pack::{is_blank_os, load_base_content};
use voxel::MAX_LOD_LEVEL;

use crate::data_paths::LocalDataPaths;
use crate::diagnostics::{
    DiagnosticsPlugin, ReproPose, default_world_seed, install_panic_diagnostic_hook,
    parse_repro_pose_arg,
};
use crate::dock_ui::DockUiPlugin;
use crate::editing::{EditState, EditingPlugin};
use crate::hud::HudPlugin;
use crate::inventory_ui::{InventoryUiPlugin, PlayerInventory};
use crate::menu::{GameMode, MenuPlugin, PauseMenuState, interactive_winit_settings};
use crate::persist::PersistExitPlugin;
use crate::player::PlayerPlugin;
use crate::player::PlayerState;
use crate::radial_ui::RadialUiPlugin;
#[cfg(test)]
use crate::settings::TimeMode;
use crate::settings::{
    AntiAliasing, CliOverrideFlags, DisplayMode, MaxFps, RenderScale, SettingsPlugin, UserSettings,
    max_fps_to_framepace_limiter, parse_anti_aliasing_arg, parse_max_fps_arg,
    parse_render_scale_arg, parse_resolution_arg,
};
use crate::title::{BaseContentRegistry, TitlePlugin};
use crate::world_runtime::{WorldRuntime, parse_cli_seed_arg};
use renderer::LodQuality;
use renderer::active_thread_budget;
use renderer::camera::{
    CameraPlugin, CameraState, DEFAULT_LOOK_SENSITIVITY, RenderScalePresenter, ViewConfig,
};
use renderer::config::{build_task_pool_options, parse_lod_quality_arg};
use renderer::day_night::{DayNightPlugin, TimeOfDay, sample_lighting};
use renderer::material::TerrainPlugin;
use renderer::pbr_atlas::DEFAULT_MAX_TEXTURE_SIZE;
use renderer::world_sync::{ActiveVoxelWorld, VisualHost, WorldSyncPlugin, WorldSyncState};

struct CliOptions {
    radius_chunks: i64,
    lod_max: Option<u8>,
    lod_quality: Option<LodQuality>,
    data_dir: Option<PathBuf>,
    pack_dir: Option<PathBuf>,
    texture_size: Option<u32>,
    no_hud: bool,
    vsync: Option<bool>,
    max_fps: Option<MaxFps>,
    resolution: Option<(u32, u32)>,
    render_scale: Option<RenderScale>,
    anti_aliasing: Option<AntiAliasing>,
    seed: Option<u64>,
    repro_pose: Option<ReproPose>,
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    parse_args_from(env::args_os().skip(1))
}

fn require_utf8_arg<'a>(flag: &str, raw: &'a OsStr) -> Result<&'a str, String> {
    raw.to_str()
        .ok_or_else(|| format!("{flag} 参数包含非 UTF-8 字符"))
}

fn require_non_blank_path_arg(flag: &str, raw: OsString) -> Result<PathBuf, String> {
    if is_blank_os(&raw) {
        return Err(format!("{flag} 不能为空或纯空白路径"));
    }
    Ok(PathBuf::from(raw))
}

fn next_utf8_arg(
    args: &mut impl Iterator<Item = OsString>,
    flag: &str,
    missing_msg: &str,
) -> Result<String, String> {
    let Some(val) = args.next() else {
        return Err(missing_msg.to_owned());
    };
    require_utf8_arg(flag, &val).map(str::to_owned)
}

fn parse_args_from<I, S>(args: I) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut radius_chunks = 8_i64;
    let mut lod_max = None;
    let mut lod_quality = None;
    let mut data_dir = None;
    let mut pack_dir = None;
    let mut texture_size = None;
    let mut no_hud = false;
    let mut vsync = None;
    let mut max_fps = None;
    let mut resolution = None;
    let mut render_scale = None;
    let mut anti_aliasing = None;
    let mut seed = None;
    let mut repro_pose = None;

    let mut args = args.into_iter().map(Into::into);
    while let Some(raw) = args.next() {
        let Some(arg) = raw.to_str() else {
            return Err(format!(
                "未知参数 '{}'，使用 --help 查看说明",
                raw.to_string_lossy()
            ));
        };
        match arg {
            "--help" | "-h" => {
                println!(
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--data-dir <dir>] [--pack <dir>] [--texture-size <px>] [--radius <chunks>] [--lod-max <0..=4>] [--lod-quality <low|med|high>] [--vsync <on|off>] [--max-fps <off|60|90|120|165|N>] [--resolution <WxH>] [--render-scale <50|75|85|100>] [--aa <off|smaa|taa|2x|4x>] [--seed <seed>] [--repro-pose <x,y,z,yaw,pitch>] [--no-hud]\n\
                     --data-dir <dir>          覆盖本地游戏数据根目录（优先于 VERDANTOR_DATA_DIR；默认使用系统标准应用数据目录）\n\
                     --pack <dir>              覆盖官方内容包目录（默认按 CARGO_MANIFEST_DIR、可执行文件目录及 Linux XDG_DATA_DIRS 探测 packs/core，缺失则告警并回退内嵌核心包）\n\
                     --texture-size <px>       覆盖 PBR Texture2DArray 贴图边长（像素，默认自适应贴图尺寸，上限 1024）\n\
                     --radius <chunks>         基础视距半径（根网格半径，默认 8；L0-L4 有效半径 2048m）\n\
                     --lod-max <0..=4>         最大 LOD 层级（默认 4 = L0-L4 2048m，0 = M1 纯 L0）\n\
                     --lod-quality <tier>      LOD 像素细分质量档位（low | med | high，默认 med）\n\
                     --vsync <on|off>          垂直同步开关（默认 on）\n\
                     --max-fps <limit>         独立最大帧率上限（off/unlimited 或 15..=1000，默认 off）\n\
                     --resolution <WxH>        指定窗口物理分辨率并切为 Windowed（例如 1920x1080、1280x720；省略时默认无边框全屏）\n\
                     --render-scale <pct>      覆盖 3D 渲染缩放比例（50 | 75 | 85 | 100，支持 % 后缀）\n\
                     --aa <mode>               覆盖 3D 抗锯齿模式（off | smaa | taa | 2x | 4x，默认 smaa）\n\
                     --seed <seed>             指定可复现内存世界种子（支持 0x 十六进制、十进制或文本）\n\
                     --repro-pose <...>        直接空投至诊断快照坐标与视角（x,y,z,yaw,pitch；不修改本地存档）\n\
                     --no-hud                  启动时默认隐藏调试 HUD（仍可按 F3 切换显隐）"
                );
                return Ok(None);
            }
            "--data-dir" => {
                let Some(val) = args.next() else {
                    return Err("--data-dir 缺少目录路径参数".to_owned());
                };
                data_dir = Some(require_non_blank_path_arg("--data-dir", val)?);
            }
            "--pack" => {
                let Some(val) = args.next() else {
                    return Err("--pack 缺少内容包目录路径参数".to_owned());
                };
                pack_dir = Some(require_non_blank_path_arg("--pack", val)?);
            }
            "--texture-size" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--texture-size",
                    "--texture-size 缺少像素尺寸参数",
                )?;
                let parsed: u32 = val
                    .parse()
                    .map_err(|e| format!("--texture-size 参数 '{val}' 无效: {e}"))?;
                if parsed == 0 || parsed > 4096 {
                    return Err("--texture-size 必须在 1..=4096 之间".to_owned());
                }
                texture_size = Some(parsed);
            }
            "--no-hud" => {
                no_hud = true;
            }
            "--vsync" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--vsync",
                    "--vsync 缺少开关参数（应为 on 或 off）",
                )?;
                let enabled = match val.as_str() {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(format!("--vsync 参数 '{other}' 无效（应为 on 或 off）"));
                    }
                };
                vsync = Some(enabled);
            }
            "--max-fps" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--max-fps",
                    "--max-fps 缺少帧率上限参数（应为 off/unlimited 或 15..=1000）",
                )?;
                max_fps = Some(parse_max_fps_arg(&val)?);
            }
            "--resolution" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--resolution",
                    "--resolution 缺少分辨率参数（应为 <W>x<H>，例如 1920x1080）",
                )?;
                resolution = Some(parse_resolution_arg(&val)?);
            }
            "--render-scale" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--render-scale",
                    "--render-scale 缺少缩放参数（应为 50、75、85 或 100）",
                )?;
                render_scale = Some(parse_render_scale_arg(&val)?);
            }
            "--aa" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--aa",
                    "--aa 缺少抗锯齿参数（应为 off、2x 或 4x）",
                )?;
                anti_aliasing = Some(parse_anti_aliasing_arg(&val)?);
            }
            "--seed" => {
                let val = next_utf8_arg(&mut args, "--seed", "--seed 缺少世界种子参数")?;
                seed = Some(parse_cli_seed_arg(&val)?);
            }
            "--repro-pose" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--repro-pose",
                    "--repro-pose 缺少位姿参数（应为 x,y,z,yaw,pitch）",
                )?;
                repro_pose = Some(parse_repro_pose_arg(&val)?);
            }
            "--radius" => {
                let val = next_utf8_arg(&mut args, "--radius", "--radius 缺少数值参数")?;
                let parsed: i64 = val
                    .parse()
                    .map_err(|e| format!("--radius 参数 '{val}' 无效: {e}"))?;
                if parsed < 1 {
                    return Err("--radius 必须 >= 1".to_owned());
                }
                radius_chunks = parsed;
            }
            "--lod-max" => {
                let val = next_utf8_arg(&mut args, "--lod-max", "--lod-max 缺少数值参数")?;
                let parsed: u8 = val
                    .parse()
                    .map_err(|e| format!("--lod-max 参数 '{val}' 无效: {e}"))?;
                if parsed > MAX_LOD_LEVEL {
                    return Err(format!("--lod-max 必须在 0..={MAX_LOD_LEVEL} 之间"));
                }
                lod_max = Some(parsed);
            }
            "--lod-quality" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--lod-quality",
                    "--lod-quality 缺少档位参数（应为 low / med / high）",
                )?;
                lod_quality = Some(parse_lod_quality_arg(&val)?);
            }
            other => {
                return Err(format!("未知参数 '{other}'，使用 --help 查看说明"));
            }
        }
    }

    Ok(Some(CliOptions {
        radius_chunks,
        lod_max,
        lod_quality,
        data_dir,
        pack_dir,
        texture_size,
        no_hud,
        vsync,
        max_fps,
        resolution,
        render_scale,
        anti_aliasing,
        seed,
        repro_pose,
    }))
}

#[inline]
const fn resolve_present_mode(vsync: Option<bool>) -> PresentMode {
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

struct ResolvedInteractiveStartup {
    effective: UserSettings,
    persisted: UserSettings,
    cli_overrides: CliOverrideFlags,
    view_lod_max: u8,
    present_mode: PresentMode,
    window_mode: WindowMode,
    window_resolution: WindowResolution,
    window_position: WindowPosition,
    window_visible: bool,
}

fn resolve_interactive_startup(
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

/// 客户端二进制主入口：解析命令行参数并启动交互游玩运行循环。
pub fn run() -> ExitCode {
    let opts = match parse_args() {
        Ok(Some(opts)) => opts,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let (base_registry, content_warning) = match load_base_content(opts.pack_dir.as_deref()) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let content = Arc::new(base_registry.clone());
    let is_repro = opts.repro_pose.is_some() || opts.seed.is_some();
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
    let mut cam_state = if let Some(pose) = opts.repro_pose {
        CameraState::from_pose(true, pose.pos, pose.yaw, pose.pitch)
    } else {
        CameraState::new(true)
    };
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
    };

    let mut app = App::new();
    let mut initial_time = TimeOfDay::new(time_mode);
    initial_time.paused = true;
    let thread_budget = active_thread_budget();
    // 提前注入 LocalDataPaths，使 DefaultPlugins 中的 LogPlugin::custom_layer 能解析 logs_dir()。
    app.insert_resource(data_paths.clone());
    app.add_plugins(
        DefaultPlugins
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
    let initial_player = if let Some(pose) = opts.repro_pose {
        PlayerState::from_meta(pose.pos, false)
    } else {
        PlayerState::default()
    };
    let initial_seed = opts.seed.unwrap_or_else(default_world_seed);
    let mut world_runtime = WorldRuntime::new(initial_seed);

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
            PlayerPlugin,
            EditingPlugin,
            DiagnosticsPlugin,
            HudPlugin {
                enabled: !opts.no_hud,
            },
            DayNightPlugin,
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
    use std::time::Duration;

    use bevy::winit::UpdateMode;

    use super::*;

    #[test]
    fn vsync_cli_parses_defaults_and_overrides() {
        let interactive_default = parse_args_from(["--radius", "6"]).unwrap().unwrap();
        assert_eq!(interactive_default.vsync, None);
        assert_eq!(
            resolve_present_mode(interactive_default.vsync),
            PresentMode::AutoVsync
        );

        let interactive_off = parse_args_from(["--vsync", "off"]).unwrap().unwrap();
        assert_eq!(interactive_off.vsync, Some(false));
        assert_eq!(
            resolve_present_mode(interactive_off.vsync),
            PresentMode::AutoNoVsync
        );

        assert!(parse_args_from(["--vsync"]).is_err());
        assert!(parse_args_from(["--vsync", "adaptive"]).is_err());

        let with_pack = parse_args_from([
            "--pack",
            "custom_pack",
            "--data-dir",
            "custom_data",
            "--texture-size",
            "512",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(with_pack.pack_dir, Some(PathBuf::from("custom_pack")));
        assert_eq!(with_pack.data_dir, Some(PathBuf::from("custom_data")));
        assert_eq!(with_pack.texture_size, Some(512));
        assert!(parse_args_from(["--pack"]).is_err());
        assert!(parse_args_from(["--data-dir"]).is_err());
        assert!(parse_args_from(["--data-dir", ""]).is_err());
        assert!(parse_args_from(["--data-dir", "   "]).is_err());
        assert!(parse_args_from(["--saves-dir", "legacy_saves"]).is_err());
        assert!(parse_args_from(["--texture-size"]).is_err());
        assert!(parse_args_from(["--texture-size", "0"]).is_err());
        assert!(parse_args_from(["--world", "saves/w1"]).is_err());

        let lod4_high = parse_args_from(["--lod-max", "4", "--lod-quality", "high"])
            .unwrap()
            .unwrap();
        assert_eq!(lod4_high.lod_max, Some(4));
        assert_eq!(lod4_high.lod_quality, Some(LodQuality::High));
        assert_eq!(interactive_default.lod_max, None);
        assert_eq!(interactive_default.lod_quality, None);
        assert_eq!(interactive_default.resolution, None);
        assert_eq!(
            parse_args_from(["--lod-quality", "med"])
                .unwrap()
                .unwrap()
                .lod_quality,
            Some(LodQuality::Medium)
        );
        assert!(parse_args_from(["--lod-quality", "ultra"]).is_err());

        // --resolution 解析合法与非法用例。
        for (arg, expected) in [
            ("1280x720", (1280, 720)),
            ("1920x1080", (1920, 1080)),
            ("2560x1440", (2560, 1440)),
            ("2560X1334", (2560, 1334)),
            ("320x240", (320, 240)),
            ("7680x4320", (7680, 4320)),
        ] {
            let parsed = parse_args_from(["--resolution", arg]).unwrap().unwrap();
            assert_eq!(parsed.resolution, Some(expected));
        }
        for bad in [
            "",
            "1920",
            "1920x",
            "x1080",
            "1920x1080x60",
            "319x720",
            "7681x720",
            "1280x239",
            "1280x4321",
            "-1280x720",
            "+1280x720",
            "abcxdef",
        ] {
            assert!(
                parse_args_from(["--resolution", bad]).is_err(),
                "must reject '{bad}'"
            );
        }
        assert!(parse_args_from(["--resolution"]).is_err());

        // --render-scale 解析合法与非法用例。
        for (arg, expected) in [
            ("50", RenderScale::Scale50),
            ("75", RenderScale::Scale75),
            ("85", RenderScale::Scale85),
            ("100", RenderScale::Scale100),
            ("50%", RenderScale::Scale50),
            ("75%", RenderScale::Scale75),
            ("85%", RenderScale::Scale85),
            ("100%", RenderScale::Scale100),
        ] {
            let parsed = parse_args_from(["--render-scale", arg]).unwrap().unwrap();
            assert_eq!(parsed.render_scale, Some(expected));
        }
        for bad in ["", "0", "40", "60", "90", "110", "75%%", "abc"] {
            assert!(
                parse_args_from(["--render-scale", bad]).is_err(),
                "must reject render_scale '{bad}'"
            );
        }
        assert!(parse_args_from(["--render-scale"]).is_err());

        // --aa 解析合法与非法用例。
        for (arg, expected) in [
            ("off", AntiAliasing::Off),
            ("OFF", AntiAliasing::Off),
            ("smaa", AntiAliasing::Smaa),
            ("SMAA", AntiAliasing::Smaa),
            ("taa", AntiAliasing::Taa),
            ("TAA", AntiAliasing::Taa),
            ("2x", AntiAliasing::Msaa2x),
            ("msaa2x", AntiAliasing::Msaa2x),
            ("msaa_2x", AntiAliasing::Msaa2x),
            ("4x", AntiAliasing::Msaa4x),
            ("msaa4x", AntiAliasing::Msaa4x),
            ("MSAA_4X", AntiAliasing::Msaa4x),
        ] {
            let parsed = parse_args_from(["--aa", arg]).unwrap().unwrap();
            assert_eq!(parsed.anti_aliasing, Some(expected));
        }
        assert!(parse_args_from(["--aa"]).is_err());
        assert!(parse_args_from(["--aa", "8x"]).is_err());

        // --seed 与 --repro-pose 解析。
        let repro = parse_args_from([
            "--seed",
            "0x0123456789abcdef",
            "--repro-pose",
            "12.5,34.0,-56.25,0.5,-0.25",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(repro.seed, Some(0x0123_4567_89ab_cdef));
        assert_eq!(
            repro.repro_pose,
            Some(ReproPose {
                pos: [12.5, 34.0, -56.25],
                yaw: 0.5,
                pitch: -0.25,
            })
        );
        assert!(parse_args_from(["--seed", "0xZZ"]).is_err());
        assert!(parse_args_from(["--repro-pose", "1,2,3"]).is_err());
    }

    #[test]
    fn repro_command_roundtrips_through_real_cli_parser_and_preserves_chunk_coord() {
        use crate::diagnostics::format_repro_command;

        let cases = [
            // 原点负侧 4mm 临界位置必须保持落在 L0 区块 x = -1，不得被舍入为 0.00 跳到 x = 0。
            (
                0xbb1c_8d64_c617_31ce_u64,
                [-0.004_f64, 6.64, -0.004],
                [-2.15_f32, -0.37],
                ViewConfig {
                    radius_chunks: 8,
                    lod_max: 4,
                    lod_quality: LodQuality::Medium,
                },
                100_u32,
                AntiAliasing::Smaa,
                voxel::ChunkCoord::new(-1, 0, -1),
            ),
            // 远距坐标与非默认画质档位。
            (
                0x0123_4567_89ab_cdef_u64,
                [-168.9647_f64, 5.1249, 6.8169],
                [-214.481_f32, -0.135],
                ViewConfig {
                    radius_chunks: 6,
                    lod_max: 3,
                    lod_quality: LodQuality::High,
                },
                75_u32,
                AntiAliasing::Taa,
                voxel::ChunkCoord::new(-11, 0, 0),
            ),
        ];

        for (seed, pos, yaw_pitch, view_cfg, scale_pct, aa, expected_chunk) in cases {
            let cmd = format_repro_command(seed, pos, yaw_pitch, view_cfg, scale_pct, aa.cli_tag());
            let tokens: Vec<&str> = cmd.split_whitespace().skip(1).collect();
            let parsed = parse_args_from(tokens)
                .expect("导出命令必须能被真实 CLI 解析器接收")
                .expect("导出命令不应触发 --help");
            assert_eq!(parsed.seed, Some(seed));
            assert_eq!(parsed.lod_max, Some(view_cfg.lod_max));
            assert_eq!(parsed.lod_quality, Some(view_cfg.lod_quality));
            assert_eq!(parsed.radius_chunks, view_cfg.radius_chunks);
            assert_eq!(parsed.anti_aliasing, Some(aa));

            let pose = parsed.repro_pose.expect("repro_pose 必须解析成功");
            let cam_state = CameraState::from_pose(true, pose.pos, pose.yaw, pose.pitch);
            let local_pos = Vec3::new(
                pose.pos[0] - cam_state.anchor.x as f32 * renderer::mesh_pack::CHUNK_SIZE_METERS,
                pose.pos[1] - cam_state.anchor.y as f32 * renderer::mesh_pack::CHUNK_SIZE_METERS,
                pose.pos[2] - cam_state.anchor.z as f32 * renderer::mesh_pack::CHUNK_SIZE_METERS,
            );
            assert_eq!(
                cam_state.chunk_coord(local_pos),
                expected_chunk,
                "复现命令落点必须保持原 L0 区块: cmd={cmd}"
            );
            assert!((pose.yaw - yaw_pitch[0]).abs() < 1e-3);
            assert!((pose.pitch - yaw_pitch[1]).abs() < 1e-3);
        }
    }

    #[test]
    fn cli_overrides_settings_toml_over_defaults() {
        let disk = UserSettings {
            display_mode: DisplayMode::Borderless,
            window_width: 1600,
            window_height: 900,
            render_scale: RenderScale::Scale85,
            anti_aliasing: AntiAliasing::Msaa4x,
            vsync: false,
            max_fps: MaxFps::from_option(Some(90)),
            sensitivity_scale: 1.5,
            lod_max: 2,
            lod_quality: LodQuality::Low,
            time_mode: TimeMode::Day,
        };

        // 无 CLI 覆盖时沿用 settings.toml；Borderless 默认直接 visible=true。
        let no_cli = parse_args_from([] as [&str; 0]).unwrap().unwrap();
        let from_disk = resolve_interactive_startup(&no_cli, &disk);
        assert_eq!(from_disk.effective, disk);
        assert_eq!(from_disk.present_mode, PresentMode::AutoNoVsync);
        assert_eq!(from_disk.view_lod_max, 2);
        assert!(from_disk.window_visible);
        assert_eq!(
            from_disk.window_mode,
            WindowMode::BorderlessFullscreen(MonitorSelection::Primary)
        );

        // 传入 CLI 参数时严格覆盖 settings.toml；Windowed 启动先 visible=false 防闪窗。
        let with_cli = parse_args_from([
            "--resolution",
            "2560X1334",
            "--render-scale",
            "75%",
            "--aa",
            "off",
            "--vsync",
            "on",
            "--max-fps",
            "120",
            "--lod-max",
            "0",
            "--lod-quality",
            "high",
        ])
        .unwrap()
        .unwrap();
        let overridden = resolve_interactive_startup(&with_cli, &disk);
        assert_eq!(overridden.effective.display_mode, DisplayMode::Windowed);
        assert_eq!(overridden.effective.render_scale, RenderScale::Scale75);
        assert_eq!(overridden.effective.anti_aliasing, AntiAliasing::Off);
        assert_eq!(
            (
                overridden.effective.window_width,
                overridden.effective.window_height
            ),
            (2560, 1334)
        );
        assert!(overridden.effective.vsync);
        assert_eq!(overridden.effective.max_fps, MaxFps::from_option(Some(120)));
        assert!(overridden.cli_overrides.max_fps);
        assert_eq!(overridden.present_mode, PresentMode::AutoVsync);
        assert_eq!(overridden.view_lod_max, 0);
        assert_eq!(overridden.effective.lod_quality, LodQuality::High);
        assert_eq!(overridden.window_mode, WindowMode::Windowed);
        assert!(!overridden.window_visible);
    }

    #[test]
    fn interactive_winit_mode_uses_reactive_title_defaults() {
        let title = interactive_winit_settings(GameMode::Title);
        assert_eq!(
            title.focused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(100),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: true,
            }
        );
        assert_eq!(
            title.unfocused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(100),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: false,
            }
        );
    }

    #[test]
    fn max_fps_cli_parsing_and_interactive_last_wins_work() {
        use crate::settings::limiter_eq;
        use bevy_framepace::Limiter;

        // 1. 合法 CLI 参数：off / unlimited / 预设 / 自定义整数。
        for (raw, expected) in [
            ("off", None),
            ("OFF", None),
            ("unlimited", None),
            ("60", Some(60)),
            ("90", Some(90)),
            ("120", Some(120)),
            ("165", Some(165)),
            ("144", Some(144)),
        ] {
            let parsed = parse_args_from(["--max-fps", raw]).unwrap().unwrap();
            assert_eq!(parsed.max_fps, Some(MaxFps::from_option(expected)));
        }
        assert!(parse_args_from(["--max-fps"]).is_err());
        for bad in [
            "", "0", "5", "10", "1001", "9999", "-60", "59.94", "60.0", "abc", "60hz",
        ] {
            assert!(
                parse_args_from(["--max-fps", bad]).is_err(),
                "must reject --max-fps '{bad}'"
            );
        }

        // 2. 即使本地磁盘持久化了 max_fps = 90，交互启动会继承 90，且 CLI 覆盖优先级更高。
        let disk_capped = UserSettings {
            max_fps: MaxFps::from_option(Some(90)),
            ..UserSettings::default()
        };
        let interactive_no_cli = parse_args_from([] as [&str; 0]).unwrap().unwrap();
        let resolved_interactive = resolve_interactive_startup(&interactive_no_cli, &disk_capped);
        assert_eq!(
            resolved_interactive.effective.max_fps,
            MaxFps::from_option(Some(90))
        );
        assert!(limiter_eq(
            &max_fps_to_framepace_limiter(resolved_interactive.effective.max_fps),
            &Limiter::from_framerate(90.0)
        ));

        // 3. 交互模式重复参数维持常规 last-wins 覆盖语义，并拒绝已迁往 verdantor-bench 的 --bench-* 参数。
        for bench_flag in [
            "--bench-scene",
            "--bench-suite",
            "--bench-stages",
            "--bench-edit",
            "--bench-persist",
            "--bench-out",
            "--speed",
        ] {
            assert!(
                parse_args_from([bench_flag]).is_err(),
                "client must reject removed benchmark flag {bench_flag}"
            );
        }

        let interactive_vsync_last_wins = parse_args_from(["--vsync", "on", "--vsync", "off"])
            .unwrap()
            .unwrap();
        assert_eq!(interactive_vsync_last_wins.vsync, Some(false));
        assert_eq!(
            resolve_present_mode(interactive_vsync_last_wins.vsync),
            PresentMode::AutoNoVsync
        );
        let interactive_vsync_on_last = parse_args_from(["--vsync", "off", "--vsync", "on"])
            .unwrap()
            .unwrap();
        assert_eq!(interactive_vsync_on_last.vsync, Some(true));
        assert_eq!(
            resolve_present_mode(interactive_vsync_on_last.vsync),
            PresentMode::AutoVsync
        );
        let interactive_fps_off_last = parse_args_from(["--max-fps", "60", "--max-fps", "off"])
            .unwrap()
            .unwrap();
        assert_eq!(interactive_fps_off_last.max_fps, Some(MaxFps::UNLIMITED));
        let interactive_fps_cap_last = parse_args_from(["--max-fps", "off", "--max-fps", "120"])
            .unwrap()
            .unwrap();
        assert_eq!(
            interactive_fps_cap_last.max_fps,
            Some(MaxFps::from_option(Some(120)))
        );
    }

    #[test]
    fn non_utf8_path_cli_args_preserve_exact_os_strings_and_reject_non_utf8_text_flags() {
        #[cfg(windows)]
        fn make_non_utf8(tag: u16) -> OsString {
            use std::os::windows::ffi::OsStringExt;
            OsString::from_wide(&[b'x' as u16, 0xD800, tag])
        }
        #[cfg(unix)]
        fn make_non_utf8(tag: u8) -> OsString {
            use std::os::unix::ffi::OsStringExt;
            OsString::from_vec(vec![b'x', 0xFF, tag])
        }

        #[cfg(any(windows, unix))]
        {
            let non_utf8_data = make_non_utf8(1);
            let non_utf8_pack = make_non_utf8(2);
            let parsed = parse_args_from([
                OsString::from("--data-dir"),
                non_utf8_data.clone(),
                OsString::from("--pack"),
                non_utf8_pack.clone(),
            ])
            .expect("non-UTF-8 --data-dir/--pack args must parse without panic")
            .expect("should not exit on help");
            assert_eq!(parsed.data_dir, Some(PathBuf::from(non_utf8_data)));
            assert_eq!(parsed.pack_dir, Some(PathBuf::from(non_utf8_pack)));

            assert!(parse_args_from([OsString::from("--pack"), OsString::from("  ")]).is_err());
            assert!(parse_args_from([OsString::from("--radius"), make_non_utf8(4)]).is_err());
            assert!(parse_args_from([make_non_utf8(5)]).is_err());
        }
    }
}
