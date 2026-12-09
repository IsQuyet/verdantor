mod bench;
mod camera;
mod editing;
mod hud;
mod inventory_ui;
mod material;
mod menu;
mod mesh_pack;
mod pbr_atlas;
mod persist;
mod player;
mod title;
mod world_sync;

use std::env;
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use bevy::light::{CascadeShadowConfigBuilder, GlobalAmbientLight};
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};
use bevy::winit::WinitSettings;
use world::{ContentRegistry, MAX_LOD_LEVEL, PlayMode, PlayerProfile, load_player_profile};

use crate::bench::{BenchPlugin, EditBenchPlugin};
use crate::camera::{CameraPlugin, CameraState, ViewConfig};
use crate::editing::{EditState, EditingPlugin};
use crate::hud::HudPlugin;
use crate::inventory_ui::{InventoryUiPlugin, PlayerInventory};
use crate::material::TerrainPlugin;
use crate::menu::{GameMode, MenuBgMode, MenuPlugin, PauseMenuState, interactive_winit_settings};
use crate::pbr_atlas::DEFAULT_MAX_TEXTURE_SIZE;
use crate::persist::{
    PersistBenchPlugin, PersistExitPlugin, TempWorldDir, open_world_storage, verify_persist_stage_b,
};
use crate::player::PlayerPlugin;
use crate::player::PlayerState;
use crate::title::{BaseContentRegistry, SavesRoot, TitlePlugin};
use crate::world_sync::WorldSyncPlugin;

struct CliOptions {
    radius_chunks: i64,
    lod_max: u8,
    bench_scene: bool,
    bench_edit: bool,
    bench_persist: bool,
    bench_speed_mps: Option<f32>,
    world_dir: Option<PathBuf>,
    saves_dir: Option<PathBuf>,
    pack_dir: Option<PathBuf>,
    texture_size: Option<u32>,
    no_hud: bool,
    vsync: Option<bool>,
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    parse_args_from(env::args().skip(1))
}

fn parse_args_from<I, S>(args: I) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut radius_chunks = 8_i64;
    let mut lod_max = MAX_LOD_LEVEL;
    let mut bench_scene = false;
    let mut bench_edit = false;
    let mut bench_persist = false;
    let mut bench_speed_mps = None;
    let mut world_dir = None;
    let mut saves_dir = None;
    let mut pack_dir = None;
    let mut texture_size = None;
    let mut no_hud = false;
    let mut vsync = None;

    let mut args = args.into_iter();
    while let Some(raw) = args.next() {
        let arg = raw.as_ref();
        match arg {
            "--help" | "-h" => {
                println!(
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--world <dir>] [--saves-dir <dir>] [--pack <dir>] [--texture-size <px>] [--radius <chunks>] [--lod-max <0..=3>] [--vsync <on|off>] [--no-hud] [--bench-scene | --bench-edit | --bench-persist] [--speed <mps>]\n\
                     --world <dir>        直进持久化世界目录（存在 world.meta 则恢复种子与姿态，否则新建；未传则进入标题界面）\n\
                     --saves-dir <dir>    覆盖多世界存档根目录（默认 ./saves）\n\
                     --pack <dir>         覆盖官方内容包目录（默认查找 ./packs/core，不存在则回退内嵌核心包）\n\
                     --texture-size <px>  覆盖 PBR Texture2DArray 贴图边长（像素，默认自适应贴图尺寸，上限 1024）\n\
                     --radius <chunks>    基础视距半径（L0 Chunk 数，默认 8；L0-L3 有效半径 1024m）\n\
                     --lod-max <0..=3>    最大 LOD 层级（默认 3 = L0-L3 1024m，0 = M1 纯 L0）\n\
                     --vsync <on|off>     垂直同步开关（交互默认 on，--bench-* 默认 off）\n\
                     --no-hud             启动时默认隐藏调试 HUD（仍可按 F3 切换显隐）\n\
                     --bench-scene        运行固定路线真实 GPU 基准并输出结构化报告\n\
                     --bench-edit         运行真机 GPU 编辑端到端延迟与砖墙合批基准\n\
                     --bench-persist      运行 M4 持久化端到端闭环（GPU 编辑落盘 -> 重启恢复 -> 384m 卸载重载）\n\
                     --speed <mps>        基准移动阶段飞行速度（m/s，L0-L3 默认 48.0，纯 L0 默认 24.0）"
                );
                return Ok(None);
            }
            "--world" => {
                let Some(val) = args.next() else {
                    return Err("--world 缺少目录路径参数".to_owned());
                };
                world_dir = Some(PathBuf::from(val.as_ref()));
            }
            "--saves-dir" => {
                let Some(val) = args.next() else {
                    return Err("--saves-dir 缺少目录路径参数".to_owned());
                };
                saves_dir = Some(PathBuf::from(val.as_ref()));
            }
            "--pack" => {
                let Some(val) = args.next() else {
                    return Err("--pack 缺少内容包目录路径参数".to_owned());
                };
                pack_dir = Some(PathBuf::from(val.as_ref()));
            }
            "--texture-size" => {
                let Some(val) = args.next() else {
                    return Err("--texture-size 缺少像素尺寸参数".to_owned());
                };
                let parsed: u32 = val
                    .as_ref()
                    .parse()
                    .map_err(|e| format!("--texture-size 参数 '{}' 无效: {e}", val.as_ref()))?;
                if parsed == 0 || parsed > 4096 {
                    return Err("--texture-size 必须在 1..=4096 之间".to_owned());
                }
                texture_size = Some(parsed);
            }
            "--no-hud" => {
                no_hud = true;
            }
            "--vsync" => {
                let Some(val) = args.next() else {
                    return Err("--vsync 缺少开关参数（应为 on 或 off）".to_owned());
                };
                vsync = Some(match val.as_ref() {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(format!("--vsync 参数 '{other}' 无效（应为 on 或 off）"));
                    }
                });
            }
            "--bench-scene" => {
                bench_scene = true;
            }
            "--bench-edit" => {
                bench_edit = true;
            }
            "--bench-persist" => {
                bench_persist = true;
            }
            "--radius" => {
                let Some(val) = args.next() else {
                    return Err("--radius 缺少数值参数".to_owned());
                };
                let parsed: i64 = val
                    .as_ref()
                    .parse()
                    .map_err(|e| format!("--radius 参数 '{}' 无效: {e}", val.as_ref()))?;
                if parsed < 1 {
                    return Err("--radius 必须 >= 1".to_owned());
                }
                radius_chunks = parsed;
            }
            "--lod-max" => {
                let Some(val) = args.next() else {
                    return Err("--lod-max 缺少数值参数".to_owned());
                };
                let parsed: u8 = val
                    .as_ref()
                    .parse()
                    .map_err(|e| format!("--lod-max 参数 '{}' 无效: {e}", val.as_ref()))?;
                if parsed > MAX_LOD_LEVEL {
                    return Err(format!("--lod-max 必须在 0..={MAX_LOD_LEVEL} 之间"));
                }
                lod_max = parsed;
            }
            "--speed" => {
                let Some(val) = args.next() else {
                    return Err("--speed 缺少数值参数".to_owned());
                };
                let parsed: f32 = val
                    .as_ref()
                    .parse()
                    .map_err(|e| format!("--speed 参数 '{}' 无效: {e}", val.as_ref()))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err("--speed 必须为正数".to_owned());
                }
                bench_speed_mps = Some(parsed);
            }
            other => {
                return Err(format!("未知参数 '{other}'，使用 --help 查看说明"));
            }
        }
    }

    let bench_count = u8::from(bench_scene) + u8::from(bench_edit) + u8::from(bench_persist);
    if bench_count > 1 {
        return Err("--bench-scene、--bench-edit 与 --bench-persist 不能同时指定".to_owned());
    }

    Ok(Some(CliOptions {
        radius_chunks,
        lod_max,
        bench_scene,
        bench_edit,
        bench_persist,
        bench_speed_mps,
        world_dir,
        saves_dir,
        pack_dir,
        texture_size,
        no_hud,
        vsync,
    }))
}

fn load_base_content(pack_dir: Option<&Path>) -> Result<ContentRegistry, String> {
    match pack_dir {
        Some(dir) => ContentRegistry::load_from_dir(dir),
        None if Path::new("packs/core").is_dir() => ContentRegistry::load_from_dir("packs/core"),
        None => Ok(ContentRegistry::builtin_core().clone()),
    }
}

#[inline]
const fn resolve_present_mode(vsync: Option<bool>, is_bench: bool) -> PresentMode {
    let enabled = match vsync {
        Some(explicit) => explicit,
        None => !is_bench,
    };
    if enabled {
        PresentMode::AutoVsync
    } else {
        PresentMode::AutoNoVsync
    }
}

#[inline]
const fn desired_frame_latency_for_mode(_is_bench: bool) -> Option<NonZero<u32>> {
    // 交互与基准统一保持默认三缓冲流水并行，禁止设置 Some(1) 破坏 PipelinedRenderingPlugin 吞吐。
    None
}

fn winit_settings_for_start(is_bench: bool, initial_mode: GameMode) -> WinitSettings {
    if is_bench {
        WinitSettings::continuous()
    } else {
        interactive_winit_settings(initial_mode, MenuBgMode::Live30Fps)
    }
}

fn setup_lighting(mut commands: Commands, view_config: Res<ViewConfig>) {
    let shadow_dist = if view_config.lod_max == 0 {
        (view_config.effective_radius_meters() * 0.85).clamp(96.0, 224.0)
    } else {
        (view_config.effective_radius_meters() * 0.22).clamp(180.0, 240.0)
    };
    commands.spawn((
        DirectionalLight {
            illuminance: 16_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.78, -0.52, 0.0)),
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 14.0,
            maximum_distance: shadow_dist,
            ..default()
        }
        .build(),
    ));
}

fn main() -> ExitCode {
    let opts = match parse_args() {
        Ok(Some(opts)) => opts,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let base_registry = match load_base_content(opts.pack_dir.as_deref()) {
        Ok(reg) => reg,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };

    let persist_temp_guard = if opts.bench_persist {
        match TempWorldDir::prepare(opts.world_dir.as_deref()) {
            Ok(guard) => Some(guard),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let effective_world_dir = persist_temp_guard
        .as_ref()
        .map(|g| g.path().to_path_buf())
        .or_else(|| opts.world_dir.clone());

    let (storage, initial_meta, content) = match effective_world_dir.as_deref() {
        Some(dir) => match open_world_storage(dir, &base_registry) {
            Ok((storage, meta, bound)) => (Some(storage), Some(meta), Arc::new(bound)),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        },
        None => (None, None, Arc::new(base_registry.clone())),
    };

    let initial_profile = match effective_world_dir.as_deref() {
        Some(dir) => match load_player_profile(dir, &content) {
            Ok(profile) => profile,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        },
        None => PlayerProfile::default(),
    };

    let is_bench = opts.bench_scene || opts.bench_edit || opts.bench_persist;
    let load_initial_world = is_bench || effective_world_dir.is_some();
    let initial_mode = if !is_bench && opts.world_dir.is_none() {
        GameMode::Title
    } else {
        GameMode::Paused
    };
    let present_mode = resolve_present_mode(opts.vsync, is_bench);
    let resolution = if is_bench {
        WindowResolution::new(1280, 720).with_scale_factor_override(1.0)
    } else {
        WindowResolution::new(1280, 720)
    };

    let view_config = ViewConfig {
        radius_chunks: opts.radius_chunks,
        lod_max: opts.lod_max,
    };

    let camera_state = match initial_meta {
        Some(ref meta) => CameraState::from_pose(
            !is_bench,
            meta.player_pos,
            meta.player_yaw_pitch[0],
            meta.player_yaw_pitch[1],
        ),
        None => CameraState::new(!is_bench),
    };
    let player_state = match initial_meta {
        Some(ref meta) => {
            let walk_mode = meta.walk_mode || initial_profile.play_mode == PlayMode::Survival;
            PlayerState::from_meta(meta.player_pos, walk_mode)
        }
        None => PlayerState::default(),
    };

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: view_config.window_title(),
            resolution,
            present_mode,
            desired_maximum_frame_latency: desired_frame_latency_for_mode(is_bench),
            ..default()
        }),
        ..default()
    }))
    .insert_resource(winit_settings_for_start(is_bench, initial_mode))
    .insert_resource(ClearColor(Color::srgb(0.54, 0.73, 0.90)))
    .insert_resource(GlobalAmbientLight {
        brightness: 260.0,
        ..default()
    })
    .insert_resource(BaseContentRegistry(Arc::new(base_registry.clone())))
    .insert_resource(SavesRoot(
        opts.saves_dir.unwrap_or_else(|| PathBuf::from("saves")),
    ))
    .insert_resource(view_config)
    .insert_resource(camera_state)
    .insert_resource(player_state)
    .insert_resource(PlayerInventory::from_profile(initial_profile))
    .insert_resource(EditState::from_registry(Arc::clone(&content)))
    .add_plugins((
        TerrainPlugin {
            content: Arc::clone(&content),
            max_texture_size: DEFAULT_MAX_TEXTURE_SIZE,
            force_texture_size: opts.texture_size,
        },
        WorldSyncPlugin {
            burst_load_budget: is_bench,
            lod_max: opts.lod_max,
            load_initial_world,
            storage: storage.clone(),
            content: Arc::clone(&content),
        },
        CameraPlugin,
        PlayerPlugin,
        EditingPlugin,
        HudPlugin {
            enabled: !opts.no_hud,
        },
    ))
    .add_systems(Startup, setup_lighting);

    if !is_bench {
        app.insert_resource(PauseMenuState::for_mode(initial_mode))
            .add_plugins((MenuPlugin, TitlePlugin, InventoryUiPlugin));
    }

    if !is_bench || storage.is_some() {
        app.add_plugins(PersistExitPlugin);
    }

    let persist_out = Arc::new(Mutex::new(None));
    if opts.bench_scene {
        let speed_mps = opts
            .bench_speed_mps
            .unwrap_or(if opts.lod_max > 0 { 48.0 } else { 24.0 });
        app.add_plugins(BenchPlugin {
            pipelined_rendering: true,
            speed_mps,
        });
    } else if opts.bench_edit {
        app.add_plugins(EditBenchPlugin {
            pipelined_rendering: true,
            content: Arc::clone(&content),
        });
    } else if opts.bench_persist {
        app.add_plugins(PersistBenchPlugin {
            pipelined_rendering: true,
            content: Arc::clone(&content),
            out: Arc::clone(&persist_out),
        });
    }

    let exit_code = match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(_) => ExitCode::FAILURE,
    };

    drop(app);
    drop(storage);

    if opts.bench_persist {
        if exit_code != ExitCode::SUCCESS {
            return exit_code;
        }
        let expectation = persist_out
            .lock()
            .expect("expectation lock")
            .take()
            .expect("持久化阶段 A 必须输出验证基线");
        let dir = persist_temp_guard
            .as_ref()
            .expect("持久化基准目录必须存在")
            .path();
        if let Err(err) = verify_persist_stage_b(dir, opts.lod_max, &base_registry, &expectation) {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    }

    exit_code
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
            resolve_present_mode(interactive_default.vsync, false),
            PresentMode::AutoVsync
        );

        let interactive_off = parse_args_from(["--vsync", "off"]).unwrap().unwrap();
        assert_eq!(interactive_off.vsync, Some(false));
        assert_eq!(
            resolve_present_mode(interactive_off.vsync, false),
            PresentMode::AutoNoVsync
        );

        let bench_default = parse_args_from(["--bench-scene"]).unwrap().unwrap();
        assert_eq!(
            resolve_present_mode(bench_default.vsync, true),
            PresentMode::AutoNoVsync
        );

        let bench_on = parse_args_from(["--bench-persist", "--vsync", "on"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_present_mode(bench_on.vsync, true),
            PresentMode::AutoVsync
        );

        assert!(parse_args_from(["--vsync"]).is_err());
        assert!(parse_args_from(["--vsync", "adaptive"]).is_err());

        let with_pack = parse_args_from([
            "--pack",
            "custom_pack",
            "--saves-dir",
            "custom_saves",
            "--texture-size",
            "512",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(with_pack.pack_dir, Some(PathBuf::from("custom_pack")));
        assert_eq!(with_pack.saves_dir, Some(PathBuf::from("custom_saves")));
        assert_eq!(with_pack.texture_size, Some(512));
        assert!(parse_args_from(["--pack"]).is_err());
        assert!(parse_args_from(["--saves-dir"]).is_err());
        assert!(parse_args_from(["--texture-size"]).is_err());
        assert!(parse_args_from(["--texture-size", "0"]).is_err());
    }

    #[test]
    fn interactive_and_bench_share_default_frame_latency_and_clean_winit_modes() {
        assert_eq!(desired_frame_latency_for_mode(false), None);
        assert_eq!(desired_frame_latency_for_mode(true), None);

        let interactive = winit_settings_for_start(false, GameMode::Paused);
        assert_eq!(
            interactive.focused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(33),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: false,
            }
        );
        assert_eq!(
            interactive.unfocused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(33),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: false,
            }
        );

        let title = winit_settings_for_start(false, GameMode::Title);
        assert_eq!(
            title.focused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(100),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: true,
            }
        );

        let bench = winit_settings_for_start(true, GameMode::Paused);
        assert_eq!(bench.focused_mode, UpdateMode::Continuous);
        assert_eq!(bench.unfocused_mode, UpdateMode::Continuous);
    }
}
