mod bench;
mod camera;
mod editing;
mod hud;
mod material;
mod mesh_pack;
mod persist;
mod player;
mod world_sync;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use bevy::light::{CascadeShadowConfigBuilder, GlobalAmbientLight};
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};
use world::MAX_LOD_LEVEL;

use crate::bench::{BenchPlugin, EditBenchPlugin};
use crate::camera::{CameraPlugin, CameraState, ViewConfig};
use crate::editing::EditingPlugin;
use crate::hud::HudPlugin;
use crate::material::TerrainPlugin;
use crate::persist::{
    PersistBenchPlugin, PersistExitPlugin, TempWorldDir, open_world_storage, verify_persist_stage_b,
};
use crate::player::PlayerPlugin;
use crate::player::PlayerState;
use crate::world_sync::WorldSyncPlugin;

struct CliOptions {
    radius_chunks: i64,
    lod_max: u8,
    bench_scene: bool,
    bench_edit: bool,
    bench_persist: bool,
    bench_speed_mps: Option<f32>,
    world_dir: Option<PathBuf>,
    no_hud: bool,
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    let mut radius_chunks = 8_i64;
    let mut lod_max = MAX_LOD_LEVEL;
    let mut bench_scene = false;
    let mut bench_edit = false;
    let mut bench_persist = false;
    let mut bench_speed_mps = None;
    let mut world_dir = None;
    let mut no_hud = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--world <dir>] [--radius <chunks>] [--lod-max <0..=3>] [--no-hud] [--bench-scene | --bench-edit | --bench-persist] [--speed <mps>]\n\
                     --world <dir>       持久化世界目录（存在 world.meta 则恢复种子与姿态，否则新建；未传则纯内存零 I/O）\n\
                     --radius <chunks>   基础视距半径（L0 Chunk 数，默认 8；L0-L3 有效半径 1024m）\n\
                     --lod-max <0..=3>   最大 LOD 层级（默认 3 = L0-L3 1024m，0 = M1 纯 L0）\n\
                     --no-hud            启动时默认隐藏调试 HUD（仍可按 F3 切换显隐）\n\
                     --bench-scene       运行固定路线真实 GPU 基准并输出结构化报告\n\
                     --bench-edit        运行真机 GPU 编辑端到端延迟与砖墙合批基准\n\
                     --bench-persist     运行 M4 持久化端到端闭环（GPU 编辑落盘 -> 重启恢复 -> 384m 卸载重载）\n\
                     --speed <mps>       基准移动阶段飞行速度（m/s，L0-L3 默认 48.0，纯 L0 默认 24.0）"
                );
                return Ok(None);
            }
            "--world" => {
                let Some(val) = args.next() else {
                    return Err("--world 缺少目录路径参数".to_owned());
                };
                world_dir = Some(PathBuf::from(val));
            }
            "--no-hud" => {
                no_hud = true;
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
                    .parse()
                    .map_err(|e| format!("--radius 参数 '{val}' 无效: {e}"))?;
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
                    .parse()
                    .map_err(|e| format!("--lod-max 参数 '{val}' 无效: {e}"))?;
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
                    .parse()
                    .map_err(|e| format!("--speed 参数 '{val}' 无效: {e}"))?;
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
        no_hud,
    }))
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

    let (storage, initial_meta) = match effective_world_dir.as_deref() {
        Some(dir) => match open_world_storage(dir) {
            Ok((storage, meta)) => (Some(storage), Some(meta)),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        },
        None => (None, None),
    };

    let is_bench = opts.bench_scene || opts.bench_edit || opts.bench_persist;
    let (present_mode, resolution) = if is_bench {
        (
            PresentMode::AutoNoVsync,
            WindowResolution::new(1280, 720).with_scale_factor_override(1.0),
        )
    } else {
        (PresentMode::AutoVsync, WindowResolution::new(1280, 720))
    };

    let view_config = ViewConfig {
        radius_chunks: opts.radius_chunks,
        lod_max: opts.lod_max,
    };
    let lod_tag = if opts.lod_max == 0 {
        "L0".to_owned()
    } else {
        format!("L0-L{}", opts.lod_max)
    };

    let camera_state = match initial_meta {
        Some(meta) => CameraState::from_pose(
            !is_bench,
            meta.player_pos,
            meta.player_yaw_pitch[0],
            meta.player_yaw_pitch[1],
        ),
        None => CameraState::new(!is_bench),
    };
    let player_state = match initial_meta {
        Some(meta) => PlayerState::from_meta(meta.player_pos, meta.walk_mode),
        None => PlayerState::default(),
    };

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: format!(
                "Verdantor ({:.0}m, {lod_tag})",
                view_config.effective_radius_meters()
            ),
            resolution,
            present_mode,
            ..default()
        }),
        ..default()
    }))
    .insert_resource(ClearColor(Color::srgb(0.54, 0.73, 0.90)))
    .insert_resource(GlobalAmbientLight {
        brightness: 260.0,
        ..default()
    })
    .insert_resource(view_config)
    .insert_resource(camera_state)
    .insert_resource(player_state)
    .add_plugins((
        TerrainPlugin,
        WorldSyncPlugin {
            burst_load_budget: is_bench,
            lod_max: opts.lod_max,
            storage: storage.clone(),
        },
        CameraPlugin,
        PlayerPlugin,
        EditingPlugin,
        HudPlugin {
            enabled: !opts.no_hud,
        },
    ))
    .add_systems(Startup, setup_lighting);

    if storage.is_some() {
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
        });
    } else if opts.bench_persist {
        app.add_plugins(PersistBenchPlugin {
            pipelined_rendering: true,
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
        if let Err(err) = verify_persist_stage_b(dir, opts.lod_max, &expectation) {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    }

    exit_code
}
