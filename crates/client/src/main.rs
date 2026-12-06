mod bench;
mod camera;
mod editing;
mod hud;
mod material;
mod mesh_pack;
mod player;
mod world_sync;

use std::env;
use std::process::ExitCode;

use bevy::light::{CascadeShadowConfigBuilder, GlobalAmbientLight};
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};

use world::MAX_LOD_LEVEL;

use crate::bench::{BenchPlugin, EditBenchPlugin};
use crate::camera::{CameraPlugin, CameraState, ViewConfig};
use crate::editing::EditingPlugin;
use crate::hud::HudPlugin;
use crate::material::TerrainPlugin;
use crate::player::PlayerPlugin;
use crate::world_sync::WorldSyncPlugin;

struct CliOptions {
    radius_chunks: i64,
    lod_max: u8,
    bench_scene: bool,
    bench_edit: bool,
    bench_speed_mps: Option<f32>,
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    let mut radius_chunks = 8_i64;
    let mut lod_max = MAX_LOD_LEVEL;
    let mut bench_scene = false;
    let mut bench_edit = false;
    let mut bench_speed_mps = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--radius <chunks>] [--lod-max <0..=3>] [--bench-scene] [--bench-edit] [--speed <mps>]\n\
                     --radius <chunks>   基础视距半径（L0 Chunk 数，默认 8；L0-L3 有效半径 1024m）\n\
                     --lod-max <0..=3>   最大 LOD 层级（默认 3 = L0-L3 1024m，0 = M1 纯 L0）\n\
                     --bench-scene       运行固定路线真实 GPU 基准并输出结构化报告\n\
                     --bench-edit        运行真机 GPU 编辑端到端延迟与砖墙合批基准\n\
                     --speed <mps>       基准移动阶段飞行速度（m/s，L0-L3 默认 48.0，纯 L0 默认 24.0）"
                );
                return Ok(None);
            }
            "--bench-scene" => {
                bench_scene = true;
            }
            "--bench-edit" => {
                bench_edit = true;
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

    if bench_scene && bench_edit {
        return Err("--bench-scene 与 --bench-edit 不能同时指定".to_owned());
    }

    Ok(Some(CliOptions {
        radius_chunks,
        lod_max,
        bench_scene,
        bench_edit,
        bench_speed_mps,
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

    let is_bench = opts.bench_scene || opts.bench_edit;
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
    .insert_resource(CameraState::new(!is_bench))
    .add_plugins((
        TerrainPlugin,
        WorldSyncPlugin {
            burst_load_budget: is_bench,
            lod_max: opts.lod_max,
        },
        CameraPlugin,
        PlayerPlugin,
        EditingPlugin,
        HudPlugin,
    ))
    .add_systems(Startup, setup_lighting);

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
    }

    match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(_) => ExitCode::FAILURE,
    }
}
