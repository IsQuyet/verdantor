mod bench;
mod camera;
mod hud;
mod material;
mod mesh_pack;
mod world_sync;

use std::env;
use std::process::ExitCode;

use bevy::light::{CascadeShadowConfigBuilder, GlobalAmbientLight};
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};

use crate::bench::BenchPlugin;
use crate::camera::{CameraPlugin, CameraState, ViewConfig};
use crate::hud::HudPlugin;
use crate::material::TerrainPlugin;
use crate::world_sync::WorldSyncPlugin;

struct CliOptions {
    radius_chunks: i64,
    bench_scene: bool,
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    let mut radius_chunks = 8_i64;
    let mut bench_scene = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--radius <chunks>] [--bench-scene]\n\
                     --radius <chunks>   视距半径（Chunk 数，默认 8 = 128m，支持 16 = 256m）\n\
                     --bench-scene       运行固定路线真实 GPU 基准并输出结构化报告"
                );
                return Ok(None);
            }
            "--bench-scene" => {
                bench_scene = true;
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
            other => {
                return Err(format!("未知参数 '{other}'，使用 --help 查看说明"));
            }
        }
    }

    Ok(Some(CliOptions {
        radius_chunks,
        bench_scene,
    }))
}

fn setup_lighting(mut commands: Commands, view_config: Res<ViewConfig>) {
    let shadow_dist = (view_config.radius_meters() * 0.85).clamp(96.0, 224.0);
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

    let (present_mode, resolution) = if opts.bench_scene {
        (
            PresentMode::AutoNoVsync,
            WindowResolution::new(1280, 720).with_scale_factor_override(1.0),
        )
    } else {
        (PresentMode::AutoVsync, WindowResolution::new(1280, 720))
    };

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: format!(
                "Verdantor ({}m)",
                opts.radius_chunks * voxel::CHUNK_EDGE as i64 / 2
            ),
            resolution,
            present_mode,
            ..default()
        }),
        ..default()
    }))
    .insert_resource(ClearColor(Color::srgb(0.52, 0.72, 0.90)))
    .insert_resource(GlobalAmbientLight {
        brightness: 260.0,
        ..default()
    })
    .insert_resource(ViewConfig {
        radius_chunks: opts.radius_chunks,
    })
    .insert_resource(CameraState::new(!opts.bench_scene))
    .add_plugins((
        TerrainPlugin,
        WorldSyncPlugin {
            burst_load_budget: opts.bench_scene,
        },
        CameraPlugin,
        HudPlugin,
    ))
    .add_systems(Startup, setup_lighting);

    if opts.bench_scene {
        app.add_plugins(BenchPlugin {
            pipelined_rendering: true,
        });
    }

    match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(_) => ExitCode::FAILURE,
    }
}
