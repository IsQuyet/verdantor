mod bench;
mod camera;
mod data_paths;
mod day_night;
mod diagnostics;
mod dock_ui;
mod editing;
mod hud;
mod inventory_ui;
mod light_volume;
mod material;
mod menu;
mod mesh_pack;
mod pbr_atlas;
mod persist;
mod player;
mod radial_ui;
mod settings;
mod title;
mod world_sync;

use std::env;
use std::ffi::{OsStr, OsString};
use std::num::NonZero;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use bevy::app::{TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy};
use bevy::light::GlobalAmbientLight;
use bevy::prelude::*;
use bevy::window::{MonitorSelection, PresentMode, WindowMode, WindowPosition, WindowResolution};
use bevy::winit::WinitSettings;
use bevy_framepace::{FramepacePlugin, FramepaceSettings, Limiter};
use world::{LodQuality, MAX_LOD_LEVEL, ThreadBudget, active_thread_budget, parse_seed_input};

use crate::bench::{
    BenchConfig, BenchOutcome, BenchPlugin, BenchStage, BenchSuite, RunnerIdentity,
    STEADY_DEFAULT_SECS, WARMUP_DEFAULT_SECS, default_timeout_for_stages_with_durations,
    parse_bench_stages_cli,
};
use crate::camera::{
    CameraPlugin, CameraState, DEFAULT_LOOK_SENSITIVITY, RenderScalePresenter, ViewConfig,
};
use crate::data_paths::{LocalDataPaths, is_blank_os, load_base_content};
use crate::day_night::{DayNightPlugin, TimeOfDay, sample_lighting};
use crate::diagnostics::{
    DiagnosticsPlugin, ReproPose, default_world_seed, install_panic_diagnostic_hook,
    parse_repro_pose_arg,
};
use crate::dock_ui::DockUiPlugin;
use crate::editing::{EditState, EditingPlugin};
use crate::hud::HudPlugin;
use crate::inventory_ui::{InventoryUiPlugin, PlayerInventory};
use crate::material::TerrainPlugin;
use crate::menu::{GameMode, MenuBgMode, MenuPlugin, PauseMenuState, interactive_winit_settings};
use crate::pbr_atlas::DEFAULT_MAX_TEXTURE_SIZE;
use crate::persist::PersistExitPlugin;
use crate::player::PlayerPlugin;
use crate::player::PlayerState;
use crate::radial_ui::RadialUiPlugin;
use crate::settings::{
    AntiAliasing, CliOverrideFlags, DisplayMode, MaxFps, RenderScale, SettingsPlugin, TimeMode,
    UserSettings, parse_anti_aliasing_arg, parse_max_fps_arg, parse_render_scale_arg,
    parse_resolution_arg,
};
use crate::title::{BaseContentRegistry, TitlePlugin};
use crate::world_sync::{InitialWorldSeed, SharedRenderTelemetry, WorldSyncPlugin, WorldSyncState};

struct CliOptions {
    radius_chunks: i64,
    lod_max: Option<u8>,
    lod_quality: Option<LodQuality>,
    bench_scene: bool,
    bench_suite: Option<BenchSuite>,
    bench_stages: Option<Vec<BenchStage>>,
    bench_max_throughput: bool,
    bench_out: Option<PathBuf>,
    bench_warmup_secs: Option<f64>,
    bench_steady_secs: Option<f64>,
    bench_timeout_secs: Option<f64>,
    bench_expected_res: Option<(u32, u32)>,
    bench_artifact_id: Option<String>,
    bench_runner_id: Option<String>,
    bench_edit: bool,
    bench_persist: bool,
    bench_speed_mps: Option<f32>,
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
    let mut bench_scene = false;
    let mut bench_suite = None;
    let mut bench_stages = None;
    let mut bench_max_throughput = false;
    let mut bench_out = None;
    let mut bench_warmup_secs = None;
    let mut bench_steady_secs = None;
    let mut bench_timeout_secs = None;
    let mut bench_expected_res = None;
    let mut bench_artifact_id = None;
    let mut bench_runner_id = None;
    let mut bench_edit = false;
    let mut bench_persist = false;
    let mut bench_speed_mps = None;
    let mut data_dir = None;
    let mut pack_dir = None;
    let mut texture_size = None;
    let mut no_hud = false;
    let mut vsync = None;
    let mut saw_vsync_on = false;
    let mut max_fps = None;
    let mut saw_capped_max_fps = false;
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
                     用法: verdantor [--data-dir <dir>] [--pack <dir>] [--texture-size <px>] [--radius <chunks>] [--lod-max <0..=4>] [--lod-quality <low|med|high>] [--vsync <on|off>] [--max-fps <off|60|90|120|165|N>] [--resolution <WxH>] [--render-scale <50|75|85|100>] [--aa <off|smaa|taa|2x|4x>] [--seed <seed>] [--repro-pose <x,y,z,yaw,pitch>] [--no-hud] [--bench-scene [--bench-suite <render|streaming|edit|persist|full> | --bench-stages <s1,s2,...>] [--bench-out <path>] [--bench-warmup-secs <sec>] [--bench-steady-secs <sec>] [--bench-timeout-secs <sec>] [--bench-expected-res <WxH>] [--bench-max-throughput] | --bench-edit | --bench-persist] [--speed <mps>]\n\
                     --data-dir <dir>          覆盖本地游戏数据根目录（优先于 VERDANTOR_DATA_DIR；默认使用系统标准应用数据目录）\n\
                     --pack <dir>              覆盖官方内容包目录（默认按 CARGO_MANIFEST_DIR、可执行文件目录及 Linux XDG_DATA_DIRS 探测 packs/core，缺失则告警并回退内嵌核心包）\n\
                     --texture-size <px>       覆盖 PBR Texture2DArray 贴图边长（像素，默认自适应贴图尺寸，上限 1024）\n\
                     --radius <chunks>         基础视距半径（根网格半径，默认 8；L0-L4 有效半径 2048m）\n\
                     --lod-max <0..=4>         最大 LOD 层级（默认 4 = L0-L4 2048m，0 = M1 纯 L0）\n\
                     --lod-quality <tier>      LOD 像素细分质量档位（low | med | high，默认 med）\n\
                     --vsync <on|off>          垂直同步开关（交互默认 on；基准模式强制 off，禁止传入 --vsync on）\n\
                     --max-fps <limit>         独立最大帧率上限（off/unlimited 或 15..=1000，交互默认 off；基准模式强制不限帧，禁止传入限帧上限）\n\
                     --resolution <WxH>        指定窗口物理分辨率并切为 Windowed（例如 1920x1080、1280x720；省略时默认无边框全屏）\n\
                     --render-scale <pct>      覆盖 3D 渲染缩放比例（50 | 75 | 85 | 100，支持 % 后缀；交互与基准均生效）\n\
                     --aa <mode>               覆盖 3D 抗锯齿模式（off | smaa | taa | 2x | 4x，默认 smaa；交互与基准均生效）\n\
                     --seed <seed>             指定可复现内存世界种子（支持 0x 十六进制、十进制或文本）\n\
                     --repro-pose <...>        直接空投至诊断快照坐标与视角（x,y,z,yaw,pitch；不修改本地存档）\n\
                     --no-hud                  启动时默认隐藏调试 HUD（仍可按 F3 切换显隐）\n\
                     --bench-scene             运行单进程多阶段真实 GPU 诚实基准（默认执行 render 套件：warmup,steady）并输出统一结构化报告\n\
                     --bench-suite <suite>     命名基准套件（render | streaming | edit | persist | full；可独立启用基准模式）\n\
                     --bench-stages <list>     显式有序阶段列表（逗号分隔，可选 warmup,steady,straight,turnaround,root_jitter,explore,edit,persist）\n\
                     --bench-out <path>        指定结构化 TOML 结果文件路径（默认写入 .local/benchmarks/，同目录自动生成 .frames.csv 原始样本）\n\
                     --bench-warmup-secs <s>   覆盖 warmup 预热阶段墙钟时长（秒，默认 3.0s，与后续测量阶段物理隔离）\n\
                     --bench-steady-secs <s>   覆盖 steady 稳态测量墙钟时长（秒，默认 10.0s）\n\
                     --bench-timeout-secs <s>  覆盖单进程受控超时上限（秒，默认按阶段列表自动汇总预算）\n\
                     --bench-expected-res <WxH> 校验实际物理分辨率（Borderless 模式下也可强制核对期望分辨率）\n\
                     --bench-max-throughput    仅可搭配场景/套件基准：开启极限满吞吐配额（非默认，结果独立标明）\n\
                     --bench-edit              等价于 --bench-suite edit（单进程执行 warmup -> edit 并输出统一 TOML 报告）\n\
                     --bench-persist           等价于 --bench-suite persist（单进程执行 warmup -> persist 并输出统一 TOML 报告）\n\
                     --speed <mps>             覆盖基准移动阶段飞行速度（m/s，straight/turnaround/explore 默认 48.0，纯 L0 straight 默认 24.0，root_jitter 默认 1.0）"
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
                if enabled {
                    saw_vsync_on = true;
                }
                vsync = Some(enabled);
            }
            "--max-fps" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--max-fps",
                    "--max-fps 缺少帧率上限参数（应为 off/unlimited 或 15..=1000）",
                )?;
                let parsed = parse_max_fps_arg(&val)?;
                if parsed.is_capped() {
                    saw_capped_max_fps = true;
                }
                max_fps = Some(parsed);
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
            "--bench-scene" => {
                bench_scene = true;
            }
            "--bench-suite" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--bench-suite",
                    "--bench-suite 缺少参数（可选: render, streaming, edit, persist, full）",
                )?;
                bench_suite = Some(BenchSuite::parse_cli(&val)?);
            }
            "--bench-stages" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--bench-stages",
                    "--bench-stages 缺少逗号分隔的阶段列表参数",
                )?;
                bench_stages = Some(parse_bench_stages_cli(&val)?);
            }
            "--bench-out" => {
                bench_out = Some(PathBuf::from(next_utf8_arg(
                    &mut args,
                    "--bench-out",
                    "--bench-out 缺少文件路径参数",
                )?));
            }
            "--bench-warmup-secs" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--bench-warmup-secs",
                    "--bench-warmup-secs 缺少数值参数",
                )?;
                let parsed: f64 = val
                    .parse()
                    .map_err(|e| format!("--bench-warmup-secs 参数 '{val}' 无效: {e}"))?;
                if !parsed.is_finite() || parsed < WARMUP_DEFAULT_SECS {
                    return Err(format!(
                        "--bench-warmup-secs 必须 >= {WARMUP_DEFAULT_SECS:.1}s（single_strict 仅允许延长预热时长，禁止低于质量下限）"
                    ));
                }
                bench_warmup_secs = Some(parsed);
            }
            "--bench-steady-secs" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--bench-steady-secs",
                    "--bench-steady-secs 缺少数值参数",
                )?;
                let parsed: f64 = val
                    .parse()
                    .map_err(|e| format!("--bench-steady-secs 参数 '{val}' 无效: {e}"))?;
                if !parsed.is_finite() || parsed < STEADY_DEFAULT_SECS {
                    return Err(format!(
                        "--bench-steady-secs 必须 >= {STEADY_DEFAULT_SECS:.1}s（single_strict 仅允许延长稳态时长，禁止低于质量下限）"
                    ));
                }
                bench_steady_secs = Some(parsed);
            }
            "--bench-timeout-secs" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--bench-timeout-secs",
                    "--bench-timeout-secs 缺少数值参数",
                )?;
                let parsed: f64 = val
                    .parse()
                    .map_err(|e| format!("--bench-timeout-secs 参数 '{val}' 无效: {e}"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err("--bench-timeout-secs 必须为正数".to_owned());
                }
                bench_timeout_secs = Some(parsed);
            }
            "--bench-expected-res" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--bench-expected-res",
                    "--bench-expected-res 缺少分辨率参数（应为 <W>x<H>）",
                )?;
                bench_expected_res = Some(parse_resolution_arg(&val)?);
            }
            "--bench-artifact-id" => {
                bench_artifact_id = Some(next_utf8_arg(
                    &mut args,
                    "--bench-artifact-id",
                    "--bench-artifact-id 缺少标识参数",
                )?);
            }
            "--bench-runner-id" => {
                bench_runner_id = Some(next_utf8_arg(
                    &mut args,
                    "--bench-runner-id",
                    "--bench-runner-id 缺少标识参数",
                )?);
            }
            "--bench-max-throughput" => {
                bench_max_throughput = true;
            }
            "--bench-edit" => {
                bench_edit = true;
            }
            "--bench-persist" => {
                bench_persist = true;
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
                lod_quality = Some(match val.as_str() {
                    "low" => LodQuality::Low,
                    "med" | "medium" => LodQuality::Medium,
                    "high" => LodQuality::High,
                    other => {
                        return Err(format!(
                            "--lod-quality 参数 '{other}' 无效（应为 low / med / high）"
                        ));
                    }
                });
            }
            "--speed" => {
                let val = next_utf8_arg(&mut args, "--speed", "--speed 缺少数值参数")?;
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

    if bench_suite.is_some() && bench_stages.is_some() {
        return Err("--bench-suite 与 --bench-stages 不能同时指定".to_owned());
    }
    let scene_or_suite = bench_scene || bench_suite.is_some() || bench_stages.is_some();
    let bench_mode_count =
        u8::from(scene_or_suite) + u8::from(bench_edit) + u8::from(bench_persist);
    if bench_mode_count > 1 {
        return Err(
            "--bench-scene/--bench-suite/--bench-stages、--bench-edit 与 --bench-persist 不能同时指定"
                .to_owned(),
        );
    }
    let is_bench = bench_mode_count > 0;
    if is_bench && saw_vsync_on {
        return Err(
            "--vsync on 不能与基准模式同时使用（基准模式统一要求关闭垂直同步以维持唯一不限帧基线）"
                .to_owned(),
        );
    }
    if is_bench && saw_capped_max_fps {
        return Err(
            "--max-fps 限帧参数不能与基准模式同时使用（基准模式统一要求 off/unlimited 不限帧基线）"
                .to_owned(),
        );
    }
    if bench_max_throughput && !scene_or_suite {
        return Err(
            "--bench-max-throughput 仅可与 --bench-scene / --bench-suite / --bench-stages 搭配使用"
                .to_owned(),
        );
    }
    let has_bench_only_opt = bench_out.is_some()
        || bench_warmup_secs.is_some()
        || bench_steady_secs.is_some()
        || bench_timeout_secs.is_some()
        || bench_expected_res.is_some()
        || bench_artifact_id.is_some()
        || bench_runner_id.is_some();
    if has_bench_only_opt && !is_bench {
        return Err(
            "--bench-out / --bench-warmup-secs / --bench-steady-secs 等基准参数仅可在基准模式下使用"
                .to_owned(),
        );
    }

    Ok(Some(CliOptions {
        radius_chunks,
        lod_max,
        lod_quality,
        bench_scene,
        bench_suite,
        bench_stages,
        bench_max_throughput,
        bench_out,
        bench_warmup_secs,
        bench_steady_secs,
        bench_timeout_secs,
        bench_expected_res,
        bench_artifact_id,
        bench_runner_id,
        bench_edit,
        bench_persist,
        bench_speed_mps,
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

fn resolve_bench_plan(opts: &CliOptions) -> Option<(String, Vec<BenchStage>)> {
    if opts.bench_edit {
        Some((
            BenchSuite::Edit.as_str().to_owned(),
            BenchSuite::Edit.stages().to_vec(),
        ))
    } else if opts.bench_persist {
        Some((
            BenchSuite::Persist.as_str().to_owned(),
            BenchSuite::Persist.stages().to_vec(),
        ))
    } else if let Some(stages) = &opts.bench_stages {
        Some(("custom".to_owned(), stages.clone()))
    } else if let Some(suite) = opts.bench_suite {
        Some((suite.as_str().to_owned(), suite.stages().to_vec()))
    } else if opts.bench_scene {
        Some((
            BenchSuite::Render.as_str().to_owned(),
            BenchSuite::Render.stages().to_vec(),
        ))
    } else {
        None
    }
}

fn parse_cli_seed_arg(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--seed 不能为空".to_owned());
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return u64::from_str_radix(hex, 16)
            .map_err(|e| format!("--seed 十六进制参数 '{raw}' 无效: {e}"));
    }
    Ok(parse_seed_input(trimmed))
}

#[inline]
const fn resolve_bench_burst_budget(opts: &CliOptions) -> bool {
    (opts.bench_scene || opts.bench_suite.is_some() || opts.bench_stages.is_some())
        && opts.bench_max_throughput
}

#[inline]
const fn resolve_bench_max_fps(cli_max_fps: Option<MaxFps>) -> MaxFps {
    match cli_max_fps {
        Some(explicit) => explicit,
        None => MaxFps::UNLIMITED,
    }
}

#[inline]
fn resolve_bench_framepace_limiter(cli_max_fps: Option<MaxFps>) -> Limiter {
    resolve_bench_max_fps(cli_max_fps).to_framepace_limiter()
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

fn winit_settings_for_start(is_bench: bool) -> WinitSettings {
    if is_bench {
        WinitSettings::continuous()
    } else {
        interactive_winit_settings(GameMode::Title, MenuBgMode::Live30Fps)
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

fn resolve_bench_window(resolution: Option<(u32, u32)>) -> (WindowMode, WindowResolution) {
    match resolution {
        Some((w, h)) => (
            WindowMode::Windowed,
            WindowResolution::new(w, h).with_scale_factor_override(1.0),
        ),
        None => (
            WindowMode::BorderlessFullscreen(MonitorSelection::Primary),
            WindowResolution::new(1280, 720),
        ),
    }
}

fn resolve_interactive_startup(
    opts: &CliOptions,
    disk: &UserSettings,
) -> ResolvedInteractiveStartup {
    let view_lod_max = opts.lod_max.unwrap_or(disk.lod_max).min(MAX_LOD_LEVEL);
    let lod_quality = opts.lod_quality.unwrap_or(disk.lod_quality);
    let effective_vsync = opts.vsync.unwrap_or(disk.vsync);
    let present_mode = resolve_present_mode(Some(effective_vsync), false);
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
        menu_bg_mode: disk.menu_bg_mode,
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

/// 客户端二进制主入口：解析命令行参数并启动交互游玩或基准运行循环。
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
    let bench_plan = resolve_bench_plan(&opts);
    let is_bench = bench_plan.is_some();
    let is_repro = !is_bench && (opts.repro_pose.is_some() || opts.seed.is_some());
    let data_paths = match LocalDataPaths::resolve_for_startup(is_bench, opts.data_dir.as_deref()) {
        Ok(paths) => paths,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::FAILURE;
        }
    };
    install_panic_diagnostic_hook(data_paths.as_ref());

    let mut startup_warnings = Vec::new();
    if let Some(msg) = content_warning {
        eprintln!("verdantor: warning: {msg}");
        startup_warnings.push(msg);
    }
    let (
        interactive_settings,
        lod_max,
        lod_quality,
        render_scale,
        anti_aliasing,
        framepace_limiter,
        time_mode,
        present_mode,
        window_mode,
        resolution,
        window_position,
        window_visible,
        winit_settings,
        cam_state,
    ) = if let Some((_, ref stages)) = bench_plan {
        let lod_max = opts.lod_max.unwrap_or(MAX_LOD_LEVEL);
        let lod_quality = opts.lod_quality.unwrap_or(LodQuality::Medium);
        let render_scale = opts.render_scale.unwrap_or_default();
        let anti_aliasing = opts.anti_aliasing.unwrap_or_default();
        let framepace_limiter = resolve_bench_framepace_limiter(opts.max_fps);
        let present_mode = resolve_present_mode(opts.vsync, true);
        let (window_mode, resolution) = resolve_bench_window(opts.resolution);
        let cam_state = if let Some(pose) = opts.repro_pose {
            CameraState::from_pose(false, pose.pos, pose.yaw, pose.pitch)
        } else if let Some(&first_stage) = stages.first() {
            CameraState::from_pose(
                false,
                first_stage.default_start_pos(),
                CameraState::DEFAULT_YAW,
                CameraState::DEFAULT_PITCH,
            )
        } else {
            CameraState::new(false)
        };
        (
            None,
            lod_max,
            lod_quality,
            render_scale,
            anti_aliasing,
            framepace_limiter,
            TimeMode::Day,
            present_mode,
            window_mode,
            resolution,
            WindowPosition::Automatic,
            true,
            winit_settings_for_start(true),
            cam_state,
        )
    } else {
        // --bench-* 分支绝不触碰 settings.toml 与玩家默认 OS 应用数据目录；仅交互模式按 CLI > settings.toml > 默认 优先级加载。
        let interactive_data_paths = data_paths
            .as_ref()
            .expect("交互模式启动前已完成 LocalDataPaths 解析与校验");
        let (disk, warnings) = UserSettings::load_or_default_from_path_with_warnings(
            &interactive_data_paths.settings_path(),
        );
        for msg in &warnings {
            eprintln!("verdantor: warning: {msg}");
        }
        startup_warnings.extend(warnings);
        let resolved = resolve_interactive_startup(&opts, &disk);
        let mut cam_state = if let Some(pose) = opts.repro_pose {
            CameraState::from_pose(true, pose.pos, pose.yaw, pose.pitch)
        } else {
            CameraState::new(true)
        };
        cam_state.look_sensitivity =
            DEFAULT_LOOK_SENSITIVITY * resolved.effective.sensitivity_scale;
        let initial_game_mode = if is_repro {
            GameMode::Paused
        } else {
            GameMode::Title
        };
        let winit_settings =
            interactive_winit_settings(initial_game_mode, resolved.effective.menu_bg_mode);
        let lod_quality = resolved.effective.lod_quality;
        let render_scale = resolved.effective.render_scale;
        let anti_aliasing = resolved.effective.anti_aliasing;
        let framepace_limiter = resolved.effective.max_fps.to_framepace_limiter();
        let time_mode = resolved.effective.time_mode;
        (
            Some((
                resolved.effective,
                resolved.persisted,
                resolved.cli_overrides,
            )),
            resolved.view_lod_max,
            lod_quality,
            render_scale,
            anti_aliasing,
            framepace_limiter,
            time_mode,
            resolved.present_mode,
            resolved.window_mode,
            resolved.window_resolution,
            resolved.window_position,
            resolved.window_visible,
            winit_settings,
            cam_state,
        )
    };

    let view_config = ViewConfig {
        radius_chunks: opts.radius_chunks,
        lod_max,
        lod_quality,
    };

    let mut app = App::new();
    let initial_time = TimeOfDay::new(time_mode);
    let thread_budget = active_thread_budget();
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin {
                task_pool_options: build_task_pool_options(thread_budget),
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: view_config.window_title(),
                    mode: window_mode,
                    position: window_position,
                    resolution,
                    present_mode,
                    visible: window_visible,
                    desired_maximum_frame_latency: desired_frame_latency_for_mode(is_bench),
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
    if let Some(seed) = opts.seed {
        app.insert_resource(InitialWorldSeed(seed));
    } else if is_repro {
        app.insert_resource(InitialWorldSeed(default_world_seed()));
    }
    let cam_initial_yaw = cam_state.yaw;
    let cam_initial_pitch = cam_state.pitch;
    let bench_starts_with_persist = bench_plan
        .as_ref()
        .is_some_and(|(_, stages)| stages.first() == Some(&BenchStage::Persist));

    app.insert_resource(ClearColor(sample_lighting(initial_time.phase).sky_color))
        .insert_resource(GlobalAmbientLight {
            brightness: 0.0,
            ..default()
        })
        .insert_resource(BaseContentRegistry(Arc::new(base_registry.clone())))
        .insert_resource(view_config)
        .insert_resource(cam_state)
        .insert_resource(initial_player)
        .insert_resource(PlayerInventory::default())
        .insert_resource(EditState::from_registry(Arc::clone(&content)))
        .add_plugins((
            TerrainPlugin {
                content: Arc::clone(&content),
                max_texture_size: DEFAULT_MAX_TEXTURE_SIZE,
                force_texture_size: opts.texture_size,
            },
            WorldSyncPlugin {
                burst_load_budget: resolve_bench_burst_budget(&opts),
                lod_max,
                load_initial_world: (is_bench && !bench_starts_with_persist) || is_repro,
                storage: None,
                content: Arc::clone(&content),
            },
            CameraPlugin,
            PlayerPlugin,
            EditingPlugin,
            DiagnosticsPlugin,
            HudPlugin {
                enabled: !opts.no_hud,
            },
            DayNightPlugin,
        ));

    if let Some(paths) = data_paths.clone() {
        app.insert_resource(paths);
    }

    if is_bench {
        app.world()
            .resource::<SharedRenderTelemetry>()
            .0
            .set_bench_inventory_active(true);
    }

    if let Some((effective_settings, persisted_settings, cli_overrides)) = interactive_settings {
        let initial_mode = if is_repro {
            GameMode::Paused
        } else {
            GameMode::Title
        };
        let mut menu_state = PauseMenuState::for_mode(initial_mode);
        menu_state.bg_mode = effective_settings.menu_bg_mode;
        menu_state.sensitivity_scale = effective_settings.sensitivity_scale;
        let interactive_data_paths = data_paths.expect("交互模式必已解析 LocalDataPaths");
        app.insert_resource(menu_state).add_plugins((
            SettingsPlugin {
                initial: effective_settings,
                persisted: Some(persisted_settings),
                cli_overrides,
                data_paths: interactive_data_paths,
            },
            MenuPlugin,
            TitlePlugin,
            DockUiPlugin,
            RadialUiPlugin,
            InventoryUiPlugin,
        ));
    }

    if !is_bench {
        app.add_plugins(PersistExitPlugin);
    }

    let scene_bench_out: Arc<Mutex<Option<BenchOutcome>>> = Arc::new(Mutex::new(None));
    if let Some((suite_label, stages)) = bench_plan {
        let mut runner_identity = RunnerIdentity::from_process_env();
        if let Some(a) = opts.bench_artifact_id.clone() {
            runner_identity.artifact_id = Some(a);
        }
        if let Some(r) = opts.bench_runner_id.clone() {
            runner_identity.runner_id = Some(r);
        }
        let active_seed = app.world().resource::<WorldSyncState>().active_seed();
        let mut cfg = BenchConfig::for_stages(suite_label, stages, lod_max, opts.bench_speed_mps);
        cfg.pipelined_rendering = true;
        cfg.max_throughput = resolve_bench_burst_budget(&opts);
        cfg.view_config = view_config;
        cfg.window_mode_requested = if opts.resolution.is_some() {
            "Windowed".to_owned()
        } else {
            "Borderless".to_owned()
        };
        cfg.resolution_requested = opts.resolution;
        cfg.expected_resolution = opts.bench_expected_res.or(opts.resolution);
        cfg.render_scale = render_scale;
        cfg.anti_aliasing = anti_aliasing;
        cfg.vsync_requested = opts.vsync.unwrap_or(false);
        cfg.max_fps_requested = resolve_bench_max_fps(opts.max_fps);
        cfg.pack_dir_requested = opts.pack_dir.as_ref().map(|p| p.display().to_string());
        cfg.world_seed_requested = active_seed;
        cfg.start_pos_override = opts.repro_pose.map(|p| p.pos);
        cfg.start_yaw = cam_initial_yaw;
        cfg.start_pitch = cam_initial_pitch;
        if let Some(w) = opts.bench_warmup_secs {
            cfg.warmup_secs = w;
        }
        if let Some(s) = opts.bench_steady_secs {
            cfg.steady_secs = s;
        }
        if let Some(t) = opts.bench_timeout_secs {
            cfg.timeout_secs = t;
        } else {
            cfg.timeout_secs = default_timeout_for_stages_with_durations(
                &cfg.stages,
                cfg.warmup_secs,
                cfg.steady_secs,
            );
        }
        cfg.output_path = opts.bench_out.clone();
        cfg.runner_identity = runner_identity;

        app.add_plugins(BenchPlugin {
            config: cfg,
            content: Arc::clone(&content),
            outcome: Arc::clone(&scene_bench_out),
        });
    }

    let exit_code = match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(_) => ExitCode::FAILURE,
    };

    drop(app);

    if is_bench {
        let outcome = scene_bench_out.lock().ok().and_then(|mut g| g.take());
        return resolve_scene_bench_exit_code(exit_code, outcome.as_ref());
    }

    exit_code
}

fn resolve_scene_bench_exit_code(app_exit: ExitCode, outcome: Option<&BenchOutcome>) -> ExitCode {
    match outcome {
        Some(out) if app_exit == ExitCode::SUCCESS && out.exit_success => ExitCode::SUCCESS,
        Some(out) => {
            eprintln!(
                "[Verdantor] Scene benchmark failed (valid={}, termination={}, codes={:?}, report={:?}, raw_csv={:?})",
                out.is_valid,
                out.termination.as_str(),
                out.failure_codes,
                out.report_path,
                out.raw_samples_path
            );
            ExitCode::FAILURE
        }
        None => {
            eprintln!("[Verdantor] Scene benchmark exited early before producing a report outcome");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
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
        let bench_explicit_off = parse_args_from(["--bench-persist", "--vsync", "off"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_present_mode(bench_explicit_off.vsync, true),
            PresentMode::AutoNoVsync
        );
        for bench_flag in ["--bench-scene", "--bench-edit", "--bench-persist"] {
            assert!(
                parse_args_from([bench_flag, "--vsync", "on"]).is_err(),
                "must reject {bench_flag} with --vsync on"
            );
        }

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
                pose.pos[0] - cam_state.anchor.x as f32 * crate::mesh_pack::CHUNK_SIZE_METERS,
                pose.pos[1] - cam_state.anchor.y as f32 * crate::mesh_pack::CHUNK_SIZE_METERS,
                pose.pos[2] - cam_state.anchor.z as f32 * crate::mesh_pack::CHUNK_SIZE_METERS,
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
            menu_bg_mode: MenuBgMode::EcoOff,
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
    fn interactive_and_bench_share_default_frame_latency_and_clean_winit_modes() {
        assert_eq!(desired_frame_latency_for_mode(false), None);
        assert_eq!(desired_frame_latency_for_mode(true), None);

        let title = winit_settings_for_start(false);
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

        let bench = winit_settings_for_start(true);
        assert_eq!(bench.focused_mode, UpdateMode::Continuous);
        assert_eq!(bench.unfocused_mode, UpdateMode::Continuous);

        // --bench-* 省略 --resolution 时对齐默认无边框全屏；指定时按精确物理像素窗口运行。
        let (default_mode, _) = resolve_bench_window(None);
        assert_eq!(
            default_mode,
            WindowMode::BorderlessFullscreen(MonitorSelection::Primary)
        );
        let (custom_mode, custom_res) = resolve_bench_window(Some((1920, 1080)));
        assert_eq!(custom_mode, WindowMode::Windowed);
        assert_eq!(
            (custom_res.physical_width(), custom_res.physical_height()),
            (1920, 1080)
        );
        assert_eq!(custom_res.scale_factor_override(), Some(1.0));
    }

    #[test]
    fn honest_bench_defaults_disable_burst_budget_and_require_explicit_opt_in() {
        let interactive = parse_args_from([] as [&str; 0]).unwrap().unwrap();
        assert!(!resolve_bench_burst_budget(&interactive));

        let scene_default = parse_args_from(["--bench-scene"]).unwrap().unwrap();
        assert!(!scene_default.bench_max_throughput);
        assert!(!resolve_bench_burst_budget(&scene_default));

        let edit_default = parse_args_from(["--bench-edit"]).unwrap().unwrap();
        assert!(!resolve_bench_burst_budget(&edit_default));

        let persist_default = parse_args_from(["--bench-persist"]).unwrap().unwrap();
        assert!(!resolve_bench_burst_budget(&persist_default));

        let max_throughput = parse_args_from(["--bench-scene", "--bench-max-throughput"])
            .unwrap()
            .unwrap();
        assert!(max_throughput.bench_max_throughput);
        assert!(resolve_bench_burst_budget(&max_throughput));

        assert!(parse_args_from(["--bench-max-throughput"]).is_err());
        assert!(parse_args_from(["--bench-edit", "--bench-max-throughput"]).is_err());
        assert!(parse_args_from(["--bench-persist", "--bench-max-throughput"]).is_err());
    }

    #[test]
    fn scene_bench_suite_and_stages_cli_flags_and_exit_code_resolution_work() {
        let full = parse_args_from([
            "--bench-scene",
            "--bench-suite",
            "full",
            "--bench-out",
            ".local/benchmarks/full.toml",
            "--bench-warmup-secs",
            "4.5",
            "--bench-steady-secs",
            "12.5",
            "--bench-timeout-secs",
            "240",
            "--bench-expected-res",
            "2560x1440",
            "--bench-artifact-id",
            "sha256:abc",
            "--bench-runner-id",
            "local-win",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(full.bench_suite, Some(BenchSuite::Full));
        assert_eq!(full.bench_stages, None);
        assert_eq!(
            resolve_bench_plan(&full),
            Some(("full".to_owned(), BenchSuite::Full.stages().to_vec()))
        );
        assert_eq!(
            full.bench_out,
            Some(PathBuf::from(".local/benchmarks/full.toml"))
        );
        assert_eq!(full.bench_warmup_secs, Some(4.5));
        assert_eq!(full.bench_steady_secs, Some(12.5));
        assert_eq!(full.bench_timeout_secs, Some(240.0));
        assert_eq!(full.bench_expected_res, Some((2560, 1440)));
        assert_eq!(full.bench_artifact_id.as_deref(), Some("sha256:abc"));
        assert_eq!(full.bench_runner_id.as_deref(), Some("local-win"));

        // --bench-suite / --bench-stages 可独立启用单进程多阶段基准。
        let standalone_suite = parse_args_from(["--bench-suite", "streaming"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_bench_plan(&standalone_suite),
            Some((
                "streaming".to_owned(),
                vec![
                    BenchStage::Warmup,
                    BenchStage::Straight,
                    BenchStage::Turnaround,
                    BenchStage::RootJitter,
                    BenchStage::Explore,
                ]
            ))
        );
        let standalone_explore = parse_args_from(["--bench-stages", "explore"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_bench_plan(&standalone_explore),
            Some(("custom".to_owned(), vec![BenchStage::Explore]))
        );
        let warmup_explore = parse_args_from(["--bench-stages", "warmup,explore"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_bench_plan(&warmup_explore),
            Some((
                "custom".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Explore]
            ))
        );
        assert!(parse_args_from(["--bench-stages", "Explore"]).is_err());
        assert!(parse_args_from(["--bench-stages", "explore", "--max-fps", "60"]).is_err());
        assert!(parse_args_from(["--bench-stages", "explore", "--vsync", "on"]).is_err());
        let standalone_stages = parse_args_from([
            "--bench-stages",
            "warmup,steady,turnaround,explore,edit",
            "--bench-out",
            "custom.toml",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(
            resolve_bench_plan(&standalone_stages),
            Some((
                "custom".to_owned(),
                vec![
                    BenchStage::Warmup,
                    BenchStage::Steady,
                    BenchStage::Turnaround,
                    BenchStage::Explore,
                    BenchStage::Edit,
                ]
            ))
        );

        // --bench-edit / --bench-persist 统一映射到多阶段管线，并支持 --bench-out。
        let edit_cli = parse_args_from(["--bench-edit", "--bench-out", "edit.toml"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_bench_plan(&edit_cli),
            Some((
                "edit".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Edit]
            ))
        );
        let persist_cli = parse_args_from(["--bench-persist", "--bench-out", "persist.toml"])
            .unwrap()
            .unwrap();
        assert_eq!(
            resolve_bench_plan(&persist_cli),
            Some((
                "persist".to_owned(),
                vec![BenchStage::Warmup, BenchStage::Persist]
            ))
        );

        // 严格拒绝已废弃的双档位/单路线参数、伪造 git 元数据参数及冲突组合。
        assert!(parse_args_from(["--bench-scene", "--bench-profile", "quick"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-profile", "formal"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-route", "straight"]).is_err());
        assert!(parse_args_from(["--bench-suite", "quick"]).is_err());
        assert!(parse_args_from(["--bench-suite", "formal"]).is_err());
        assert!(
            parse_args_from(["--bench-suite", "render", "--bench-stages", "warmup,steady"])
                .is_err()
        );
        assert!(parse_args_from(["--bench-edit", "--bench-suite", "render"]).is_err());
        assert!(parse_args_from(["--bench-persist", "--bench-stages", "persist"]).is_err());
        assert!(parse_args_from(["--bench-stages", "warmup"]).is_err());
        assert!(parse_args_from(["--bench-stages", "steady,warmup"]).is_err());
        assert!(parse_args_from(["--bench-stages", "warmup,steady,steady"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-git-commit", "deadbeef"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-git-dirty", "false"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-warmup-secs", "0"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-warmup-secs", "2.9"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-steady-secs", "0"]).is_err());
        assert!(
            parse_args_from(["--bench-stages", "steady", "--bench-steady-secs", "0.001"]).is_err()
        );
        assert!(parse_args_from(["--bench-scene", "--bench-steady-secs", "9.9"]).is_err());
        assert!(parse_args_from(["--bench-scene", "--bench-timeout-secs", "-1"]).is_err());
        assert!(parse_args_from(["--bench-out", "a.toml"]).is_err());

        // 即使 AppExit::Success（如窗口关闭提前退出），outcome 为 None 或 exit_success=false 必须返回 FAILURE。
        assert_eq!(
            resolve_scene_bench_exit_code(ExitCode::SUCCESS, None),
            ExitCode::FAILURE
        );
        let invalid_out = BenchOutcome {
            report_path: None,
            raw_samples_path: None,
            is_valid: false,
            exit_success: false,
            termination: crate::bench::TerminationStatus::EarlyExit,
            failure_codes: vec!["early_exit".to_owned()],
        };
        assert_eq!(
            resolve_scene_bench_exit_code(ExitCode::SUCCESS, Some(&invalid_out)),
            ExitCode::FAILURE
        );
        let valid_out = BenchOutcome {
            report_path: None,
            raw_samples_path: None,
            is_valid: true,
            exit_success: true,
            termination: crate::bench::TerminationStatus::Completed,
            failure_codes: Vec::new(),
        };
        assert_eq!(
            resolve_scene_bench_exit_code(ExitCode::SUCCESS, Some(&valid_out)),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn max_fps_cli_parsing_and_bench_uncapping_work() {
        use crate::settings::limiter_eq;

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

        // 2. 即使本地磁盘持久化了 max_fps = 90，交互启动会继承 90，而所有基准模式默认强制 Limiter::Off。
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
            &resolved_interactive
                .effective
                .max_fps
                .to_framepace_limiter(),
            &Limiter::from_framerate(90.0)
        ));
        for bench_flag in ["--bench-scene", "--bench-edit", "--bench-persist"] {
            let opts = parse_args_from([bench_flag]).unwrap().unwrap();
            assert_eq!(opts.max_fps, None);
            assert!(matches!(
                resolve_bench_framepace_limiter(opts.max_fps),
                Limiter::Off
            ));
        }

        // 3. 基准模式统一强制唯一不限帧基线：CLI 入口直接拒绝 --max-fps 限帧值与 --vsync on，
        //    但允许显式传入 --max-fps off / unlimited（与唯一不限帧基线一致）。
        for bench_flag in ["--bench-scene", "--bench-edit", "--bench-persist"] {
            for capped in ["60", "90", "120", "165"] {
                assert!(
                    parse_args_from([bench_flag, "--max-fps", capped]).is_err(),
                    "must reject {bench_flag} --max-fps {capped}"
                );
            }
            for uncapped in ["off", "unlimited"] {
                let parsed = parse_args_from([bench_flag, "--max-fps", uncapped])
                    .unwrap()
                    .unwrap();
                assert_eq!(resolve_bench_max_fps(parsed.max_fps), MaxFps::UNLIMITED);
                assert!(matches!(
                    resolve_bench_framepace_limiter(parsed.max_fps),
                    Limiter::Off
                ));
            }
        }
        for suite in ["render", "streaming", "edit", "persist", "full"] {
            assert!(
                parse_args_from(["--bench-suite", suite, "--max-fps", "60"]).is_err(),
                "suite '{suite}' must reject --max-fps cap"
            );
            assert!(
                parse_args_from(["--bench-suite", suite, "--vsync", "on"]).is_err(),
                "suite '{suite}' must reject --vsync on"
            );
        }
        assert!(
            parse_args_from(["--bench-stages", "warmup,steady", "--max-fps", "120"]).is_err(),
            "--bench-stages must reject --max-fps cap"
        );
        assert!(
            parse_args_from(["--bench-stages", "warmup,steady", "--vsync", "on"]).is_err(),
            "--bench-stages must reject --vsync on"
        );

        // 4. 重复参数校验：基准模式只要出现过任意冲突 --vsync on 或限帧 --max-fps，即使后续再传 off 也必须拒绝；
        //    非基准交互模式维持常规 last-wins 覆盖语义。
        for bench_flag in ["--bench-scene", "--bench-edit", "--bench-persist"] {
            assert!(
                parse_args_from([bench_flag, "--vsync", "on", "--vsync", "off"]).is_err(),
                "must reject repeated conflicting --vsync on then off with {bench_flag}"
            );
            assert!(
                parse_args_from([bench_flag, "--vsync", "off", "--vsync", "on"]).is_err(),
                "must reject repeated conflicting --vsync off then on with {bench_flag}"
            );
            assert!(
                parse_args_from([bench_flag, "--max-fps", "60", "--max-fps", "off"]).is_err(),
                "must reject repeated conflicting --max-fps 60 then off with {bench_flag}"
            );
            assert!(
                parse_args_from([bench_flag, "--max-fps", "90", "--max-fps", "unlimited"]).is_err(),
                "must reject repeated conflicting --max-fps 90 then unlimited with {bench_flag}"
            );
            let repeated_uncapped = parse_args_from([
                bench_flag,
                "--vsync",
                "off",
                "--max-fps",
                "off",
                "--max-fps",
                "unlimited",
            ])
            .unwrap()
            .unwrap();
            assert_eq!(repeated_uncapped.vsync, Some(false));
            assert_eq!(
                resolve_bench_max_fps(repeated_uncapped.max_fps),
                MaxFps::UNLIMITED
            );
        }

        let interactive_vsync_last_wins = parse_args_from(["--vsync", "on", "--vsync", "off"])
            .unwrap()
            .unwrap();
        assert_eq!(interactive_vsync_last_wins.vsync, Some(false));
        assert_eq!(
            resolve_present_mode(interactive_vsync_last_wins.vsync, false),
            PresentMode::AutoNoVsync
        );
        let interactive_vsync_on_last = parse_args_from(["--vsync", "off", "--vsync", "on"])
            .unwrap()
            .unwrap();
        assert_eq!(interactive_vsync_on_last.vsync, Some(true));
        assert_eq!(
            resolve_present_mode(interactive_vsync_on_last.vsync, false),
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
    fn scene_bench_default_output_is_decoupled_from_data_dir() {
        let opts = parse_args_from(["--bench-scene", "--data-dir", "custom_data_root"])
            .unwrap()
            .unwrap();
        assert_eq!(opts.data_dir, Some(PathBuf::from("custom_data_root")));
        assert_eq!(opts.bench_out, None);

        let (suite_label, stages) = resolve_bench_plan(&opts).expect("bench plan");
        let mut cfg = BenchConfig::for_stages(suite_label, stages, 4, Some(48.0));
        cfg.output_path = opts.bench_out.clone();
        let resolved = cfg.resolve_output_path();
        assert_eq!(
            resolved.parent(),
            Some(crate::bench::default_bench_output_dir().as_path())
        );
        assert!(
            resolved
                .parent()
                .is_some_and(|p| p.ends_with(Path::new(".local").join("benchmarks")))
        );
        assert!(!resolved.components().any(|c| {
            c.as_os_str() == std::ffi::OsStr::new("custom_data_root")
                || c.as_os_str() == std::ffi::OsStr::new("saves")
        }));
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

            assert!(
                parse_args_from([
                    OsString::from("--bench-scene"),
                    OsString::from("--bench-out"),
                    make_non_utf8(3),
                ])
                .is_err(),
                "--bench-out must reject non-UTF-8 path per TOML UTF-8 requirement"
            );
            assert!(parse_args_from([OsString::from("--pack"), OsString::from("  ")]).is_err());
            assert!(parse_args_from([OsString::from("--radius"), make_non_utf8(4)]).is_err());
            assert!(parse_args_from([make_non_utf8(5)]).is_err());
        }
    }
}
