mod config;
mod edit_persist;
mod export;
mod lifecycle;
mod move_stage;
mod render_bridge;
mod report_model;
mod runner;
mod stats;
mod validity;
mod world_host;

use std::env;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy::app::{
    AppExit, OnAppExitSystems, TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy,
};
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::ecs::system::SystemParam;
use bevy::light::GlobalAmbientLight;
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::view::Msaa;
use bevy::render::{ExtractSchedule, RenderApp};
use bevy::window::{
    MonitorSelection, PresentMode, PrimaryWindow, WindowCloseRequested, WindowMode, WindowPosition,
    WindowResolution,
};
use bevy::winit::WinitSettings;
use bevy_framepace::{FramepacePlugin, FramepaceSettings, Limiter};
use content::ContentRegistry;
use content::core_pack::{is_blank_os, load_base_content};
use voxel::{ChunkCoord, MAX_LOD_LEVEL};

use renderer::camera::{
    CameraPlugin, CameraState, FlyCamera, RenderScalePresenter, RenderSyncStep, ViewConfig,
};
use renderer::config::{AntiAliasing, MaxFps, RenderScale, TimeMode, parse_sse_threshold_str};
use renderer::day_night::{
    DayNightPlugin, DayNightStep, HandheldLightStep, TimeOfDay, sample_lighting,
};
use renderer::light_volume::LightVolumeState;
use renderer::material::{TerrainGlobals, TerrainPlugin};
use renderer::pbr_atlas::{DEFAULT_MAX_TEXTURE_SIZE, PbrAtlasStats};
use renderer::telemetry::{
    MainCpuFrameTimer, mark_main_cpu_start, mark_main_update_end, record_main_cpu_end,
};
use renderer::world_sync::{
    ActiveVoxelWorld, SharedRenderTelemetry, VisualHost, WorldSyncPlugin, WorldSyncState,
    register_detailed_render_profiling,
};
use renderer::{LodQuality, ThreadBudget, active_thread_budget};
use world_host::{BenchWorldRuntime, parse_cli_seed_arg};

#[cfg(test)]
pub use config::TerminationStatus;
pub use config::{
    BenchConfig, BenchOutcome, BenchStage, BenchSuite, RunnerIdentity,
    default_timeout_for_stages_with_durations, max_fps_to_framepace_limiter,
    parse_bench_stages_cli,
};
#[cfg(test)]
use config::{
    MAX_MOVING_LAPS, MIN_MOVING_SAMPLES, ROOT_JITTER_HALF_SPAN_M, ROOT_JITTER_SPAN_M,
    WARMUP_DEFAULT_MIN_FRAMES, default_timeout_for_stages, stage_requires_world_reset,
};
use config::{
    ReproPose, parse_anti_aliasing_arg, parse_max_fps_arg, parse_render_scale_arg,
    parse_repro_pose_arg, parse_resolution_arg,
};
pub(crate) use config::{STEADY_DEFAULT_SECS, WARMUP_DEFAULT_SECS};
use edit_persist::step_benchmark_edit;
#[cfg(test)]
pub(crate) use export::default_bench_output_dir;
#[cfg(test)]
use export::default_bench_output_dir_from;
use lifecycle::{handle_bench_early_exit, step_benchmark};
use move_stage::step_benchmark_move;
#[cfg(test)]
use move_stage::{advance_bench_flight, advance_root_jitter};
#[cfg(feature = "gpu-timing")]
use render_bridge::{
    ExtractedBenchGpuPhaseTag, extract_bench_gpu_phase_tag, record_bench_gpu_phase_tag,
};
#[cfg(test)]
use render_bridge::{
    ResolvedPresentMode, SurfacePresentModeKey, resolve_present_mode_from_supported,
};
use render_bridge::{SharedGpuAdapterDetails, collect_bench_adapter_details};
use report_model::BenchPhase;
#[cfg(test)]
use report_model::SamplePhase;
use runner::BenchRunner;
#[cfg(test)]
use stats::{DeliveryProbeTracker, encode_bench_gpu_phase_tag, summarize};

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BenchScheduleStep {
    Move,
    Edit,
    Hud,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BenchStep {
    RecordFrameEnd,
}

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

struct CliOptions {
    radius_chunks: i64,
    lod_max: Option<u8>,
    lod_quality: Option<LodQuality>,
    sse_threshold: Option<f32>,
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
    pack_dir: Option<PathBuf>,
    texture_size: Option<u32>,
    vsync: Option<bool>,
    max_fps: Option<MaxFps>,
    resolution: Option<(u32, u32)>,
    render_scale: Option<RenderScale>,
    anti_aliasing: Option<AntiAliasing>,
    seed: Option<u64>,
    world_preset: Option<worldgen::TerrainPreset>,
    repro_pose: Option<ReproPose>,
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

fn parse_args() -> Result<Option<CliOptions>, String> {
    parse_args_from(env::args_os().skip(1))
}

fn parse_args_from<I, S>(args: I) -> Result<Option<CliOptions>, String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut radius_chunks = 8_i64;
    let mut lod_max = None;
    let mut lod_quality = None;
    let mut sse_threshold = None;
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
    let mut pack_dir = None;
    let mut texture_size = None;
    let mut vsync = None;
    let mut saw_vsync_on = false;
    let mut max_fps = None;
    let mut saw_capped_max_fps = false;
    let mut resolution = None;
    let mut render_scale = None;
    let mut anti_aliasing = None;
    let mut seed = None;
    let mut world_preset = None;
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
                    "Verdantor 独立性能基准运行器\n\
                     用法: verdantor-bench (--bench-scene [--bench-suite <render|streaming|edit|persist|full> | --bench-stages <s1,s2,...>] [--bench-max-throughput] | --bench-suite <suite> | --bench-stages <list> | --bench-edit | --bench-persist) [--bench-out <path>] [--bench-warmup-secs <sec>] [--bench-steady-secs <sec>] [--bench-timeout-secs <sec>] [--bench-expected-res <WxH>] [--bench-artifact-id <id>] [--bench-runner-id <id>] [--speed <mps>] [--pack <dir>] [--texture-size <px>] [--radius <chunks>] [--lod-max <0..=4>] [--lod-quality <low|med|high>] [--sse-threshold <f32>] [--vsync <off>] [--max-fps <off|unlimited>] [--resolution <WxH>] [--render-scale <50|75|85|100>] [--aa <off|smaa|taa|2x|4x>] [--seed <seed>] [--world-preset <preset>] [--repro-pose <x,y,z,yaw,pitch>]\n\
                     --bench-scene             运行单进程多阶段真实 GPU 诚实基准（默认执行 render 套件：warmup,steady）并输出统一结构化报告\n\
                     --bench-suite <suite>     命名基准套件（render | streaming | edit | persist | full；可独立启用基准模式）\n\
                     --bench-stages <list>     显式有序阶段列表（逗号分隔，可选 warmup,steady,straight,turnaround,root_jitter,explore,edit,persist）\n\
                     --bench-out <path>        指定结构化 TOML 结果文件路径（默认写入 .local/benchmarks/，同目录自动生成 .frames.csv 原始样本）\n\
                     --bench-warmup-secs <s>   覆盖 warmup 预热阶段墙钟时长（秒，默认 3.0s，与后续测量阶段物理隔离）\n\
                     --bench-steady-secs <s>   覆盖 steady 稳态测量墙钟时长（秒，默认 10.0s）\n\
                     --bench-timeout-secs <s>  覆盖单进程受控超时上限（秒，默认按阶段列表自动汇总预算）\n\
                     --bench-expected-res <WxH> 校验实际物理分辨率（Borderless 模式下也可强制核对期望分辨率）\n\
                     --bench-artifact-id <id>  覆盖产物标识元数据\n\
                     --bench-runner-id <id>    覆盖运行机标识元数据\n\
                     --bench-max-throughput    仅可搭配场景/套件基准：开启极限满吞吐配额（非默认，结果独立标明）\n\
                     --bench-edit              等价于 --bench-suite edit（单进程执行 warmup -> edit 并输出统一 TOML 报告）\n\
                     --bench-persist           等价于 --bench-suite persist（单进程执行 warmup -> persist 并输出统一 TOML 报告）\n\
                     --speed <mps>             覆盖基准移动阶段飞行速度（m/s，straight/turnaround/explore 默认 48.0，纯 L0 straight 默认 24.0，root_jitter 默认 1.0）\n\
                     --pack <dir>              覆盖只读官方内容包目录（默认按 CARGO_MANIFEST_DIR、可执行文件目录及 Linux XDG_DATA_DIRS 探测 packs/core）\n\
                     --texture-size <px>       覆盖 PBR Texture2DArray 贴图边长（像素，默认自适应贴图尺寸，上限 1024）\n\
                     --radius <chunks>         基础视距半径（根网格半径，默认 8；L0-L4 有效半径 2048m）\n\
                     --lod-max <0..=4>         最大 LOD 层级（默认 4 = L0-L4 2048m，0 = M1 纯 L0）\n\
                     --lod-quality <tier>      LOD 归一化 SSE 质量预设（low | med | high，默认 med）\n\
                     --sse-threshold <f32>     直接指定归一化屏幕空间误差分裂阈值（0.0005..=0.25，越小越精细；覆盖 --lod-quality 预设）\n\
                     --vsync <off>             垂直同步开关（基准模式强制 off，禁止传入 --vsync on）\n\
                     --max-fps <off|unlimited> 帧率上限开关（基准模式强制不限帧，禁止传入限帧上限）\n\
                     --resolution <WxH>        指定窗口物理分辨率并切为 Windowed（省略时默认无边框全屏）\n\
                     --render-scale <pct>      覆盖 3D 渲染缩放比例（50 | 75 | 85 | 100，支持 % 后缀）\n\
                     --aa <mode>               覆盖 3D 抗锯齿模式（off | smaa | taa | 2x | 4x，默认 smaa）\n\
                     --seed <seed>             指定可复现内存世界种子（支持 0x 十六进制、十进制或文本）\n\
                     --world-preset <preset>   指定测试世界地形预设（classic_hills | alpine_canyons | sky_islands | cavern_labyrinth | canopy_pillars，默认 classic_hills）\n\
                     --repro-pose <...>        指定起始相机位姿（x,y,z,yaw,pitch）"
                );
                return Ok(None);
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
                    "--aa 缺少抗锯齿参数（应为 off、smaa、taa、2x 或 4x）",
                )?;
                anti_aliasing = Some(parse_anti_aliasing_arg(&val)?);
            }
            "--seed" => {
                let val = next_utf8_arg(&mut args, "--seed", "--seed 缺少世界种子参数")?;
                seed = Some(parse_cli_seed_arg(&val)?);
            }
            "--world-preset" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--world-preset",
                    "--world-preset 缺少地形预设参数",
                )?;
                world_preset = Some(val.parse::<worldgen::TerrainPreset>()?);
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
            "--sse-threshold" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--sse-threshold",
                    "--sse-threshold 缺少数值参数（应为 0.0005..=0.25 之间的浮点数）",
                )?;
                sse_threshold = Some(
                    parse_sse_threshold_str(&val)
                        .map_err(|err| format!("--sse-threshold: {err}"))?,
                );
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
    if bench_mode_count == 0 {
        return Err(
            "请显式指定基准模式：--bench-scene、--bench-suite、--bench-stages、--bench-edit 或 --bench-persist"
                .to_owned(),
        );
    }
    if saw_vsync_on {
        return Err(
            "--vsync on 不能与基准模式同时使用（基准模式统一要求关闭垂直同步以维持唯一不限帧基线）"
                .to_owned(),
        );
    }
    if saw_capped_max_fps {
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

    Ok(Some(CliOptions {
        radius_chunks,
        lod_max,
        lod_quality,
        sse_threshold,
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
        pack_dir,
        texture_size,
        vsync,
        max_fps,
        resolution,
        render_scale,
        anti_aliasing,
        seed,
        world_preset,
        repro_pose,
    }))
}

fn resolve_bench_plan(opts: &CliOptions) -> (String, Vec<BenchStage>) {
    if opts.bench_edit {
        (
            BenchSuite::Edit.as_str().to_owned(),
            BenchSuite::Edit.stages().to_vec(),
        )
    } else if opts.bench_persist {
        (
            BenchSuite::Persist.as_str().to_owned(),
            BenchSuite::Persist.stages().to_vec(),
        )
    } else if let Some(stages) = &opts.bench_stages {
        ("custom".to_owned(), stages.clone())
    } else if let Some(suite) = opts.bench_suite {
        (suite.as_str().to_owned(), suite.stages().to_vec())
    } else {
        (
            BenchSuite::Render.as_str().to_owned(),
            BenchSuite::Render.stages().to_vec(),
        )
    }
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
    max_fps_to_framepace_limiter(resolve_bench_max_fps(cli_max_fps))
}

#[inline]
const fn resolve_bench_present_mode(vsync: Option<bool>) -> PresentMode {
    match vsync {
        Some(true) => PresentMode::AutoVsync,
        Some(false) | None => PresentMode::AutoNoVsync,
    }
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

/// 独立基准二进制入口函数。
fn main() -> ExitCode {
    run()
}

/// 独立基准二进制主入口：解析命令行参数、加载只读核心包并执行单进程多阶段真实 GPU 基准。
fn run() -> ExitCode {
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

    if let Some(msg) = &content_warning {
        eprintln!("verdantor-bench: warning: {msg}");
    }

    let content = Arc::new(base_registry);
    let (suite_label, stages) = resolve_bench_plan(&opts);
    let lod_max = opts.lod_max.unwrap_or(MAX_LOD_LEVEL);
    let lod_quality = opts.lod_quality.unwrap_or(LodQuality::Medium);
    let render_scale = opts.render_scale.unwrap_or_default();
    let anti_aliasing = opts.anti_aliasing.unwrap_or_default();
    let framepace_limiter = resolve_bench_framepace_limiter(opts.max_fps);
    let present_mode = resolve_bench_present_mode(opts.vsync);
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
    let cam_initial_yaw = cam_state.yaw;
    let cam_initial_pitch = cam_state.pitch;
    let bench_starts_with_persist = stages.first() == Some(&BenchStage::Persist);

    let view_config = ViewConfig {
        radius_chunks: opts.radius_chunks,
        lod_max,
        lod_quality,
        sse_threshold_override: opts.sse_threshold,
    };

    let mut app = App::new();
    let mut initial_time = TimeOfDay::new(TimeMode::Day);
    initial_time.paused = false;
    let thread_budget = active_thread_budget();
    app.add_plugins(
        DefaultPlugins
            .set(renderer::terrain_render_plugin())
            .set(TaskPoolPlugin {
                task_pool_options: build_task_pool_options(thread_budget),
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: view_config.window_title(),
                    mode: window_mode,
                    position: WindowPosition::Automatic,
                    resolution,
                    present_mode,
                    visible: true,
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
    .insert_resource(WinitSettings::continuous())
    .insert_resource(RenderScalePresenter::new(render_scale).with_anti_aliasing(anti_aliasing))
    .insert_resource(initial_time);

    if let Some(msg) = &content_warning {
        warn!("{msg}");
    }
    let requested_seed = opts
        .seed
        .unwrap_or_else(|| worldgen::TerrainConfig::default().seed);
    let requested_preset = opts.world_preset.unwrap_or_default();
    let mut bench_runtime = BenchWorldRuntime::new_with_preset(requested_seed, requested_preset);

    app.insert_resource(ClearColor(sample_lighting(initial_time.phase).sky_color))
        .insert_resource(GlobalAmbientLight {
            brightness: 0.0,
            ..default()
        })
        .insert_resource(view_config)
        .insert_resource(cam_state)
        .add_plugins((
            TerrainPlugin {
                content: Arc::clone(&content),
                max_texture_size: DEFAULT_MAX_TEXTURE_SIZE,
                force_texture_size: opts.texture_size,
            },
            WorldSyncPlugin {
                burst_load_budget: resolve_bench_burst_budget(&opts),
            },
            CameraPlugin,
            DayNightPlugin,
        ));

    if !bench_starts_with_persist {
        let mut active_world = app
            .world_mut()
            .remove_non_send::<ActiveVoxelWorld>()
            .unwrap();
        let mut visual_host = app.world_mut().remove_non_send::<VisualHost>().unwrap();
        let mut sync_state = app.world_mut().remove_resource::<WorldSyncState>().unwrap();
        if let Err(err) = bench_runtime.attach_world(
            &mut active_world,
            &mut visual_host,
            &mut sync_state,
            None,
            requested_seed,
            requested_preset,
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
    let active_seed = bench_runtime.active_seed;
    app.insert_resource(bench_runtime);

    app.world()
        .resource::<SharedRenderTelemetry>()
        .0
        .set_bench_inventory_active(true);

    let scene_bench_out: Arc<Mutex<Option<BenchOutcome>>> = Arc::new(Mutex::new(None));
    let mut runner_identity = RunnerIdentity::from_process_env();
    if let Some(a) = opts.bench_artifact_id.clone() {
        runner_identity.artifact_id = Some(a);
    }
    if let Some(r) = opts.bench_runner_id.clone() {
        runner_identity.runner_id = Some(r);
    }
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
    cfg.world_preset_requested = requested_preset;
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
        content,
        outcome: Arc::clone(&scene_bench_out),
    });

    let exit_code = match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(_) => ExitCode::FAILURE,
    };

    drop(app);

    let outcome = scene_bench_out.lock().ok().and_then(|mut g| g.take());
    resolve_scene_bench_exit_code(exit_code, outcome.as_ref())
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

pub struct BenchPlugin {
    pub config: BenchConfig,
    pub content: Arc<ContentRegistry>,
    pub outcome: Arc<Mutex<Option<BenchOutcome>>>,
}

impl Plugin for BenchPlugin {
    fn build(&self, app: &mut App) {
        let mut cfg = self.config.clone();
        cfg.pipelined_rendering =
            cfg.pipelined_rendering && app.is_plugin_added::<PipelinedRenderingPlugin>();
        if let Some(telemetry) = app.world().get_resource::<SharedRenderTelemetry>() {
            telemetry.0.clock_epoch.get_or_init(Instant::now);
            telemetry.0.set_bench_inventory_active(true);
            telemetry.0.set_detailed_profiling_active(true);
        }
        if let Some(mut sync) = app.world_mut().get_resource_mut::<WorldSyncState>() {
            sync.set_detailed_profiling(true);
        }
        let adapter_shared = SharedGpuAdapterDetails::default();
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            adapter_shared
                .0
                .has_render_app
                .store(true, Ordering::Release);
            register_detailed_render_profiling(render_app);
            render_app
                .insert_resource(adapter_shared.clone())
                .add_systems(ExtractSchedule, collect_bench_adapter_details);
        }
        #[cfg(feature = "gpu-timing")]
        if app.get_sub_app(RenderApp).is_some() {
            if !app.is_plugin_added::<bevy::render::diagnostic::RenderDiagnosticsPlugin>() {
                app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
            }
            if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
                render_app
                    .init_resource::<renderer::telemetry::ExtractedDiagGpuFrameSeq>()
                    .init_resource::<ExtractedBenchGpuPhaseTag>()
                    .add_systems(
                        ExtractSchedule,
                        (
                            renderer::telemetry::extract_diag_gpu_frame_seq,
                            extract_bench_gpu_phase_tag,
                        ),
                    )
                    .add_systems(
                        bevy::render::renderer::RenderGraph,
                        (
                            renderer::telemetry::record_diag_gpu_frame_seq,
                            record_bench_gpu_phase_tag,
                        )
                            .after(bevy::render::renderer::RenderGraphSystems::Render)
                            .before(bevy::render::diagnostic::resolve_encoder),
                    );
            }
        }
        if !app
            .world()
            .contains_resource::<Messages<WindowCloseRequested>>()
        {
            app.add_message::<WindowCloseRequested>();
        }
        if !app.world().contains_resource::<Messages<AppExit>>() {
            app.add_message::<AppExit>();
        }
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<MainCpuFrameTimer>()
            .insert_resource(adapter_shared)
            .insert_resource(BenchRunner::new(
                cfg,
                Arc::clone(&self.content),
                Arc::clone(&self.outcome),
            ))
            .add_systems(Startup, sync_bench_initial_world_offset)
            .add_systems(First, (mark_main_cpu_start, mark_bench_frame_begin).chain())
            .configure_sets(
                Update,
                (
                    BenchScheduleStep::Move,
                    RenderSyncStep::Rebase,
                    RenderSyncStep::Stream,
                    BenchScheduleStep::Edit,
                    BenchScheduleStep::Hud,
                )
                    .chain(),
            )
            .configure_sets(
                Update,
                (
                    DayNightStep.before(BenchScheduleStep::Move),
                    HandheldLightStep.after(BenchScheduleStep::Edit),
                ),
            )
            .add_systems(
                Update,
                (
                    step_benchmark_move.in_set(BenchScheduleStep::Move),
                    step_benchmark_edit.in_set(BenchScheduleStep::Edit),
                    mark_main_update_end.after(BenchScheduleStep::Hud),
                ),
            )
            .add_systems(
                Last,
                (
                    record_main_cpu_end.in_set(BenchStep::RecordFrameEnd),
                    (
                        step_benchmark,
                        handle_bench_early_exit.after(step_benchmark),
                    )
                        .after(BenchStep::RecordFrameEnd)
                        .before(OnAppExitSystems),
                ),
            );
    }
}

fn sync_bench_initial_world_offset(
    cam_state: Res<CameraState>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    if cam_state.anchor == ChunkCoord::default() {
        return;
    }
    if let Some(globals) = terrain_globals.as_deref_mut() {
        globals.set_world_offset(cam_state.anchor);
    }
}

fn mark_bench_frame_begin(mut runner: ResMut<BenchRunner>, telemetry: Res<SharedRenderTelemetry>) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }
    runner.frame_begin_ns = runner.current_monotonic_ns(&telemetry);
}

type CameraMetaQuery<'w, 's> = Single<
    'w,
    's,
    (
        &'static mut Transform,
        Option<&'static Projection>,
        Has<DepthPrepass>,
        Has<OcclusionCulling>,
        Option<&'static Msaa>,
    ),
    With<FlyCamera>,
>;

#[derive(SystemParam)]
struct BenchWorldEnv<'w> {
    arena: Res<'w, renderer::arena::SharedTerrainArena>,
    sync: ResMut<'w, WorldSyncState>,
    runtime: Option<ResMut<'w, BenchWorldRuntime>>,
    voxel_world_slot: Option<NonSendMut<'w, ActiveVoxelWorld>>,
    visual_host: Option<NonSendMut<'w, VisualHost>>,
    cam_state: ResMut<'w, CameraState>,
    light_volume: Option<ResMut<'w, LightVolumeState>>,
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
}

#[derive(SystemParam)]
struct BenchAuditEnv<'w, 's> {
    telemetry: Res<'w, SharedRenderTelemetry>,
    adapter_details: Res<'w, SharedGpuAdapterDetails>,
    view_config: Res<'w, ViewConfig>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    framepace: Option<Res<'w, FramepaceSettings>>,
    #[cfg(any(feature = "gpu-timing", test))]
    diag_store: Option<Res<'w, bevy::diagnostic::DiagnosticsStore>>,
    camera: CameraMetaQuery<'w, 's>,
    windows: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
}

#[cfg(test)]
mod tests;
