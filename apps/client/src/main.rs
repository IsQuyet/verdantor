mod app;
mod camera;
mod diagnostics;
mod interaction;
mod settings;
mod ui;

use std::env;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::process::ExitCode;

use content::core_pack::is_blank_os;
use renderer::LodQuality;
use renderer::config::{parse_lod_quality_str, parse_sse_threshold_str};
use voxel::MAX_LOD_LEVEL;
use worldgen::TerrainPreset;

use crate::app::runtime::parse_cli_seed_arg;
use crate::diagnostics::{ReproPose, parse_repro_pose_arg};
use crate::settings::{
    AntiAliasing, MaxFps, RenderScale, parse_anti_aliasing_arg, parse_max_fps_arg,
    parse_render_scale_arg, parse_resolution_arg,
};

pub(crate) struct CliOptions {
    pub(crate) radius_chunks: i64,
    pub(crate) lod_max: Option<u8>,
    pub(crate) lod_quality: Option<LodQuality>,
    pub(crate) sse_threshold: Option<f32>,
    pub(crate) data_dir: Option<PathBuf>,
    pub(crate) pack_dir: Option<PathBuf>,
    pub(crate) texture_size: Option<u32>,
    pub(crate) no_hud: bool,
    pub(crate) vsync: Option<bool>,
    pub(crate) max_fps: Option<MaxFps>,
    pub(crate) resolution: Option<(u32, u32)>,
    pub(crate) render_scale: Option<RenderScale>,
    pub(crate) anti_aliasing: Option<AntiAliasing>,
    pub(crate) seed: Option<u64>,
    pub(crate) world_preset: Option<TerrainPreset>,
    pub(crate) repro_pose: Option<ReproPose>,
}

fn parse_args() -> Result<Option<CliOptions>, String> {
    parse_args_from(env::args_os().skip(1))
}

fn parse_lod_quality_arg(raw: &str) -> Result<LodQuality, String> {
    parse_lod_quality_str(raw).map_err(|err| format!("--lod-quality: {err}"))
}

fn parse_sse_threshold_arg(raw: &str) -> Result<f32, String> {
    parse_sse_threshold_str(raw).map_err(|err| format!("--sse-threshold: {err}"))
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
    let mut sse_threshold = None;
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
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--data-dir <dir>] [--pack <dir>] [--texture-size <px>] [--radius <chunks>] [--lod-max <0..=4>] [--lod-quality <low|med|high>] [--sse-threshold <f32>] [--vsync <on|off>] [--max-fps <off|60|90|120|165|N>] [--resolution <WxH>] [--render-scale <50|75|85|100>] [--aa <off|smaa|taa|2x|4x>] [--seed <seed>] [--world-preset <preset>] [--repro-pose <x,y,z,yaw,pitch>] [--no-hud]\n\
                     --data-dir <dir>          覆盖本地游戏数据根目录（优先于 VERDANTOR_DATA_DIR；默认使用系统标准应用数据目录）\n\
                     --pack <dir>              覆盖官方内容包目录（默认按 CARGO_MANIFEST_DIR、可执行文件目录及 Linux XDG_DATA_DIRS 探测 packs/core，缺失则告警并回退内嵌核心包）\n\
                     --texture-size <px>       覆盖 PBR Texture2DArray 贴图边长（像素，默认自适应贴图尺寸，上限 1024）\n\
                     --radius <chunks>         基础视距半径（根网格半径，默认 8；L0-L4 有效半径 2048m）\n\
                     --lod-max <0..=4>         最大 LOD 层级（默认 4 = L0-L4 2048m，0 = M1 纯 L0）\n\
                     --lod-quality <tier>      LOD 归一化 SSE 质量预设（low | med | high，默认 med）\n\
                     --sse-threshold <f32>     直接指定归一化屏幕空间误差分裂阈值（0.0005..=0.25，越小越精细；覆盖 --lod-quality 预设）\n\
                     --vsync <on|off>          垂直同步开关（默认 on）\n\
                     --max-fps <limit>         独立最大帧率上限（off/unlimited 或 15..=1000，默认 off）\n\
                     --resolution <WxH>        指定窗口物理分辨率并切为 Windowed（例如 1920x1080、1280x720；省略时默认无边框全屏）\n\
                     --render-scale <pct>      覆盖 3D 渲染缩放比例（50 | 75 | 85 | 100，支持 % 后缀）\n\
                     --aa <mode>               覆盖 3D 抗锯齿模式（off | smaa | taa | 2x | 4x，默认 smaa）\n\
                     --seed <seed>             指定可复现内存世界种子（支持 0x 十六进制、十进制或文本）\n\
                     --world-preset <preset>   指定内存世界地形预设（epic_overworld | classic_hills | alpine_canyons | sky_islands | cavern_labyrinth | canopy_pillars）\n\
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
            "--world-preset" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--world-preset",
                    "--world-preset 缺少地形预设参数",
                )?;
                world_preset = Some(val.parse::<TerrainPreset>()?);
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
            "--sse-threshold" => {
                let val = next_utf8_arg(
                    &mut args,
                    "--sse-threshold",
                    "--sse-threshold 缺少数值参数（应为 0.0005..=0.25 之间的浮点数）",
                )?;
                sse_threshold = Some(parse_sse_threshold_arg(&val)?);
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
        sse_threshold,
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
        world_preset,
        repro_pose,
    }))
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
    app::run(opts)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::prelude::Vec3;
    use bevy::window::{MonitorSelection, PresentMode, WindowMode};
    use bevy::winit::UpdateMode;
    use renderer::camera::{CameraState, ViewConfig};

    use super::*;
    use crate::app::{resolve_interactive_startup, resolve_present_mode};
    use crate::settings::{DisplayMode, TimeMode, UserSettings, max_fps_to_framepace_limiter};
    use crate::ui::menu::{GameMode, interactive_winit_settings};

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
        assert_eq!(lod4_high.sse_threshold, None);
        assert_eq!(interactive_default.lod_max, None);
        assert_eq!(interactive_default.lod_quality, None);
        assert_eq!(interactive_default.sse_threshold, None);
        assert_eq!(interactive_default.resolution, None);
        assert_eq!(
            parse_args_from(["--lod-quality", "med"])
                .unwrap()
                .unwrap()
                .lod_quality,
            Some(LodQuality::Medium)
        );
        assert!(parse_args_from(["--lod-quality", "ultra"]).is_err());

        let custom_sse = parse_args_from(["--sse-threshold", "0.0055"])
            .unwrap()
            .unwrap();
        assert_eq!(custom_sse.sse_threshold, Some(0.0055));
        assert_eq!(
            parse_args_from(["--sse-threshold", "0.0005"])
                .unwrap()
                .unwrap()
                .sse_threshold,
            Some(renderer::MIN_SSE_THRESHOLD)
        );
        assert_eq!(
            parse_args_from(["--sse-threshold", "0.25"])
                .unwrap()
                .unwrap()
                .sse_threshold,
            Some(renderer::MAX_SSE_THRESHOLD)
        );
        // 双参双向顺序传入均保留双方值，运行时由 ViewConfig::effective_sse_threshold 恒优先采用精细阈值。
        for args in [
            ["--lod-quality", "high", "--sse-threshold", "0.01"],
            ["--sse-threshold", "0.01", "--lod-quality", "high"],
        ] {
            let both = parse_args_from(args).unwrap().unwrap();
            assert_eq!(both.lod_quality, Some(LodQuality::High));
            assert_eq!(both.sse_threshold, Some(0.01));
            let vc = ViewConfig {
                lod_quality: both.lod_quality.unwrap(),
                sse_threshold_override: both.sse_threshold,
                ..ViewConfig::default()
            };
            assert_eq!(vc.effective_sse_threshold(), 0.01);
        }
        assert!(parse_args_from(["--sse-threshold"]).is_err());
        for bad in [
            "0.0", "-0.0", "-0.01", "0.00049", "0.2501", "0.5", "NaN", "inf", "-inf",
        ] {
            assert!(
                parse_args_from(["--sse-threshold", bad]).is_err(),
                "must reject --sse-threshold '{bad}'"
            );
        }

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

        let with_preset = parse_args_from(["--world-preset", "sky_islands"])
            .unwrap()
            .unwrap();
        assert_eq!(with_preset.world_preset, Some(TerrainPreset::SkyIslands));
        assert!(parse_args_from(["--world-preset", "bogus"]).is_err());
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
                    sse_threshold_override: None,
                },
                100_u32,
                AntiAliasing::Smaa,
                voxel::ChunkCoord::new(-1, 0, -1),
            ),
            // 远距坐标与非默认画质档位及精细 SSE 阈值覆盖。
            (
                0x0123_4567_89ab_cdef_u64,
                [-168.9647_f64, 5.1249, 6.8169],
                [-214.481_f32, -0.135],
                ViewConfig {
                    radius_chunks: 6,
                    lod_max: 3,
                    lod_quality: LodQuality::High,
                    sse_threshold_override: Some(0.0055),
                },
                75_u32,
                AntiAliasing::Taa,
                voxel::ChunkCoord::new(-11, 0, 0),
            ),
        ];

        for (seed, pos, yaw_pitch, view_cfg, scale_pct, aa, expected_chunk) in cases {
            let cmd = format_repro_command(
                seed,
                TerrainPreset::SkyIslands,
                pos,
                yaw_pitch,
                view_cfg,
                scale_pct,
                aa.cli_tag(),
            );
            let tokens: Vec<&str> = cmd.split_whitespace().skip(1).collect();
            let parsed = parse_args_from(tokens)
                .expect("导出命令必须能被真实 CLI 解析器接收")
                .expect("导出命令不应触发 --help");
            assert_eq!(parsed.seed, Some(seed));
            assert_eq!(parsed.world_preset, Some(TerrainPreset::SkyIslands));
            assert_eq!(parsed.lod_max, Some(view_cfg.lod_max));
            assert_eq!(parsed.lod_quality, Some(view_cfg.lod_quality));
            assert_eq!(parsed.sse_threshold, view_cfg.sse_threshold_override);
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
