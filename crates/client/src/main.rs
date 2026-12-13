mod bench;
mod camera;
mod dock_ui;
mod editing;
mod hud;
mod inventory_ui;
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
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use bevy::light::{CascadeShadowConfigBuilder, GlobalAmbientLight};
use bevy::prelude::*;
use bevy::window::{MonitorSelection, PresentMode, WindowMode, WindowPosition, WindowResolution};
use bevy::winit::WinitSettings;
use world::{ContentRegistry, LodQuality, MAX_LOD_LEVEL};

use crate::bench::{BenchPlugin, EditBenchPlugin};
use crate::camera::{
    CameraPlugin, CameraState, DEFAULT_LOOK_SENSITIVITY, FlyCamera, RenderScalePresenter,
    ViewConfig,
};
use crate::dock_ui::DockUiPlugin;
use crate::editing::{EditState, EditingPlugin};
use crate::hud::HudPlugin;
use crate::inventory_ui::{InventoryUiPlugin, PlayerInventory};
use crate::material::{
    DAY_CAVE_AMBIENT, DAY_SKY_AMBIENT, NIGHT_CAVE_AMBIENT, NIGHT_SKY_AMBIENT,
    SharedTerrainMaterial, TerrainMaterial, TerrainPlugin,
};
use crate::menu::{GameMode, MenuBgMode, MenuPlugin, PauseMenuState, interactive_winit_settings};
use crate::pbr_atlas::DEFAULT_MAX_TEXTURE_SIZE;
use crate::persist::{
    PersistBenchPlugin, PersistExitPlugin, TempWorldDir, open_world_storage, verify_persist_stage_b,
};
use crate::player::PlayerPlugin;
use crate::player::PlayerState;
use crate::radial_ui::RadialUiPlugin;
use crate::settings::{
    AntiAliasing, DisplayMode, RenderScale, SettingsPlugin, TimeOfDay, TimePreset, UserSettings,
    parse_anti_aliasing_arg, parse_render_scale_arg, parse_resolution_arg,
};
use crate::title::{BaseContentRegistry, SavesRoot, TitlePlugin};
use crate::world_sync::WorldSyncPlugin;

struct CliOptions {
    radius_chunks: i64,
    lod_max: Option<u8>,
    lod_quality: Option<LodQuality>,
    bench_scene: bool,
    bench_edit: bool,
    bench_persist: bool,
    bench_speed_mps: Option<f32>,
    saves_dir: Option<PathBuf>,
    pack_dir: Option<PathBuf>,
    texture_size: Option<u32>,
    no_hud: bool,
    vsync: Option<bool>,
    resolution: Option<(u32, u32)>,
    render_scale: Option<RenderScale>,
    anti_aliasing: Option<AntiAliasing>,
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
    let mut lod_max = None;
    let mut lod_quality = None;
    let mut bench_scene = false;
    let mut bench_edit = false;
    let mut bench_persist = false;
    let mut bench_speed_mps = None;
    let mut saves_dir = None;
    let mut pack_dir = None;
    let mut texture_size = None;
    let mut no_hud = false;
    let mut vsync = None;
    let mut resolution = None;
    let mut render_scale = None;
    let mut anti_aliasing = None;

    let mut args = args.into_iter();
    while let Some(raw) = args.next() {
        let arg = raw.as_ref();
        match arg {
            "--help" | "-h" => {
                println!(
                    "Verdantor 体素地形客户端\n\
                     用法: verdantor [--saves-dir <dir>] [--pack <dir>] [--texture-size <px>] [--radius <chunks>] [--lod-max <0..=4>] [--lod-quality <low|med|high>] [--vsync <on|off>] [--resolution <WxH>] [--render-scale <50|75|85|100>] [--aa <off|2x|4x>] [--no-hud] [--bench-scene | --bench-edit | --bench-persist] [--speed <mps>]\n\
                     --saves-dir <dir>    覆盖多世界存档根目录（默认 ./saves）\n\
                     --pack <dir>         覆盖官方内容包目录（默认查找 ./packs/core，不存在则回退内嵌核心包）\n\
                     --texture-size <px>  覆盖 PBR Texture2DArray 贴图边长（像素，默认自适应贴图尺寸，上限 1024）\n\
                     --radius <chunks>    基础视距半径（根网格半径，默认 8；L0-L4 有效半径 2048m）\n\
                     --lod-max <0..=4>    最大 LOD 层级（默认 4 = L0-L4 2048m，0 = M1 纯 L0）\n\
                     --lod-quality <tier> LOD 像素细分质量档位（low | med | high，默认 med）\n\
                     --vsync <on|off>     垂直同步开关（交互默认 on，--bench-* 默认 off）\n\
                     --resolution <WxH>   覆盖窗口物理分辨率（例如 1280x720、1920x1080、2560x1440；交互与基准均生效）\n\
                     --render-scale <pct> 覆盖 3D 渲染缩放比例（50 | 75 | 85 | 100，支持 % 后缀；交互与基准均生效）\n\
                     --aa <off|2x|4x>     覆盖 3D 抗锯齿模式（off | 2x | 4x，默认 2x；交互与基准均生效）\n\
                     --no-hud             启动时默认隐藏调试 HUD（仍可按 F3 切换显隐）\n\
                     --bench-scene        运行固定路线真实 GPU 基准并输出结构化报告\n\
                     --bench-edit         运行真机 GPU 编辑端到端延迟与砖墙合批基准\n\
                     --bench-persist      运行 M4 持久化端到端闭环（GPU 编辑落盘 -> 重启恢复 -> 384m 卸载重载）\n\
                     --speed <mps>        基准移动阶段飞行速度（m/s，L0-L3 默认 48.0，纯 L0 默认 24.0）"
                );
                return Ok(None);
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
            "--resolution" => {
                let Some(val) = args.next() else {
                    return Err(
                        "--resolution 缺少分辨率参数（应为 <W>x<H>，例如 1920x1080）".to_owned(),
                    );
                };
                resolution = Some(parse_resolution_arg(val.as_ref())?);
            }
            "--render-scale" => {
                let Some(val) = args.next() else {
                    return Err("--render-scale 缺少缩放参数（应为 50、75、85 或 100）".to_owned());
                };
                render_scale = Some(parse_render_scale_arg(val.as_ref())?);
            }
            "--aa" => {
                let Some(val) = args.next() else {
                    return Err("--aa 缺少抗锯齿参数（应为 off、2x 或 4x）".to_owned());
                };
                anti_aliasing = Some(parse_anti_aliasing_arg(val.as_ref())?);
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
                lod_max = Some(parsed);
            }
            "--lod-quality" => {
                let Some(val) = args.next() else {
                    return Err("--lod-quality 缺少档位参数（应为 low / med / high）".to_owned());
                };
                lod_quality = Some(match val.as_ref() {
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
        lod_quality,
        bench_scene,
        bench_edit,
        bench_persist,
        bench_speed_mps,
        saves_dir,
        pack_dir,
        texture_size,
        no_hud,
        vsync,
        resolution,
        render_scale,
        anti_aliasing,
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

fn winit_settings_for_start(is_bench: bool) -> WinitSettings {
    if is_bench {
        WinitSettings::continuous()
    } else {
        interactive_winit_settings(GameMode::Title, MenuBgMode::Live30Fps)
    }
}

#[derive(Component)]
struct SunLight;

#[derive(Component)]
struct HandheldLight;

const DAY_SKY_COLOR: Color = Color::srgb(0.54, 0.73, 0.90);
const NIGHT_SKY_COLOR: Color = Color::srgb(0.03, 0.04, 0.09);
const HANDHELD_MAX_INTENSITY_LUMENS: f32 = 320_000.0;

fn time_preset_params(preset: TimePreset) -> (f32, Color, Quat, Color, Vec4, Vec4) {
    match preset {
        TimePreset::Day => (
            16_000.0,
            Color::srgb(1.0, 0.97, 0.92),
            Quat::from_euler(EulerRot::XYZ, -0.78, -0.52, 0.0),
            DAY_SKY_COLOR,
            DAY_SKY_AMBIENT,
            DAY_CAVE_AMBIENT,
        ),
        TimePreset::Night => (
            1_100.0,
            Color::srgb(0.55, 0.68, 1.0),
            Quat::from_euler(EulerRot::XYZ, -0.62, 2.35, 0.0),
            NIGHT_SKY_COLOR,
            NIGHT_SKY_AMBIENT,
            NIGHT_CAVE_AMBIENT,
        ),
    }
}

fn setup_lighting(
    mut commands: Commands,
    view_config: Res<ViewConfig>,
    time_of_day: Option<Res<TimeOfDay>>,
) {
    let shadow_dist = if view_config.lod_max == 0 {
        (view_config.effective_radius_meters() * 0.85).clamp(96.0, 224.0)
    } else {
        (view_config.effective_radius_meters() * 0.22).clamp(180.0, 240.0)
    };
    let preset = time_of_day.as_deref().map_or(TimePreset::Day, |t| t.0);
    let (illuminance, sun_color, sun_rot, _, _, _) = time_preset_params(preset);

    commands.spawn((
        SunLight,
        DirectionalLight {
            illuminance,
            color: sun_color,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(sun_rot),
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 14.0,
            maximum_distance: shadow_dist,
            ..default()
        }
        .build(),
    ));

    commands.spawn((
        HandheldLight,
        PointLight {
            color: Color::WHITE,
            intensity: 0.0,
            range: 18.0,
            radius: 0.25,
            shadow_maps_enabled: false,
            ..default()
        },
        Visibility::Hidden,
        Transform::default(),
    ));
}

fn sync_time_of_day_lighting(
    time_of_day: Res<TimeOfDay>,
    mut last_applied: Local<Option<TimePreset>>,
    mut clear_color: ResMut<ClearColor>,
    mut sun: Query<(&mut DirectionalLight, &mut Transform), With<SunLight>>,
    mut fog: Query<&mut DistanceFog, With<FlyCamera>>,
    shared_mat: Option<Res<SharedTerrainMaterial>>,
    mut materials: Option<ResMut<Assets<TerrainMaterial>>>,
) {
    if *last_applied == Some(time_of_day.0) {
        return;
    }
    *last_applied = Some(time_of_day.0);

    let (illuminance, sun_color, sun_rot, sky_color, sky_amb, cave_amb) =
        time_preset_params(time_of_day.0);
    clear_color.0 = sky_color;
    for (mut dir_light, mut tf) in &mut sun {
        dir_light.illuminance = illuminance;
        dir_light.color = sun_color;
        tf.rotation = sun_rot;
    }
    for mut dist_fog in &mut fog {
        dist_fog.color = sky_color;
    }
    if let (Some(shared), Some(mats)) = (shared_mat.as_deref(), materials.as_deref_mut())
        && let Some(mut mat) = mats.get_mut(&shared.0)
    {
        mat.extension.uniform.sky_ambient_color = sky_amb;
        mat.extension.uniform.cave_ambient_color = cave_amb;
    }
}

fn active_held_emissive_light(
    inventory: Option<&PlayerInventory>,
    edit_state: Option<&EditState>,
) -> [u8; 3] {
    let (Some(inv), Some(edit)) = (inventory, edit_state) else {
        return [0, 0, 0];
    };
    let resolved = inv
        .profile
        .dock
        .resolve_active(&inv.profile.inventory, edit.registry());
    let Some(def) = resolved.item_def else {
        return [0, 0, 0];
    };
    let held_available = resolved.status == world::DockSlotStatus::Ready
        || (inv.is_creative() && resolved.status == world::DockSlotStatus::Depleted);
    if !held_available {
        return [0, 0, 0];
    }
    let Some(place) = def.place.as_ref() else {
        return [0, 0, 0];
    };
    edit.registry()
        .material(place.material_index)
        .map_or([0, 0, 0], |m| m.emissive_light)
}

fn sync_handheld_light(
    inventory: Option<Res<PlayerInventory>>,
    edit_state: Option<Res<EditState>>,
    camera: Query<&Transform, (With<FlyCamera>, Without<HandheldLight>)>,
    mut handheld: Query<(&mut PointLight, &mut Visibility, &mut Transform), With<HandheldLight>>,
) {
    let Ok((mut light, mut vis, mut tf)) = handheld.single_mut() else {
        return;
    };

    let emissive = active_held_emissive_light(inventory.as_deref(), edit_state.as_deref());
    let max_c = emissive[0].max(emissive[1]).max(emissive[2]);
    if max_c == 0 {
        if light.intensity != 0.0 {
            light.intensity = 0.0;
        }
        if *vis != Visibility::Hidden {
            *vis = Visibility::Hidden;
        }
        return;
    }
    if let Ok(cam_tf) = camera.single() {
        tf.translation = cam_tf.translation + cam_tf.right() * 0.32 - cam_tf.up() * 0.25
            + cam_tf.forward() * 0.18;
    }
    let denom = f32::from(max_c);
    light.color = Color::srgb(
        f32::from(emissive[0]) / denom,
        f32::from(emissive[1]) / denom,
        f32::from(emissive[2]) / denom,
    );
    light.intensity = (denom / 15.0) * HANDHELD_MAX_INTENSITY_LUMENS;
    if *vis != Visibility::Visible {
        *vis = Visibility::Visible;
    }
}

struct ResolvedInteractiveStartup {
    effective: UserSettings,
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
        menu_bg_mode: disk.menu_bg_mode,
        sensitivity_scale: disk.sensitivity_scale,
        lod_max: opts
            .lod_max
            .map_or(disk.lod_max, |l| l.clamp(1, MAX_LOD_LEVEL)),
        lod_quality,
        time_preset: disk.time_preset,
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
    ResolvedInteractiveStartup {
        effective,
        view_lod_max,
        present_mode,
        window_mode,
        window_resolution,
        window_position,
        window_visible,
    }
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
        match TempWorldDir::prepare() {
            Ok(guard) => Some(guard),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let (storage, content) = match persist_temp_guard.as_ref() {
        Some(guard) => match open_world_storage(guard.path(), &base_registry) {
            Ok((storage, _meta, bound)) => (Some(storage), Arc::new(bound)),
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::FAILURE;
            }
        },
        None => (None, Arc::new(base_registry.clone())),
    };

    let is_bench = opts.bench_scene || opts.bench_edit || opts.bench_persist;
    let saves_root = opts
        .saves_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("saves"));

    let (
        interactive_settings,
        lod_max,
        lod_quality,
        render_scale,
        anti_aliasing,
        time_preset,
        present_mode,
        window_mode,
        resolution,
        window_position,
        window_visible,
        winit_settings,
        cam_state,
    ) = if is_bench {
        let lod_max = opts.lod_max.unwrap_or(MAX_LOD_LEVEL);
        let lod_quality = opts.lod_quality.unwrap_or(LodQuality::Medium);
        let render_scale = opts.render_scale.unwrap_or_default();
        let anti_aliasing = opts.anti_aliasing.unwrap_or_default();
        let present_mode = resolve_present_mode(opts.vsync, true);
        let (bench_w, bench_h) = opts.resolution.unwrap_or((1280, 720));
        let resolution = WindowResolution::new(bench_w, bench_h).with_scale_factor_override(1.0);
        (
            None,
            lod_max,
            lod_quality,
            render_scale,
            anti_aliasing,
            TimePreset::Day,
            present_mode,
            WindowMode::Windowed,
            resolution,
            WindowPosition::Automatic,
            true,
            winit_settings_for_start(true),
            CameraState::new(false),
        )
    } else {
        // --bench-* 分支绝不触碰 settings.toml；仅交互模式按 CLI > settings.toml > 默认 优先级加载。
        let disk = UserSettings::load_or_default(&saves_root);
        let resolved = resolve_interactive_startup(&opts, &disk);
        let mut cam_state = CameraState::new(true);
        cam_state.look_sensitivity =
            DEFAULT_LOOK_SENSITIVITY * resolved.effective.sensitivity_scale;
        let winit_settings =
            interactive_winit_settings(GameMode::Title, resolved.effective.menu_bg_mode);
        let lod_quality = resolved.effective.lod_quality;
        let render_scale = resolved.effective.render_scale;
        let anti_aliasing = resolved.effective.anti_aliasing;
        let time_preset = resolved.effective.time_preset;
        (
            Some(resolved.effective),
            resolved.view_lod_max,
            lod_quality,
            render_scale,
            anti_aliasing,
            time_preset,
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
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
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
    }))
    .insert_resource(winit_settings)
    .insert_resource(RenderScalePresenter::new(render_scale).with_anti_aliasing(anti_aliasing))
    .insert_resource(TimeOfDay(time_preset))
    .insert_resource(ClearColor(DAY_SKY_COLOR))
    .insert_resource(GlobalAmbientLight {
        brightness: 0.0,
        ..default()
    })
    .insert_resource(BaseContentRegistry(Arc::new(base_registry.clone())))
    .insert_resource(SavesRoot(saves_root.clone()))
    .insert_resource(view_config)
    .insert_resource(cam_state)
    .insert_resource(PlayerState::default())
    .insert_resource(PlayerInventory::default())
    .insert_resource(EditState::from_registry(Arc::clone(&content)))
    .add_plugins((
        TerrainPlugin {
            content: Arc::clone(&content),
            max_texture_size: DEFAULT_MAX_TEXTURE_SIZE,
            force_texture_size: opts.texture_size,
        },
        WorldSyncPlugin {
            burst_load_budget: is_bench,
            lod_max,
            load_initial_world: is_bench,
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
    .add_systems(Startup, setup_lighting)
    .add_systems(
        Update,
        (
            sync_time_of_day_lighting.after(crate::camera::ClientStep::Menu),
            sync_handheld_light.after(crate::camera::ClientStep::Edit),
        ),
    );

    if let Some(effective_settings) = interactive_settings {
        let mut menu_state = PauseMenuState::for_mode(GameMode::Title);
        menu_state.bg_mode = effective_settings.menu_bg_mode;
        menu_state.sensitivity_scale = effective_settings.sensitivity_scale;
        app.insert_resource(menu_state).add_plugins((
            SettingsPlugin {
                initial: effective_settings,
                saves_root,
            },
            MenuPlugin,
            TitlePlugin,
            DockUiPlugin,
            RadialUiPlugin,
            InventoryUiPlugin,
        ));
    }

    if !is_bench || storage.is_some() {
        app.add_plugins(PersistExitPlugin);
    }

    let persist_out = Arc::new(Mutex::new(None));
    if opts.bench_scene {
        let speed_mps = opts
            .bench_speed_mps
            .unwrap_or(if lod_max > 0 { 48.0 } else { 24.0 });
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
        if let Err(err) = verify_persist_stage_b(dir, lod_max, &base_registry, &expectation) {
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
            menu_bg_mode: MenuBgMode::EcoOff,
            sensitivity_scale: 1.5,
            lod_max: 2,
            lod_quality: LodQuality::Low,
            time_preset: TimePreset::Day,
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
    }

    #[test]
    fn handheld_light_activates_only_on_emissive_held_material() {
        let content = Arc::new(ContentRegistry::builtin_core().clone());
        let mut app = App::new();
        app.init_resource::<ViewConfig>()
            .init_resource::<TimeOfDay>()
            .insert_resource(ClearColor(DAY_SKY_COLOR))
            .insert_resource(PlayerInventory::default())
            .insert_resource(EditState::from_registry(Arc::clone(&content)))
            .add_systems(Startup, setup_lighting)
            .add_systems(Update, (sync_time_of_day_lighting, sync_handheld_light));

        app.world_mut().spawn((
            FlyCamera,
            DistanceFog::default(),
            Transform::from_xyz(10.0, 20.0, 30.0),
        ));

        // 1. 创造模式下 Dock 槽绑定并选中 Lantern Stone -> PointLight 点亮且为暖色调。
        {
            let mut inv = app.world_mut().resource_mut::<PlayerInventory>();
            inv.profile.play_mode = world::PlayMode::Creative;
            assert!(inv.profile.dock.bind_type(
                0,
                "core:lantern_stone",
                world::PlacementContext::default_for_item("core:lantern_stone", &content),
            ));
            assert!(inv.profile.dock.select(0));
        }
        app.update();

        let (intensity, vis, color) = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(&PointLight, &Visibility), With<HandheldLight>>();
            let (p, v) = q.single(world).unwrap();
            (p.intensity, *v, p.color.to_srgba())
        };
        assert!(intensity > 100_000.0);
        assert_eq!(vis, Visibility::Visible);
        assert!(color.red > color.blue);

        // 2. 切换至生存模式（背包无 Lantern Stone 存量）-> 手持光源关闭并隐藏。
        app.world_mut()
            .resource_mut::<PlayerInventory>()
            .profile
            .play_mode = world::PlayMode::Survival;
        app.update();
        let (survival_intensity, survival_vis) = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(&PointLight, &Visibility), With<HandheldLight>>();
            let (p, v) = q.single(world).unwrap();
            (p.intensity, *v)
        };
        assert_eq!(survival_intensity, 0.0);
        assert_eq!(survival_vis, Visibility::Hidden);

        // 3. 切换昼夜预设至 Night -> 日光、雾色与背景色联动切换。
        app.world_mut().resource_mut::<TimeOfDay>().0 = TimePreset::Night;
        app.update();
        let night_sun = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<&DirectionalLight, With<SunLight>>();
            q.single(world).unwrap().illuminance
        };
        assert!(night_sun < 5_000.0);
        assert_eq!(app.world().resource::<ClearColor>().0, NIGHT_SKY_COLOR);
    }
}
