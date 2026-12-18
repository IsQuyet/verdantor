use std::f32::consts::TAU;

use bevy::light::{CascadeShadowConfig, CascadeShadowConfigBuilder};
use bevy::prelude::*;

use crate::camera::{FlyCamera, ViewConfig};
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::material::{
    DAY_CAVE_AMBIENT, DAY_SKY_AMBIENT, NIGHT_CAVE_AMBIENT, NIGHT_SKY_AMBIENT, TerrainGlobals,
};
use crate::menu::PauseMenuState;
use crate::settings::TimeMode;

/// `Auto` 模式冷启动相位（对应明亮晴朗的上午时段，确保玩家首帧即看到清晰日照与立体阴影）。
pub(crate) const AUTO_INITIAL_PHASE: f32 = 0.34;
pub(crate) const DAWN_PHASE: f32 = 0.25;
pub(crate) const DAY_PHASE: f32 = 0.50;
pub(crate) const SUNSET_PHASE: f32 = 0.75;
pub(crate) const NIGHT_PHASE: f32 = 0.00;

/// 完整昼夜天文循环周期时长（12 分钟实时流逝）。
pub(crate) const DAY_CYCLE_SECONDS: f32 = 720.0;

pub(crate) const DAY_SKY_COLOR: Color = Color::srgb(0.54, 0.73, 0.90);
pub(crate) const NIGHT_SKY_COLOR: Color = Color::srgb(0.03, 0.04, 0.09);
const HANDHELD_MAX_INTENSITY_LUMENS: f32 = 320_000.0;
const PHASE_SYNC_EPSILON: f32 = 1e-4;

/// 连续昼夜相位与手持光源插件。
///
/// # Why / Purpose
/// 将太阳/月亮连续天文轨迹、天空/远雾/地表天光环境插值与手持自发光光源从 `main.rs` 抽离到独立模块，
/// 消除 `Day <-> Night` 瞬切闪烁并支持可暂停的连续日夜推进。
///
/// # Requires / Pitfalls
/// - 依赖 `PauseMenuState` 判断是否处于 `Playing`；在 `Paused` / `Title` 界面自动冻结昼夜流逝。
/// - 基准测试与命令行固定模式依赖 `TimeOfDay::new(TimeMode::Day)` 将相位锁定在正午 `0.50`。
/// - 更新 `TerrainMaterial` 统一材质前必须通过相位与 epsilon 阈值去重，避免静止帧触发材质资产脏标与贴图提取开销。
///
/// # Performance Overhead / Tradeoffs
/// - 纯标量与关键帧线性插值每帧耗时不足微秒级；固定预设或暂停态 `sync_time_of_day_lighting` 零 `Assets<TerrainMaterial>::get_mut` 写入。
///
/// # High-level Mechanism
/// `advance_time_of_day` 在 `Playing + Auto` 下以 `dt / 720s` 推进 `phase`，随后 `.chain()` 触发
/// `sync_time_of_day_lighting` 同步主平行光、晴空背景色、大气雾与地形 Uniform；太阳在地平线以下零照度死区无感切换至月光方向，彻底避免阴影跳变。
pub struct DayNightPlugin;

impl Plugin for DayNightPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<TimeOfDay>()
            .add_systems(Startup, setup_lighting)
            .add_systems(
                Update,
                (
                    sync_shadow_distance_on_view_config.run_if(resource_changed::<ViewConfig>),
                    advance_time_of_day,
                    sync_time_of_day_lighting,
                )
                    .chain()
                    .after(crate::camera::ClientStep::Menu),
            )
            .add_systems(
                Update,
                sync_handheld_light.after(crate::camera::ClientStep::Edit),
            );
    }
}

/// 客户端实时昼夜状态（模式 + 归一化循环相位）。
///
/// # Why / Purpose
/// 同时承载玩家设置挡位（`Auto / Dawn / Day / Sunset / Night`）与连续相位 `phase ∈ [0.0, 1.0)`：
/// `0.00 = Midnight`、`0.25 = Dawn`、`0.50 = Noon`、`0.75 = Sunset`。
///
/// # Requires / Pitfalls
/// - 切换固定挡位应调用 [`TimeOfDay::set_mode`] 以同步跳转目标规范相位；`Auto` 模式会从当前相位无缝继续推进。
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct TimeOfDay {
    pub mode: TimeMode,
    pub phase: f32,
}

impl TimeOfDay {
    #[inline]
    #[must_use]
    pub const fn canonical_phase(mode: TimeMode) -> f32 {
        match mode {
            TimeMode::Auto => AUTO_INITIAL_PHASE,
            TimeMode::Dawn => DAWN_PHASE,
            TimeMode::Day => DAY_PHASE,
            TimeMode::Sunset => SUNSET_PHASE,
            TimeMode::Night => NIGHT_PHASE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn new(mode: TimeMode) -> Self {
        Self {
            mode,
            phase: Self::canonical_phase(mode),
        }
    }

    /// 切换昼夜模式；固定时段同步重置到规范相位，`Auto` 则沿当前相位平滑续行。
    #[inline]
    pub fn set_mode(&mut self, mode: TimeMode) {
        self.mode = mode;
        self.phase = match mode {
            TimeMode::Auto => normalize_phase(self.phase),
            _ => Self::canonical_phase(mode),
        };
    }
}

impl Default for TimeOfDay {
    fn default() -> Self {
        Self::new(TimeMode::default())
    }
}

/// 主平行日光/月光标记组件（挂接全场景级联阴影投射源）。
#[derive(Component)]
pub(crate) struct SunLight;

/// 玩家第一人称手持自发光点光源标记组件（仅在手持槽位为有效发光物质时点亮）。
#[derive(Component)]
pub(crate) struct HandheldLight;

#[derive(Debug, Clone, Copy)]
pub(crate) struct LightingSample {
    pub(crate) illuminance: f32,
    pub(crate) sun_color: Color,
    pub(crate) sun_rotation: Quat,
    pub(crate) sky_color: Color,
    pub(crate) sky_ambient: Vec4,
    pub(crate) cave_ambient: Vec4,
}

#[derive(Clone, Copy)]
struct LightingKeyframe {
    phase: f32,
    sky_color: Color,
    light_color: Color,
    sky_ambient: Vec4,
    cave_ambient: Vec4,
}

const NIGHT_LIGHT_COLOR: Color = Color::srgb(0.55, 0.68, 1.0);
const NOON_LIGHT_COLOR: Color = Color::srgb(1.0, 0.97, 0.92);

const KEYFRAMES: &[LightingKeyframe] = &[
    LightingKeyframe {
        phase: 0.00,
        sky_color: NIGHT_SKY_COLOR,
        light_color: NIGHT_LIGHT_COLOR,
        sky_ambient: NIGHT_SKY_AMBIENT,
        cave_ambient: NIGHT_CAVE_AMBIENT,
    },
    LightingKeyframe {
        phase: 0.17,
        sky_color: Color::srgb(0.04, 0.055, 0.12),
        light_color: Color::srgb(0.58, 0.70, 1.0),
        sky_ambient: Vec4::new(0.042, 0.056, 0.100, 0.12),
        cave_ambient: NIGHT_CAVE_AMBIENT,
    },
    LightingKeyframe {
        phase: 0.215,
        sky_color: Color::srgb(0.24, 0.24, 0.42),
        light_color: Color::srgb(0.95, 0.62, 0.48),
        sky_ambient: Vec4::new(0.118, 0.120, 0.188, 0.34),
        cave_ambient: Vec4::new(0.013, 0.016, 0.023, 2.35),
    },
    LightingKeyframe {
        phase: 0.25,
        sky_color: Color::srgb(0.84, 0.62, 0.56),
        light_color: Color::srgb(1.0, 0.68, 0.42),
        sky_ambient: Vec4::new(0.185, 0.165, 0.215, 0.58),
        cave_ambient: Vec4::new(0.014, 0.016, 0.023, 2.30),
    },
    LightingKeyframe {
        phase: 0.32,
        sky_color: Color::srgb(0.55, 0.73, 0.90),
        light_color: Color::srgb(1.0, 0.93, 0.84),
        sky_ambient: Vec4::new(0.225, 0.252, 0.305, 0.90),
        cave_ambient: DAY_CAVE_AMBIENT,
    },
    LightingKeyframe {
        phase: 0.50,
        sky_color: DAY_SKY_COLOR,
        light_color: NOON_LIGHT_COLOR,
        sky_ambient: DAY_SKY_AMBIENT,
        cave_ambient: DAY_CAVE_AMBIENT,
    },
    LightingKeyframe {
        phase: 0.68,
        sky_color: Color::srgb(0.62, 0.72, 0.86),
        light_color: Color::srgb(1.0, 0.90, 0.76),
        sky_ambient: Vec4::new(0.225, 0.238, 0.285, 0.88),
        cave_ambient: DAY_CAVE_AMBIENT,
    },
    LightingKeyframe {
        phase: 0.75,
        sky_color: Color::srgb(0.82, 0.48, 0.38),
        light_color: Color::srgb(1.0, 0.56, 0.30),
        sky_ambient: Vec4::new(0.195, 0.145, 0.185, 0.55),
        cave_ambient: Vec4::new(0.014, 0.016, 0.023, 2.30),
    },
    LightingKeyframe {
        phase: 0.785,
        sky_color: Color::srgb(0.22, 0.20, 0.38),
        light_color: Color::srgb(0.85, 0.55, 0.62),
        sky_ambient: Vec4::new(0.112, 0.110, 0.178, 0.30),
        cave_ambient: Vec4::new(0.013, 0.016, 0.023, 2.35),
    },
    LightingKeyframe {
        phase: 0.83,
        sky_color: Color::srgb(0.04, 0.055, 0.12),
        light_color: Color::srgb(0.58, 0.70, 1.0),
        sky_ambient: Vec4::new(0.042, 0.056, 0.100, 0.12),
        cave_ambient: NIGHT_CAVE_AMBIENT,
    },
    LightingKeyframe {
        phase: 1.00,
        sky_color: NIGHT_SKY_COLOR,
        light_color: NIGHT_LIGHT_COLOR,
        sky_ambient: NIGHT_SKY_AMBIENT,
        cave_ambient: NIGHT_CAVE_AMBIENT,
    },
];

#[inline]
fn normalize_phase(phase: f32) -> f32 {
    if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        AUTO_INITIAL_PHASE
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_linear_color(a: Color, b: Color, t: f32) -> Color {
    let la = a.to_linear();
    let lb = b.to_linear();
    Color::LinearRgba(LinearRgba::new(
        la.red + (lb.red - la.red) * t,
        la.green + (lb.green - la.green) * t,
        la.blue + (lb.blue - la.blue) * t,
        1.0,
    ))
}

/// 按规范化昼夜相位 `phase ∈ [0.0, 1.0)` 计算主光源、晴空背景色、大气雾与地形环境光参数。
///
/// 在地平线以下零照度死区 (`sun_sin = -0.14`) 完成太阳向月亮的阴影方向交接，
/// 确保全周期切换零阴影闪烁；同时提高晴空 `Noon` 照度至 HDR Bloom 阈值之下避免白昼泛光。
#[must_use]
pub(crate) fn sample_lighting(phase: f32) -> LightingSample {
    let p = normalize_phase(phase);

    let seg_idx = KEYFRAMES
        .windows(2)
        .position(|w| p <= w[1].phase)
        .unwrap_or(KEYFRAMES.len() - 2);
    let a = KEYFRAMES[seg_idx];
    let b = KEYFRAMES[seg_idx + 1];
    let span = (b.phase - a.phase).max(1e-5);
    let raw_t = ((p - a.phase) / span).clamp(0.0, 1.0);
    let t = raw_t * raw_t * (3.0 - 2.0 * raw_t);

    let sky_color = lerp_linear_color(a.sky_color, b.sky_color, t);
    let sun_color = lerp_linear_color(a.light_color, b.light_color, t);
    let sky_ambient = a.sky_ambient.lerp(b.sky_ambient, t);
    let cave_ambient = a.cave_ambient.lerp(b.cave_ambient, t);

    let theta = (p - DAWN_PHASE) * TAU;
    let sun_sin = theta.sin();
    let (illuminance, sun_rotation) = if sun_sin >= -0.14 {
        let sun_fade = smoothstep(-0.14, -0.01, sun_sin);
        let day_arc = sun_sin.max(0.0);
        let lux_curve = day_arc * (1.6 - 0.6 * day_arc);
        let pitch_curve = day_arc * (1.4 - 0.4 * day_arc);
        let sun_lux = (2_400.0 + 11_400.0 * lux_curve) * sun_fade;
        let t_day = ((p - DAWN_PHASE) / 0.50).clamp(-0.08, 1.08);
        let pitch = -0.20 - 0.58 * pitch_curve;
        let yaw = 1.15 - 3.34 * t_day;
        (sun_lux, Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0))
    } else {
        let moon_fade = smoothstep(-0.14, -0.32, sun_sin);
        let moon_arc = ((-sun_sin - 0.14) / 0.86).clamp(0.0, 1.0);
        let moon_curve = moon_arc * (1.4 - 0.4 * moon_arc);
        let moon_lux = (400.0 + 700.0 * moon_curve) * moon_fade;
        let night_frac = ((p - SUNSET_PHASE).rem_euclid(1.0) / 0.50).clamp(0.0, 1.0);
        let pitch = -0.26 - 0.36 * moon_curve;
        let yaw = 0.85 + 3.00 * night_frac;
        (moon_lux, Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0))
    };

    LightingSample {
        illuminance,
        sun_color,
        sun_rotation,
        sky_color,
        sky_ambient,
        cave_ambient,
    }
}

pub(crate) fn setup_lighting(
    mut commands: Commands,
    view_config: Res<ViewConfig>,
    time_of_day: Option<Res<TimeOfDay>>,
) {
    let shadow_dist = view_config.shadow_max_distance();
    let tod = time_of_day.as_deref().copied().unwrap_or_default();
    let sample = sample_lighting(tod.phase);

    commands.spawn((
        SunLight,
        DirectionalLight {
            illuminance: sample.illuminance,
            color: sample.sun_color,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(sample.sun_rotation),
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

fn sync_shadow_distance_on_view_config(
    view_config: Res<ViewConfig>,
    mut last_dist: Local<Option<f32>>,
    mut sun: Query<&mut CascadeShadowConfig, With<SunLight>>,
) {
    let shadow_dist = view_config.shadow_max_distance();
    if *last_dist == Some(shadow_dist) {
        return;
    }
    *last_dist = Some(shadow_dist);
    let next_cfg = CascadeShadowConfigBuilder {
        first_cascade_far_bound: 14.0,
        maximum_distance: shadow_dist,
        ..default()
    }
    .build();
    for mut cfg in &mut sun {
        if cfg.bounds != next_cfg.bounds {
            *cfg = next_cfg.clone();
        }
    }
}

pub(crate) fn advance_time_of_day(
    time: Res<Time>,
    menu: Option<Res<PauseMenuState>>,
    mut time_of_day: ResMut<TimeOfDay>,
) {
    if time_of_day.mode != TimeMode::Auto {
        return;
    }
    let playing = menu.as_deref().is_some_and(PauseMenuState::is_playing);
    if !playing {
        return;
    }
    let dt = time.delta_secs();
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }
    time_of_day.phase = normalize_phase(time_of_day.phase + dt / DAY_CYCLE_SECONDS);
}

pub(crate) fn sync_time_of_day_lighting(
    mut time_of_day: ResMut<TimeOfDay>,
    mut last_synced: Local<Option<(TimeMode, f32)>>,
    mut clear_color: Option<ResMut<ClearColor>>,
    mut sun: Query<(&mut DirectionalLight, &mut Transform), With<SunLight>>,
    mut fog: Query<&mut DistanceFog, With<FlyCamera>>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    if time_of_day.mode != TimeMode::Auto {
        let canonical = TimeOfDay::canonical_phase(time_of_day.mode);
        if (time_of_day.phase - canonical).abs() > 1e-6 {
            time_of_day.phase = canonical;
        }
    } else {
        time_of_day.phase = normalize_phase(time_of_day.phase);
    }

    let phase = time_of_day.phase;
    if let Some((prev_mode, prev_phase)) = *last_synced {
        let delta = (phase - prev_phase).abs();
        let wrapped_delta = delta.min(1.0 - delta);
        if prev_mode == time_of_day.mode && wrapped_delta < PHASE_SYNC_EPSILON {
            return;
        }
    }
    *last_synced = Some((time_of_day.mode, phase));

    let sample = sample_lighting(phase);
    if let Some(clear) = clear_color.as_deref_mut() {
        clear.0 = sample.sky_color;
    }
    for (mut dir_light, mut tf) in &mut sun {
        dir_light.illuminance = sample.illuminance;
        dir_light.color = sample.sun_color;
        tf.rotation = sample.sun_rotation;
    }
    for mut dist_fog in &mut fog {
        dist_fog.color = sample.sky_color;
    }
    if let Some(globals) = terrain_globals.as_deref_mut() {
        let u = &globals.uniform;
        let sky_changed = u.sky_ambient_color.distance_squared(sample.sky_ambient) > 1e-8;
        let cave_changed = u.cave_ambient_color.distance_squared(sample.cave_ambient) > 1e-8;
        if sky_changed || cave_changed {
            globals.set_ambient(sample.sky_ambient, sample.cave_ambient);
        }
    }
}

pub(crate) fn active_held_emissive_light(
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

pub(crate) fn sync_handheld_light(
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

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use world::ContentRegistry;

    use super::*;
    use crate::menu::GameMode;

    fn assert_color_near(actual: Color, expected: Color) {
        let a = actual.to_linear();
        let b = expected.to_linear();
        let diff = (a.red - b.red).abs() + (a.green - b.green).abs() + (a.blue - b.blue).abs();
        assert!(diff < 1e-4, "color mismatch: actual={a:?}, expected={b:?}");
    }

    #[test]
    fn astronomical_curve_is_continuous_and_balanced_across_cycle() {
        let midnight = sample_lighting(NIGHT_PHASE);
        let dawn = sample_lighting(DAWN_PHASE);
        let morning = sample_lighting(AUTO_INITIAL_PHASE);
        let noon = sample_lighting(DAY_PHASE);
        let sunset = sample_lighting(SUNSET_PHASE);
        let wrap = sample_lighting(0.9999);

        // 1. 边界连续性：0.9999 与 0.0000 无突跳。
        assert!((wrap.illuminance - midnight.illuminance).abs() < 2.0);
        assert!(wrap.sky_ambient.distance(midnight.sky_ambient) < 0.005);

        // 2. 日照峰值递进关系：Midnight < Dawn/Sunset < Morning < Noon。
        assert!((midnight.illuminance - 1_100.0).abs() < 1.0);
        assert!(dawn.illuminance > midnight.illuminance && dawn.illuminance < noon.illuminance);
        assert!(morning.illuminance >= 9_000.0 && morning.illuminance < noon.illuminance);
        assert!(sunset.illuminance > midnight.illuminance && sunset.illuminance < noon.illuminance);
        assert!((noon.illuminance - 13_800.0).abs() < 1.0);
        assert_color_near(noon.sky_color, DAY_SKY_COLOR);
        assert_color_near(midnight.sky_color, NIGHT_SKY_COLOR);

        // 3. 夜空天光略高于深洞穴底光，且保持各自配置基线。
        assert!(
            midnight.sky_ambient.x > midnight.cave_ambient.x
                && midnight.sky_ambient.z > midnight.cave_ambient.z
        );
        assert!(midnight.sky_ambient.distance(NIGHT_SKY_AMBIENT) < 1e-5);
        assert!(midnight.cave_ambient.distance(NIGHT_CAVE_AMBIENT) < 1e-5);
        assert!(noon.sky_ambient.distance(DAY_SKY_AMBIENT) < 1e-5);
        assert!(noon.cave_ambient.distance(DAY_CAVE_AMBIENT) < 1e-5);

        // 4. 日出/日落暖色调 vs 正午清朗日光 vs 子夜冷月光。
        let dawn_sun = dawn.sun_color.to_linear();
        let sunset_sun = sunset.sun_color.to_linear();
        let night_moon = midnight.sun_color.to_linear();
        assert!(dawn_sun.red > dawn_sun.blue);
        assert!(sunset_sun.red > sunset_sun.blue);
        assert!(night_moon.blue > night_moon.red);

        // 5. 全周期任意相邻千分之一相位间隔无突变跳峰，且太阳/月光束始终从天空向下照射（严禁翻入地下）。
        let mut prev = sample_lighting(0.0);
        for i in 0..=1000 {
            let cur = sample_lighting(i as f32 / 1000.0);
            let light_dir = cur.sun_rotation * Vec3::NEG_Z;
            assert!(
                light_dir.y < -0.15,
                "主平行光在相位 step {i} 翻入地下向上照射: dir={light_dir:?}"
            );
            if i > 0 {
                assert!(
                    (cur.illuminance - prev.illuminance).abs() < 250.0,
                    "照度在相位 step {i} 发生突变: {} -> {}",
                    prev.illuminance,
                    cur.illuminance
                );
                assert!(cur.sky_ambient.distance(prev.sky_ambient) < 0.02);
            }
            prev = cur;
        }
    }

    #[test]
    fn auto_advances_only_while_playing_and_freezes_in_paused_and_title() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default())
            .init_resource::<TimeOfDay>()
            .init_resource::<PauseMenuState>()
            .add_systems(Update, advance_time_of_day);

        let initial_phase = app.world().resource::<TimeOfDay>().phase;
        assert_eq!(app.world().resource::<TimeOfDay>().mode, TimeMode::Auto);
        assert!((initial_phase - AUTO_INITIAL_PHASE).abs() < 1e-6);

        // Title 与 Paused 态均不得推进时间。
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Title;
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        assert!((app.world().resource::<TimeOfDay>().phase - initial_phase).abs() < 1e-6);

        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Paused;
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        assert!((app.world().resource::<TimeOfDay>().phase - initial_phase).abs() < 1e-6);

        // 切入 Playing：每帧 30s -> 推进 30 / 720。
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        let after_play = app.world().resource::<TimeOfDay>().phase;
        assert!((after_play - (initial_phase + 30.0 / DAY_CYCLE_SECONDS)).abs() < 1e-5);

        // 切到固定 Day 时冻结在 0.50。
        app.world_mut()
            .resource_mut::<TimeOfDay>()
            .set_mode(TimeMode::Day);
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        assert!((app.world().resource::<TimeOfDay>().phase - DAY_PHASE).abs() < 1e-6);
    }

    #[test]
    fn handheld_light_activates_only_on_emissive_held_material() {
        let content = Arc::new(ContentRegistry::builtin_core().clone());
        let mut app = App::new();
        app.init_resource::<ViewConfig>()
            .insert_resource(TimeOfDay::new(TimeMode::Day))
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

        // 3. 切换昼夜模式至 Night -> 月光、雾色与背景色联动切换。
        app.world_mut()
            .resource_mut::<TimeOfDay>()
            .set_mode(TimeMode::Night);
        app.update();
        let night_sun = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<&DirectionalLight, With<SunLight>>();
            q.single(world).unwrap().illuminance
        };
        assert!((900.0..1_300.0).contains(&night_sun));
        assert_color_near(app.world().resource::<ClearColor>().0, NIGHT_SKY_COLOR);
    }

    #[test]
    fn auto_time_of_day_updates_shader_buffer_without_mutating_terrain_material() {
        use bevy::asset::AssetEvent;
        use bevy::render::storage::ShaderBuffer;

        use crate::material::{
            SharedTerrainMaterial, SharedTerrainUniformBuffer, TerrainExtension, TerrainGlobals,
            TerrainMaterial, TerrainUniform, flush_terrain_globals_system,
            new_terrain_uniform_buffer,
        };

        let mut app = App::new();
        app.init_resource::<ClearColor>()
            .init_resource::<TerrainGlobals>()
            .init_resource::<Assets<ShaderBuffer>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .init_resource::<Messages<AssetEvent<TerrainMaterial>>>()
            .insert_resource(TimeOfDay {
                mode: TimeMode::Auto,
                phase: 0.690,
            })
            .add_systems(Update, sync_time_of_day_lighting)
            .add_systems(PostUpdate, flush_terrain_globals_system);

        let buf_handle = app
            .world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .add(new_terrain_uniform_buffer(&TerrainUniform::default()));
        let mat_handle = app
            .world_mut()
            .resource_mut::<Assets<TerrainMaterial>>()
            .add(TerrainMaterial {
                base: StandardMaterial::default(),
                extension: TerrainExtension {
                    uniform: buf_handle.clone(),
                    ..default()
                },
            });
        app.insert_resource(SharedTerrainUniformBuffer(buf_handle.clone()));
        app.insert_resource(SharedTerrainMaterial(mat_handle));
        app.world_mut()
            .spawn((SunLight, DirectionalLight::default(), Transform::default()));

        // 连续推进 20 次黄昏斜坡相位：仅原地覆写 96 B ShaderBuffer，绝对不能标脏 TerrainMaterial。
        let mut last_sky = app
            .world()
            .resource::<TerrainGlobals>()
            .uniform
            .sky_ambient_color;
        let mut sky_updates = 0usize;
        for step in 0..20 {
            app.world_mut().resource_mut::<TimeOfDay>().phase = 0.690 + step as f32 * 0.002;
            app.update();
            let cur_sky = app
                .world()
                .resource::<TerrainGlobals>()
                .uniform
                .sky_ambient_color;
            if cur_sky.distance_squared(last_sky) > 1e-8 {
                sky_updates += 1;
                last_sky = cur_sky;
            }
            let buf = app
                .world()
                .resource::<Assets<ShaderBuffer>>()
                .get(&buf_handle)
                .unwrap();
            assert_eq!(buf.buffer_size(), 96);
            assert_eq!(&*buf.label, "terrain_globals");
        }
        assert!(
            sky_updates >= 10,
            "Auto 黄昏斜坡应连续更新环境光，实得 {sky_updates}"
        );

        let modified_mats = app
            .world()
            .resource::<Messages<AssetEvent<TerrainMaterial>>>()
            .iter_current_update_messages()
            .filter(|ev| matches!(ev, AssetEvent::Modified { .. }))
            .count();
        assert_eq!(
            modified_mats, 0,
            "Auto 昼夜同步不得修改 Assets<TerrainMaterial>"
        );
    }

    #[test]
    fn cascade_shadow_distance_is_consistent_across_lod_toggles_at_same_view_distance() {
        let spawn_and_read_max_bound = |view_config: ViewConfig| -> f32 {
            let mut app = App::new();
            app.insert_resource(view_config)
                .insert_resource(TimeOfDay::new(TimeMode::Day))
                .add_systems(Startup, setup_lighting)
                .add_systems(
                    Update,
                    sync_shadow_distance_on_view_config.run_if(resource_changed::<ViewConfig>),
                );
            app.update();
            let world = app.world_mut();
            let mut q = world.query_filtered::<&CascadeShadowConfig, With<SunLight>>();
            *q.single(world).unwrap().bounds.last().unwrap()
        };

        let l0_256m = spawn_and_read_max_bound(ViewConfig {
            radius_chunks: 16,
            lod_max: 0,
            lod_quality: world::LodQuality::Medium,
        });
        let l1_256m = spawn_and_read_max_bound(ViewConfig {
            radius_chunks: 8,
            lod_max: 1,
            lod_quality: world::LodQuality::Medium,
        });
        assert_eq!(l0_256m, l1_256m);

        // 运行期切换 ViewConfig 也应同步更新 CascadeShadowConfig 上界。
        let mut app = App::new();
        app.insert_resource(ViewConfig {
            radius_chunks: 8,
            lod_max: 0,
            lod_quality: world::LodQuality::Medium,
        })
        .insert_resource(TimeOfDay::new(TimeMode::Day))
        .add_systems(Startup, setup_lighting)
        .add_systems(
            Update,
            sync_shadow_distance_on_view_config.run_if(resource_changed::<ViewConfig>),
        );
        app.update();
        app.world_mut().resource_mut::<ViewConfig>().lod_max = 3;
        app.update();
        let world = app.world_mut();
        let mut q = world.query_filtered::<&CascadeShadowConfig, With<SunLight>>();
        let max_bound = *q.single(world).unwrap().bounds.last().unwrap();
        assert!((max_bound - 240.0).abs() < 1e-3, "got {max_bound}");
    }
}
