use std::borrow::Cow;

use bevy::app::{TaskPoolOptions, TaskPoolThreadAssignmentPolicy};
use bevy::render::view::Msaa;
use storage::parse_seed_input;
use world::serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use world::{LodQuality, ThreadBudget, toml};

pub const MIN_WINDOW_WIDTH: u32 = 320;
pub const MAX_WINDOW_WIDTH: u32 = 7680;
pub const MIN_WINDOW_HEIGHT: u32 = 240;
pub const MAX_WINDOW_HEIGHT: u32 = 4320;

pub const DEFAULT_WINDOW_WIDTH: u32 = 1600;
pub const DEFAULT_WINDOW_HEIGHT: u32 = 900;

pub const MIN_MAX_FPS: u32 = 15;
pub const MAX_MAX_FPS: u32 = 1000;

/// 昼夜时间模式（`Auto` / `Dawn` / `Day` / `Sunset` / `Night`）。
///
/// 交互模式默认 `Auto`（自明亮上午 `phase = 0.34` 平滑推进 12 分钟完整昼夜循环）；
/// 独立基准二进制固定锁定 `Day`（正午 `phase = 0.50`）以保证帧率与画质 100% 可复现。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum TimeMode {
    #[default]
    Auto,
    Dawn,
    Day,
    Sunset,
    Night,
}

impl TimeMode {
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Dawn => "Dawn",
            Self::Day => "Day",
            Self::Sunset => "Sunset",
            Self::Night => "Night",
        }
    }

    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Auto => Self::Dawn,
            Self::Dawn => Self::Day,
            Self::Day => Self::Sunset,
            Self::Sunset => Self::Night,
            Self::Night => Self::Auto,
        }
    }
}

/// 3D 渲染缩放挡位（UI 始终按原生窗口分辨率绘制，仅 3D 主视角离屏缩放并双线性升采样）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderScale {
    Scale50,
    Scale75,
    Scale85,
    #[default]
    Scale100,
}

impl RenderScale {
    #[inline]
    #[must_use]
    pub const fn percent(self) -> u8 {
        match self {
            Self::Scale50 => 50,
            Self::Scale75 => 75,
            Self::Scale85 => 85,
            Self::Scale100 => 100,
        }
    }

    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Scale100 => Self::Scale85,
            Self::Scale85 => Self::Scale75,
            Self::Scale75 => Self::Scale50,
            Self::Scale50 => Self::Scale100,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_percent_exact(pct: u8) -> Option<Self> {
        match pct {
            50 => Some(Self::Scale50),
            75 => Some(Self::Scale75),
            85 => Some(Self::Scale85),
            100 => Some(Self::Scale100),
            _ => None,
        }
    }
}

impl Serialize for RenderScale {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.percent())
    }
}

impl<'de> Deserialize<'de> for RenderScale {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RenderScaleVisitor;

        impl de::Visitor<'_> for RenderScaleVisitor {
            type Value = RenderScale;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a render scale percentage (50, 75, 85, or 100)")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u8::try_from(v)
                    .ok()
                    .and_then(RenderScale::from_percent_exact)
                    .ok_or_else(|| {
                        E::custom(format!(
                            "render_scale 值 '{v}' 无效（仅支持 50、75、85 或 100）"
                        ))
                    })
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u8::try_from(v)
                    .ok()
                    .and_then(RenderScale::from_percent_exact)
                    .ok_or_else(|| {
                        E::custom(format!(
                            "render_scale 值 '{v}' 无效（仅支持 50、75、85 或 100）"
                        ))
                    })
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if !v.is_finite() || v.fract() != 0.0 || !(0.0..=255.0).contains(&v) {
                    return Err(E::custom(format!(
                        "render_scale 值 '{v}' 无效（仅支持 50、75、85 或 100）"
                    )));
                }
                RenderScale::from_percent_exact(v as u8).ok_or_else(|| {
                    E::custom(format!(
                        "render_scale 值 '{v}' 无效（仅支持 50、75、85 或 100）"
                    ))
                })
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_render_scale_str(v).map_err(E::custom)
            }
        }

        deserializer.deserialize_any(RenderScaleVisitor)
    }
}

/// 唯一权威的字符串 `render_scale` 解析与校验函数（支持 `50`/`75`/`85`/`100` 及可选 `%` 后缀）。
pub fn parse_render_scale_str(raw: &str) -> Result<RenderScale, String> {
    let trimmed = raw.trim();
    let digits = trimmed.strip_suffix('%').unwrap_or(trimmed).trim();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "render_scale 参数 '{raw}' 无效（仅支持 50、75、85 或 100）"
        ));
    }
    let pct: u8 = digits
        .parse()
        .map_err(|_| format!("render_scale 参数 '{raw}' 超出范围（仅支持 50、75、85、100）"))?;
    RenderScale::from_percent_exact(pct)
        .ok_or_else(|| format!("render_scale 参数 '{raw}' 无效（仅支持 50、75、85 或 100）"))
}

/// 解析 CLI `--render-scale <50|75|85|100>` 参数（支持可选 `%` 后缀，与 `settings.toml` 复用同一校验口径）。
pub fn parse_render_scale_arg(raw: &str) -> Result<RenderScale, String> {
    parse_render_scale_str(raw).map_err(|err| format!("--render-scale: {err}"))
}

/// 3D 抗锯齿模式（`Off` / `SMAA High` / `TAA + RCAS (0.6)` / `MSAA 2x` / `MSAA 4x`，默认 `SMAA High`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(crate = "world::serde")]
pub enum AntiAliasing {
    #[serde(rename = "off")]
    Off,
    #[default]
    #[serde(rename = "smaa")]
    Smaa,
    #[serde(rename = "taa")]
    Taa,
    #[serde(rename = "msaa_2x")]
    Msaa2x,
    #[serde(rename = "msaa_4x")]
    Msaa4x,
}

impl<'de> Deserialize<'de> for AntiAliasing {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        parse_anti_aliasing_str(&raw).map_err(de::Error::custom)
    }
}

impl AntiAliasing {
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Smaa => "SMAA High",
            Self::Taa => "TAA + RCAS (0.6)",
            Self::Msaa2x => "MSAA 2x",
            Self::Msaa4x => "MSAA 4x",
        }
    }

    #[inline]
    #[must_use]
    pub const fn cli_tag(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Smaa => "smaa",
            Self::Taa => "taa",
            Self::Msaa2x => "2x",
            Self::Msaa4x => "4x",
        }
    }

    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::Smaa,
            Self::Smaa => Self::Taa,
            Self::Taa => Self::Msaa2x,
            Self::Msaa2x => Self::Msaa4x,
            Self::Msaa4x => Self::Off,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_bevy_msaa(self) -> Msaa {
        match self {
            Self::Off | Self::Smaa | Self::Taa => Msaa::Off,
            Self::Msaa2x => Msaa::Sample2,
            Self::Msaa4x => Msaa::Sample4,
        }
    }
}

/// 唯一权威的 `anti_aliasing` 字符串解析与校验函数（大小写不敏感，CLI `--aa` 与 `settings.toml` 共用）。
pub fn parse_anti_aliasing_str(raw: &str) -> Result<AntiAliasing, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(AntiAliasing::Off),
        "smaa" => Ok(AntiAliasing::Smaa),
        "taa" => Ok(AntiAliasing::Taa),
        "2x" | "msaa2x" | "msaa_2x" => Ok(AntiAliasing::Msaa2x),
        "4x" | "msaa4x" | "msaa_4x" => Ok(AntiAliasing::Msaa4x),
        _ => Err(format!(
            "anti_aliasing 参数 '{raw}' 无效（仅支持 off、smaa、taa、2x 或 4x）"
        )),
    }
}

/// 解析 CLI `--aa <off|smaa|taa|2x|4x>` 参数（与 `settings.toml` 复用同一校验口径）。
pub fn parse_anti_aliasing_arg(raw: &str) -> Result<AntiAliasing, String> {
    parse_anti_aliasing_str(raw).map_err(|err| format!("--aa: {err}"))
}

/// 唯一权威的 `lod_quality` 字符串解析与校验函数（大小写不敏感，CLI `--lod-quality` 与 `settings.toml` 共用）。
pub fn parse_lod_quality_str(raw: &str) -> Result<LodQuality, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Ok(LodQuality::Low),
        "med" | "medium" => Ok(LodQuality::Medium),
        "high" => Ok(LodQuality::High),
        _ => Err(format!(
            "lod_quality 参数 '{raw}' 无效（应为 low / med / medium / high）"
        )),
    }
}

/// 解析 CLI `--lod-quality <low|med|high>` 参数（与 `settings.toml` 复用同一校验口径）。
pub fn parse_lod_quality_arg(raw: &str) -> Result<LodQuality, String> {
    parse_lod_quality_str(raw).map_err(|err| format!("--lod-quality: {err}"))
}

/// 计算实际 3D 内部渲染像素尺寸（缩放挡位 `< 100%` 时对齐偶数像素并保底 `>= 320x240`）。
#[must_use]
pub fn scaled_3d_size(window_physical: (u32, u32), scale: RenderScale) -> (u32, u32) {
    let base_w = window_physical.0.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH);
    let base_h = window_physical
        .1
        .clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT);
    if scale == RenderScale::Scale100 {
        return (base_w, base_h);
    }
    let pct = u32::from(scale.percent());
    let round_even = |raw: u32, base: u32, min_val: u32| -> u32 {
        let even = ((raw + 1) & !1).clamp(min_val, base.max(min_val));
        if even & 1 == 1 && even > min_val {
            even - 1
        } else {
            even
        }
    };
    let raw_w = (base_w * pct + 50) / 100;
    let raw_h = (base_h * pct + 50) / 100;
    (
        round_even(raw_w, base_w, MIN_WINDOW_WIDTH),
        round_even(raw_h, base_h, MIN_WINDOW_HEIGHT),
    )
}

#[inline]
const fn clamp_max_fps(fps: u32) -> u32 {
    if fps < MIN_MAX_FPS {
        MIN_MAX_FPS
    } else if fps > MAX_MAX_FPS {
        MAX_MAX_FPS
    } else {
        fps
    }
}

/// 独立于垂直同步的最大帧率上限（`None` 表示不限帧 `Unlimited`）。
///
/// 菜单预设循环为 `Unlimited -> 60 -> 90 -> 120 -> 165 -> Unlimited`，
/// CLI `--max-fps <off|60|90|120|165|N>` 支持 `15..=1000` 任意整数或 `off` / `unlimited`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MaxFps(Option<u32>);

impl MaxFps {
    pub const UNLIMITED: Self = Self(None);

    #[inline]
    #[must_use]
    pub const fn from_option(fps: Option<u32>) -> Self {
        match fps {
            None => Self(None),
            Some(v) => Self(Some(clamp_max_fps(v))),
        }
    }

    #[inline]
    #[must_use]
    pub const fn value(self) -> Option<u32> {
        match self.0 {
            None => None,
            Some(fps) => Some(clamp_max_fps(fps)),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_capped(self) -> bool {
        self.0.is_some()
    }

    #[must_use]
    pub fn config_value_string(self) -> String {
        match self.0 {
            None => "unlimited".to_owned(),
            Some(fps) => clamp_max_fps(fps).to_string(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn clamped(self) -> Self {
        Self::from_option(self.0)
    }

    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self.0 {
            None => Self(Some(60)),
            Some(fps) if fps < 60 => Self(Some(60)),
            Some(60) => Self(Some(90)),
            Some(fps) if fps < 90 => Self(Some(90)),
            Some(90) => Self(Some(120)),
            Some(fps) if fps < 120 => Self(Some(120)),
            Some(120) => Self(Some(165)),
            Some(fps) if fps < 165 => Self(Some(165)),
            Some(_) => Self(None),
        }
    }

    #[must_use]
    pub fn label(self) -> Cow<'static, str> {
        match self.0 {
            None => Cow::Borrowed("Unlimited"),
            Some(60) => Cow::Borrowed("60 FPS"),
            Some(90) => Cow::Borrowed("90 FPS"),
            Some(120) => Cow::Borrowed("120 FPS"),
            Some(165) => Cow::Borrowed("165 FPS"),
            Some(fps) => Cow::Owned(format!("{fps} FPS")),
        }
    }
}

impl Serialize for MaxFps {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            None => serializer.serialize_str("unlimited"),
            Some(fps) => serializer.serialize_u32(clamp_max_fps(fps)),
        }
    }
}

/// 唯一权威的整数帧率上限校验函数（CLI 与 `settings.toml` 共用）。
pub fn validate_max_fps_u32(fps: u32) -> Result<MaxFps, String> {
    if !(MIN_MAX_FPS..=MAX_MAX_FPS).contains(&fps) {
        return Err(format!(
            "max_fps 值 '{fps}' 超出范围（仅支持 off/unlimited 或 {MIN_MAX_FPS}..={MAX_MAX_FPS}）"
        ));
    }
    Ok(MaxFps(Some(fps)))
}

/// 唯一权威的字符串 `max_fps` 解析与校验函数（支持 `off`/`unlimited`/`none` 与 `15..=1000`）。
pub fn parse_max_fps_str(raw: &str) -> Result<MaxFps, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("unlimited")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok(MaxFps::UNLIMITED);
    }
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "max_fps 参数 '{raw}' 无效（仅支持 off/unlimited 或 {MIN_MAX_FPS}..={MAX_MAX_FPS}）"
        ));
    }
    let fps: u32 = trimmed.parse().map_err(|_| {
        format!(
            "max_fps 参数 '{raw}' 超出范围（仅支持 off/unlimited 或 {MIN_MAX_FPS}..={MAX_MAX_FPS}）"
        )
    })?;
    validate_max_fps_u32(fps)
}

/// 唯一权威的 TOML `max_fps` 值解析与校验函数（复用 [`validate_max_fps_u32`] 与 [`parse_max_fps_str`]）。
///
/// 拒绝 `0`、负数、越界整数、浮点数、非法字符串及布尔/数组/表等错误类型。
pub fn parse_max_fps_toml_value(value: &toml::Value) -> Result<MaxFps, String> {
    match value {
        toml::Value::Integer(v) => {
            let fps = u32::try_from(*v).map_err(|_| {
                format!(
                    "max_fps 值 '{v}' 超出范围（仅支持 off/unlimited 或 {MIN_MAX_FPS}..={MAX_MAX_FPS}）"
                )
            })?;
            validate_max_fps_u32(fps)
        }
        toml::Value::String(s) => parse_max_fps_str(s),
        other => Err(format!(
            "max_fps 值 '{other}' 类型无效（仅支持 off/unlimited 或 {MIN_MAX_FPS}..={MAX_MAX_FPS} 整数）"
        )),
    }
}

impl<'de> Deserialize<'de> for MaxFps {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = toml::Value::deserialize(deserializer)?;
        parse_max_fps_toml_value(&raw).map_err(de::Error::custom)
    }
}

/// 解析 CLI `--max-fps <off|60|90|120|165|N>` 参数（与 `settings.toml` 复用同一校验口径）。
pub fn parse_max_fps_arg(raw: &str) -> Result<MaxFps, String> {
    parse_max_fps_str(raw).map_err(|err| format!("--max-fps: {err}"))
}

/// 唯一权威的窗口宽度范围校验函数（CLI `--resolution` 与 `settings.toml` 共用）。
pub fn validate_window_width(width: u32) -> Result<u32, String> {
    if !(MIN_WINDOW_WIDTH..=MAX_WINDOW_WIDTH).contains(&width) {
        return Err(format!(
            "window_width 值 '{width}' 超出范围（要求 {MIN_WINDOW_WIDTH}..={MAX_WINDOW_WIDTH}）"
        ));
    }
    Ok(width)
}

/// 唯一权威的窗口高度范围校验函数（CLI `--resolution` 与 `settings.toml` 共用）。
pub fn validate_window_height(height: u32) -> Result<u32, String> {
    if !(MIN_WINDOW_HEIGHT..=MAX_WINDOW_HEIGHT).contains(&height) {
        return Err(format!(
            "window_height 值 '{height}' 超出范围（要求 {MIN_WINDOW_HEIGHT}..={MAX_WINDOW_HEIGHT}）"
        ));
    }
    Ok(height)
}

/// 解析 CLI `--resolution <WxH>` 参数（支持大小写 `x`/`X` 并校验物理像素范围）。
pub fn parse_resolution_arg(raw: &str) -> Result<(u32, u32), String> {
    let trimmed = raw.trim();
    let Some((w_str, h_str)) = trimmed.split_once(['x', 'X']) else {
        return Err(format!(
            "--resolution 参数 '{raw}' 无效（应为 <W>x<H>，例如 1920x1080）"
        ));
    };
    if w_str.is_empty()
        || h_str.is_empty()
        || !w_str.bytes().all(|b| b.is_ascii_digit())
        || !h_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "--resolution 参数 '{raw}' 无效（宽高必须为正整数）"
        ));
    }
    let width: u32 = w_str
        .parse()
        .map_err(|e| format!("--resolution 宽度 '{w_str}' 无效: {e}"))?;
    let height: u32 = h_str
        .parse()
        .map_err(|e| format!("--resolution 高度 '{h_str}' 无效: {e}"))?;
    validate_window_width(width).map_err(|err| format!("--resolution '{raw}': {err}"))?;
    validate_window_height(height).map_err(|err| format!("--resolution '{raw}': {err}"))?;
    Ok((width, height))
}

/// CLI `--repro-pose <x,y,z,yaw,pitch>` 解析后的可复现相机位姿。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReproPose {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

/// 解析 `--repro-pose <x,y,z,yaw,pitch>`（5 个有限浮点数，俯仰角自动夹紧至安全视角范围）。
pub fn parse_repro_pose_arg(raw: &str) -> Result<ReproPose, String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 5 {
        return Err(format!(
            "--repro-pose 参数 '{raw}' 无效（应为 x,y,z,yaw,pitch，共 5 个逗号分隔数字）"
        ));
    }
    let mut vals = [0.0_f32; 5];
    for (i, part) in parts.iter().enumerate() {
        let v: f32 = part
            .parse()
            .map_err(|e| format!("--repro-pose 第 {} 项 '{}' 解析失败: {e}", i + 1, part))?;
        if !v.is_finite() {
            return Err(format!("--repro-pose 第 {} 项必须为有限数字", i + 1));
        }
        vals[i] = v;
    }
    Ok(ReproPose {
        pos: [vals[0], vals[1], vals[2]],
        yaw: vals[3],
        pitch: vals[4].clamp(-1.55, 1.55),
    })
}

/// 解析 CLI `--seed <seed>` 参数（支持 `0x` 十六进制、十进制或文本）。
pub fn parse_cli_seed_arg(raw: &str) -> Result<u64, String> {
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

/// 将统一线程预算转换为 Bevy `TaskPoolOptions`（客户端与独立基准共享同一配额契约）。
#[must_use]
pub fn build_task_pool_options(budget: ThreadBudget) -> TaskPoolOptions {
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
