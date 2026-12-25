use std::borrow::Cow;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
#[cfg(windows)]
use std::thread;
use std::time::Duration;

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::prelude::*;
use bevy::render::view::Msaa;
use bevy::render::{Extract, ExtractSchedule, RenderApp};
use bevy::ui::UiScale;
use bevy::window::{
    Monitor, MonitorSelection, OnMonitor, PresentMode, PrimaryMonitor, PrimaryWindow, WindowMode,
    WindowPosition,
};
use bevy_framepace::{FramepaceSettings, FrametimeLimit, Limiter};
use world::serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use world::toml;
use world::{LodQuality, MAX_LOD_LEVEL};

use crate::camera::{CameraPostStartupSync, ClientStep, RenderScalePresenter, ViewConfig};
use crate::data_paths::LocalDataPaths;
pub use crate::data_paths::SETTINGS_FILE_NAME;
use crate::menu::{MenuBgMode, MenuStep, PauseMenuState};

const SETTINGS_TMP_FILE_NAME: &str = "settings.toml.tmp";

pub const MIN_WINDOW_WIDTH: u32 = 320;
pub const MAX_WINDOW_WIDTH: u32 = 7680;
pub const MIN_WINDOW_HEIGHT: u32 = 240;
pub const MAX_WINDOW_HEIGHT: u32 = 4320;

pub const DEFAULT_WINDOW_WIDTH: u32 = 1600;
pub const DEFAULT_WINDOW_HEIGHT: u32 = 900;

pub const MIN_MAX_FPS: u32 = 15;
pub const MAX_MAX_FPS: u32 = 1000;
/// `settings.toml` 显式写入非法 `max_fps` 时的确定性安全回退上限（避免误配静默解限帧）。
pub const SAFE_INVALID_MAX_FPS_FALLBACK: u32 = 60;

const RESIZE_SAVE_DEBOUNCE: Duration = Duration::from_millis(400);
pub const UI_SCALE_REF_LOGICAL_HEIGHT: f32 = 680.0;
pub const MIN_ADAPTIVE_UI_SCALE: f32 = 0.55;

/// 昼夜时间模式（`Auto` / `Dawn` / `Day` / `Sunset` / `Night`）。
///
/// 交互模式默认 `Auto`（自明亮上午 `phase = 0.34` 平滑推进 12 分钟完整昼夜循环）；
/// `--bench-*` 基准测试固定锁定 `Day`（正午 `phase = 0.50`）以保证帧率与画质 100% 可复现。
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

/// 客户端显示模式（持久化至 `<data_root>/settings.toml`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(crate = "world::serde", rename_all = "lowercase")]
pub enum DisplayMode {
    Windowed,
    #[default]
    Borderless,
}

impl DisplayMode {
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Windowed => "Windowed",
            Self::Borderless => "Borderless",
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
                Ok(u8::try_from(v)
                    .ok()
                    .and_then(RenderScale::from_percent_exact)
                    .unwrap_or_default())
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(u8::try_from(v)
                    .ok()
                    .and_then(RenderScale::from_percent_exact)
                    .unwrap_or_default())
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                if !v.is_finite() {
                    return Ok(RenderScale::default());
                }
                let rounded = v.round();
                if (v - rounded).abs() > 1e-4 || !(0.0..=255.0).contains(&rounded) {
                    return Ok(RenderScale::default());
                }
                Ok(RenderScale::from_percent_exact(rounded as u8).unwrap_or_default())
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(parse_render_scale_arg(v).unwrap_or_default())
            }
        }

        deserializer.deserialize_any(RenderScaleVisitor)
    }
}

/// 解析 CLI `--render-scale <50|75|85|100>` 参数（支持可选 `%` 后缀）。
pub fn parse_render_scale_arg(raw: &str) -> Result<RenderScale, String> {
    let trimmed = raw.trim();
    let digits = trimmed.strip_suffix('%').unwrap_or(trimmed).trim();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "--render-scale 参数 '{raw}' 无效（仅支持 50、75、85 或 100）"
        ));
    }
    let pct: u8 = digits
        .parse()
        .map_err(|_| format!("--render-scale 参数 '{raw}' 超出范围（仅支持 50、75、85、100）"))?;
    RenderScale::from_percent_exact(pct)
        .ok_or_else(|| format!("--render-scale 参数 '{raw}' 无效（仅支持 50、75、85、100）"))
}

/// 3D 抗锯齿模式（`Off` / `SMAA High` / `TAA + RCAS (0.6)` / `MSAA 2x` / `MSAA 4x`，默认 `SMAA High`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(crate = "world::serde")]
pub enum AntiAliasing {
    #[serde(rename = "off")]
    Off,
    #[default]
    #[serde(rename = "smaa")]
    Smaa,
    #[serde(rename = "taa")]
    Taa,
    #[serde(rename = "msaa_2x", alias = "msaa2x", alias = "2x")]
    Msaa2x,
    #[serde(rename = "msaa_4x", alias = "msaa4x", alias = "4x")]
    Msaa4x,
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

/// 解析 CLI `--aa <off|smaa|taa|2x|4x>` 参数（大小写不敏感，兼容 `msaa2x`/`msaa_2x`/`msaa4x`/`msaa_4x`）。
pub fn parse_anti_aliasing_arg(raw: &str) -> Result<AntiAliasing, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(AntiAliasing::Off),
        "smaa" => Ok(AntiAliasing::Smaa),
        "taa" => Ok(AntiAliasing::Taa),
        "2x" | "msaa2x" | "msaa_2x" => Ok(AntiAliasing::Msaa2x),
        "4x" | "msaa4x" | "msaa_4x" => Ok(AntiAliasing::Msaa4x),
        _ => Err(format!(
            "--aa 参数 '{raw}' 无效（仅支持 off、smaa、taa、2x 或 4x）"
        )),
    }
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
    pub const SAFE_INVALID_FALLBACK: Self = Self(Some(SAFE_INVALID_MAX_FPS_FALLBACK));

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

    #[inline]
    #[must_use]
    pub fn to_framepace_limiter(self) -> Limiter {
        match self.0 {
            None => Limiter::Off,
            Some(fps) => Limiter::from_framerate(f64::from(clamp_max_fps(fps))),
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
/// 拒绝 `0`、负数、越界整数、浮点数、非法字符串及布尔/数组/表等错误类型，彻底消除静默夹紧与静默解限帧。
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

/// `settings.toml` 中 `max_fps` 字段的显式解析来源，避免按数值 60 误判合法配置与非法回退。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParsedMaxFpsField {
    Omitted,
    Valid(MaxFps),
    InvalidFallback,
}

#[inline]
pub(crate) fn limiter_eq(a: &Limiter, b: &Limiter) -> bool {
    match (a, b) {
        (Limiter::Auto, Limiter::Auto) | (Limiter::Off, Limiter::Off) => true,
        (Limiter::Manual(da), Limiter::Manual(db)) => da == db,
        _ => false,
    }
}

/// 跨世界全局用户设置（持久化至 `<data_root>/settings.toml`，加载时自动限幅）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(crate = "world::serde", default)]
pub struct UserSettings {
    pub display_mode: DisplayMode,
    pub window_width: u32,
    pub window_height: u32,
    pub render_scale: RenderScale,
    pub anti_aliasing: AntiAliasing,
    pub vsync: bool,
    pub max_fps: MaxFps,
    pub menu_bg_mode: MenuBgMode,
    pub sensitivity_scale: f32,
    pub lod_max: u8,
    pub lod_quality: LodQuality,
    #[serde(alias = "time_preset")]
    pub time_mode: TimeMode,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            display_mode: DisplayMode::Borderless,
            window_width: DEFAULT_WINDOW_WIDTH,
            window_height: DEFAULT_WINDOW_HEIGHT,
            render_scale: RenderScale::Scale100,
            anti_aliasing: AntiAliasing::default(),
            vsync: true,
            max_fps: MaxFps::UNLIMITED,
            menu_bg_mode: MenuBgMode::Live30Fps,
            sensitivity_scale: 1.0,
            lod_max: MAX_LOD_LEVEL,
            lod_quality: LodQuality::Medium,
            time_mode: TimeMode::Auto,
        }
    }
}

impl UserSettings {
    /// 对所有数值字段执行安全边界夹紧与非有限数兜底。
    #[must_use]
    pub fn clamped(mut self) -> Self {
        self.window_width = self.window_width.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH);
        self.window_height = self
            .window_height
            .clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT);
        self.sensitivity_scale = if self.sensitivity_scale.is_finite() {
            self.sensitivity_scale.clamp(
                PauseMenuState::MIN_SENSITIVITY_SCALE,
                PauseMenuState::MAX_SENSITIVITY_SCALE,
            )
        } else {
            1.0
        };
        self.lod_max = self.lod_max.clamp(1, MAX_LOD_LEVEL);
        self.max_fps = self.max_fps.clamped();
        self
    }

    /// 从 TOML 文本解析并返回所有配置告警；`max_fps` 与 CLI 复用同一校验口径：
    /// 省略 `max_fps` 键沿用默认 `Unlimited`，显式写入非法值时确定性回退至安全上限 `60 FPS` 且保留其余合法字段。
    #[must_use]
    pub fn from_toml_str_with_warnings(text: &str) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let mut table = match toml::from_str::<toml::Table>(text) {
            Ok(table) => table,
            Err(err) => {
                warnings.push(format!(
                    "解析 {SETTINGS_FILE_NAME} 失败（{err}），已回退默认设置"
                ));
                return (Self::default(), warnings);
            }
        };
        let max_fps_field = match table.remove("max_fps") {
            None => ParsedMaxFpsField::Omitted,
            Some(raw_max_fps) => match parse_max_fps_toml_value(&raw_max_fps) {
                Ok(valid) => ParsedMaxFpsField::Valid(valid),
                Err(reason) => {
                    warnings.push(format!(
                        "{SETTINGS_FILE_NAME} 中的 max_fps 配置无效（{reason}），已安全回退至 {SAFE_INVALID_MAX_FPS_FALLBACK} FPS"
                    ));
                    ParsedMaxFpsField::InvalidFallback
                }
            },
        };
        let settings = match toml::Value::Table(table).try_into::<Self>() {
            Ok(parsed) => {
                let mut normalized = parsed.clamped();
                match max_fps_field {
                    ParsedMaxFpsField::Omitted => {}
                    ParsedMaxFpsField::Valid(max_fps) => normalized.max_fps = max_fps,
                    ParsedMaxFpsField::InvalidFallback => {
                        normalized.max_fps = MaxFps::SAFE_INVALID_FALLBACK;
                    }
                }
                normalized
            }
            Err(err) => {
                warnings.push(format!(
                    "解析 {SETTINGS_FILE_NAME} 字段失败（{err}），已回退默认设置"
                ));
                let mut fallback = Self::default();
                if matches!(max_fps_field, ParsedMaxFpsField::InvalidFallback) {
                    fallback.max_fps = MaxFps::SAFE_INVALID_FALLBACK;
                }
                fallback
            }
        };
        (settings, warnings)
    }

    /// 从 TOML 文本解析；若存在非法 `max_fps` 或格式损坏则记录明确告警并安全回退且永不 panic。
    #[cfg(test)]
    #[must_use]
    pub fn from_toml_str_or_default(text: &str) -> Self {
        let (settings, warnings) = Self::from_toml_str_with_warnings(text);
        for msg in &warnings {
            warn!("{msg}");
            eprintln!("verdantor: warning: {msg}");
        }
        settings
    }

    /// 从指定 `settings.toml` 文件路径读取设置并返回告警列表（文件缺失视为首次启动，不产生告警）。
    #[must_use]
    pub fn load_or_default_from_path_with_warnings(path: &Path) -> (Self, Vec<String>) {
        match fs::read_to_string(path) {
            Ok(text) => Self::from_toml_str_with_warnings(&text),
            Err(err) if err.kind() == io::ErrorKind::NotFound => (Self::default(), Vec::new()),
            Err(err) => (
                Self::default(),
                vec![format!(
                    "读取 '{}' 失败（{err}），已回退默认设置",
                    path.display()
                )],
            ),
        }
    }

    /// 从 `<data_root>/settings.toml` 读取设置并返回告警列表（文件缺失视为首次启动，不产生告警）。
    #[cfg(test)]
    #[must_use]
    pub fn load_or_default_with_warnings(data_root: &Path) -> (Self, Vec<String>) {
        Self::load_or_default_from_path_with_warnings(&data_root.join(SETTINGS_FILE_NAME))
    }

    /// 从 `<data_root>/settings.toml` 读取设置；文件缺失或损坏时安全回退默认。
    #[cfg(test)]
    #[must_use]
    pub fn load_or_default(data_root: &Path) -> Self {
        let (settings, warnings) = Self::load_or_default_with_warnings(data_root);
        for msg in &warnings {
            warn!("{msg}");
            eprintln!("verdantor: warning: {msg}");
        }
        settings
    }

    /// 原子写入指定 `settings.toml` 文件路径（必要时自动创建父目录）。
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(SETTINGS_FILE_NAME);
        let tmp_name = if file_name == SETTINGS_FILE_NAME {
            SETTINGS_TMP_FILE_NAME.to_owned()
        } else {
            format!("{file_name}.tmp")
        };
        fs::create_dir_all(dir).map_err(|e| {
            format!(
                "Failed to create settings directory '{}': {e}",
                dir.display()
            )
        })?;
        let normalized = self.clone().clamped();
        let text = toml::to_string_pretty(&normalized)
            .map_err(|e| format!("Failed to serialize {file_name}: {e}"))?;
        write_atomic_file(dir, &tmp_name, file_name, text.as_bytes())
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
    }

    /// 原子写入 `<data_root>/settings.toml`（必要时自动创建父目录）。
    #[cfg(test)]
    pub fn save_to_dir(&self, data_root: &Path) -> Result<(), String> {
        self.save_to_path(&data_root.join(SETTINGS_FILE_NAME))
    }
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
    if !(MIN_WINDOW_WIDTH..=MAX_WINDOW_WIDTH).contains(&width)
        || !(MIN_WINDOW_HEIGHT..=MAX_WINDOW_HEIGHT).contains(&height)
    {
        return Err(format!(
            "--resolution '{raw}' 超出范围（要求宽度 {MIN_WINDOW_WIDTH}..={MAX_WINDOW_WIDTH}，高度 {MIN_WINDOW_HEIGHT}..={MAX_WINDOW_HEIGHT}）"
        ));
    }
    Ok((width, height))
}

#[inline]
#[must_use]
pub const fn display_mode_from_window(window: &Window) -> DisplayMode {
    match window.mode {
        WindowMode::Windowed => DisplayMode::Windowed,
        WindowMode::BorderlessFullscreen(_) | WindowMode::Fullscreen(_, _) => {
            DisplayMode::Borderless
        }
    }
}

/// 查询当前窗口所在显示器的物理像素分辨率（依次回退：`OnMonitor` -> `PrimaryMonitor` -> 首个显示器）。
#[must_use]
pub fn current_monitor_physical_size(
    on_monitor: Option<&OnMonitor>,
    monitors: &Query<(Entity, &Monitor, Has<PrimaryMonitor>)>,
) -> Option<(u32, u32)> {
    if let Some(link) = on_monitor
        && let Ok((_, mon, _)) = monitors.get(link.0)
        && mon.physical_width > 0
        && mon.physical_height > 0
    {
        return Some((mon.physical_width, mon.physical_height));
    }
    if let Some((_, mon, _)) = monitors.iter().find(|(_, mon, is_primary)| {
        *is_primary && mon.physical_width > 0 && mon.physical_height > 0
    }) {
        return Some((mon.physical_width, mon.physical_height));
    }
    monitors
        .iter()
        .find(|(_, mon, _)| mon.physical_width > 0 && mon.physical_height > 0)
        .map(|(_, mon, _)| (mon.physical_width, mon.physical_height))
}

/// 计算安全默认窗口物理尺寸（严格小于显示器物理宽高的 88%，避免遮挡 Windows 任务栏或越界）。
#[must_use]
pub fn safe_fallback_windowed_size(monitor_size: Option<(u32, u32)>) -> (u32, u32) {
    let Some((mw, mh)) = monitor_size else {
        return (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT);
    };
    if mw == 0 || mh == 0 {
        return (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT);
    }
    let cap_w = ((mw * 85) / 100).max(MIN_WINDOW_WIDTH.min(mw));
    let cap_h = ((mh * 85) / 100).max(MIN_WINDOW_HEIGHT.min(mh));
    if DEFAULT_WINDOW_WIDTH <= cap_w && DEFAULT_WINDOW_HEIGHT <= cap_h {
        return (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT);
    }
    let w_from_h = (u64::from(cap_h) * u64::from(DEFAULT_WINDOW_WIDTH)
        / u64::from(DEFAULT_WINDOW_HEIGHT)) as u32;
    let (raw_w, raw_h) = if w_from_h <= cap_w {
        (w_from_h, cap_h)
    } else {
        let h_from_w = (u64::from(cap_w) * u64::from(DEFAULT_WINDOW_HEIGHT)
            / u64::from(DEFAULT_WINDOW_WIDTH)) as u32;
        (cap_w, h_from_w)
    };
    let round_even = |raw: u32, max_bound: u32, min_bound: u32| -> u32 {
        let even = raw & !1;
        let clamped = even.clamp(min_bound.min(max_bound), max_bound);
        clamped.clamp(MIN_WINDOW_HEIGHT.min(min_bound), MAX_WINDOW_WIDTH)
    };
    (
        round_even(raw_w, mw, MIN_WINDOW_WIDTH),
        round_even(raw_h, mh, MIN_WINDOW_HEIGHT),
    )
}

/// 将记忆的窗口物理分辨率限制在显示器安全工作区间内；超界或铺满屏幕时回退至安全居中尺寸。
#[must_use]
pub fn clamp_windowed_resolution(
    width: u32,
    height: u32,
    monitor_size: Option<(u32, u32)>,
) -> (u32, u32) {
    let w = width.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH);
    let h = height.clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT);
    let Some((mw, mh)) = monitor_size else {
        return (w, h);
    };
    if mw == 0 || mh == 0 {
        return (w, h);
    }
    if w <= mw && h <= mh && !(w == mw && h == mh) {
        return (w, h);
    }
    safe_fallback_windowed_size(Some((mw, mh)))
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

/// 格式化 Settings 页面中的 `Render Scale` 按钮文本（100% 纯 ASCII）。
#[must_use]
pub fn format_render_scale_label(scale: RenderScale, window_physical: (u32, u32)) -> String {
    let (w, h) = scaled_3d_size(window_physical, scale);
    format!("{}% ({w}x{h})", scale.percent())
}

/// 按主窗口逻辑高度计算自适应 `UiScale`（防止小窗或高 DPI 缩放下菜单/HUD 裁切）。
#[must_use]
pub fn adaptive_ui_scale(logical_height: f32) -> f32 {
    if !logical_height.is_finite()
        || logical_height <= 0.0
        || logical_height >= UI_SCALE_REF_LOGICAL_HEIGHT
    {
        1.0
    } else {
        (logical_height / UI_SCALE_REF_LOGICAL_HEIGHT).clamp(MIN_ADAPTIVE_UI_SCALE, 1.0)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CliOverrideFlags {
    pub(crate) display_or_resolution: bool,
    pub(crate) render_scale: bool,
    pub(crate) anti_aliasing: bool,
    pub(crate) vsync: bool,
    pub(crate) max_fps: bool,
    pub(crate) lod_max: bool,
    pub(crate) lod_quality: bool,
}

/// 菜单层向设置权威提交的图形设置变更意图（运行态应用、校验与落盘均收口于 `settings.rs`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::enum_variant_names,
    reason = "当前图形设置意图均为循环切换档位，保留 Cycle 前缀以维持调用点语义清晰"
)]
pub(crate) enum GraphicsSettingIntent {
    CycleRenderScale,
    CycleAntiAliasing,
    CycleMaxFps,
}

#[derive(Resource, Debug, Clone)]
pub(crate) struct SettingsState {
    pub(crate) settings: UserSettings,
    persisted: UserSettings,
    cli_overrides: CliOverrideFlags,
    pending_graphics_intents: Vec<GraphicsSettingIntent>,
    pub(crate) data_paths: LocalDataPaths,
    pub(crate) startup_applied: bool,
    pending_windowed_restore: Option<((u32, u32), u8)>,
    last_observed_windowed_phys: Option<(u32, u32)>,
    pending_resize_save_deadline: Option<Duration>,
}

impl SettingsState {
    pub(crate) fn new(initial: UserSettings, data_paths: LocalDataPaths) -> Self {
        let clamped = initial.clamped();
        Self {
            settings: clamped.clone(),
            persisted: clamped,
            cli_overrides: CliOverrideFlags::default(),
            pending_graphics_intents: Vec::new(),
            data_paths,
            startup_applied: false,
            pending_windowed_restore: None,
            last_observed_windowed_phys: None,
            pending_resize_save_deadline: None,
        }
    }

    pub(crate) fn with_cli_isolation(
        effective: UserSettings,
        persisted: UserSettings,
        cli_overrides: CliOverrideFlags,
        data_paths: LocalDataPaths,
    ) -> Self {
        Self {
            settings: effective.clamped(),
            persisted: persisted.clamped(),
            cli_overrides,
            pending_graphics_intents: Vec::new(),
            data_paths,
            startup_applied: false,
            pending_windowed_restore: None,
            last_observed_windowed_phys: None,
            pending_resize_save_deadline: None,
        }
    }

    pub(crate) fn submit_graphics_intent(&mut self, intent: GraphicsSettingIntent) {
        self.pending_graphics_intents.push(intent);
    }

    pub(crate) fn clear_vsync_cli_override(&mut self) {
        self.cli_overrides.vsync = false;
    }

    pub(crate) fn clear_lod_max_cli_override(&mut self) {
        self.cli_overrides.lod_max = false;
    }

    pub(crate) fn clear_lod_quality_cli_override(&mut self) {
        self.cli_overrides.lod_quality = false;
    }

    pub(crate) fn save_quietly(&self) {
        if let Err(err) = self
            .persisted
            .save_to_path(&self.data_paths.settings_path())
        {
            eprintln!("verdantor: {err}");
        }
    }

    fn sync_window_snapshot(&mut self, window: Option<&Window>) {
        if let Some(win) = window {
            let vsync = win.present_mode == PresentMode::AutoVsync;
            self.settings.vsync = vsync;
            if !self.cli_overrides.vsync {
                self.persisted.vsync = vsync;
            }
            let mode = display_mode_from_window(win);
            self.settings.display_mode = mode;
            if !self.cli_overrides.display_or_resolution {
                self.persisted.display_mode = mode;
            }
            if mode == DisplayMode::Windowed && self.startup_applied {
                let phys = win.physical_size();
                if phys.x >= MIN_WINDOW_WIDTH && phys.y >= MIN_WINDOW_HEIGHT {
                    let clamped = (phys.x.min(MAX_WINDOW_WIDTH), phys.y.min(MAX_WINDOW_HEIGHT));
                    self.settings.window_width = clamped.0;
                    self.settings.window_height = clamped.1;
                    self.last_observed_windowed_phys = Some(clamped);
                    if !self.cli_overrides.display_or_resolution {
                        self.persisted.window_width = clamped.0;
                        self.persisted.window_height = clamped.1;
                    }
                }
            }
        }
    }

    /// 任意非显示类的 Settings UI 修改后同步当前窗口状态并落盘 `settings.toml`。
    pub(crate) fn record_ui_change_and_save(
        &mut self,
        window: Option<&Window>,
        menu: &PauseMenuState,
        view_config: &ViewConfig,
        time_mode: Option<TimeMode>,
    ) {
        self.sync_window_snapshot(window);
        self.settings.menu_bg_mode = menu.bg_mode;
        self.persisted.menu_bg_mode = menu.bg_mode;
        self.settings.sensitivity_scale = menu.sensitivity_scale;
        self.persisted.sensitivity_scale = menu.sensitivity_scale;
        if view_config.lod_max >= 1 {
            let clamped_lod = view_config.lod_max.min(MAX_LOD_LEVEL);
            self.settings.lod_max = clamped_lod;
            if !self.cli_overrides.lod_max {
                self.persisted.lod_max = clamped_lod;
            }
        }
        self.settings.lod_quality = view_config.lod_quality;
        if !self.cli_overrides.lod_quality {
            self.persisted.lod_quality = view_config.lod_quality;
        }
        if let Some(tm) = time_mode {
            self.settings.time_mode = tm;
            self.persisted.time_mode = tm;
        }
        self.pending_resize_save_deadline = None;
        self.save_quietly();
    }
}

/// 在 `Windowed` 与 `Borderless` 间切换，记忆上次窗口物理尺寸并在切回时按物理像素恢复（HiDPI 安全）。
pub(crate) fn apply_display_mode_toggle(
    window: &mut Window,
    monitor_size: Option<(u32, u32)>,
    settings: Option<&mut SettingsState>,
    fallback_windowed_size: &mut (u32, u32),
) {
    match display_mode_from_window(window) {
        DisplayMode::Windowed => {
            let phys = window.physical_size();
            let remembered = if phys.x >= MIN_WINDOW_WIDTH && phys.y >= MIN_WINDOW_HEIGHT {
                (
                    phys.x.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH),
                    phys.y.clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT),
                )
            } else {
                *fallback_windowed_size
            };
            *fallback_windowed_size = remembered;
            window.mode = WindowMode::BorderlessFullscreen(MonitorSelection::Current);
            // 清除旧居中标记，确保下次切回 Windowed 时设置 Centered 一定会触发位置重算。
            window.position = WindowPosition::Automatic;
            if let Some(state) = settings {
                state.settings.window_width = remembered.0;
                state.settings.window_height = remembered.1;
                state.settings.display_mode = DisplayMode::Borderless;
                state.persisted.window_width = remembered.0;
                state.persisted.window_height = remembered.1;
                state.persisted.display_mode = DisplayMode::Borderless;
                state.cli_overrides.display_or_resolution = false;
                state.pending_windowed_restore = None;
                state.last_observed_windowed_phys = Some(remembered);
                state.pending_resize_save_deadline = None;
                state.save_quietly();
            }
        }
        DisplayMode::Borderless => {
            let desired = settings.as_deref().map_or(*fallback_windowed_size, |s| {
                (s.settings.window_width, s.settings.window_height)
            });
            let (w, h) = clamp_windowed_resolution(desired.0, desired.1, monitor_size);
            *fallback_windowed_size = (w, h);
            window.mode = WindowMode::Windowed;
            // 显式写入物理像素，避免 Windows HiDPI 缩放下 WindowResolution::set 误乘 scale_factor。
            window.resolution.set_physical_resolution(w, h);
            window.position = WindowPosition::Centered(MonitorSelection::Current);
            if let Some(state) = settings {
                state.settings.display_mode = DisplayMode::Windowed;
                state.settings.window_width = w;
                state.settings.window_height = h;
                state.persisted.display_mode = DisplayMode::Windowed;
                state.persisted.window_width = w;
                state.persisted.window_height = h;
                state.cli_overrides.display_or_resolution = false;
                state.pending_windowed_restore = Some(((w, h), 3));
                state.last_observed_windowed_phys = Some((w, h));
                state.pending_resize_save_deadline = None;
                state.save_quietly();
            }
        }
    }
}

/// 交互模式全局设置插件：首帧无闪烁应用窗口配置、自适应 `UiScale`、响应 `F11` 并防抖落盘。
pub struct SettingsPlugin {
    pub initial: UserSettings,
    pub persisted: Option<UserSettings>,
    pub cli_overrides: CliOverrideFlags,
    pub data_paths: LocalDataPaths,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GraphicsSettingIntentStep;

/// 在首个 `Update` 运行前，按 ECS 资源访问元数据把所有只读消费 `FramepaceSettings` 的
/// `Update` 系统（即 `bevy_framepace` 内部私有同步系统）严格排在 `GraphicsSettingIntentStep` 之后，
/// 确保切档当帧即可同步到渲染线程的代理配置与帧时间上限，不依赖 `debug` 特性下的系统名。
fn order_framepace_readers_after_settings_intents(world: &mut World) {
    use bevy::ecs::schedule::{InternedSystemSet, NodeId};
    use bevy::ecs::system::SystemAccess;

    let Some(framepace_id) = world.component_id::<FramepaceSettings>() else {
        return;
    };

    let _ = world.try_schedule_scope(Update, |world, update| {
        if update.initialize(world).is_err() {
            return;
        }
        let intent_set = GraphicsSettingIntentStep.intern();
        let intent_node = update
            .graph()
            .system_sets
            .get_key(intent_set)
            .map(NodeId::Set);

        let reader_sets: Vec<InternedSystemSet> = update
            .systems_with_access()
            .ok()
            .into_iter()
            .flatten()
            .filter(|(_, swa)| match swa.access() {
                SystemAccess::Shared(access) => {
                    let combined = access.combined_access();
                    combined.has_read(framepace_id) && !combined.has_write(framepace_id)
                }
                _ => false,
            })
            .flat_map(|(_, swa)| swa.system().default_system_sets())
            .filter(|fp_set| {
                let Some(src) = intent_node else {
                    return true;
                };
                let Some(dst_key) = update.graph().system_sets.get_key(*fp_set) else {
                    return true;
                };
                !update
                    .graph()
                    .dependency()
                    .graph()
                    .contains_edge(src, NodeId::Set(dst_key))
            })
            .collect();

        for fp_set in reader_sets {
            update.configure_sets(GraphicsSettingIntentStep.before(fp_set));
        }
    });
}

impl Plugin for SettingsPlugin {
    fn build(&self, app: &mut App) {
        let state = match &self.persisted {
            Some(persisted) => SettingsState::with_cli_isolation(
                self.initial.clone(),
                persisted.clone(),
                self.cli_overrides,
                self.data_paths.clone(),
            ),
            None => SettingsState::new(self.initial.clone(), self.data_paths.clone()),
        };
        app.insert_resource(state)
            .add_systems(
                PostStartup,
                (
                    apply_initial_window_settings,
                    sync_initial_framepace_settings,
                    order_framepace_readers_after_settings_intents
                        .after(sync_initial_framepace_settings),
                    sync_adaptive_ui_scale.after(apply_initial_window_settings),
                )
                    .before(CameraPostStartupSync),
            )
            .add_systems(
                Update,
                (
                    handle_f11_shortcut.in_set(MenuStep::HandleMenu),
                    reconcile_window_state
                        .in_set(MenuStep::HandleMenu)
                        .after(handle_f11_shortcut),
                    track_windowed_resize
                        .in_set(MenuStep::HandleMenu)
                        .after(reconcile_window_state),
                    sync_adaptive_ui_scale
                        .in_set(MenuStep::HandleMenu)
                        .after(track_windowed_resize),
                    apply_graphics_setting_intents
                        .in_set(ClientStep::Menu)
                        .in_set(GraphicsSettingIntentStep)
                        .after(MenuStep::HandleMenu)
                        .before(MenuStep::Sync),
                ),
            )
            .add_systems(Last, save_pending_settings_on_exit.in_set(OnAppExitSystems));
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.add_systems(ExtractSchedule, sync_framepace_limit_on_extract);
        }
    }
}

/// 在主世界与渲染世界的同步屏障（`ExtractSchedule`，此时上一帧 `Render` 已结束且无锁竞争）
/// 将最新 `FramepaceSettings` 无损同步到 `FrametimeLimit`：
/// - 防止流水渲染期间 `Update` 与 `Render::framerate_limiter` 的 `try_lock()` 冲突导致切档（如 60->90 或 165->Off）漏更新；
/// - `Limiter::Off` 时显式清零 `FrametimeLimit`，即便代理锁在当帧瞬态未刷新也不会发生多余睡眠。
fn sync_framepace_limit_on_extract(
    settings: Extract<Option<Res<FramepaceSettings>>>,
    limit: Option<Res<FrametimeLimit>>,
) {
    let (Some(settings), Some(limit)) = (settings.as_deref(), limit) else {
        return;
    };
    let desired = match settings.limiter {
        Limiter::Manual(duration) => Some(duration),
        Limiter::Off => Some(Duration::ZERO),
        Limiter::Auto => None,
    };
    if let Some(desired) = desired
        && let Ok(mut guard) = limit.0.lock()
    {
        *guard = desired;
    }
}

fn sync_framepace_limiter(
    settings: &UserSettings,
    framepace: Option<ResMut<FramepaceSettings>>,
    force_notify_proxy: bool,
) {
    let Some(mut framepace) = framepace else {
        return;
    };
    let target = settings.max_fps.to_framepace_limiter();
    if !limiter_eq(&framepace.limiter, &target) {
        framepace.limiter = target;
    } else if force_notify_proxy {
        // 持续保持变更标记，确保 `bevy_framepace::update_proxy_resources` 即便在前一帧
        // 与流水渲染的 `is_enabled()` 发生极短 `try_lock` 瞬态竞争，也会在下一帧自愈收敛。
        framepace.set_changed();
    }
}

fn sync_initial_framepace_settings(
    settings: Res<SettingsState>,
    framepace: Option<ResMut<FramepaceSettings>>,
) {
    sync_framepace_limiter(&settings.settings, framepace, false);
}

fn apply_graphics_setting_intents(
    mut settings: ResMut<SettingsState>,
    mut presenter: Option<ResMut<RenderScalePresenter>>,
    framepace: Option<ResMut<FramepaceSettings>>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    let has_intents = !settings.pending_graphics_intents.is_empty();
    if has_intents {
        let intents = std::mem::take(&mut settings.pending_graphics_intents);
        for intent in intents {
            match intent {
                GraphicsSettingIntent::CycleRenderScale => {
                    let next_scale = settings.settings.render_scale.next();
                    settings.settings.render_scale = next_scale;
                    settings.persisted.render_scale = next_scale;
                    settings.cli_overrides.render_scale = false;
                }
                GraphicsSettingIntent::CycleAntiAliasing => {
                    let next_aa = settings.settings.anti_aliasing.next();
                    settings.settings.anti_aliasing = next_aa;
                    settings.persisted.anti_aliasing = next_aa;
                    settings.cli_overrides.anti_aliasing = false;
                }
                GraphicsSettingIntent::CycleMaxFps => {
                    let next_fps = settings.settings.max_fps.next();
                    settings.settings.max_fps = next_fps;
                    settings.persisted.max_fps = next_fps;
                    settings.cli_overrides.max_fps = false;
                }
            }
        }
        settings.settings = settings.settings.clone().clamped();
        settings.persisted = settings.persisted.clone().clamped();
    }

    if has_intents || settings.is_changed() {
        if let Some(presenter) = presenter.as_deref_mut() {
            if presenter.scale != settings.settings.render_scale {
                presenter.scale = settings.settings.render_scale;
            }
            if presenter.anti_aliasing != settings.settings.anti_aliasing {
                presenter.anti_aliasing = settings.settings.anti_aliasing;
            }
        }
        sync_framepace_limiter(&settings.settings, framepace, true);
    } else {
        // 即使本帧无新意图，也保持 `FramepaceSettings` 的变更通知供 `bevy_framepace` 私有代理锁自愈。
        sync_framepace_limiter(&settings.settings, framepace, true);
    }

    if has_intents {
        settings.sync_window_snapshot(primary.single().ok());
        settings.pending_resize_save_deadline = None;
        settings.save_quietly();
    }
}

fn apply_initial_window_settings(
    mut settings: ResMut<SettingsState>,
    mut primary: Query<(&mut Window, Option<&OnMonitor>), With<PrimaryWindow>>,
    monitors: Query<(Entity, &Monitor, Has<PrimaryMonitor>)>,
) {
    if settings.startup_applied {
        return;
    }
    settings.startup_applied = true;
    let Ok((mut window, on_monitor)) = primary.single_mut() else {
        return;
    };
    if settings.settings.display_mode != DisplayMode::Windowed {
        settings.last_observed_windowed_phys = None;
        if !window.visible {
            window.visible = true;
        }
        return;
    }
    let monitor_size = current_monitor_physical_size(on_monitor, &monitors);
    let (w, h) = clamp_windowed_resolution(
        settings.settings.window_width,
        settings.settings.window_height,
        monitor_size,
    );
    window.resolution.set_physical_resolution(w, h);
    window.position = WindowPosition::Centered(MonitorSelection::Primary);
    window.visible = true;
    settings.settings.window_width = w;
    settings.settings.window_height = h;
    settings.last_observed_windowed_phys = Some((w, h));
    settings.pending_resize_save_deadline = None;
}

fn handle_f11_shortcut(
    keys: Res<ButtonInput<KeyCode>>,
    mut settings: ResMut<SettingsState>,
    mut primary: Query<(&mut Window, Option<&OnMonitor>), With<PrimaryWindow>>,
    monitors: Query<(Entity, &Monitor, Has<PrimaryMonitor>)>,
    mut fallback_size: Local<Option<(u32, u32)>>,
) {
    if !keys.just_pressed(KeyCode::F11) {
        return;
    }
    let Ok((mut window, on_monitor)) = primary.single_mut() else {
        return;
    };
    if !window.focused {
        return;
    }
    let monitor_size = current_monitor_physical_size(on_monitor, &monitors);
    let fallback = fallback_size.get_or_insert((
        settings.settings.window_width,
        settings.settings.window_height,
    ));
    apply_display_mode_toggle(&mut window, monitor_size, Some(&mut settings), fallback);
}

fn reconcile_window_state(
    mut settings: ResMut<SettingsState>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
) {
    let Some(((target_w, target_h), frames_left)) = settings.pending_windowed_restore else {
        return;
    };
    let Ok(mut window) = primary.single_mut() else {
        settings.pending_windowed_restore = None;
        return;
    };
    if display_mode_from_window(&window) == DisplayMode::Windowed
        && (window.physical_width() != target_w || window.physical_height() != target_h)
    {
        window
            .resolution
            .set_physical_resolution(target_w, target_h);
        window.position = WindowPosition::Centered(MonitorSelection::Current);
    }
    settings.last_observed_windowed_phys = Some((target_w, target_h));
    if frames_left <= 1 {
        settings.pending_windowed_restore = None;
    } else {
        settings.pending_windowed_restore = Some(((target_w, target_h), frames_left - 1));
    }
}

fn track_windowed_resize(
    mut settings: ResMut<SettingsState>,
    real_time: Option<Res<Time<Real>>>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    if !settings.startup_applied || settings.pending_windowed_restore.is_some() {
        return;
    }
    let now = real_time.as_deref().map_or(Duration::ZERO, Time::elapsed);
    if let Ok(window) = primary.single()
        && display_mode_from_window(window) == DisplayMode::Windowed
    {
        let phys = window.physical_size();
        if phys.x >= MIN_WINDOW_WIDTH && phys.y >= MIN_WINDOW_HEIGHT {
            let current = (
                phys.x.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH),
                phys.y.clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT),
            );
            if Some(current) != settings.last_observed_windowed_phys {
                settings.last_observed_windowed_phys = Some(current);
                settings.settings.display_mode = DisplayMode::Windowed;
                settings.settings.window_width = current.0;
                settings.settings.window_height = current.1;
                settings.persisted.display_mode = DisplayMode::Windowed;
                settings.persisted.window_width = current.0;
                settings.persisted.window_height = current.1;
                settings.cli_overrides.display_or_resolution = false;
                settings.pending_resize_save_deadline = Some(now + RESIZE_SAVE_DEBOUNCE);
            }
        }
    }
    if let Some(deadline) = settings.pending_resize_save_deadline
        && now >= deadline
    {
        settings.pending_resize_save_deadline = None;
        settings.save_quietly();
    }
}

fn sync_adaptive_ui_scale(
    primary: Query<&Window, With<PrimaryWindow>>,
    ui_scale: Option<ResMut<UiScale>>,
) {
    let Some(mut ui_scale) = ui_scale else {
        return;
    };
    let Ok(window) = primary.single() else {
        return;
    };
    let target = adaptive_ui_scale(window.height());
    if (ui_scale.0 - target).abs() > 1e-4 {
        ui_scale.0 = target;
    }
}

fn save_pending_settings_on_exit(
    mut exits: MessageReader<AppExit>,
    mut settings: ResMut<SettingsState>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    if exits.read().next().is_none() {
        return;
    }
    let mut dirty = settings.pending_resize_save_deadline.take().is_some();
    if settings.startup_applied
        && settings.pending_windowed_restore.is_none()
        && let Ok(window) = primary.single()
        && display_mode_from_window(window) == DisplayMode::Windowed
    {
        let phys = window.physical_size();
        if phys.x >= MIN_WINDOW_WIDTH && phys.y >= MIN_WINDOW_HEIGHT {
            let current = (
                phys.x.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH),
                phys.y.clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT),
            );
            if Some(current) != settings.last_observed_windowed_phys {
                settings.last_observed_windowed_phys = Some(current);
                settings.settings.display_mode = DisplayMode::Windowed;
                settings.settings.window_width = current.0;
                settings.settings.window_height = current.1;
                settings.persisted.display_mode = DisplayMode::Windowed;
                settings.persisted.window_width = current.0;
                settings.persisted.window_height = current.1;
                settings.cli_overrides.display_or_resolution = false;
                dirty = true;
            }
        }
    }
    if dirty {
        settings.save_quietly();
    }
}

fn write_atomic_file(dir: &Path, tmp_name: &str, dst_name: &str, bytes: &[u8]) -> io::Result<()> {
    let tmp_path = dir.join(tmp_name);
    let dst_path = dir.join(dst_name);
    {
        let mut tmp = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        tmp.write_all(bytes)?;
        tmp.sync_all()?;
    }
    replace_file(&tmp_path, &dst_path)
}

fn replace_file(tmp: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        for attempt in 0..8 {
            match fs::rename(tmp, dst) {
                Ok(()) => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::PermissionDenied && attempt < 7 => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    fs::remove_file(dst)?;
                }
                Err(err) => return Err(err),
            }
        }
        fs::rename(tmp, dst)
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dst)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bevy::window::WindowResolution;
    use world::list_worlds;

    use super::*;

    struct TempSettingsDir(PathBuf);

    impl TempSettingsDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_settings_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempSettingsDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn settings_toml_round_trip_partial_defaults_corrupt_fallback_and_clamping() {
        let dir = TempSettingsDir::new("roundtrip");
        let missing_dir = dir.0.join("nested").join("data");
        let defaults = UserSettings::load_or_default(&missing_dir);
        assert_eq!(defaults, UserSettings::default());
        assert_eq!(defaults.display_mode, DisplayMode::Borderless);
        assert_eq!(defaults.render_scale, RenderScale::Scale100);
        assert_eq!(defaults.anti_aliasing, AntiAliasing::Smaa);
        assert_eq!(defaults.max_fps, MaxFps::UNLIMITED);
        assert_eq!(defaults.time_mode, TimeMode::Auto);
        assert_eq!(
            (defaults.window_width, defaults.window_height),
            (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
        );

        let custom = UserSettings {
            display_mode: DisplayMode::Windowed,
            window_width: 2560,
            window_height: 1440,
            render_scale: RenderScale::Scale75,
            anti_aliasing: AntiAliasing::Msaa4x,
            vsync: false,
            max_fps: MaxFps::from_option(Some(90)),
            menu_bg_mode: MenuBgMode::EcoOff,
            sensitivity_scale: 1.75,
            lod_max: 3,
            lod_quality: LodQuality::High,
            time_mode: TimeMode::Night,
        };
        custom.save_to_dir(&missing_dir).expect("save settings");
        let raw_toml = fs::read_to_string(missing_dir.join(SETTINGS_FILE_NAME)).unwrap();
        assert!(raw_toml.contains("display_mode = \"windowed\""));
        assert!(raw_toml.contains("render_scale = 75"));
        assert!(raw_toml.contains("anti_aliasing = \"msaa_4x\""));
        assert!(raw_toml.contains("max_fps = 90"));
        assert!(raw_toml.contains("time_mode = \"night\""));
        assert_eq!(UserSettings::load_or_default(&missing_dir), custom);

        // 向后兼容旧版无 render_scale / anti_aliasing / max_fps / time_mode 字段的 settings.toml，同时支持局部字段回填、旧键名与夹紧。
        let legacy_partial = UserSettings::from_toml_str_or_default(
            "display_mode = \"windowed\"\nvsync = false\nsensitivity_scale = 9.5\nlod_max = 0\nwindow_width = 100\nwindow_height = 99999\n",
        );
        assert_eq!(legacy_partial.display_mode, DisplayMode::Windowed);
        assert_eq!(legacy_partial.render_scale, RenderScale::Scale100);
        assert_eq!(legacy_partial.anti_aliasing, AntiAliasing::Smaa);
        assert!(!legacy_partial.vsync);
        assert_eq!(legacy_partial.max_fps, MaxFps::UNLIMITED);
        assert_eq!(legacy_partial.sensitivity_scale, 3.0);
        assert_eq!(legacy_partial.lod_max, 1);
        assert_eq!(legacy_partial.window_width, MIN_WINDOW_WIDTH);
        assert_eq!(legacy_partial.window_height, MAX_WINDOW_HEIGHT);
        assert_eq!(legacy_partial.menu_bg_mode, MenuBgMode::Live30Fps);
        assert_eq!(legacy_partial.lod_quality, LodQuality::Medium);
        assert_eq!(legacy_partial.time_mode, TimeMode::Auto);

        // 向后兼容旧 settings.toml 中的 `time_preset = "day"` / `"night"`。
        assert_eq!(
            UserSettings::from_toml_str_or_default("time_preset = \"day\"\n").time_mode,
            TimeMode::Day
        );
        assert_eq!(
            UserSettings::from_toml_str_or_default("time_preset = \"night\"\n").time_mode,
            TimeMode::Night
        );
        assert_eq!(TimeMode::Auto.next(), TimeMode::Dawn);
        assert_eq!(TimeMode::Dawn.next(), TimeMode::Day);
        assert_eq!(TimeMode::Day.next(), TimeMode::Sunset);
        assert_eq!(TimeMode::Sunset.next(), TimeMode::Night);
        assert_eq!(TimeMode::Night.next(), TimeMode::Auto);
        for mode in [
            TimeMode::Auto,
            TimeMode::Dawn,
            TimeMode::Day,
            TimeMode::Sunset,
            TimeMode::Night,
        ] {
            assert!(mode.label().is_ascii());
        }

        // anti_aliasing 解析与兼容别名。
        assert_eq!(
            UserSettings::from_toml_str_or_default("anti_aliasing = \"off\"\n").anti_aliasing,
            AntiAliasing::Off
        );
        assert_eq!(
            UserSettings::from_toml_str_or_default("anti_aliasing = \"smaa\"\n").anti_aliasing,
            AntiAliasing::Smaa
        );
        assert_eq!(
            UserSettings::from_toml_str_or_default("anti_aliasing = \"taa\"\n").anti_aliasing,
            AntiAliasing::Taa
        );
        assert_eq!(
            UserSettings::from_toml_str_or_default("anti_aliasing = \"2x\"\n").anti_aliasing,
            AntiAliasing::Msaa2x
        );
        assert_eq!(
            UserSettings::from_toml_str_or_default("anti_aliasing = \"4x\"\n").anti_aliasing,
            AntiAliasing::Msaa4x
        );
        assert_eq!(AntiAliasing::Off.next(), AntiAliasing::Smaa);
        assert_eq!(AntiAliasing::Smaa.next(), AntiAliasing::Taa);
        assert_eq!(AntiAliasing::Taa.next(), AntiAliasing::Msaa2x);
        assert_eq!(AntiAliasing::Msaa2x.next(), AntiAliasing::Msaa4x);
        assert_eq!(AntiAliasing::Msaa4x.next(), AntiAliasing::Off);
        assert_eq!(AntiAliasing::Off.to_bevy_msaa(), Msaa::Off);
        assert_eq!(AntiAliasing::Smaa.to_bevy_msaa(), Msaa::Off);
        assert_eq!(AntiAliasing::Taa.to_bevy_msaa(), Msaa::Off);
        assert_eq!(AntiAliasing::Msaa2x.to_bevy_msaa(), Msaa::Sample2);
        assert_eq!(AntiAliasing::Msaa4x.to_bevy_msaa(), Msaa::Sample4);
        assert_eq!(AntiAliasing::Off.label(), "Off");
        assert_eq!(AntiAliasing::Smaa.label(), "SMAA High");
        assert_eq!(AntiAliasing::Taa.label(), "TAA + RCAS (0.6)");
        assert_eq!(AntiAliasing::Msaa2x.label(), "MSAA 2x");
        assert_eq!(AntiAliasing::Msaa4x.label(), "MSAA 4x");
        for (raw, expected) in [
            ("off", AntiAliasing::Off),
            ("OFF", AntiAliasing::Off),
            ("smaa", AntiAliasing::Smaa),
            ("SMAA", AntiAliasing::Smaa),
            ("taa", AntiAliasing::Taa),
            ("TAA", AntiAliasing::Taa),
            ("2x", AntiAliasing::Msaa2x),
            ("msaa2x", AntiAliasing::Msaa2x),
            ("MSAA_2X", AntiAliasing::Msaa2x),
            ("4x", AntiAliasing::Msaa4x),
            ("msaa4x", AntiAliasing::Msaa4x),
            ("msaa_4x", AntiAliasing::Msaa4x),
        ] {
            assert_eq!(parse_anti_aliasing_arg(raw).unwrap(), expected);
        }
        assert!(parse_anti_aliasing_arg("8x").is_err());
        assert!(parse_anti_aliasing_arg("").is_err());

        // render_scale 字符串、整数与越界回退（不得影响其余合法字段）。
        let pct_str =
            UserSettings::from_toml_str_or_default("render_scale = \"85%\"\nvsync = false\n");
        assert_eq!(pct_str.render_scale, RenderScale::Scale85);
        assert!(!pct_str.vsync);

        let out_of_range = UserSettings::from_toml_str_or_default(
            "render_scale = 90\ndisplay_mode = \"windowed\"\nwindow_width = 1400\n",
        );
        assert_eq!(out_of_range.render_scale, RenderScale::Scale100);
        assert_eq!(out_of_range.display_mode, DisplayMode::Windowed);
        assert_eq!(out_of_range.window_width, 1400);

        let bad_scale_str =
            UserSettings::from_toml_str_or_default("render_scale = \"invalid\"\nvsync = false\n");
        assert_eq!(bad_scale_str.render_scale, RenderScale::Scale100);
        assert!(!bad_scale_str.vsync);

        // 非有限浮点数必须安全重置为 1.0。
        let nan_sens = UserSettings::from_toml_str_or_default("sensitivity_scale = nan\n");
        assert_eq!(nan_sens.sensitivity_scale, 1.0);

        // 损坏的 TOML 文件必须安全回退默认值，不得 panic。
        fs::write(missing_dir.join(SETTINGS_FILE_NAME), "not = [valid toml").unwrap();
        assert_eq!(
            UserSettings::load_or_default(&missing_dir),
            UserSettings::default()
        );

        // 即使误放入 saves/ 目录，顶层 settings.toml 普通文件仍被 world::list_worlds 安全忽略。
        custom.save_to_dir(&missing_dir).unwrap();
        assert!(list_worlds(&missing_dir).is_empty());
    }

    #[test]
    fn render_scale_cycling_math_labels_and_windowed_safe_clamping() {
        assert_eq!(RenderScale::Scale100.next(), RenderScale::Scale85);
        assert_eq!(RenderScale::Scale85.next(), RenderScale::Scale75);
        assert_eq!(RenderScale::Scale75.next(), RenderScale::Scale50);
        assert_eq!(RenderScale::Scale50.next(), RenderScale::Scale100);

        assert_eq!(
            scaled_3d_size((2560, 1440), RenderScale::Scale100),
            (2560, 1440)
        );
        assert_eq!(
            scaled_3d_size((2560, 1440), RenderScale::Scale85),
            (2176, 1224)
        );
        assert_eq!(
            scaled_3d_size((2560, 1440), RenderScale::Scale75),
            (1920, 1080)
        );
        assert_eq!(
            scaled_3d_size((2560, 1440), RenderScale::Scale50),
            (1280, 720)
        );
        assert_eq!(
            scaled_3d_size((1600, 900), RenderScale::Scale75),
            (1200, 676)
        );
        assert_eq!(scaled_3d_size((400, 300), RenderScale::Scale50), (320, 240));
        for &scale in &[
            RenderScale::Scale50,
            RenderScale::Scale75,
            RenderScale::Scale85,
            RenderScale::Scale100,
        ] {
            if scale != RenderScale::Scale100 {
                let (w, h) = scaled_3d_size((1920, 1080), scale);
                assert_eq!(w % 2, 0);
                assert_eq!(h % 2, 0);
                assert!(w >= MIN_WINDOW_WIDTH && h >= MIN_WINDOW_HEIGHT);
            }
        }

        assert_eq!(
            format_render_scale_label(RenderScale::Scale100, (2560, 1440)),
            "100% (2560x1440)"
        );
        assert_eq!(
            format_render_scale_label(RenderScale::Scale75, (2560, 1440)),
            "75% (1920x1080)"
        );
        assert_eq!(
            format_render_scale_label(RenderScale::Scale50, (2560, 1440)),
            "50% (1280x720)"
        );

        // 安全默认窗口尺寸严格 < 88% 显示器宽高，且自定义拖拽尺寸在安全范围内保留。
        for &(mw, mh) in &[(1366, 768), (1920, 1080), (2560, 1440), (3840, 2160)] {
            let (fw, fh) = safe_fallback_windowed_size(Some((mw, mh)));
            assert!(fw * 100 < mw * 88, "{fw} should be < 88% of {mw}");
            assert!(fh * 100 < mh * 88, "{fh} should be < 88% of {mh}");
            assert!(fw >= MIN_WINDOW_WIDTH && fh >= MIN_WINDOW_HEIGHT);
        }
        assert_eq!(safe_fallback_windowed_size(Some((1920, 1080))), (1600, 900));
        assert_eq!(
            clamp_windowed_resolution(3840, 2160, Some((1920, 1080))),
            (1600, 900)
        );
        assert_eq!(
            clamp_windowed_resolution(1920, 1080, Some((1920, 1080))),
            (1600, 900)
        );
        assert_eq!(
            clamp_windowed_resolution(1680, 960, Some((2560, 1440))),
            (1680, 960)
        );
        assert_eq!(
            clamp_windowed_resolution(1920, 1080, Some((1366, 768))),
            safe_fallback_windowed_size(Some((1366, 768)))
        );

        // 自适应 UiScale：小逻辑高度按 680.0 等比缩小且保底 0.55；>=680 固定 1.0。
        assert!((adaptive_ui_scale(480.0) - (480.0 / 680.0)).abs() < 1e-6);
        assert!((adaptive_ui_scale(600.0) - (600.0 / 680.0)).abs() < 1e-6);
        assert_eq!(adaptive_ui_scale(680.0), 1.0);
        assert_eq!(adaptive_ui_scale(720.0), 1.0);
        assert_eq!(adaptive_ui_scale(1080.0), 1.0);
        assert_eq!(adaptive_ui_scale(200.0), MIN_ADAPTIVE_UI_SCALE);
        assert_eq!(adaptive_ui_scale(f32::NAN), 1.0);
    }

    #[test]
    fn hidpi_150_percent_and_f11_toggle_preserve_exact_physical_pixels_and_save() {
        let dir = TempSettingsDir::new("hidpi_f11");
        let initial = UserSettings {
            display_mode: DisplayMode::Windowed,
            window_width: 1920,
            window_height: 1080,
            ..UserSettings::default()
        };

        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<UiScale>();
        app.add_plugins(SettingsPlugin {
            initial,
            persisted: None,
            cli_overrides: CliOverrideFlags::default(),
            data_paths: LocalDataPaths::from_root(dir.0.clone()),
        });

        let mut win_res = WindowResolution::new(1280, 720);
        win_res.set_scale_factor_and_apply_to_physical_size(1.5);
        assert_eq!(win_res.physical_size(), UVec2::new(1920, 1080));

        let monitor_entity = app
            .world_mut()
            .spawn((
                PrimaryMonitor,
                Monitor {
                    name: Some("Test 1440p".to_owned()),
                    physical_width: 2560,
                    physical_height: 1440,
                    physical_position: IVec2::ZERO,
                    refresh_rate_millihertz: Some(144_000),
                    scale_factor: 1.5,
                    video_modes: Vec::new(),
                },
            ))
            .id();
        let window_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                OnMonitor(monitor_entity),
                Window {
                    visible: false,
                    focused: true,
                    resolution: win_res,
                    ..default()
                },
            ))
            .id();

        app.update();
        // 启动完成后无闪烁显示窗口且不覆盖磁盘 settings.toml。
        {
            let win = app.world().entity(window_entity).get::<Window>().unwrap();
            assert!(win.visible);
            assert_eq!(
                win.position,
                WindowPosition::Centered(MonitorSelection::Primary)
            );
        }
        assert!(!dir.0.join(SETTINGS_FILE_NAME).exists());
        assert_eq!(app.world().resource::<UiScale>().0, 1.0);

        // 模拟 150% DPI 下显式设置 1920x1080 物理像素（逻辑尺寸应为 1280x720，而非 2880x1620）。
        {
            let mut win = app.world_mut().entity_mut(window_entity);
            let mut win = win.get_mut::<Window>().unwrap();
            win.resolution.set_physical_resolution(1920, 1080);
            assert_eq!(win.physical_size(), UVec2::new(1920, 1080));
            assert!((win.width() - 1280.0).abs() < 1e-3);
            assert!((win.height() - 720.0).abs() < 1e-3);
            // 模拟用户手动拖拽窗口至较小物理尺寸（1080x675 @ 150% = 720x450 逻辑 px -> 触发自适应 UiScale）。
            win.resolution.set_physical_resolution(1080, 675);
        }
        app.update();
        assert!(
            (app.world().resource::<UiScale>().0 - adaptive_ui_scale(450.0)).abs() < 1e-4,
            "expected adaptive UiScale for 450 logical px height"
        );
        // 防抖窗口未到期前不应立即写盘。
        assert!(!dir.0.join(SETTINGS_FILE_NAME).exists());
        // 触发 AppExit 立即刷新尚未到期防抖的窗口拖拽尺寸。
        app.world_mut().write_message(AppExit::Success);
        app.update();
        let saved_drag = UserSettings::load_or_default(&dir.0);
        assert_eq!(
            (saved_drag.window_width, saved_drag.window_height),
            (1080, 675)
        );

        // 首次按 F11：切为 BorderlessFullscreen(Current)，记住 1080x675 并写入 settings.toml。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F11);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        {
            let mut win = app.world_mut().entity_mut(window_entity);
            let mut win = win.get_mut::<Window>().unwrap();
            assert_eq!(
                win.mode,
                WindowMode::BorderlessFullscreen(MonitorSelection::Current)
            );
            assert_eq!(win.position, WindowPosition::Automatic);
            // 模拟 OS 调整无边框窗口至显示器原生 2560x1440。
            win.resolution.set_physical_resolution(2560, 1440);
        }
        let saved_borderless = UserSettings::load_or_default(&dir.0);
        assert_eq!(saved_borderless.display_mode, DisplayMode::Borderless);
        assert_eq!(
            (
                saved_borderless.window_width,
                saved_borderless.window_height
            ),
            (1080, 675)
        );

        // 再次按 F11：恢复 Windowed 与精确 1080x675 物理像素居中并落盘。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F11);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        {
            let win = app.world().entity(window_entity).get::<Window>().unwrap();
            assert_eq!(win.mode, WindowMode::Windowed);
            assert_eq!(win.physical_size(), UVec2::new(1080, 675));
            assert!((win.scale_factor() - 1.5).abs() < 1e-6);
            assert_eq!(
                win.position,
                WindowPosition::Centered(MonitorSelection::Current)
            );
        }
        let saved_windowed = UserSettings::load_or_default(&dir.0);
        assert_eq!(saved_windowed.display_mode, DisplayMode::Windowed);
        assert_eq!(
            (saved_windowed.window_width, saved_windowed.window_height),
            (1080, 675)
        );
    }

    #[test]
    fn cold_start_borderless_f11_to_windowed_uses_safe_centered_fallback_size() {
        let dir = TempSettingsDir::new("cold_borderless");
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.add_plugins(SettingsPlugin {
            initial: UserSettings::default(),
            persisted: None,
            cli_overrides: CliOverrideFlags::default(),
            data_paths: LocalDataPaths::from_root(dir.0.clone()),
        });

        let monitor_entity = app
            .world_mut()
            .spawn((
                PrimaryMonitor,
                Monitor {
                    name: Some("Test 1080p".to_owned()),
                    physical_width: 1920,
                    physical_height: 1080,
                    physical_position: IVec2::ZERO,
                    refresh_rate_millihertz: Some(144_000),
                    scale_factor: 1.0,
                    video_modes: Vec::new(),
                },
            ))
            .id();
        let window_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                OnMonitor(monitor_entity),
                Window {
                    mode: WindowMode::BorderlessFullscreen(MonitorSelection::Primary),
                    focused: true,
                    resolution: WindowResolution::new(1920, 1080),
                    ..default()
                },
            ))
            .id();

        app.update();
        assert!(!dir.0.join(SETTINGS_FILE_NAME).exists());

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F11);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();

        let win = app.world().entity(window_entity).get::<Window>().unwrap();
        assert_eq!(win.mode, WindowMode::Windowed);
        assert_eq!(win.physical_size(), UVec2::new(1600, 900));
        assert_eq!(
            win.position,
            WindowPosition::Centered(MonitorSelection::Current)
        );
    }

    #[test]
    fn max_fps_roundtrip_clamping_cli_isolation_and_framepace_sync() {
        let dir = TempSettingsDir::new("max_fps");

        // 1. TOML 往返（Unlimited 与数值）及边界夹紧 / 无效回退。
        let unlimited = UserSettings::default();
        unlimited.save_to_dir(&dir.0).expect("save unlimited");
        let raw_unlimited = fs::read_to_string(dir.0.join(SETTINGS_FILE_NAME)).unwrap();
        assert!(raw_unlimited.contains("max_fps = \"unlimited\""));
        assert_eq!(
            UserSettings::load_or_default(&dir.0).max_fps,
            MaxFps::UNLIMITED
        );

        let (off_parsed, off_warnings) =
            UserSettings::from_toml_str_with_warnings("max_fps = \"off\"\n");
        assert_eq!(off_parsed.max_fps, MaxFps::UNLIMITED);
        assert!(off_warnings.is_empty());

        // 非法 max_fps 必须与 CLI 统一拒绝并确定性回退至安全上限 60 FPS（绝不静默解限帧或静默夹紧）。
        for raw_toml in [
            "max_fps = 0\n",
            "max_fps = -60\n",
            "max_fps = 5\n",
            "max_fps = 9999\n",
            "max_fps = 59.94\n",
            "max_fps = \"bad\"\n",
            "max_fps = \"5\"\n",
            "max_fps = true\n",
            "max_fps = [60]\n",
        ] {
            let (parsed, warnings) = UserSettings::from_toml_str_with_warnings(raw_toml);
            assert_eq!(
                parsed.max_fps,
                MaxFps::SAFE_INVALID_FALLBACK,
                "invalid {raw_toml:?} must fall back to 60 FPS instead of silently uncapping/clamping"
            );
            assert_ne!(parsed.max_fps, MaxFps::UNLIMITED);
            assert!(
                !warnings.is_empty(),
                "invalid {raw_toml:?} must emit explicit warning"
            );
        }

        // 2. 预设循环与 Framepace Limiter 映射。
        let mut step = MaxFps::UNLIMITED;
        for expected in [Some(60), Some(90), Some(120), Some(165), None] {
            step = step.next();
            assert_eq!(step, MaxFps::from_option(expected));
            assert!(step.label().is_ascii());
        }
        assert!(matches!(
            MaxFps::UNLIMITED.to_framepace_limiter(),
            Limiter::Off
        ));
        assert!(limiter_eq(
            &MaxFps::from_option(Some(90)).to_framepace_limiter(),
            &Limiter::from_framerate(90.0)
        ));

        // 3. CLI 覆盖隔离 + SettingsPlugin 同帧同步 ResMut<FramepaceSettings>。
        let disk = UserSettings {
            max_fps: MaxFps::from_option(Some(90)),
            ..UserSettings::default()
        };
        disk.save_to_dir(&dir.0).expect("seed disk settings");
        let effective = UserSettings {
            max_fps: MaxFps::from_option(Some(120)),
            ..disk.clone()
        };
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.insert_resource(FramepaceSettings {
            limiter: Limiter::Auto,
        });
        app.add_plugins(SettingsPlugin {
            initial: effective,
            persisted: Some(disk),
            cli_overrides: CliOverrideFlags {
                max_fps: true,
                ..CliOverrideFlags::default()
            },
            data_paths: LocalDataPaths::from_root(dir.0.clone()),
        });
        app.update();

        assert!(limiter_eq(
            &app.world().resource::<FramepaceSettings>().limiter,
            &Limiter::from_framerate(120.0)
        ));
        // 触发无关落盘后，磁盘上的 max_fps 仍保留 90。
        app.world_mut()
            .resource_mut::<SettingsState>()
            .save_quietly();
        assert_eq!(
            UserSettings::load_or_default(&dir.0).max_fps,
            MaxFps::from_option(Some(90))
        );

        // 提交 CycleMaxFps 意图（120 -> 165）：同帧同步 FramepaceSettings 并落盘 165。
        app.world_mut()
            .resource_mut::<SettingsState>()
            .submit_graphics_intent(GraphicsSettingIntent::CycleMaxFps);
        app.update();
        assert!(limiter_eq(
            &app.world().resource::<FramepaceSettings>().limiter,
            &Limiter::from_framerate(165.0)
        ));
        assert_eq!(
            UserSettings::load_or_default(&dir.0).max_fps,
            MaxFps::from_option(Some(165))
        );

        // 再次 CycleMaxFps（165 -> Unlimited）：同帧映射 Limiter::Off 并落盘。
        app.world_mut()
            .resource_mut::<SettingsState>()
            .submit_graphics_intent(GraphicsSettingIntent::CycleMaxFps);
        app.update();
        assert!(matches!(
            app.world().resource::<FramepaceSettings>().limiter,
            Limiter::Off
        ));
        assert_eq!(
            UserSettings::load_or_default(&dir.0).max_fps,
            MaxFps::UNLIMITED
        );
    }

    #[test]
    fn framepace_update_systems_strictly_follow_graphics_setting_intents_same_frame() {
        use bevy::app::SubApp;
        use bevy::ecs::schedule::NodeId;
        use bevy::ecs::system::SystemAccess;
        use bevy::render::{MainWorld, RenderApp};
        use bevy_framepace::{FramepacePlugin, FrametimeLimit};

        #[derive(Resource, Default)]
        struct TriggerCycleMaxFps(u8);

        #[derive(Resource, Default)]
        struct ObservedFramepaceChanged(bool);

        fn submit_cycle_in_menu_handle(
            mut trigger: ResMut<TriggerCycleMaxFps>,
            mut settings: ResMut<SettingsState>,
        ) {
            let count = std::mem::take(&mut trigger.0);
            for _ in 0..count {
                settings.submit_graphics_intent(GraphicsSettingIntent::CycleMaxFps);
            }
        }

        fn observe_framepace_changed(
            fp: Res<FramepaceSettings>,
            mut observed: ResMut<ObservedFramepaceChanged>,
        ) {
            observed.0 = fp.is_changed();
        }

        fn run_render_extract(app: &mut App) {
            let mut mw = MainWorld::default();
            std::mem::swap(&mut *mw, app.world_mut());
            let mut render_app = app.remove_sub_app(RenderApp).expect("RenderApp");
            render_app.world_mut().insert_resource(mw);
            render_app.world_mut().run_schedule(ExtractSchedule);
            let mut mw = render_app
                .world_mut()
                .remove_resource::<MainWorld>()
                .expect("MainWorld");
            app.insert_sub_app(RenderApp, render_app);
            std::mem::swap(&mut *mw, app.world_mut());
        }

        let dir = TempSettingsDir::new("framepace_order");
        let mut app = App::new();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<TriggerCycleMaxFps>();
        app.init_resource::<ObservedFramepaceChanged>();
        app.insert_sub_app(RenderApp, SubApp::new());

        // 故意先挂 SettingsPlugin 再挂 FramepacePlugin，验证任意插件顺序下仍建立严格 Update 依赖边与 Extract 同步。
        app.add_plugins(SettingsPlugin {
            initial: UserSettings::default(),
            persisted: None,
            cli_overrides: CliOverrideFlags::default(),
            data_paths: LocalDataPaths::from_root(dir.0.clone()),
        });
        app.add_plugins(FramepacePlugin);
        app.add_systems(
            Update,
            (
                submit_cycle_in_menu_handle.in_set(MenuStep::HandleMenu),
                observe_framepace_changed.after(GraphicsSettingIntentStep),
            ),
        );

        app.update();
        run_render_extract(&mut app);

        // 1. 显式核验 Update 调度图存在 GraphicsSettingIntentStep -> 全部 FramepaceSettings 只读消费系统
        // （update_proxy_resources 与 get_display_refresh_rate）的严格依赖边。
        {
            let framepace_id = app
                .world()
                .component_id::<FramepaceSettings>()
                .expect("FramepaceSettings registered");
            let update = app.get_schedule(Update).expect("Update schedule");
            let intent_node = NodeId::Set(
                update
                    .graph()
                    .system_sets
                    .get_key(GraphicsSettingIntentStep.intern())
                    .expect("GraphicsSettingIntentStep in Update"),
            );
            let fp_reader_sets: Vec<_> = update
                .systems_with_access()
                .expect("Update schedule should be initialized after app.update()")
                .filter(|(_, swa)| match swa.access() {
                    SystemAccess::Shared(access) => {
                        let combined = access.combined_access();
                        combined.has_read(framepace_id) && !combined.has_write(framepace_id)
                    }
                    _ => false,
                })
                .flat_map(|(_, swa)| swa.system().default_system_sets())
                .collect();
            assert_eq!(
                fp_reader_sets.len(),
                3,
                "Expected 2 FramepacePlugin Update consumers + 1 test probe reading FramepaceSettings"
            );
            for fp_set in fp_reader_sets {
                let fp_set_key = update
                    .graph()
                    .system_sets
                    .get_key(fp_set)
                    .expect("SystemTypeSet for bevy_framepace consumer");
                assert!(
                    update
                        .graph()
                        .dependency()
                        .graph()
                        .contains_edge(intent_node, NodeId::Set(fp_set_key)),
                    "missing Update dependency GraphicsSettingIntentStep -> FramepaceSettings reader"
                );
            }
        }

        // 初始 Unlimited -> Limiter::Off，FrametimeLimit 为 0。
        assert!(matches!(
            app.world().resource::<FramepaceSettings>().limiter,
            Limiter::Off
        ));
        assert_eq!(
            *app.world().resource::<FrametimeLimit>().0.lock().unwrap(),
            Duration::ZERO
        );

        // 2. 在 MenuStep::HandleMenu 当帧提交 CycleMaxFps（Unlimited -> 60 FPS）：
        // 同一 app.update() 内 bevy_framepace::get_display_refresh_rate 必须同帧读到新 Limiter 并更新 FrametimeLimit。
        app.world_mut().resource_mut::<TriggerCycleMaxFps>().0 = 1;
        app.update();
        assert!(limiter_eq(
            &app.world().resource::<FramepaceSettings>().limiter,
            &Limiter::from_framerate(60.0)
        ));
        assert_eq!(
            *app.world().resource::<FrametimeLimit>().0.lock().unwrap(),
            Duration::from_secs_f64(1.0 / 60.0)
        );

        // 3. 模拟流水渲染锁竞争：在 Update 期间按住 FrametimeLimit 锁（等价 Render 正在 spin_sleep），
        // 切档 60 -> 90 FPS 时 get_display_refresh_rate 的 try_lock 必然跳过；
        // 释放锁进入主渲染同步屏障 ExtractSchedule 后，FrametimeLimit 必须仍在当帧精准更新到 1/90s。
        let shared_limit = app.world().resource::<FrametimeLimit>().0.clone();
        {
            let _held_during_update = shared_limit.lock().unwrap();
            app.world_mut().resource_mut::<TriggerCycleMaxFps>().0 = 1;
            app.update();
        }
        assert_eq!(
            *shared_limit.lock().unwrap(),
            Duration::from_secs_f64(1.0 / 60.0),
            "Update 期间锁被渲染线程持有时 try_lock 应保持旧值"
        );
        run_render_extract(&mut app);
        assert_eq!(
            *shared_limit.lock().unwrap(),
            Duration::from_secs_f64(1.0 / 90.0),
            "ExtractSchedule 主渲染同步点必须在当帧可靠交付 60->90 切档"
        );

        // 4. 模拟 90 -> 120 -> 165 -> Off 同样遭遇锁竞争：
        // ExtractSchedule 必须将 FrametimeLimit 显式清零，避免旧 165 FPS 时长残留；
        // 且下一帧无新意图时 FramepaceSettings 仍持续标记变更供代理锁自愈。
        {
            let _held_during_update = shared_limit.lock().unwrap();
            app.world_mut().resource_mut::<TriggerCycleMaxFps>().0 = 3;
            app.update();
        }
        assert!(matches!(
            app.world().resource::<FramepaceSettings>().limiter,
            Limiter::Off
        ));
        run_render_extract(&mut app);
        assert_eq!(
            *shared_limit.lock().unwrap(),
            Duration::ZERO,
            "切回 Unlimited (Off) 在 ExtractSchedule 必须显式清零 FrametimeLimit"
        );
        // 下一无意图帧仍应保持 FramepaceSettings changed，确保代理锁自愈。
        app.world_mut().resource_mut::<ObservedFramepaceChanged>().0 = false;
        app.update();
        assert!(
            app.world().resource::<ObservedFramepaceChanged>().0,
            "FramepaceSettings 应保持变更通知以便 update_proxy_resources 在瞬态竞争后自愈"
        );
    }

    #[test]
    fn max_fps_unified_validation_across_settings_toml_and_cli_never_silently_uncaps() {
        // 1. 省略 max_fps 键保持默认 Unlimited 且无告警（向后兼容旧 settings.toml）。
        let (omitted, omitted_warnings) =
            UserSettings::from_toml_str_with_warnings("vsync = false\nwindow_width = 1920\n");
        assert_eq!(omitted.max_fps, MaxFps::UNLIMITED);
        assert!(!omitted.vsync);
        assert_eq!(omitted.window_width, 1920);
        assert!(omitted_warnings.is_empty());

        // 2. 所有合法值在 CLI 与 settings.toml 解析结果完全一致且无告警。
        for (cli_raw, toml_literal, expected) in [
            ("off", "\"off\"", MaxFps::UNLIMITED),
            ("OFF", "\"OFF\"", MaxFps::UNLIMITED),
            ("unlimited", "\"unlimited\"", MaxFps::UNLIMITED),
            ("none", "\"none\"", MaxFps::UNLIMITED),
            ("15", "15", MaxFps::from_option(Some(15))),
            ("60", "60", MaxFps::from_option(Some(60))),
            ("60", "\"60\"", MaxFps::from_option(Some(60))),
            ("90", "90", MaxFps::from_option(Some(90))),
            ("120", "120", MaxFps::from_option(Some(120))),
            ("144", "144", MaxFps::from_option(Some(144))),
            ("165", "165", MaxFps::from_option(Some(165))),
            ("1000", "1000", MaxFps::from_option(Some(1000))),
        ] {
            let cli_val = parse_max_fps_arg(cli_raw).expect("CLI should accept valid max_fps");
            assert_eq!(cli_val, expected);
            let toml_text = format!("max_fps = {toml_literal}\nvsync = false\n");
            let (cfg, warnings) = UserSettings::from_toml_str_with_warnings(&toml_text);
            assert_eq!(cfg.max_fps, cli_val);
            assert!(!cfg.vsync);
            assert!(
                warnings.is_empty(),
                "valid {toml_literal} must not warn: {warnings:?}"
            );
            let strict: UserSettings =
                toml::from_str(&toml_text).expect("strict serde deserialize must accept valid");
            assert_eq!(strict.max_fps, cli_val);
        }

        // 3. 所有非法值在 CLI 与直接 serde 反序列化均被拒绝；settings.toml 加载则确定性回退 60 FPS、
        //    发出明确告警，且不得抹掉同文件内其余合法配置项。
        for (cli_raw, toml_literal) in [
            ("0", "0"),
            ("-1", "-1"),
            ("-60", "-60"),
            ("5", "5"),
            ("14", "14"),
            ("1001", "1001"),
            ("9999", "9999"),
            ("59.94", "59.94"),
            ("60.0", "60.0"),
            ("nan", "nan"),
            ("inf", "inf"),
            ("", "\"\""),
            ("0", "\"0\""),
            ("5", "\"5\""),
            ("-60", "\"-60\""),
            ("9999", "\"9999\""),
            ("bad", "\"bad\""),
            ("60hz", "\"60hz\""),
            ("true", "true"),
            ("[60]", "[60]"),
            ("{ fps = 60 }", "{ fps = 60 }"),
        ] {
            assert!(
                parse_max_fps_arg(cli_raw).is_err(),
                "CLI must reject invalid --max-fps '{cli_raw}'"
            );
            let toml_text = format!(
                "display_mode = \"windowed\"\nwindow_width = 1920\nrender_scale = 75\nvsync = false\nmax_fps = {toml_literal}\n"
            );
            assert!(
                toml::from_str::<UserSettings>(&toml_text).is_err(),
                "strict UserSettings deserialize must reject invalid max_fps = {toml_literal}"
            );
            let (cfg, warnings) = UserSettings::from_toml_str_with_warnings(&toml_text);
            assert_eq!(
                cfg.max_fps,
                MaxFps::SAFE_INVALID_FALLBACK,
                "settings.toml max_fps = {toml_literal} must fall back to 60 FPS, never Unlimited"
            );
            assert_eq!(
                cfg.max_fps,
                MaxFps::from_option(Some(SAFE_INVALID_MAX_FPS_FALLBACK))
            );
            assert_eq!(cfg.display_mode, DisplayMode::Windowed);
            assert_eq!(cfg.window_width, 1920);
            assert_eq!(cfg.render_scale, RenderScale::Scale75);
            assert!(!cfg.vsync);
            assert_eq!(
                warnings.len(),
                1,
                "invalid max_fps = {toml_literal} should emit exactly one warning: {warnings:?}"
            );
            assert!(
                warnings[0].contains("max_fps") && warnings[0].contains("60 FPS"),
                "warning should explain max_fps fallback: {}",
                warnings[0]
            );
        }

        // 4. 磁盘文件加载路径同样触发确定性回退与告警，且缺失文件不告警。
        let dir = TempSettingsDir::new("max_fps_invalid_disk");
        let (missing_cfg, missing_warnings) = UserSettings::load_or_default_with_warnings(&dir.0);
        assert_eq!(missing_cfg.max_fps, MaxFps::UNLIMITED);
        assert!(missing_warnings.is_empty());

        fs::write(
            dir.0.join(SETTINGS_FILE_NAME),
            "vsync = false\nmax_fps = 59.94\n",
        )
        .unwrap();
        let (disk_cfg, disk_warnings) = UserSettings::load_or_default_with_warnings(&dir.0);
        assert_eq!(disk_cfg.max_fps, MaxFps::SAFE_INVALID_FALLBACK);
        assert!(!disk_cfg.vsync);
        assert_eq!(disk_warnings.len(), 1);
    }

    #[test]
    fn valid_max_fps_60_and_90_behave_identically_when_unrelated_toml_field_fails() {
        // 无关字段解析失败触发整体回退时，合法 max_fps = 60 与合法 max_fps = 90 必须表现完全一致，
        // 不得因 60 恰好等于 SAFE_INVALID_MAX_FPS_FALLBACK 而走入非法回退分支。
        let (cfg_60, warn_60) = UserSettings::from_toml_str_with_warnings(
            "max_fps = 60\ndisplay_mode = \"invalid_mode\"\n",
        );
        let (cfg_90, warn_90) = UserSettings::from_toml_str_with_warnings(
            "max_fps = 90\ndisplay_mode = \"invalid_mode\"\n",
        );
        assert_eq!(cfg_60, UserSettings::default());
        assert_eq!(cfg_90, UserSettings::default());
        assert_eq!(cfg_60.max_fps, cfg_90.max_fps);
        assert_eq!(warn_60.len(), 1);
        assert_eq!(warn_90.len(), 1);

        // 仅当 max_fps 本身非法时，即使无关字段同时损坏也仍保留安全回退 60 FPS 并输出两条告警。
        let (cfg_bad, warn_bad) = UserSettings::from_toml_str_with_warnings(
            "max_fps = \"bad\"\ndisplay_mode = \"invalid_mode\"\n",
        );
        assert_eq!(cfg_bad.max_fps, MaxFps::SAFE_INVALID_FALLBACK);
        assert_eq!(warn_bad.len(), 2);
    }
}
