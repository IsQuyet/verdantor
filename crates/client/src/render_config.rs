use bevy::render::view::Msaa;
use world::serde::{Deserialize, Deserializer, Serialize, Serializer, de};

pub const MIN_WINDOW_WIDTH: u32 = 320;
pub const MAX_WINDOW_WIDTH: u32 = 7680;
pub const MIN_WINDOW_HEIGHT: u32 = 240;
pub const MAX_WINDOW_HEIGHT: u32 = 4320;

pub const DEFAULT_WINDOW_WIDTH: u32 = 1600;
pub const DEFAULT_WINDOW_HEIGHT: u32 = 900;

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
