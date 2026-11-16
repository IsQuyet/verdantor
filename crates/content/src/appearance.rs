use std::num::{NonZeroU16, NonZeroU32};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 三平面投影使用的有理格周期，每 cells 个世界格重复 repeats 次。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TexturePeriod {
    /// 周期分子，单位为世界格。
    pub cells: NonZeroU32,
    /// 周期内重复次数。
    pub repeats: NonZeroU16,
}

/// 自然材料的源外观，顶部和底部是 sides 的明确可选覆盖。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NaturalAppearanceSource {
    /// 侧面使用的表面稳定身份。
    pub sides: String,
    /// 正 Y 面覆盖，未填时使用 sides。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top: Option<String>,
    /// 负 Y 面覆盖，未填时使用 sides。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bottom: Option<String>,
    /// 与浮动原点无关的世界格周期。
    pub period: TexturePeriod,
    /// 三平面法线混合锐度，编译时要求有限且为正数。
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub projection_sharpness: f32,
}

/// 一对自然材料的过渡方式，未声明的有效材料对默认为 Smooth。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransitionMode {
    /// 由表现层依据真实材料邻域连续混合。
    Smooth,
    /// 表现层保持材料之间的硬边界。
    Hard,
}

#[derive(JsonSchema)]
#[schemars(transparent)]
pub(crate) struct UnitChannel(#[schemars(range(min = 0, max = 1))] f32);
impl UnitChannel {
    fn checked(value: f32) -> Option<Self> {
        (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(Self(if value == 0.0 {
            0.0
        } else {
            value
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct SurfaceData {
    #[schemars(with = "[UnitChannel; 3]")]
    tint: [f32; 3],
    #[schemars(with = "UnitChannel")]
    roughness: f32,
    #[schemars(with = "UnitChannel")]
    metallic: f32,
}

/// 已校验的线性 tint 与 PBR 表面参数，所有分量均有限且在 0..=1 内。
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, JsonSchema)]
#[serde(try_from = "SurfaceData")]
pub struct SurfaceParameters(SurfaceData);
impl Default for SurfaceParameters {
    fn default() -> Self {
        Self(SurfaceData {
            tint: [1.0; 3],
            roughness: 1.0,
            metallic: 0.0,
        })
    }
}
impl SurfaceParameters {
    /// 线性 RGB 乘色。
    #[must_use]
    pub const fn tint(self) -> [f32; 3] {
        self.0.tint
    }

    /// 感知粗糙度。
    #[must_use]
    pub const fn roughness(self) -> f32 {
        self.0.roughness
    }

    /// 金属度。
    #[must_use]
    pub const fn metallic(self) -> f32 {
        self.0.metallic
    }

    pub(crate) fn checked(tint: [f32; 3], roughness: f32, metallic: f32) -> Option<Self> {
        let [Some(red), Some(green), Some(blue)] = tint.map(UnitChannel::checked) else {
            return None;
        };
        // 负零与正零是同一参数，由单位分量模型统一规范，不修改任何非零有效值。
        Some(Self(SurfaceData {
            tint: [red.0, green.0, blue.0],
            roughness: UnitChannel::checked(roughness)?.0,
            metallic: UnitChannel::checked(metallic)?.0,
        }))
    }
}
impl Serialize for SurfaceParameters {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}
impl TryFrom<SurfaceData> for SurfaceParameters {
    type Error = &'static str;

    fn try_from(value: SurfaceData) -> Result<Self, Self::Error> {
        Self::checked(value.tint, value.roughness, value.metallic)
            .ok_or("表面参数必须有限且处于 0..=1")
    }
}

pub(crate) fn default_tint() -> [f32; 3] {
    SurfaceParameters::default().tint()
}
pub(crate) fn default_roughness() -> f32 {
    SurfaceParameters::default().roughness()
}
pub(crate) fn default_metallic() -> f32 {
    SurfaceParameters::default().metallic()
}
