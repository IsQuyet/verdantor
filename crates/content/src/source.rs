use std::{fmt, num::NonZeroU8};

use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};

use crate::{
    Coexistence, NaturalAppearanceSource, QuarterTurn, ResourcePath, ShapeBox, TexturePeriod,
    TransitionMode,
};

/// 内容源文件当前解释版本，旧格式明确拒绝。
pub const SOURCE_FORMAT_VERSION: u32 = 4;

/// 内容包清单，包身份与目录位置无关。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// 必须与当前源格式版本一致。
    pub format_version: u32,
    /// 稳定包身份。
    pub id: String,
    /// 决定覆盖先后的显式依赖。
    pub dependencies: Vec<String>,
}

/// 输入纹理的像素来源，PNG 由 I/O 层解码为与过程纹理相同的 RGBA8 sRGB。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TextureSource {
    /// 包内 PNG 图像，不将路径写入编译资源身份。
    Png {
        /// 包内相对定位。
        path: ResourcePath,
    },
    /// 由两个 RGBA8 sRGB 颜色构成的真实棋盘资源。
    Checker {
        /// 精确像素宽高，不缩放到统一尺寸。
        #[schemars(with = "[std::num::NonZeroU16; 2]")]
        size: [u16; 2],
        /// 棋盘单元边长，必须非零。
        #[schemars(with = "std::num::NonZeroU16")]
        cell_size: u16,
        /// 偶数与奇数棋盘单元的颜色。
        colors: [[u8; 4]; 2],
    },
    /// 每个像素相同的真实资源。
    Solid {
        /// 精确像素宽高。
        #[schemars(with = "[std::num::NonZeroU16; 2]")]
        size: [u16; 2],
        /// RGBA8 sRGB 颜色。
        color: [u8; 4],
    },
}

/// 内容源定义。资源、表面和过渡共用稳定身份，但不占用任何世界列编号。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DefinitionBody {
    /// 自然材料，缺外观时仍是合法语义定义，图形装配不能默认为灰色。
    Natural {
        /// 可选的实际显示外观。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        appearance: Option<NaturalAppearanceSource>,
    },
    /// 完整独占一格的方块，每种类型只有一个无属性状态。
    Cube {
        /// 六面表面稳定身份，顺序为 -X、+X、-Y、+Y、-Z、+Z。
        faces: [String; 6],
        /// 六面共用的世界格纹理周期。
        period: TexturePeriod,
    },
    /// 通过盒组件并集描述单格实体，不占用任何世界列状态编号。
    Shape {
        /// 非空的局部正体积盒组件，允许重叠或相接。
        #[schemars(length(min = 1))]
        boxes: Vec<ShapeBox>,
    },
    /// 使用显式形状、六面表面与朝向列表的方块类型。
    Template {
        /// Shape 定义的稳定身份。
        shape: String,
        /// -X、+X、-Y、+Y、-Z、+Z 朝向的表面稳定身份，随几何一起旋转。
        faces: [String; 6],
        /// 六面共用的世界格纹理周期。
        period: TexturePeriod,
        /// 非空且不重复的朝向集合，编译时按固定朝向顺序编号。
        #[schemars(length(min = 1, max = 4), extend("uniqueItems" = true))]
        rotations: Vec<QuarterTurn>,
        /// 与同格自然材料和液体的独立共存声明。
        coexistence: Coexistence,
    },
    /// 自动展开水源、流动与有限液体状态。
    Liquid {
        /// 流动与有限液体的最大等级。
        max_level: NonZeroU8,
    },
    /// 可供表面引用的纹理资源。
    Texture {
        /// 资源来源。
        source: TextureSource,
    },
    /// 带 PBR 参数的表面，不是世界列状态。
    Surface {
        /// 颜色纹理的稳定身份。
        albedo: String,
        /// 线性 RGB 乘色，默认值来自 `SurfaceParameters`。
        #[serde(default = "crate::appearance::default_tint")]
        #[schemars(with = "[crate::appearance::UnitChannel; 3]")]
        tint: [f32; 3],
        /// 感知粗糙度，必须有限且位于 0..=1。
        #[serde(default = "crate::appearance::default_roughness")]
        #[schemars(with = "crate::appearance::UnitChannel")]
        roughness: f32,
        /// 金属度，必须有限且位于 0..=1。
        #[serde(default = "crate::appearance::default_metallic")]
        #[schemars(with = "crate::appearance::UnitChannel")]
        metallic: f32,
    },
    /// 无序自然材料对的显式过渡例外。
    Transition {
        /// 两个不同的自然材料稳定身份。
        materials: [String; 2],
        /// 该对材料使用的过渡方式。
        mode: TransitionMode,
    },
}

/// 对稳定内容身份的首次定义或完整替换，未知补丁操作明确拒绝。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum DefinitionChange {
    /// 首次定义，重复定义不隐式覆盖。
    Define {
        /// 稳定内容身份。
        id: String,
        /// 完整源定义。
        definition: DefinitionBody,
    },
    /// 对依赖闭包内当前提供者的完整替换。
    Replace {
        /// 被替换的稳定身份。
        id: String,
        /// 必须与当前有效提供者相同。
        after: String,
        /// 替换后的完整定义。
        definition: DefinitionBody,
    },
}

/// 已解析但尚未通过依赖、引用与覆盖关系校验的单包数据。
#[derive(Debug, Clone)]
pub struct PackSource {
    /// 包清单。
    pub manifest: Manifest,
    /// 独立 JSON 数组中的定义操作。
    pub definitions: Vec<DefinitionChange>,
}

/// 源 JSON 的语法或类型错误，保留文件职责。
#[derive(Debug)]
pub enum ParseError {
    /// 包清单无效。
    Manifest(serde_json::Error),
    /// 定义操作无效。
    Definitions(serde_json::Error),
}
impl fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest(error) => write!(formatter, "manifest.json: {error}"),
            Self::Definitions(error) => write!(formatter, "definitions.json: {error}"),
        }
    }
}
impl std::error::Error for ParseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Manifest(error) | Self::Definitions(error) => Some(error),
        }
    }
}
impl PackSource {
    /// 从 JSON 文本解析源结构，不访问文件系统，也不把结构合法当作语义合法。
    ///
    /// # Errors
    ///
    /// 未知字段、未知种类、未知操作或字段类型不符时返回行列诊断。
    pub fn parse(manifest: &str, definitions: &str) -> Result<Self, ParseError> {
        Ok(Self {
            manifest: serde_json::from_str(manifest).map_err(ParseError::Manifest)?,
            definitions: serde_json::from_str(definitions).map_err(ParseError::Definitions)?,
        })
    }
}

/// 从权威 Rust 清单声明派生 JSON Schema，并绑定当前源版本。
#[must_use]
pub fn manifest_schema() -> Schema {
    with_format_version(schema_for!(Manifest), SOURCE_FORMAT_VERSION)
}

/// 从权威定义声明派生数组 JSON Schema，并标明对应源版本。
#[must_use]
pub fn definitions_schema() -> Schema {
    with_format_version(schema_for!(Vec<DefinitionChange>), SOURCE_FORMAT_VERSION)
}

pub(crate) fn with_format_version(mut schema: Schema, version: u32) -> Schema {
    schema.insert("x-verdantor-format-version".to_owned(), version.into());
    if let Some(serde_json::Value::Object(field)) = schema.pointer_mut("/properties/format_version")
    {
        field.insert("const".to_owned(), version.into());
    }
    schema
}
