use std::{fmt, num::NonZeroU8};

use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};

/// 内容源文件当前解释版本，由解析校验与生成的产物共同使用。
pub const SOURCE_FORMAT_VERSION: u32 = 1;

/// 每个内容包的清单。名称进入编译器后才转换为可信身份。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// 源格式版本，不支持的版本明确拒绝。
    pub format_version: u32,
    /// 与目录路径无关的稳定包身份。
    pub id: String,
    /// 显式依赖的包身份，允许通过依赖链确定覆盖先后。
    pub dependencies: Vec<String>,
}

/// 首版可以编译的体素内容定义，不把未知类别静默降为空内容。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DefinitionBody {
    /// 自然材料当前没有可穷举属性，每个名称对应一个状态。
    Natural {},
    /// 液体类型自动展开水源、流动与有限液体状态。
    Liquid {
        /// 流动与有限液体的最大等级，源状态不使用此等级。
        max_level: NonZeroU8,
    },
}

/// 对一个稳定内容身份的显式定义或完整替换。
///
/// 尚不支持的补丁操作在解析时明确报错。以后新增操作仍在编译输入侧归一化，
/// 运行时不遍历包栈。重复 Define 永不隐式覆盖。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum DefinitionChange {
    /// 首次定义内容。
    Define {
        /// 内容稳定身份。
        id: String,
        /// 该身份的完整定义。
        definition: DefinitionBody,
    },
    /// 明确替换某包提供的有效定义。
    Replace {
        /// 被替换的稳定身份。
        id: String,
        /// 必须与当前有效提供者一致，且在本包的依赖闭包中。
        after: String,
        /// 替换后的完整定义。
        definition: DefinitionBody,
    },
}

/// 读入但尚未通过依赖、命名和覆盖关系校验的单包源数据。
#[derive(Debug, Clone)]
pub struct PackSource {
    /// 包清单。
    pub manifest: Manifest,
    /// 独立 JSON 数组中的定义变更。
    pub definitions: Vec<DefinitionChange>,
}

/// JSON 源文件的语法或类型错误，保留发生错误的文件职责。
#[derive(Debug)]
pub enum ParseError {
    /// 清单解析失败。
    Manifest(serde_json::Error),
    /// 定义数组解析失败。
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
    /// 从已读入的 JSON 文本解析包，不访问文件系统。
    ///
    /// # Errors
    ///
    /// 语法错误、未知字段、未知操作或字段类型不匹配时返回文件与行列诊断。
    pub fn parse(manifest: &str, definitions: &str) -> Result<Self, ParseError> {
        Ok(Self {
            manifest: serde_json::from_str(manifest).map_err(ParseError::Manifest)?,
            definitions: serde_json::from_str(definitions).map_err(ParseError::Definitions)?,
        })
    }
}

/// 从权威 Rust 声明生成清单 JSON Schema，不独立手工维护字段副本。
#[must_use]
pub fn manifest_schema() -> Schema {
    schema_for!(Manifest)
}

/// 从同一源定义声明生成定义数组 JSON Schema。
#[must_use]
pub fn definitions_schema() -> Schema {
    schema_for!(Vec<DefinitionChange>)
}
