use std::{borrow::Cow, fmt};

use schemars::{JsonSchema, Schema, SchemaGenerator};
use serde::{Deserialize, Serialize};

/// 资源定位不符合包内相对路径语法。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourcePathError;

impl fmt::Display for ResourcePathError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("资源路径必须为斜杠分隔的包内相对路径，不允许空段、.、..、反斜杠或冒号")
    }
}
impl std::error::Error for ResourcePathError {}

/// 已校验的 UTF-8 包内资源路径，不代表文件已经存在或已通过 I/O 边界检查。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ResourcePath(String);

impl ResourcePath {
    /// 校验原文，不改写斜杠、大小写或 Unicode。
    ///
    /// # Errors
    ///
    /// 绝对路径、空路径段、.、..、反斜杠、冒号或 NUL 字符均被拒绝。
    pub fn new(value: impl Into<String>) -> Result<Self, ResourcePathError> {
        let value = value.into();
        if value.contains(['\\', ':', '\0'])
            || value
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(ResourcePathError);
        }
        Ok(Self(value))
    }

    /// 保留作者原文的包内定位。
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl TryFrom<String> for ResourcePath {
    type Error = ResourcePathError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}
impl From<ResourcePath> for String {
    fn from(value: ResourcePath) -> Self {
        value.0
    }
}
impl fmt::Display for ResourcePath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
impl JsonSchema for ResourcePath {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("ResourcePath")
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        // 正则与按段校验表达相同的规范形式，不将文件系统平台规则带入内容身份。
        schemars::json_schema!({
            "type": "string",
            "pattern": r"^(?!(?:\.{1,2})(?:/|$))[^/\\:\u0000]+(?:/(?!(?:\.{1,2})(?:/|$))[^/\\:\u0000]+)*$"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 资源路径接收包内规范原文并保留 Unicode，构造与反序列化均拒绝非法路径。
    #[test]
    fn resource_paths_require_pack_relative_form_and_preserve_unicode() {
        for good in ["textures/岩石.png", "a b/纹理.png", "a/.hidden.png"] {
            assert_eq!(ResourcePath::new(good).unwrap().as_str(), good);
            let json = serde_json::to_string(&ResourcePath::new(good).unwrap()).unwrap();
            assert_eq!(
                serde_json::from_str::<ResourcePath>(&json)
                    .unwrap()
                    .as_str(),
                good
            );
        }
        for bad in [
            "", "/a", "a/", "a//b", ".", "..", "./a", "a/../b", "a/./b", "a\\b", "C:/a", "a\0b",
        ] {
            assert!(ResourcePath::new(bad).is_err(), "{bad:?}");
            assert!(
                serde_json::from_str::<ResourcePath>(&serde_json::to_string(bad).unwrap()).is_err()
            );
        }
    }
}
