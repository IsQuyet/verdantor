use std::{borrow::Borrow, fmt};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 稳定身份不符合命名语法。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NameError;

impl fmt::Display for NameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("身份必须由小写 ASCII 字母、数字及 ._- 组成，首字符为字母或数字")
    }
}
impl std::error::Error for NameError {}

fn valid_part(value: &str) -> bool {
    value
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        })
}

/// 已验证的包身份，与目录路径和加载顺序无关。
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(try_from = "String", into = "String")]
pub struct PackId(String);

impl PackId {
    /// 构造稳定包身份，例如 `verdantor.base`。
    ///
    /// # Errors
    ///
    /// 不满足小写 ASCII 名称语法时返回错误。
    pub fn new(value: impl Into<String>) -> Result<Self, NameError> {
        let value = value.into();
        if valid_part(&value) {
            Ok(Self(value))
        } else {
            Err(NameError)
        }
    }

    /// 不含文件路径的稳定包名。
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl TryFrom<String> for PackId {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}
impl From<PackId> for String {
    fn from(value: PackId) -> Self {
        value.0
    }
}
impl Borrow<str> for PackId {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}
impl fmt::Display for PackId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// 已验证的 `namespace:name` 稳定内容身份，不是运行时编号。
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(try_from = "String", into = "String")]
pub struct StableName(String);

impl StableName {
    /// 构造命名空间与内容名组成的稳定身份。
    ///
    /// # Errors
    ///
    /// 不是唯一冒号分隔的两个合法名称时返回错误。
    pub fn new(value: impl Into<String>) -> Result<Self, NameError> {
        let value = value.into();
        if value
            .split_once(':')
            .is_some_and(|(namespace, name)| valid_part(namespace) && valid_part(name))
        {
            Ok(Self(value))
        } else {
            Err(NameError)
        }
    }

    /// 稳定名称的规范字符串。
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl TryFrom<String> for StableName {
    type Error = NameError;
    fn try_from(value: String) -> Result<Self, NameError> {
        Self::new(value)
    }
}
impl From<StableName> for String {
    fn from(value: StableName) -> Self {
        value.0
    }
}
impl Borrow<str> for StableName {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}
impl fmt::Display for StableName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 稳定身份只接收规范形式，合法原文保持不变，非法形式明确拒绝。
    #[test]
    fn stable_names_require_canonical_input() {
        for good in ["base:rock", "verdantor.base:water-flow_1"] {
            assert_eq!(StableName::new(good).unwrap().as_str(), good);
        }
        for bad in [
            "",
            "rock",
            ":rock",
            "base:",
            "base:rock:extra",
            "Base:rock",
            "base:rock stone",
            "base:/rock",
        ] {
            assert!(StableName::new(bad).is_err(), "{bad}");
        }
    }
}
