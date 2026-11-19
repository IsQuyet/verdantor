use std::fmt;

/// 生成器要求的内容未在该快照中提供。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingContent(pub String);

impl fmt::Display for MissingContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "地形生成器缺少内容：{}", self.0)
    }
}

impl std::error::Error for MissingContent {}
