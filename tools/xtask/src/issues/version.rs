use std::path::Path;

use super::git;
use crate::error::TaskError;

#[derive(Clone, Copy)]
pub(super) enum VersionMode {
    Head,
    Actual,
    None,
}

pub(super) enum Version {
    Head(String),
    Actual,
    None,
}

impl VersionMode {
    pub(super) fn parse(value: &str) -> Option<Self> {
        match value {
            "head" => Some(Self::Head),
            "actual" => Some(Self::Actual),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    pub(super) fn resolve(self, root: &Path) -> Result<Version, TaskError> {
        match self {
            Self::Head => Ok(Version::Head(git::head(root)?)),
            Self::Actual => Ok(Version::Actual),
            Self::None => Ok(Version::None),
        }
    }
}

impl Version {
    pub(super) fn value<'a>(&'a self, provided: &'a str) -> Result<&'a str, TaskError> {
        match self {
            Self::Head(head) if provided.is_empty() => Ok(head),
            Self::None if provided.is_empty() => Ok(""),
            Self::Actual if !provided.trim().is_empty() => Ok(provided),
            Self::Head(_) | Self::None => Err(TaskError::Issue(
                "head/none 模式要求输入 version 留空".into(),
            )),
            Self::Actual => Err(TaskError::Issue(
                "actual 模式要求提供实际程序版本或构建标识".into(),
            )),
        }
    }

    pub(super) fn mode(&self) -> &'static str {
        match self {
            Self::Head(_) => "head",
            Self::Actual => "actual",
            Self::None => "none",
        }
    }

    pub(super) fn head(&self) -> Option<&str> {
        match self {
            Self::Head(head) => Some(head),
            Self::Actual | Self::None => None,
        }
    }

    pub(super) fn check_current(&self, root: &Path) -> Result<(), TaskError> {
        if let Self::Head(expected) = self
            && git::head(root)? != *expected
        {
            return Err(TaskError::Issue(
                "HEAD 在准备正文后发生变化，本次未发送；请重新核对版本".into(),
            ));
        }
        Ok(())
    }
}
