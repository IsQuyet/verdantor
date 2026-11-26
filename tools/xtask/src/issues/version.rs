use std::path::Path;

use serde::{Deserialize, Serialize};

use super::git;
use crate::error::TaskError;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum VersionMode {
    Head,
    Commit,
    Actual,
    None,
}

#[derive(Clone)]
pub(super) enum Version {
    Head { hash: String, title: String },
    Commit { hash: String, title: String },
    Actual,
    None,
}

impl VersionMode {
    pub(super) fn parse(value: &str) -> Option<Self> {
        match value {
            "head" => Some(Self::Head),
            "commit" => Some(Self::Commit),
            "actual" => Some(Self::Actual),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    pub(super) fn resolve(self, root: &Path, provided: &str) -> Result<Version, TaskError> {
        match self {
            Self::Head => {
                if !provided.is_empty() {
                    return Err(TaskError::Issue(
                        "head/none 模式要求输入 version 留空".into(),
                    ));
                }
                let hash = git::head(root)?;
                // 按已解析的提交身份读取标题，保证并发切换 HEAD 时两者仍属于同一提交。
                let title = git::commit_title(root, &hash)?;
                Ok(Version::Head { hash, title })
            }
            Self::Commit => {
                let hash = git::commit(root, provided)?;
                let title = git::commit_title(root, &hash)?;
                Ok(Version::Commit { hash, title })
            }
            Self::Actual => Ok(Version::Actual),
            Self::None => Ok(Version::None),
        }
    }
}

impl Version {
    pub(super) fn value(&self, provided: &str) -> Result<String, TaskError> {
        match self {
            Self::Head { hash, title } if provided.is_empty() => Ok(format!("{title}（{hash}）")),
            Self::Commit { hash, title } if provided.eq_ignore_ascii_case(hash) => {
                Ok(format!("{title}（{hash}）"))
            }
            Self::None if provided.is_empty() => Ok(String::new()),
            Self::Actual if !provided.trim().is_empty() => Ok(provided.to_owned()),
            Self::Head { .. } | Self::None => Err(TaskError::Issue(
                "head/none 模式要求输入 version 留空".into(),
            )),
            Self::Commit { .. } => Err(TaskError::Issue(
                "commit 模式要求在 version 中填写已解析的完整提交哈希".into(),
            )),
            Self::Actual => Err(TaskError::Issue(
                "actual 模式要求提供实际程序版本或构建标识".into(),
            )),
        }
    }

    pub(super) fn mode(&self) -> &'static str {
        match self {
            Self::Head { .. } => "head",
            Self::Commit { .. } => "commit",
            Self::Actual => "actual",
            Self::None => "none",
        }
    }

    pub(super) fn remote_commit(&self) -> Option<&str> {
        match self {
            Self::Head { hash, .. } | Self::Commit { hash, .. } => Some(hash),
            Self::Actual | Self::None => None,
        }
    }

    pub(super) fn check_current(&self, root: &Path) -> Result<(), TaskError> {
        if let Self::Head { hash, .. } = self
            && git::head(root)? != *hash
        {
            return Err(TaskError::Issue(
                "HEAD 在准备正文后发生变化，本次未发送；请重新核对版本".into(),
            ));
        }
        Ok(())
    }
}
