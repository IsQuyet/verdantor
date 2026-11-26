use std::path::Path;

use serde::{Deserialize, Serialize};

use super::git;
use crate::error::TaskError;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum VersionMode {
    Commit,
    Actual,
    None,
}

#[derive(Clone)]
pub(super) enum Version {
    Commit { hash: String, title: String },
    Actual,
    None,
}

impl VersionMode {
    pub(super) fn parse(value: &str) -> Option<Self> {
        match value {
            "commit" => Some(Self::Commit),
            "actual" => Some(Self::Actual),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    pub(super) fn resolve(self, root: &Path, provided: &str) -> Result<Version, TaskError> {
        match self {
            Self::Commit => {
                let hash = if provided.is_empty() || provided.eq_ignore_ascii_case("head") {
                    git::head(root)?
                } else {
                    git::commit(root, provided)?
                };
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
            Self::Commit { hash, title }
                if provided.is_empty()
                    || provided.eq_ignore_ascii_case("head")
                    || provided.eq_ignore_ascii_case(hash) =>
            {
                Ok(format!("{title}（{hash}）"))
            }
            Self::None if provided.is_empty() => Ok(String::new()),
            Self::Actual if !provided.trim().is_empty() => Ok(provided.to_owned()),
            Self::None => Err(TaskError::Issue("none 模式要求输入 version 留空".into())),
            Self::Commit { .. } => Err(TaskError::Issue(
                "commit 模式要求 version 为 head、留空或对应完整提交哈希".into(),
            )),
            Self::Actual => Err(TaskError::Issue(
                "actual 模式要求提供实际程序版本或构建标识".into(),
            )),
        }
    }

    pub(super) fn mode(&self) -> &'static str {
        match self {
            Self::Commit { .. } => "commit",
            Self::Actual => "actual",
            Self::None => "none",
        }
    }

    pub(super) fn remote_commit(&self) -> Option<&str> {
        match self {
            Self::Commit { hash, .. } => Some(hash),
            Self::Actual | Self::None => None,
        }
    }

    pub(super) fn verify_before_send(&self, root: &Path) -> Result<(), TaskError> {
        if let Self::Commit { hash, .. } = self {
            git::commit(root, hash)?;
        }
        Ok(())
    }
}
