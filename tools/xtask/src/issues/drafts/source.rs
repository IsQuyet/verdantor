use std::{fs, path::Path};

use serde::Deserialize;

use super::model::Draft;
use crate::{
    error::TaskError,
    issues::{identity::NoteId, input::Fields, version::VersionMode},
};

pub(in crate::issues) enum Source {
    Public(Fields),
    Managed(Draft),
}

// 只探测包裹层；随后从原始字节完整解码，保留所有层的重复键检查。
#[derive(Deserialize)]
struct Shape {
    format_version: Option<serde::de::IgnoredAny>,
}

impl Source {
    pub(in crate::issues) fn load(path: &Path) -> Result<Self, TaskError> {
        let bytes = fs::read(path).map_err(|error| {
            TaskError::Issue(format!("读取输入 {} 失败：{error}", path.display()))
        })?;
        let decode = || -> Result<Self, serde_json::Error> {
            match serde_json::from_slice::<Fields>(&bytes) {
                Ok(fields) => Ok(Self::Public(fields)),
                Err(public_error) => {
                    let shape: Shape = serde_json::from_slice(&bytes)?;
                    if shape.format_version.is_some() {
                        serde_json::from_slice(&bytes).map(Self::Managed)
                    } else {
                        Err(public_error)
                    }
                }
            }
        };
        let source = decode().map_err(|error| {
            TaskError::Issue(format!("Issue 输入无效（{}）：{error}", path.display()))
        })?;
        if let Self::Managed(draft) = &source {
            draft.validate(path)?;
        }
        Ok(source)
    }

    pub(in crate::issues) fn fields(&self) -> &Fields {
        match self {
            Self::Public(fields) => fields,
            Self::Managed(draft) => &draft.input,
        }
    }

    pub(in crate::issues) fn mode(
        &self,
        requested: Option<VersionMode>,
    ) -> Result<VersionMode, TaskError> {
        match (self, requested) {
            (Self::Public(_), Some(mode)) => Ok(mode),
            (Self::Public(_), None) => {
                Err(TaskError::Issue("公开输入要求显式 --version-mode".into()))
            }
            (Self::Managed(draft), mode) if mode.is_none_or(|mode| mode == draft.version_mode) => {
                Ok(draft.version_mode)
            }
            (Self::Managed(_), _) => {
                Err(TaskError::Issue("--version-mode 与草稿元数据冲突".into()))
            }
        }
    }

    pub(in crate::issues) fn note(
        &self,
        requested: Option<NoteId>,
    ) -> Result<Option<NoteId>, TaskError> {
        match self {
            Self::Public(_) => Ok(requested),
            Self::Managed(draft) if requested.is_none_or(|id| id == draft.id) => Ok(Some(draft.id)),
            Self::Managed(_) => Err(TaskError::Issue("--note 与草稿 UUID 冲突".into())),
        }
    }
}
