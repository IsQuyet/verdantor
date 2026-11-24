use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    error::TaskError,
    issues::{
        identity::NoteId,
        input::Fields,
        limits::{DRAFT_STEM_MIN, DRAFT_STEM_STEP},
        version::VersionMode,
    },
};

const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::issues) struct Draft {
    pub(super) format_version: u32,
    pub(super) id: NoteId,
    pub(super) file_stem: String,
    pub(super) version_mode: VersionMode,
    pub(super) input: Fields,
}

impl Draft {
    pub(super) fn new(id: NoteId, file_stem: String, mode: VersionMode, input: Fields) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            id,
            file_stem,
            version_mode: mode,
            input,
        }
    }

    pub(super) fn validate(&self, path: &Path) -> Result<(), TaskError> {
        if self.format_version != FORMAT_VERSION {
            return Err(TaskError::Issue(format!(
                "未知草稿格式版本：{}",
                self.format_version
            )));
        }
        let compact = self.id.compact();
        let length = self.file_stem.len();
        if length < DRAFT_STEM_MIN
            || length > compact.len()
            || !(length - DRAFT_STEM_MIN).is_multiple_of(DRAFT_STEM_STEP)
            || !compact.starts_with(&self.file_stem)
            || path.file_name().and_then(|name| name.to_str())
                != Some(format!("{}.json", self.file_stem).as_str())
        {
            return Err(TaskError::Issue(format!(
                "草稿文件名、file_stem 与 UUID 不一致：{}",
                path.display()
            )));
        }
        Ok(())
    }
}
