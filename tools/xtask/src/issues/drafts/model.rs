use std::path::Path;

use serde::{Deserialize, Serialize};

use super::time;
use crate::{
    error::TaskError,
    issues::{
        form::text,
        git,
        identity::NoteId,
        input::Fields,
        limits::{DRAFT_STEM_MIN, DRAFT_STEM_STEP},
        version::VersionMode,
    },
};

const FORMAT_VERSION: u32 = 3;
pub(super) const UNKNOWN: &str = "未知";

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub(in crate::issues) enum DraftStatus {
    Open,
    Closed {
        closed_at: String,
        resolution: String,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::issues) struct LocalContext {
    pub(super) discoverer: String,
    pub(super) recovery: String,
}

impl Default for LocalContext {
    fn default() -> Self {
        Self {
            discoverer: UNKNOWN.to_owned(),
            recovery: UNKNOWN.to_owned(),
        }
    }
}

impl LocalContext {
    pub(super) fn from_options(discoverer: Option<&str>, recovery: Option<&str>) -> Self {
        Self {
            discoverer: discoverer.unwrap_or(UNKNOWN).trim().to_owned(),
            recovery: recovery.unwrap_or(UNKNOWN).trim().to_owned(),
        }
    }

    pub(super) fn updated(&self, discoverer: Option<&str>, recovery: Option<&str>) -> Self {
        Self {
            discoverer: discoverer
                .map_or_else(|| self.discoverer.clone(), |value| value.trim().to_owned()),
            recovery: recovery
                .map_or_else(|| self.recovery.clone(), |value| value.trim().to_owned()),
        }
    }

    pub(super) fn validate(&self) -> Result<(), TaskError> {
        for (name, value) in [
            ("local.discoverer", &self.discoverer),
            ("local.recovery", &self.recovery),
        ] {
            text(value, name)?;
            if value.trim().is_empty() {
                return Err(TaskError::Issue(format!(
                    "{name} 未知时请明确填写{UNKNOWN}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::issues) struct Draft {
    pub(super) format_version: u32,
    pub(in crate::issues) id: NoteId,
    pub(super) file_stem: String,
    pub(super) version_mode: VersionMode,
    pub(super) created_at: String,
    pub(super) updated_at: String,
    pub(super) status: DraftStatus,
    pub(super) local: LocalContext,
    pub(super) input: Fields,
}

impl Draft {
    pub(super) fn create(
        id: NoteId,
        file_stem: String,
        mode: VersionMode,
        now: String,
        local: LocalContext,
        input: Fields,
    ) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            id,
            file_stem,
            version_mode: mode,
            created_at: now.clone(),
            updated_at: now,
            status: DraftStatus::Open,
            local,
            input,
        }
    }

    pub(super) fn update_from(
        existing: &Self,
        mode: VersionMode,
        now: String,
        local: LocalContext,
        input: Fields,
    ) -> Self {
        let updated_at = monotonic_timestamp(now, [&existing.created_at, &existing.updated_at]);
        Self {
            format_version: FORMAT_VERSION,
            id: existing.id,
            file_stem: existing.file_stem.clone(),
            version_mode: mode,
            created_at: existing.created_at.clone(),
            updated_at,
            status: existing.status.clone(),
            local,
            input,
        }
    }

    pub(in crate::issues) fn is_closed(&self) -> bool {
        matches!(self.status, DraftStatus::Closed { .. })
    }

    pub(super) fn close(&mut self, now: String, resolution: &str) -> Result<(), TaskError> {
        if self.is_closed() {
            return Err(TaskError::Issue(
                "草稿已处于 closed 状态；如需变更请先执行 issue reopen".into(),
            ));
        }
        let resolution = resolution.trim().to_owned();
        if resolution.is_empty() {
            return Err(TaskError::Issue(
                "关闭本地草稿必须提供非空 --resolution（如提交号与结论）".into(),
            ));
        }
        let closed_at = monotonic_timestamp(now, [&self.created_at, &self.updated_at]);
        self.updated_at.clone_from(&closed_at);
        self.status = DraftStatus::Closed {
            closed_at,
            resolution,
        };
        Ok(())
    }

    pub(super) fn reopen(&mut self, now: String) -> Result<(), TaskError> {
        let DraftStatus::Closed { closed_at, .. } = &self.status else {
            return Err(TaskError::Issue("草稿当前已是 open 状态".into()));
        };
        self.updated_at = monotonic_timestamp(now, [&self.created_at, &self.updated_at, closed_at]);
        self.status = DraftStatus::Open;
        Ok(())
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
        if self.version_mode == VersionMode::Commit
            && !git::is_full_commit_hash(self.input.version_field())
        {
            return Err(TaskError::Issue(format!(
                "受管理 commit 草稿的 input.version 必须为已冻结的完整提交哈希：{}",
                path.display()
            )));
        }
        time::validate_utc(&self.created_at, "created_at")?;
        time::validate_utc(&self.updated_at, "updated_at")?;
        if self.updated_at < self.created_at {
            return Err(TaskError::Issue(format!(
                "草稿 updated_at 早于 created_at：{}",
                path.display()
            )));
        }
        self.local.validate()?;
        if let DraftStatus::Closed {
            closed_at,
            resolution,
        } = &self.status
        {
            time::validate_utc(closed_at, "status.closed_at")?;
            if closed_at < &self.created_at {
                return Err(TaskError::Issue(format!(
                    "草稿 closed_at 早于 created_at：{}",
                    path.display()
                )));
            }
            if resolution.trim().is_empty() {
                return Err(TaskError::Issue(format!(
                    "已关闭草稿缺少非空 status.resolution：{}",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

fn monotonic_timestamp<'a>(now: String, bounds: impl IntoIterator<Item = &'a String>) -> String {
    bounds.into_iter().fold(now, |current, bound| {
        if current.as_str() < bound.as_str() {
            bound.clone()
        } else {
            current
        }
    })
}
