use std::{fs, path::Path};

use serde::{Deserialize, Serialize};

use super::super::{
    form::{single_line, text},
    identity::{IssueIdentity, NoteId, Repository},
    input::Submission,
};
use crate::error::TaskError;

pub(super) const FORMAT_VERSION: u32 = 1;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::issues) struct PrivateContext {
    #[serde(default = "unknown")]
    discoverer: String,
    #[serde(default = "unknown")]
    recovery: String,
}

impl Default for PrivateContext {
    fn default() -> Self {
        Self {
            discoverer: unknown(),
            recovery: unknown(),
        }
    }
}

fn unknown() -> String {
    "未知".into()
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::issues) struct LocalNote {
    #[serde(default)]
    title: String,
    #[serde(default)]
    note: String,
    #[serde(default)]
    pub(in crate::issues) private: PrivateContext,
}

impl LocalNote {
    pub(in crate::issues) fn load(path: &Path) -> Result<Self, TaskError> {
        let bytes = fs::read(path)
            .map_err(|error| TaskError::Issue(format!("读取本地暂记输入失败：{error}")))?;
        let note: Self = serde_json::from_slice(&bytes)
            .map_err(|error| TaskError::Issue(format!("本地暂记输入无效：{error}")))?;
        note.validate()?;
        Ok(note)
    }

    fn validate(&self) -> Result<(), TaskError> {
        if !self.title.is_empty() {
            single_line(&self.title, "本地 title")?;
        }
        text(&self.note, "本地 note")?;
        self.private.validate()
    }
}

impl PrivateContext {
    fn validate(&self) -> Result<(), TaskError> {
        for (name, value) in [
            ("private.discoverer", &self.discoverer),
            ("private.recovery", &self.recovery),
        ] {
            text(value, name)?;
            if value.trim().is_empty() {
                return Err(TaskError::Issue(format!("{name} 未知时请明确填写未知")));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub(in crate::issues) enum State {
    Pending {
        note: LocalNote,
    },
    Publishing {
        note: LocalNote,
        repository: Repository,
        submission: Submission,
        known: Option<IssueIdentity>,
        diagnostic: Option<String>,
    },
    Linked {
        issue: IssueIdentity,
        private: PrivateContext,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    pub(super) format_version: u32,
    pub(super) id: NoteId,
    pub(super) state: State,
}

impl Record {
    pub(super) fn validate(&self, expected_id: NoteId) -> Result<(), TaskError> {
        if self.format_version != FORMAT_VERSION {
            return Err(TaskError::Issue(format!(
                "未知本地记录格式版本：{}",
                self.format_version
            )));
        }
        if self.id != expected_id {
            return Err(TaskError::Issue("本地记录 UUID 与路径不一致".into()));
        }
        match &self.state {
            State::Pending { note } => note.validate(),
            State::Publishing {
                note,
                repository,
                submission,
                known,
                diagnostic,
            } => {
                note.validate()?;
                single_line(&submission.title, "冻结 title")?;
                single_line(&submission.issue_type, "冻结 type")?;
                text(&submission.body, "冻结 body")?;
                if let Some(issue) = known {
                    issue.validate()?;
                    if issue.repository != *repository {
                        return Err(TaskError::Issue(
                            "本地已知 Issue 与冻结目标仓库不一致".into(),
                        ));
                    }
                }
                if let Some(diagnostic) = diagnostic {
                    text(diagnostic, "发布诊断")?;
                }
                Ok(())
            }
            State::Linked { issue, private } => {
                issue.validate()?;
                private.validate()
            }
        }
    }
}
