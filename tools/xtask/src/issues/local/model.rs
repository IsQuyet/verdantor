use serde::{Deserialize, Serialize};

use super::super::{
    form::{single_line, text},
    identity::{IssueIdentity, NoteId, Repository},
    input::Submission,
};
use crate::error::TaskError;

pub(super) const FORMAT_VERSION: u32 = 2;

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub(in crate::issues) enum State {
    Pending,
    Publishing {
        repository: Repository,
        submission: Submission,
        known: Option<IssueIdentity>,
        diagnostic: Option<String>,
    },
    Linked {
        issue: IssueIdentity,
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
                "未知发布事务格式版本：{}",
                self.format_version
            )));
        }
        if self.id != expected_id {
            return Err(TaskError::Issue("发布事务 UUID 与路径不一致".into()));
        }
        match &self.state {
            State::Pending => Ok(()),
            State::Publishing {
                repository,
                submission,
                known,
                diagnostic,
            } => {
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
            State::Linked { issue } => issue.validate(),
        }
    }
}
