use serde::{Deserialize, Serialize};

use super::super::{
    form::{single_line, text},
    identity::{IssueIdentity, Repository},
    input::Submission,
};
use crate::error::IssueError;

pub(super) const FORMAT_VERSION: u32 = 2;

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum State {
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

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ManuscriptStamp {
    #[serde(rename = "task_id")]
    pub(super) id: String,
    pub(super) created_at: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    pub(super) format_version: u32,
    // 保持原记录在换用文件入口后仍能拦截重复发送。
    #[serde(rename = "backlog")]
    pub(super) manuscript: ManuscriptStamp,
    pub(super) state: State,
}

impl Record {
    pub(super) fn validate(&self) -> Result<(), IssueError> {
        if self.format_version != FORMAT_VERSION {
            return Err(IssueError::Issue(format!(
                "未知发布事务格式版本：{}",
                self.format_version
            )));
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
                if let Some(priority) = &submission.priority {
                    single_line(priority, "冻结 priority")?;
                }
                if let Some(issue) = known {
                    issue.validate()?;
                    if issue.repository != *repository {
                        return Err(IssueError::Issue(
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
