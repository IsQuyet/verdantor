use serde::{Deserialize, Serialize};

use crate::error::IssueError;

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "String", into = "String")]
pub(super) struct Repository {
    owner: String,
    name: String,
}

impl Repository {
    pub(super) fn from_remote(remote: &str) -> Result<Self, IssueError> {
        let path = remote
            .strip_prefix("https://github.com/")
            .or_else(|| remote.strip_prefix("git@github.com:"))
            .or_else(|| remote.strip_prefix("ssh://git@github.com/"))
            .ok_or_else(|| {
                IssueError::Issue("origin 必须是 github.com 的 HTTPS 或 SSH 仓库 URL".into())
            })?;
        Self::try_from(path.strip_suffix(".git").unwrap_or(path).to_owned())
    }

    pub(super) fn components(&self) -> (&str, &str) {
        (&self.owner, &self.name)
    }

    pub(super) fn slug(&self) -> String {
        format!("{}/{}", self.owner, self.name)
    }

    pub(super) fn api(&self, suffix: &str) -> String {
        format!("repos/{}/{}", self.slug(), suffix)
    }

    pub(super) fn issue_number(&self, url: &str) -> Result<u64, IssueError> {
        let prefix = format!("https://github.com/{}/issues/", self.slug());
        let suffix = url
            .get(..prefix.len())
            .filter(|value| value.eq_ignore_ascii_case(&prefix))
            .and_then(|_| url.get(prefix.len()..));
        suffix
            .filter(|number| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|number| number.parse::<u64>().ok())
            .filter(|number| *number > 0)
            .ok_or_else(|| IssueError::Issue("Issue URL 与已确认仓库不一致，或编号无效".into()))
    }
}

impl TryFrom<String> for Repository {
    type Error = IssueError;
    fn try_from(path: String) -> Result<Self, Self::Error> {
        let (owner, name) = path
            .split_once('/')
            .ok_or_else(|| IssueError::Issue("仓库身份缺少 owner/repository".into()))?;
        if !valid_component(owner) || !valid_component(name) {
            return Err(IssueError::Issue("仓库 owner/repository 无效".into()));
        }
        Ok(Self {
            owner: owner.into(),
            name: name.into(),
        })
    }
}

impl From<Repository> for String {
    fn from(repository: Repository) -> Self {
        repository.slug()
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct IssueIdentity {
    pub(super) repository: Repository,
    pub(super) number: u64,
    pub(super) url: String,
}

impl IssueIdentity {
    pub(super) fn validate(&self) -> Result<(), IssueError> {
        if self.repository.issue_number(&self.url)? != self.number {
            return Err(IssueError::Issue("Issue 编号与 URL 不一致".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ManuscriptId(String);

impl ManuscriptId {
    pub(super) fn new() -> Self {
        Self(format!("DRAFT-{:X}", uuid::Uuid::new_v4().simple()))
    }

    pub(super) fn is_generated(&self) -> bool {
        self.0
            .strip_prefix("DRAFT-")
            .is_some_and(|suffix| suffix.len() == 32 && uuid::Uuid::try_parse(suffix).is_ok())
    }

    pub(super) fn parse(value: &str) -> Result<Self, IssueError> {
        let id = Self(value.to_ascii_uppercase());
        if id.is_generated() {
            return Ok(id);
        }
        if value.len() <= 96
            && let Some((prefix, number)) = value.split_once('-')
            && !prefix.is_empty()
            && prefix.bytes().all(|byte| byte.is_ascii_alphabetic())
            && number.split('.').all(|part| {
                !part.is_empty()
                    && part.bytes().all(|byte| byte.is_ascii_digit())
                    && part.bytes().any(|byte| byte != b'0')
            })
        {
            return Ok(id);
        }
        Err(IssueError::Issue(
            "事项标识无效，请使用模板生成的标识或完整任务 ID，例如 TASK-12".into(),
        ))
    }

    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

fn valid_component(component: &str) -> bool {
    !component.is_empty()
        && !matches!(component, "." | "..")
        && component
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}
