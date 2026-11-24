use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uuid::Uuid;

use crate::error::TaskError;

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "String", into = "String")]
pub(super) struct Repository {
    owner: String,
    name: String,
}

impl Repository {
    pub(super) fn from_remote(remote: &str) -> Result<Self, TaskError> {
        let path = remote
            .strip_prefix("https://github.com/")
            .or_else(|| remote.strip_prefix("git@github.com:"))
            .or_else(|| remote.strip_prefix("ssh://git@github.com/"))
            .ok_or_else(|| {
                TaskError::Issue("origin 必须是 github.com 的 HTTPS 或 SSH 仓库 URL".into())
            })?;
        Self::try_from(path.strip_suffix(".git").unwrap_or(path).to_owned())
    }

    pub(super) fn slug(&self) -> String {
        format!("{}/{}", self.owner, self.name)
    }

    pub(super) fn api(&self, suffix: &str) -> String {
        format!("repos/{}/{}", self.slug(), suffix)
    }

    pub(super) fn issue_number(&self, url: &str) -> Result<u64, TaskError> {
        let prefix = format!("https://github.com/{}/issues/", self.slug());
        let suffix = url
            .get(..prefix.len())
            .filter(|value| value.eq_ignore_ascii_case(&prefix))
            .and_then(|_| url.get(prefix.len()..));
        suffix
            .filter(|number| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|number| number.parse::<u64>().ok())
            .filter(|number| *number > 0)
            .ok_or_else(|| TaskError::Issue("Issue URL 与已确认仓库不一致，或编号无效".into()))
    }
}

impl TryFrom<String> for Repository {
    type Error = TaskError;
    fn try_from(path: String) -> Result<Self, Self::Error> {
        let (owner, name) = path
            .split_once('/')
            .ok_or_else(|| TaskError::Issue("仓库身份缺少 owner/repository".into()))?;
        if !valid_component(owner) || !valid_component(name) {
            return Err(TaskError::Issue("仓库 owner/repository 无效".into()));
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
    pub(super) fn validate(&self) -> Result<(), TaskError> {
        if self.repository.issue_number(&self.url)? != self.number {
            return Err(TaskError::Issue("Issue 编号与 URL 不一致".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct NoteId(Uuid);

impl NoteId {
    pub(super) fn new() -> Self {
        Self(Uuid::new_v4())
    }

    pub(super) fn compact(self) -> String {
        self.0.simple().to_string()
    }

    pub(super) fn parse(value: &str) -> Result<Self, TaskError> {
        Uuid::parse_str(value)
            .map(Self)
            .map_err(|error| TaskError::Issue(format!("note 必须为 UUID：{error}")))
    }
}

impl fmt::Display for NoteId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl Serialize for NoteId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for NoteId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

fn valid_component(component: &str) -> bool {
    !component.is_empty()
        && !matches!(component, "." | "..")
        && component
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}
