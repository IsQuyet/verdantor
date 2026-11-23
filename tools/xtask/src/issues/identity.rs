use crate::error::TaskError;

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
        let path = path.strip_suffix(".git").unwrap_or(path);
        let (owner, name) = path
            .split_once('/')
            .ok_or_else(|| TaskError::Issue("origin 缺少 owner/repository".into()))?;
        if !valid_component(owner) || !valid_component(name) {
            return Err(TaskError::Issue("origin 的 owner/repository 无效".into()));
        }
        Ok(Self {
            owner: owner.into(),
            name: name.into(),
        })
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
        let number = suffix
            .filter(|number| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|number| number.parse::<u64>().ok())
            .filter(|number| *number > 0)
            .ok_or_else(|| TaskError::Issue("Issue URL 与已确认仓库不一致，或编号无效".into()))?;
        Ok(number)
    }
}

fn valid_component(component: &str) -> bool {
    !component.is_empty()
        && !matches!(component, "." | "..")
        && component
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}
