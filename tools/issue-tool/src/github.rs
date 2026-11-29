use std::path::Path;
use std::process::{Command, Output, Stdio};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::error::IssueError;
use crate::identity::{IssueIdentity, Repository};
use crate::input::Input;
use crate::limits::SEARCH_LIMIT;

pub(super) struct Github<'a> {
    directory: &'a Path,
    pub(super) repository: &'a Repository,
}

#[derive(Deserialize)]
struct RepositoryResponse {
    full_name: String,
    has_issues: bool,
    archived: bool,
    permissions: Permissions,
}

#[derive(Deserialize)]
struct Permissions {
    push: bool,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Candidate {
    number: u64,
    url: String,
    title: String,
    state: String,
}

#[derive(Deserialize)]
struct RemoteIssue {
    number: u64,
    html_url: String,
    repository_url: String,
    pull_request: Option<serde_json::Value>,
}

impl<'a> Github<'a> {
    pub(super) fn new(directory: &'a Path, repository: &'a Repository) -> Self {
        Self {
            directory,
            repository,
        }
    }

    pub(super) fn check_writable(&self) -> Result<(), IssueError> {
        let repository: RepositoryResponse =
            self.api(&format!("repos/{}", self.repository.slug()))?;
        if !repository
            .full_name
            .eq_ignore_ascii_case(&self.repository.slug())
        {
            return Err(IssueError::Issue("远端仓库身份与本地 origin 不一致".into()));
        }
        if !repository.has_issues || repository.archived || !repository.permissions.push {
            return Err(IssueError::Issue(
                "目标仓库必须开启 Issues、处于可写状态，且当前账号具备写入权限".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn check_commit(&self, head: &str) -> Result<(), IssueError> {
        #[derive(Deserialize)]
        struct CommitResponse {
            sha: String,
        }
        let commit: CommitResponse = self.api(&self.repository.api(&format!("commits/{head}")))?;
        if commit.sha != head {
            return Err(IssueError::Issue(
                "目标仓库返回的提交身份与当前 HEAD 不一致，本次未发送".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn search(&self, input: &Input) -> Result<Vec<Candidate>, IssueError> {
        let title = search_phrase(&input.title);
        if title.is_empty() {
            return Err(IssueError::Issue("标题缺少可用于查重的文字或数字".into()));
        }
        let mut query = format!("\"{title}\"");
        if let Some(location) = input.location() {
            let location = search_phrase(location);
            if !location.is_empty() {
                query = format!("{query} OR \"{location}\"");
            }
        }
        query.push_str(" in:title,body");
        let limit = SEARCH_LIMIT.to_string();
        let output = self
            .command()
            .args([
                "issue",
                "list",
                "--repo",
                &self.repository.slug(),
                "--state",
                "all",
                "--limit",
                &limit,
                "--search",
                &query,
                "--json",
                "number,url,title,state",
            ])
            .output()
            .map_err(|error| IssueError::Issue(format!("查重进程启动失败：{error}")))?;
        let candidates: Vec<Candidate> = decode(&output, "Issue 查重")?;
        if candidates.len() > SEARCH_LIMIT {
            return Err(IssueError::Issue("查重返回超过约定的候选数量".into()));
        }
        for candidate in &candidates {
            if self.repository.issue_number(&candidate.url)? != candidate.number
                || !matches!(candidate.state.as_str(), "OPEN" | "CLOSED")
                || candidate.title.trim().is_empty()
            {
                return Err(IssueError::Issue("查重候选返回无效字段".into()));
            }
        }
        Ok(candidates)
    }

    pub(super) fn read_identity(&self, url: &str) -> Result<IssueIdentity, IssueError> {
        let number = self.repository.issue_number(url)?;
        let issue: RemoteIssue = self.api(&self.repository.api(&format!("issues/{number}")))?;
        let expected_repository_url =
            format!("https://api.github.com/repos/{}", self.repository.slug());
        if issue.number != number
            || issue.html_url != url
            || !issue
                .repository_url
                .eq_ignore_ascii_case(&expected_repository_url)
        {
            return Err(IssueError::Issue(
                "Issue 回读身份与目标仓库、编号或 URL 不一致".into(),
            ));
        }
        if issue.pull_request.is_some() {
            return Err(IssueError::Issue(
                "关联目标是 Pull Request，需要真正的 Issue".into(),
            ));
        }
        Ok(IssueIdentity {
            repository: self.repository.clone(),
            number,
            url: issue.html_url,
        })
    }

    fn api<T: DeserializeOwned>(&self, endpoint: &str) -> Result<T, IssueError> {
        let output = self
            .command()
            .args([
                "api",
                "--hostname",
                "github.com",
                "--method",
                "GET",
                endpoint,
            ])
            .output()
            .map_err(|error| IssueError::Issue(format!("GitHub 读取进程启动失败：{error}")))?;
        decode(&output, "GitHub 读取")
    }

    pub(super) fn command(&self) -> Command {
        let mut command = Command::new("gh");
        command
            .current_dir(self.directory)
            .env("GH_HOST", "github.com")
            .env("GH_PROMPT_DISABLED", "1")
            .env("GH_PAGER", "cat")
            .env_remove("GH_REPO")
            .stdin(Stdio::null());
        command
    }
}

fn decode<T: DeserializeOwned>(output: &Output, operation: &str) -> Result<T, IssueError> {
    if !output.status.success() {
        return Err(IssueError::Issue(format!(
            "{operation}失败（{}）：{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|error| IssueError::Issue(format!("{operation}返回无效 JSON：{error}")))
}

fn search_phrase(value: &str) -> String {
    value
        .split(|character: char| !character.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .take(12)
        .collect::<Vec<_>>()
        .join(" ")
}
