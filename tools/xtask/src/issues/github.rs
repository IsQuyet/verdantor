use std::{
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
    thread,
};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{identity::Repository, input::Input, limits::SEARCH_LIMIT};
use crate::error::TaskError;

pub(super) struct Github<'a> {
    directory: &'a Path,
    repository: &'a Repository,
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

#[derive(Deserialize)]
struct RepositoryIssueType {
    name: String,
    is_enabled: bool,
}

#[derive(Deserialize)]
struct AssignedIssueType {
    name: String,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Candidate {
    number: u64,
    url: String,
    title: String,
    state: String,
}

#[derive(Deserialize)]
struct Readback {
    number: u64,
    html_url: String,
    repository_url: String,
    title: String,
    body: String,
    #[serde(rename = "type")]
    issue_type: Option<AssignedIssueType>,
}

#[derive(Serialize)]
pub(super) struct Created {
    pub(super) number: u64,
    pub(super) url: String,
    pub(super) repository: String,
    pub(super) issue_type: String,
}

impl<'a> Github<'a> {
    pub(super) fn new(directory: &'a Path, repository: &'a Repository) -> Self {
        Self {
            directory,
            repository,
        }
    }

    pub(super) fn check_create(&self, issue_type: &str) -> Result<(), TaskError> {
        let repository: RepositoryResponse =
            self.api(&format!("repos/{}", self.repository.slug()))?;
        if !repository
            .full_name
            .eq_ignore_ascii_case(&self.repository.slug())
        {
            return Err(TaskError::Issue("远端仓库身份与本地 origin 不一致".into()));
        }
        if !repository.has_issues || repository.archived || !repository.permissions.push {
            return Err(TaskError::Issue(
                "目标仓库必须开启 Issues、处于可写状态，且当前账号具备写入权限".into(),
            ));
        }
        let types: Vec<RepositoryIssueType> = self.api(&self.repository.api("issue-types"))?;
        if !types
            .iter()
            .any(|kind| kind.is_enabled && kind.name == issue_type)
        {
            return Err(TaskError::Issue(format!(
                "目标仓库未启用 Issue Type：{issue_type}"
            )));
        }
        Ok(())
    }

    pub(super) fn check_commit(&self, head: &str) -> Result<(), TaskError> {
        #[derive(Deserialize)]
        struct CommitResponse {
            sha: String,
        }
        let commit: CommitResponse = self.api(&self.repository.api(&format!("commits/{head}")))?;
        if commit.sha != head {
            return Err(TaskError::Issue(
                "目标仓库返回的提交身份与当前 HEAD 不一致，本次未发送".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn search(&self, input: &Input) -> Result<Vec<Candidate>, TaskError> {
        let title = search_phrase(&input.title);
        if title.is_empty() {
            return Err(TaskError::Issue("标题缺少可用于查重的文字或数字".into()));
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
            .map_err(|error| TaskError::Issue(format!("查重进程启动失败：{error}")))?;
        let candidates: Vec<Candidate> = decode(&output, "Issue 查重")?;
        if candidates.len() > SEARCH_LIMIT {
            return Err(TaskError::Issue("查重返回超过约定的候选数量".into()));
        }
        for candidate in &candidates {
            if self.repository.issue_number(&candidate.url)? != candidate.number
                || !matches!(candidate.state.as_str(), "OPEN" | "CLOSED")
                || candidate.title.trim().is_empty()
            {
                return Err(TaskError::Issue("查重候选返回无效字段".into()));
            }
        }
        Ok(candidates)
    }

    pub(super) fn create(&self, input: &Input, body: &str) -> Result<Created, TaskError> {
        let mut child = self
            .command()
            .args([
                "issue",
                "create",
                "--repo",
                &self.repository.slug(),
                "--title",
                &input.title,
                "--type",
                &input.issue_type,
                "--body-file",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| TaskError::Issue(format!("创建进程未启动，尚未发送请求：{error}")))?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(TaskError::IssueCreateUncertain {
                detail: "创建进程未提供 stdin；先查证远端，禁止自动重试".into(),
            });
        };
        let (output, written) = thread::scope(|scope| {
            let writer = scope.spawn(move || stdin.write_all(body.as_bytes()));
            let output = child.wait_with_output();
            (output, writer.join())
        });
        let output = output.map_err(|error| TaskError::IssueCreateUncertain {
            detail: format!("等待创建响应失败：{error}"),
        })?;
        let stdout =
            String::from_utf8(output.stdout).map_err(|error| TaskError::IssueCreateUncertain {
                detail: format!("创建响应并非 UTF-8：{error}"),
            })?;
        let urls: Vec<_> = stdout
            .lines()
            .filter_map(|line| {
                let url = line.trim();
                self.repository
                    .issue_number(url)
                    .ok()
                    .map(|number| (number, url))
            })
            .collect();
        // 即使进程随后报错，只要已经返回目标 Issue 身份，就保留它并进入回读核验。
        if urls.len() != 1 {
            return Err(TaskError::IssueCreateUncertain {
                detail: format!(
                    "未取得唯一目标 Issue URL（{}）；stdout={stdout:?}；stderr={}；先查证远端，输入已保留；未自动重试",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                ),
            });
        }
        let (number, url) = urls[0];
        let readback = self.verify(number, url, input, body).map_err(|error| {
            TaskError::IssueCreatedUnverified {
                number,
                url: url.into(),
                detail: error.to_string(),
            }
        })?;
        if !output.status.success() || !matches!(written, Ok(Ok(()))) {
            return Err(TaskError::IssueCreatedUnverified {
                number,
                url: url.into(),
                detail: format!(
                    "已确认远端编号 {number}，创建进程或 stdin 收尾异常；进程状态 {}，请人工核对，未自动重试",
                    output.status
                ),
            });
        }
        Ok(readback)
    }

    fn verify(
        &self,
        number: u64,
        url: &str,
        input: &Input,
        body: &str,
    ) -> Result<Created, TaskError> {
        let issue: Readback = self.api(&self.repository.api(&format!("issues/{number}")))?;
        let expected_repository_url =
            format!("https://api.github.com/repos/{}", self.repository.slug());
        if issue.number != number
            || issue.html_url != url
            || self.repository.issue_number(&issue.html_url)? != number
            || !issue
                .repository_url
                .eq_ignore_ascii_case(&expected_repository_url)
        {
            return Err(TaskError::Issue(
                "已创建 Issue 的回读身份与目标仓库不一致".into(),
            ));
        }
        let kind = issue
            .issue_type
            .filter(|kind| kind.name == input.issue_type)
            .ok_or_else(|| {
                TaskError::Issue("已创建 Issue 的实际 Type 丢失或与请求不一致".into())
            })?;
        if issue.title != input.title || issue.body != body {
            return Err(TaskError::Issue(
                "已创建 Issue 的标题或正文与本次提交不一致".into(),
            ));
        }
        Ok(Created {
            number,
            url: issue.html_url,
            repository: self.repository.slug(),
            issue_type: kind.name,
        })
    }

    fn api<T: DeserializeOwned>(&self, endpoint: &str) -> Result<T, TaskError> {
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
            .map_err(|error| TaskError::Issue(format!("GitHub 读取进程启动失败：{error}")))?;
        decode(&output, "GitHub 读取")
    }

    fn command(&self) -> Command {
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

fn decode<T: DeserializeOwned>(output: &Output, operation: &str) -> Result<T, TaskError> {
    if !output.status.success() {
        return Err(TaskError::Issue(format!(
            "{operation}失败（{}）：{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|error| TaskError::Issue(format!("{operation}返回无效 JSON：{error}")))
}

fn search_phrase(value: &str) -> String {
    value
        .split(|character: char| !character.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .take(12)
        .collect::<Vec<_>>()
        .join(" ")
}
