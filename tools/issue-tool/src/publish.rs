use std::path::Path;

use super::{
    github::{Candidate, Github},
    github_create::{Created, Destination, Sent},
    identity::{IssueIdentity, Repository},
    input::{Input, Submission},
    local::{LockedRecord, State},
    version::Version,
};
use crate::error::{IssueCreateError, IssueError};

pub(super) struct Request<'a> {
    pub(super) input: &'a Input,
    pub(super) submission: Submission,
    pub(super) version: &'a Version,
    pub(super) choose_new: bool,
    pub(super) confirmed_not_created: bool,
}

pub(super) enum Decision {
    Candidates(Vec<Candidate>),
    Created(Created),
}

pub(super) fn create(
    root: &Path,
    repository: &Repository,
    mut record: LockedRecord,
    request: &Request<'_>,
) -> Result<Decision, IssueError> {
    ensure_publishable(&record, request.confirmed_not_created)?;
    let github = Github::new(root, repository);
    let destination = github.destination(&request.submission)?;
    if let Some(commit) = request.version.remote_commit() {
        github.check_commit(commit)?;
    }
    let candidates = github.search(request.input)?;
    if !candidates.is_empty() && !request.choose_new {
        return Ok(Decision::Candidates(candidates));
    }
    let publishing = State::Publishing {
        repository: repository.clone(),
        submission: request.submission.clone(),
        known: None,
        diagnostic: None,
    };
    // 持久化是发送屏障；失败时从未启动创建进程。
    record.replace(publishing)?;
    if let Err(error) = request.version.verify_before_send(root) {
        return Err(restore_pending(&mut record, &error.to_string()));
    }
    match github.send(&destination, &request.submission) {
        Err(IssueCreateError::NotStarted { detail }) => Err(restore_pending(&mut record, &detail)),
        Err(IssueCreateError::Uncertain { mut detail }) => {
            if let Err(error) = record.remember_publication(None, Some(detail.clone())) {
                detail = format!("{detail}；发布诊断保存失败：{error}");
            }
            Err(IssueError::IssueCreateUncertain { detail })
        }
        Ok(sent) => verify_and_link(
            &mut record,
            &github,
            &request.submission,
            &destination,
            sent,
        )
        .map(Decision::Created),
    }
}

fn ensure_publishable(
    record: &LockedRecord,
    confirmed_not_created: bool,
) -> Result<(), IssueError> {
    match record.state() {
        State::Pending if !confirmed_not_created => Ok(()),
        State::Pending => Err(IssueError::Issue(
            "--confirmed-not-created 仅用于无可靠身份的 Publishing 恢复".into(),
        )),
        State::Publishing { known: None, .. } if confirmed_not_created => Ok(()),
        State::Publishing {
            known: Some(issue), ..
        } => Err(IssueError::Issue(format!(
            "该草稿已有远端身份 #{} {}，请用 link 核对关联，禁止再次创建",
            issue.number, issue.url
        ))),
        State::Publishing { known: None, .. } => Err(IssueError::Issue(
            "该草稿为 Publishing，先查证远端；确未创建后才可显式 --confirmed-not-created，搜索无候选不会自动重发".into(),
        )),
        State::Linked { issue } => Err(IssueError::Issue(format!(
            "该草稿已关联 #{} {}，无需再次创建",
            issue.number, issue.url
        ))),
    }
}

fn restore_pending(record: &mut LockedRecord, detail: &str) -> IssueError {
    match record.replace(State::Pending) {
        Ok(()) => IssueError::Issue(format!("尚未发送请求，已恢复 Pending：{detail}")),
        Err(error) => IssueError::Issue(format!(
            "尚未发送请求，恢复 Pending 写入失败；保留 Publishing 现场：{detail}；{error}"
        )),
    }
}

fn verify_and_link(
    record: &mut LockedRecord,
    github: &Github<'_>,
    submission: &Submission,
    destination: &Destination,
    sent: Sent,
) -> Result<Created, IssueError> {
    let Sent { issue, diagnostic } = sent;
    record
        .remember_publication(Some(issue.clone()), diagnostic)
        .map_err(|error| IssueError::IssueCreatedUnverified {
            number: issue.number,
            url: issue.url.clone(),
            detail: format!("远端身份已取得，本地保存身份失败：{error}；请用 link 恢复"),
        })?;
    // 先保存可靠身份再发起回读；回读期间中断也保留 URL 并阻止重发。
    let created = match github.verify(&issue, submission, destination) {
        Ok(created) => created,
        Err(error) => {
            let mut detail = error.to_string();
            if let Err(error) =
                record.remember_publication(Some(issue.clone()), Some(detail.clone()))
            {
                detail = format!("{detail}；回读诊断保存失败：{error}");
            }
            return Err(IssueError::IssueCreatedUnverified {
                number: issue.number,
                url: issue.url,
                detail,
            });
        }
    };
    record
        .replace(State::Linked {
            issue: issue.clone(),
        })
        .map_err(|error| IssueError::IssueRemoteSucceededLocalFailed {
            number: issue.number,
            url: issue.url,
            detail: error.to_string(),
        })?;
    Ok(created)
}

pub(super) fn link(
    root: &Path,
    repository: &Repository,
    mut record: LockedRecord,
    url: &str,
) -> Result<IssueIdentity, IssueError> {
    match record.state() {
        State::Publishing {
            repository: frozen,
            known,
            ..
        } => {
            if frozen != repository || known.as_ref().is_some_and(|issue| issue.url != url) {
                return Err(IssueError::Issue(
                    "link 目标与 Publishing 中冻结的仓库或已知身份不一致".into(),
                ));
            }
        }
        State::Linked { issue } if issue.repository != *repository || issue.url != url => {
            return Err(IssueError::Issue("Linked 记录已关联其他事项".into()));
        }
        State::Pending | State::Linked { .. } => {}
    }
    let issue = Github::new(root, repository).read_identity(url)?;
    record
        .replace(State::Linked {
            issue: issue.clone(),
        })
        .map_err(|error| {
            IssueError::Issue(format!(
                "link 已只读核验 #{} {}，本地关联保存失败：{error}；请恢复后重试 link",
                issue.number, issue.url
            ))
        })?;
    Ok(issue)
}
