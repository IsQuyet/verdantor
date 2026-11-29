use std::ffi::OsString;
use std::path::Path;

use serde_json::json;

use super::cli::{Action, Command};
use super::{cli, client, sections, setup};
use crate::error::IssueError;
use crate::form::Form;
use crate::github::Github;
use crate::identity::BacklogId;
use crate::input::{Input, Submission};
use crate::limits::SEARCH_LIMIT;
use crate::local::{self, LockedRecord, State};
use crate::{git, publish};

pub(crate) fn run(directory: &Path, args: &[OsString]) -> Result<(), IssueError> {
    match cli::parse(args)? {
        Command::Help => {
            println!("{}", cli::USAGE);
            Ok(())
        }
        Command::Init => {
            let paths = setup::initialize(&git::root(directory)?)?;
            print_json(
                &json!({"status":"initialized", "checkout":paths.checkout, "shared":paths.shared}),
            )
        }
        Command::Detach => {
            let paths = setup::detach(&git::root(directory)?)?;
            print_json(
                &json!({"status":"detached", "checkout":paths.checkout, "shared":paths.shared}),
            )
        }
        Command::Template => {
            let form = Form::load(&git::root(directory)?)?;
            print!("{}", sections::template(&form));
            Ok(())
        }
        Command::Task { id, action } => {
            task(&git::root(directory)?, &BacklogId::parse(id)?, action)
        }
    }
}

fn task(root: &Path, id: &BacklogId, action: Action<'_>) -> Result<(), IssueError> {
    let task = client::view(root, id)?;
    let name = id.as_str();
    let created_at = &task.created_at;
    if matches!(action, Action::Status) {
        let state = local::backlog_state(root, id, created_at)?;
        let (status, issue) = match &state {
            State::Pending => ("pending", None),
            State::Publishing { known, .. } => ("publishing", known.as_ref()),
            State::Linked { issue } => ("linked", Some(issue)),
        };
        return print_json(
            &json!({"id":name, "status":status, "issue":issue, "archived":task.archived}),
        );
    }
    let repository = git::repository(root)?;
    if let Action::Link(url) = action {
        repository.issue_number(url)?;
        let record = LockedRecord::open_backlog(root, id, created_at)?;
        let issue = publish::link(root, &repository, record, url)?;
        return print_json(&json!({"status":"linked", "id":name, "issue":issue}));
    }
    if task.archived && matches!(action, Action::Create { .. }) {
        return Err(IssueError::Issue(
            "Backlog 事项已归档，请先恢复再发布".into(),
        ));
    }
    let form = Form::load(root)?;
    let (fields, mode) = sections::public_fields(
        &form,
        &task.title,
        task.issue_type.as_deref().unwrap_or_default(),
        &task.description,
    )?;
    let version = mode.resolve(root, fields.version_field())?;
    let input = Input::from_fields(&fields, &form, &version)?;
    match action {
        Action::Prepare => print_json(&json!({
            "status":"prepared", "id":name, "repository":repository.slug(),
            "title":input.title, "type":input.issue_type, "type_verified":false,
            "version_mode":version.mode(), "version_remote_verified":false,
            "body":input.render(&form)
        })),
        Action::Search => {
            let candidates = Github::new(root, &repository).search(&input)?;
            print_json(&json!({
                "status":"searched", "id":name, "repository":repository.slug(),
                "candidates":candidates, "limit":SEARCH_LIMIT, "scope":"open_and_closed"
            }))
        }
        Action::Create {
            choose_new,
            confirmed_not_created,
        } => {
            let request = publish::Request {
                input: &input,
                submission: Submission {
                    title: input.title.clone(),
                    issue_type: input.issue_type.clone(),
                    body: input.render(&form),
                },
                version: &version,
                choose_new,
                confirmed_not_created,
            };
            let record = LockedRecord::open_backlog(root, id, created_at)?;
            let result = publish::create(root, &repository, record, &request)?;
            report_created(result, name, &repository)
        }
        Action::Status | Action::Link(_) => unreachable!("本地状态和关联在解析正文前处理"),
    }
}

fn report_created(
    decision: publish::Decision,
    id: &str,
    repository: &crate::identity::Repository,
) -> Result<(), IssueError> {
    match decision {
        publish::Decision::Candidates(candidates) => {
            print_json(
                &json!({"status":"candidates_require_decision", "id":id, "repository":repository.slug(), "candidates":candidates, "next":"核对后复用已有 Issue 并 link；明确新建时重新 create --new"}),
            )?;
            Err(IssueError::Issue(
                "已发现候选，尚未创建；需要明确选择新建".into(),
            ))
        }
        publish::Decision::Created(issue) => {
            print_json(&json!({"status":"created_and_verified", "id":id, "issue":issue}))
        }
    }
}

fn print_json(value: &serde_json::Value) -> Result<(), IssueError> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|error| IssueError::Issue(format!("序列化 Issue 结果失败：{error}")))?;
    println!("{json}");
    Ok(())
}
