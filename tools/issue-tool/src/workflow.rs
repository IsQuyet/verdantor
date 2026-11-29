use std::ffi::OsString;
use std::path::Path;

use serde_json::{Value, json};

use crate::cli::{self, Action, Command, IdentitySource};
use crate::error::IssueError;
use crate::form::Form;
use crate::github::Github;
use crate::identity::{ManuscriptId, Repository};
use crate::input::{Input, Submission};
use crate::limits::SEARCH_LIMIT;
use crate::local::{self, LockedRecord, State};
use crate::manuscript::{self, Manuscript};
use crate::{backlog, git, publish, sections};

pub(super) fn run(directory: &Path, args: &[OsString]) -> Result<(), IssueError> {
    let command = cli::parse(args)?;
    if matches!(command, Command::Help) {
        println!("{}", cli::USAGE);
        return Ok(());
    }
    let root = git::root(directory)?;
    match command {
        Command::Help => Ok(()),
        Command::BacklogInit => {
            let paths = backlog::initialize(&root)?;
            print_json(
                &json!({"status":"initialized", "checkout":paths.checkout, "shared":paths.shared}),
            )
        }
        Command::BacklogDetach => {
            let paths = backlog::detach(&root)?;
            print_json(
                &json!({"status":"detached", "checkout":paths.checkout, "shared":paths.shared}),
            )
        }
        Command::Template => {
            print!("{}", manuscript::template(&Form::load(&root)?));
            Ok(())
        }
        Command::Manuscript { path, action } => {
            act(&root, &manuscript::read(&directory.join(path))?, action)
        }
        Command::State { source, url } => {
            let (id, created_at) = match source {
                IdentitySource::File(path) => {
                    let draft = manuscript::read(&directory.join(path))?;
                    (draft.id, Some(draft.created_at))
                }
                IdentitySource::Id(id) => (ManuscriptId::parse(id)?, None),
            };
            publication_state(&root, &id, created_at.as_deref(), url)
        }
    }
}

fn publication_state(
    root: &Path,
    id: &ManuscriptId,
    created_at: Option<&str>,
    url: Option<&str>,
) -> Result<(), IssueError> {
    let name = id.as_str();
    if let Some(url) = url {
        let repository = git::repository(root)?;
        repository.issue_number(url)?;
        let record = LockedRecord::open(root, id, created_at)?;
        let issue = publish::link(root, &repository, record, url)?;
        return print_json(&json!({"status":"linked", "id":name, "issue":issue}));
    }
    let state = local::state(root, id, created_at)?;
    let (status, issue) = match &state {
        State::Pending => ("pending", None),
        State::Publishing { known, .. } => ("publishing", known.as_ref()),
        State::Linked { issue } => ("linked", Some(issue)),
    };
    print_json(&json!({"id":name, "status":status, "issue":issue}))
}

fn act(root: &Path, draft: &Manuscript, action: Action) -> Result<(), IssueError> {
    let name = draft.id.as_str();
    let form = Form::load(root)?;
    let (fields, mode) =
        sections::public_fields(&form, &draft.title, &draft.issue_type, &draft.description)?;
    let version = mode.resolve(root, fields.version_field())?;
    let input = Input::from_fields(&fields, &form, &version)?;
    match action {
        Action::Prepare => print_json(&json!({
            "status":"prepared", "id":name, "title":input.title, "type":input.issue_type,
            "type_verified":false, "priority":draft.priority, "version_mode":version.mode(), "version_remote_verified":false,
            "body":input.render(&form)
        })),
        Action::Search => {
            let repository = git::repository(root)?;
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
            let repository = git::repository(root)?;
            let request = publish::Request {
                input: &input,
                submission: Submission {
                    title: input.title.clone(),
                    issue_type: input.issue_type.clone(),
                    body: input.render(&form),
                    priority: draft.priority.clone(),
                },
                version: &version,
                choose_new,
                confirmed_not_created,
            };
            let record = LockedRecord::open(root, &draft.id, Some(&draft.created_at))?;
            report_created(
                publish::create(root, &repository, record, &request)?,
                name,
                &repository,
            )
        }
    }
}

fn report_created(
    decision: publish::Decision,
    id: &str,
    repository: &Repository,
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

fn print_json(value: &Value) -> Result<(), IssueError> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|error| IssueError::Issue(format!("序列化 Issue 结果失败：{error}")))?;
    println!("{json}");
    Ok(())
}
