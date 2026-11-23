use std::{ffi::OsString, path::Path};

use serde::Serialize;
use serde_json::json;

use super::{
    cli::{self, Action, Command},
    form::Form,
    git,
    github::Github,
    input::{Input, Submission},
    limits::SEARCH_LIMIT,
    local::{self, LocalNote},
    publish::{self, Decision},
    version::VersionMode,
};
use crate::error::TaskError;

pub(crate) fn run(directory: &Path, args: &[OsString]) -> Result<(), TaskError> {
    match cli::parse(args)? {
        None => {
            println!("{}", cli::USAGE);
            Ok(())
        }
        Some(Command::Note { input }) => {
            eprintln!("输入保留于 {}", input.display());
            let record = local::create(directory, LocalNote::load(&input)?)?;
            print_json(&json!({"status":"noted", "note":record.id(), "path":record.path}))
        }
        Some(Command::Link { note, url }) => {
            let root = git::root(directory)?;
            let repository = git::repository(&root)?;
            let issue = publish::link(&root, &repository, note, &url)?;
            print_json(&json!({"status":"linked", "note":note, "issue":issue}))
        }
        Some(Command::Public {
            action,
            input,
            version_mode,
        }) => public(directory, action, &input, version_mode),
    }
}

fn public(
    directory: &Path,
    action: Action,
    path: &Path,
    mode: VersionMode,
) -> Result<(), TaskError> {
    eprintln!("输入保留于 {}", path.display());
    let root = git::root(directory)?;
    let repository = git::repository(&root)?;
    let form = Form::load(&root)?;
    let version = mode.resolve(&root)?;
    let input = Input::load(path, &form, &version)?;
    let body = input.render(&form);
    match action {
        Action::Preview => print_json(&json!({
            "status":"preview", "repository":repository.slug(), "title":input.title, "type":input.issue_type,
            "type_verified":false, "version_mode":version.mode(), "version_remote_verified":false,
            "remote_validation":"离线预览：Type、权限、仓库状态及 head 提交可取得性尚未经远端校验", "body":body
        })),
        Action::Search => {
            let candidates = Github::new(&root, &repository).search(&input)?;
            print_json(
                &json!({"status":"searched", "repository":repository.slug(), "candidates":candidates, "limit":SEARCH_LIMIT, "scope":"open_and_closed"}),
            )
        }
        Action::Create {
            note,
            choose_new,
            confirmed_not_created,
        } => {
            let submission = Submission {
                title: input.title.clone(),
                issue_type: input.issue_type.clone(),
                body,
            };
            let request = publish::Request {
                input: &input,
                submission,
                version: &version,
                choose_new,
                confirmed_not_created,
            };
            match publish::create(&root, &repository, note, &request)? {
                Decision::Candidates(candidates) => {
                    print_json(
                        &json!({"status":"candidates_require_decision", "note":note, "repository":repository.slug(), "candidates":candidates, "next":"核对后复用已有 Issue 并 link；明确新建时重新 create --new"}),
                    )?;
                    Err(TaskError::Issue(
                        "已发现候选，尚未创建；需要明确选择新建".into(),
                    ))
                }
                Decision::Created(issue) => print_json(
                    &json!({"status":"created_and_verified", "note":note, "issue":issue}),
                ),
            }
        }
    }
}

fn print_json(value: &impl Serialize) -> Result<(), TaskError> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|error| TaskError::Issue(format!("序列化 Issue 结果失败：{error}")))?;
    println!("{json}");
    Ok(())
}
