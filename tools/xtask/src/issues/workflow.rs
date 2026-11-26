use std::{ffi::OsString, path::Path};

use serde::Serialize;
use serde_json::json;

use super::{
    cli::{self, Action, Command},
    drafts::{self, Source},
    export,
    form::Form,
    git,
    github::Github,
    identity::{NoteId, Repository},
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
        Some(Command::Index) => {
            let root = git::root(directory)?;
            let indexed = drafts::index(&root, &Form::load(&root)?)?;
            print_json(&json!({
                "status":"indexed",
                "count":indexed.count,
                "open":indexed.open,
                "closed":indexed.closed,
                "index":indexed.index
            }))
        }
        Some(Command::Close { input, resolution }) => {
            let root = git::root(directory)?;
            let updated = drafts::close(&root, &Form::load(&root)?, &input, &resolution)?;
            print_json(&json!({
                "status":"closed",
                "note":updated.id,
                "short_id":updated.file_stem,
                "draft_status":updated.status,
                "json":updated.json,
                "markdown":updated.markdown,
                "index":updated.index
            }))
        }
        Some(Command::Reopen { input }) => {
            let root = git::root(directory)?;
            let updated = drafts::reopen(&root, &Form::load(&root)?, &input)?;
            print_json(&json!({
                "status":"reopened",
                "note":updated.id,
                "short_id":updated.file_stem,
                "draft_status":updated.status,
                "json":updated.json,
                "markdown":updated.markdown,
                "index":updated.index
            }))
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
    requested: Option<VersionMode>,
) -> Result<(), TaskError> {
    eprintln!("输入保留于 {}", path.display());
    let root = git::root(directory)?;
    let repository = git::repository(&root)?;
    let form = Form::load(&root)?;
    let source = Source::load(path)?;
    let mode = source.mode(requested)?;
    let version = mode.resolve(&root, source.fields().version_field())?;
    let input = Input::from_fields(source.fields(), &form, &version)?;
    let body = input.render(&form);
    match action {
        Action::Prepare => print_json(&json!({
            "status":"prepared", "repository":repository.slug(), "title":input.title, "type":input.issue_type,
            "type_verified":false, "version_mode":version.mode(), "version_remote_verified":false,
            "remote_validation":"离线准备：Type、权限、仓库状态及 head 提交可取得性尚未经远端校验", "body":body
        })),
        Action::Export {
            output: Some(output),
            ..
        } => {
            export::write(&output, &body)?;
            print_json(&json!({
                "status":"exported", "output":output, "repository":repository.slug(),
                "title":input.title, "type":input.issue_type, "version_mode":version.mode(),
                "type_verified":false, "version_remote_verified":false,
                "remote_validation":"离线导出：Type、权限、仓库状态及 head 提交可取得性尚未经远端校验"
            }))
        }
        Action::Export { output: None, note } => {
            let exported =
                drafts::export(&root, &form, &source, mode, source.note(note)?, &version)?;
            print_json(&json!({
                "status":"exported", "note":exported.id, "short_id":exported.file_stem,
                "json":exported.json, "markdown":exported.markdown, "index":exported.index,
                "repository":repository.slug(), "title":input.title, "type":input.issue_type,
                "version_mode":version.mode(), "type_verified":false, "version_remote_verified":false,
                "remote_validation":"离线草稿：Type、权限、仓库状态及 head 提交可取得性尚未经远端校验"
            }))
        }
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
            if let Source::Managed(draft) = &source
                && draft.is_closed()
            {
                return Err(TaskError::Issue(
                    "本地草稿已关闭留档，不直接发布到 GitHub；如确认仍需公开登记，请先执行 issue reopen".into(),
                ));
            }
            let note = source
                .note(note)?
                .ok_or_else(|| TaskError::Issue("公开输入创建要求既有 --note".into()))?;
            let request = publish::Request {
                input: &input,
                submission: Submission {
                    title: input.title.clone(),
                    issue_type: input.issue_type.clone(),
                    body,
                },
                version: &version,
                choose_new,
                confirmed_not_created,
            };
            create(&root, &repository, note, &request)
        }
    }
}

fn create(
    root: &Path,
    repository: &Repository,
    note: NoteId,
    request: &publish::Request<'_>,
) -> Result<(), TaskError> {
    match publish::create(root, repository, note, request)? {
        Decision::Candidates(candidates) => {
            print_json(
                &json!({"status":"candidates_require_decision", "note":note, "repository":repository.slug(), "candidates":candidates, "next":"核对后复用已有 Issue 并 link；明确新建时重新 create --new"}),
            )?;
            Err(TaskError::Issue(
                "已发现候选，尚未创建；需要明确选择新建".into(),
            ))
        }
        Decision::Created(issue) => {
            print_json(&json!({"status":"created_and_verified", "note":note, "issue":issue}))
        }
    }
}

fn print_json(value: &impl Serialize) -> Result<(), TaskError> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|error| TaskError::Issue(format!("序列化 Issue 结果失败：{error}")))?;
    println!("{json}");
    Ok(())
}
