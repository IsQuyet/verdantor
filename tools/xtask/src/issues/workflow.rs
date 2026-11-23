use std::{ffi::OsString, path::Path};

use serde::Serialize;
use serde_json::json;

use super::{
    cli::{self, Action},
    form::Form,
    git,
    github::Github,
    input::Input,
    limits::SEARCH_LIMIT,
};
use crate::error::TaskError;

pub(crate) fn run(directory: &Path, args: &[OsString]) -> Result<(), TaskError> {
    let Some(options) = cli::parse(args)? else {
        println!("{}", cli::USAGE);
        return Ok(());
    };
    // 此工具从不写入、移动或删除调用方的输入；每次调用都重新采集现场与读取表单。
    eprintln!("输入保留于 {}", options.input.display());
    let snapshot = git::collect(directory)?;
    let form = Form::load(&snapshot.root)?;
    let input = Input::load(&options.input, &form)?;
    let body = input.render(&form, &snapshot);
    let github = Github::new(&snapshot.root, &snapshot.repository);
    match options.action {
        Action::Preview => print_json(&json!({
            "status": "preview",
            "repository": snapshot.repository.slug(),
            "title": input.title,
            "type": input.issue_type,
            "type_verified": false,
            "remote_validation": "离线预览：Type、权限与仓库状态尚未经远端校验",
            "body": body
        })),
        Action::Search => {
            let candidates = github.search(&input)?;
            print_json(
                &json!({ "status": "searched", "repository": snapshot.repository.slug(), "candidates": candidates, "limit": SEARCH_LIMIT, "scope": "open_and_closed" }),
            )
        }
        Action::Create { choose_new } => {
            github.check_create(&input.issue_type)?;
            let candidates = github.search(&input)?;
            if !candidates.is_empty() && !choose_new {
                print_json(
                    &json!({ "status": "candidates_require_decision", "repository": snapshot.repository.slug(), "candidates": candidates, "next": "核对候选并选择复用；明确选择新建时重新运行 create --new" }),
                )?;
                return Err(TaskError::Issue(
                    "已发现候选，尚未创建；需要明确选择新建".into(),
                ));
            }
            let created = github.create(&input, &body)?;
            print_json(&json!({ "status": "created_and_verified", "issue": created }))
        }
    }
}

fn print_json(value: &impl Serialize) -> Result<(), TaskError> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|error| TaskError::Issue(format!("序列化 Issue 结果失败：{error}")))?;
    println!("{json}");
    Ok(())
}
