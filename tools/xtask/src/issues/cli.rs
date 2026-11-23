use std::{ffi::OsString, path::PathBuf};

use crate::error::TaskError;

pub(super) const USAGE: &str = "cargo xtask issue preview|search|create --input <json> [--new]\nJSON: title、type 与 record.yml 的字段 ID，值均为字符串。\ncreate 遇候选先返回；核对后以 --new 明确选择新建。Priority 留空。\npreview 离线；search/create 使用当前目录 Git origin 指向的 GitHub 仓库。输入文件始终保留。";

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Action {
    Preview,
    Search,
    Create { choose_new: bool },
}

pub(super) struct Options {
    pub(super) action: Action,
    pub(super) input: PathBuf,
}

pub(super) fn parse(args: &[OsString]) -> Result<Option<Options>, TaskError> {
    if args == [OsString::from("--help")] || args == [OsString::from("-h")] {
        return Ok(None);
    }
    let action = match args.first().and_then(|arg| arg.to_str()) {
        Some("preview") => Action::Preview,
        Some("search") => Action::Search,
        Some("create") => Action::Create { choose_new: false },
        _ => return Err(TaskError::InvalidInput(USAGE)),
    };
    let mut input = None;
    let mut choose_new = false;
    let mut index = 1;
    while index < args.len() {
        match args[index].to_str() {
            Some("--input") if input.is_none() => {
                let value = args
                    .get(index + 1)
                    .filter(|arg| !arg.is_empty())
                    .ok_or(TaskError::InvalidInput(USAGE))?;
                input = Some(PathBuf::from(value));
                index += 2;
            }
            Some("--new") if matches!(action, Action::Create { .. }) && !choose_new => {
                choose_new = true;
                index += 1;
            }
            Some("--help" | "-h") if args.len() == 2 => return Ok(None),
            _ => return Err(TaskError::InvalidInput(USAGE)),
        }
    }
    let input = input.ok_or(TaskError::InvalidInput(USAGE))?;
    let action = if matches!(action, Action::Create { .. }) {
        Action::Create { choose_new }
    } else {
        action
    };
    Ok(Some(Options { action, input }))
}
