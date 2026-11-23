use std::{ffi::OsString, path::PathBuf};

use super::version::VersionMode;
use crate::error::TaskError;

pub(super) const USAGE: &str = "cargo xtask issue preview|search|create --input <json> --version-mode head|actual|none [--new]\nJSON: title、type 与 record.yml 的公开字段 ID，值均为字符串。\nhead: version 留空，填入当前 HEAD，创建前核验远端提交；actual: version 必填实际程序版本；none: version 留空，不读取 HEAD。\n相关 diff 是否影响事项由记录者核对；工具不采集 branch/dirty 或私有现场。\ncreate 遇候选先返回；核对后以 --new 明确选择新建。Priority 留空。\npreview 离线；search/create 使用当前目录 Git origin 指向的 GitHub 仓库。输入文件始终保留。";

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Action {
    Preview,
    Search,
    Create { choose_new: bool },
}

pub(super) struct Options {
    pub(super) action: Action,
    pub(super) input: PathBuf,
    pub(super) version_mode: VersionMode,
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
    let mut version_mode = None;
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
            Some("--version-mode") if version_mode.is_none() => {
                version_mode = Some(
                    args.get(index + 1)
                        .and_then(|arg| arg.to_str())
                        .and_then(VersionMode::parse)
                        .ok_or(TaskError::InvalidInput(USAGE))?,
                );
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
    let version_mode = version_mode.ok_or(TaskError::InvalidInput(USAGE))?;
    Ok(Some(Options {
        action,
        input,
        version_mode,
    }))
}
