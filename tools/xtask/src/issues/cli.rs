use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
};

use super::{identity::NoteId, version::VersionMode};
use crate::error::TaskError;

pub(super) const USAGE: &str = "cargo xtask issue note --input <local.json>\ncargo xtask issue preview|search --input <public.json> --version-mode head|actual|none\ncargo xtask issue create --input <public.json> --note <uuid> --version-mode head|actual|none [--new] [--confirmed-not-created]\ncargo xtask issue link --note <uuid> --url <issue-url>\nnote 私有输入：title、note、private.discoverer、private.recovery；可缺省未知信息。\n公开 JSON：title、type 与 record.yml 的字段 ID，均为字符串，不从私有暂记生成。\nhead: version 留空，展示提交标题（完整 HEAD 哈希），远端按完整哈希核验；actual: version 必填实际版本；none: version 留空，不读 HEAD。\n相关 diff 由记录者核对；工具不采集 branch/dirty。Priority 留空。\n候选需 --new 明确新建；Publishing 无可靠身份时，经调用者查证确未创建才用 --confirmed-not-created 重试；已有 URL 用 link 恢复。输入始终保留，POST 不自动重试。";

pub(super) enum Command {
    Note {
        input: PathBuf,
    },
    Public {
        action: Action,
        input: PathBuf,
        version_mode: VersionMode,
    },
    Link {
        note: NoteId,
        url: String,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Action {
    Preview,
    Search,
    Create {
        note: NoteId,
        choose_new: bool,
        confirmed_not_created: bool,
    },
}

#[derive(Default)]
struct Arguments {
    input: Option<PathBuf>,
    version_mode: Option<VersionMode>,
    note: Option<NoteId>,
    url: Option<String>,
    choose_new: bool,
    confirmed_not_created: bool,
}

pub(super) fn parse(args: &[OsString]) -> Result<Option<Command>, TaskError> {
    if args == [OsString::from("--help")] || args == [OsString::from("-h")] {
        return Ok(None);
    }
    let command = args
        .first()
        .and_then(|arg| arg.to_str())
        .filter(|arg| matches!(*arg, "note" | "preview" | "search" | "create" | "link"))
        .ok_or(TaskError::InvalidInput(USAGE))?;
    if args.len() == 2 && matches!(args[1].to_str(), Some("--help" | "-h")) {
        return Ok(None);
    }
    let arguments = parse_arguments(&args[1..])?;
    match command {
        "note"
            if arguments.note.is_none()
                && arguments.url.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Note {
                input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
            }))
        }
        "link"
            if arguments.input.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Link {
                note: arguments.note.ok_or(TaskError::InvalidInput(USAGE))?,
                url: arguments.url.ok_or(TaskError::InvalidInput(USAGE))?,
            }))
        }
        "preview" | "search" | "create" if arguments.url.is_none() => {
            public(command, arguments).map(Some)
        }
        _ => Err(TaskError::InvalidInput(USAGE)),
    }
}

fn public(command: &str, arguments: Arguments) -> Result<Command, TaskError> {
    let action = match command {
        "preview" | "search"
            if arguments.note.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            if command == "preview" {
                Action::Preview
            } else {
                Action::Search
            }
        }
        "create" => Action::Create {
            note: arguments.note.ok_or(TaskError::InvalidInput(USAGE))?,
            choose_new: arguments.choose_new,
            confirmed_not_created: arguments.confirmed_not_created,
        },
        _ => return Err(TaskError::InvalidInput(USAGE)),
    };
    Ok(Command::Public {
        action,
        input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
        version_mode: arguments
            .version_mode
            .ok_or(TaskError::InvalidInput(USAGE))?,
    })
}

fn parse_arguments(args: &[OsString]) -> Result<Arguments, TaskError> {
    let mut result = Arguments::default();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--input") if result.input.is_none() => {
                result.input = Some(PathBuf::from(value(&mut args)?));
            }
            Some("--note") if result.note.is_none() => {
                result.note = Some(NoteId::parse(utf8(value(&mut args)?)?)?);
            }
            Some("--url") if result.url.is_none() => {
                result.url = Some(utf8(value(&mut args)?)?.into());
            }
            Some("--version-mode") if result.version_mode.is_none() => {
                result.version_mode = Some(
                    VersionMode::parse(utf8(value(&mut args)?)?)
                        .ok_or(TaskError::InvalidInput(USAGE))?,
                );
            }
            Some("--new") if !result.choose_new => result.choose_new = true,
            Some("--confirmed-not-created") if !result.confirmed_not_created => {
                result.confirmed_not_created = true;
            }
            _ => return Err(TaskError::InvalidInput(USAGE)),
        }
    }
    Ok(result)
}

fn value<'a>(args: &mut impl Iterator<Item = &'a OsString>) -> Result<&'a OsStr, TaskError> {
    args.next()
        .filter(|value| !value.is_empty())
        .map(OsString::as_os_str)
        .ok_or(TaskError::InvalidInput(USAGE))
}

fn utf8(value: &OsStr) -> Result<&str, TaskError> {
    value.to_str().ok_or(TaskError::InvalidInput(USAGE))
}
