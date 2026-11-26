use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
};

use super::version::VersionMode;
use crate::error::TaskError;

pub(super) const USAGE: &str = concat!(
    "cargo xtask issue export --input <json> [--version-mode commit|actual|none] [--discoverer <text>] [--recovery <text>]\n",
    "cargo xtask issue export --input <json> [--version-mode commit|actual|none] --output <body.md>\n",
    "cargo xtask issue index\n",
    "cargo xtask issue close --input <draft.json> --resolution <text>\n",
    "cargo xtask issue reopen --input <draft.json>\n",
    "cargo xtask issue prepare|search --input <json> [--version-mode commit|actual|none]\n",
    "cargo xtask issue create --input <draft.json> [--version-mode commit|actual|none] [--new] [--confirmed-not-created]\n",
    "cargo xtask issue link --input <draft.json> --url <issue-url>\n",
    "公开输入：title、type 与 record.yml 字段 ID，均为字符串，须显式 --version-mode。\n",
    "受管理草稿（issues/<短ID>.json）：含格式版本、UUID、file_stem、version_mode、created_at、updated_at、status、local(discoverer/recovery) 与 input。\n",
    "commit: 接受 head（或留空，导出时立即冻结为当时 HEAD 完整哈希）或指定 40/64 位完整提交哈希，展示提交标题（完整哈希）并在发布前核验远端存在；\n",
    "actual: version 必填实际程序版本或构建标识；none: version 留空，不读 Git。\n",
    "local(discoverer/recovery) 仅保留在本地草稿与阅读稿中，prepare/create 发往 GitHub 时自动忽略，不污染远端。\n",
    "close/reopen 仅管理尚未发布到 GitHub 的本地草稿留档；已关联远端 Issue 的状态由 GitHub 管理，已关闭草稿不可直接 create。\n",
    "--output 仅导出最终正文，已有文件保留，父目录须存在，相对路径按调用目录解析。\n",
    "index 从权威 JSON 重建阅读稿和按时间分表的索引；create/link 须使用 issues/ 下的受管理草稿，发布事务锁由工具自动维护。\n",
    "候选需 --new 明确新建；Publishing 无可靠身份时，经查证确未创建才用 --confirmed-not-created；已有 URL 用 link。输入保留，POST 不自动重试。"
);

pub(super) enum Command {
    Public {
        action: Action,
        input: PathBuf,
        version_mode: Option<VersionMode>,
    },
    Close {
        input: PathBuf,
        resolution: String,
    },
    Reopen {
        input: PathBuf,
    },
    Index,
    Link {
        input: PathBuf,
        url: String,
    },
}

pub(super) enum Action {
    Prepare,
    Export {
        output: Option<PathBuf>,
        discoverer: Option<String>,
        recovery: Option<String>,
    },
    Search,
    Create {
        choose_new: bool,
        confirmed_not_created: bool,
    },
}

#[derive(Default)]
struct Arguments {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    version_mode: Option<VersionMode>,
    url: Option<String>,
    resolution: Option<String>,
    discoverer: Option<String>,
    recovery: Option<String>,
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
        .filter(|arg| {
            matches!(
                *arg,
                "prepare" | "export" | "close" | "reopen" | "index" | "search" | "create" | "link"
            )
        })
        .ok_or(TaskError::InvalidInput(USAGE))?;
    if args.len() == 2 && matches!(args[1].to_str(), Some("--help" | "-h")) {
        return Ok(None);
    }
    if command == "index" {
        return if args.len() == 1 {
            Ok(Some(Command::Index))
        } else {
            Err(TaskError::InvalidInput(USAGE))
        };
    }
    let arguments = parse_arguments(&args[1..])?;
    match command {
        "close"
            if arguments.output.is_none()
                && arguments.url.is_none()
                && arguments.discoverer.is_none()
                && arguments.recovery.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Close {
                input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
                resolution: arguments.resolution.ok_or(TaskError::InvalidInput(USAGE))?,
            }))
        }
        "reopen"
            if arguments.output.is_none()
                && arguments.url.is_none()
                && arguments.resolution.is_none()
                && arguments.discoverer.is_none()
                && arguments.recovery.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Reopen {
                input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
            }))
        }
        "link"
            if arguments.output.is_none()
                && arguments.resolution.is_none()
                && arguments.discoverer.is_none()
                && arguments.recovery.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Link {
                input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
                url: arguments.url.ok_or(TaskError::InvalidInput(USAGE))?,
            }))
        }
        "prepare" | "export" | "search" | "create"
            if arguments.url.is_none() && arguments.resolution.is_none() =>
        {
            public(command, arguments).map(Some)
        }
        _ => Err(TaskError::InvalidInput(USAGE)),
    }
}

fn public(command: &str, arguments: Arguments) -> Result<Command, TaskError> {
    let action = match command {
        "prepare" | "search"
            if arguments.output.is_none()
                && arguments.discoverer.is_none()
                && arguments.recovery.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            if command == "prepare" {
                Action::Prepare
            } else {
                Action::Search
            }
        }
        "export"
            if !arguments.choose_new
                && !arguments.confirmed_not_created
                && (arguments.output.is_none()
                    || (arguments.discoverer.is_none() && arguments.recovery.is_none())) =>
        {
            Action::Export {
                output: arguments.output,
                discoverer: arguments.discoverer,
                recovery: arguments.recovery,
            }
        }
        "create"
            if arguments.output.is_none()
                && arguments.discoverer.is_none()
                && arguments.recovery.is_none() =>
        {
            Action::Create {
                choose_new: arguments.choose_new,
                confirmed_not_created: arguments.confirmed_not_created,
            }
        }
        _ => return Err(TaskError::InvalidInput(USAGE)),
    };
    Ok(Command::Public {
        action,
        input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
        version_mode: arguments.version_mode,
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
            Some("--output") if result.output.is_none() => {
                result.output = Some(PathBuf::from(value(&mut args)?));
            }
            Some("--url") if result.url.is_none() => {
                result.url = Some(utf8(value(&mut args)?)?.into());
            }
            Some("--resolution") if result.resolution.is_none() => {
                result.resolution = Some(utf8(value(&mut args)?)?.into());
            }
            Some("--discoverer") if result.discoverer.is_none() => {
                result.discoverer = Some(utf8(value(&mut args)?)?.into());
            }
            Some("--recovery") if result.recovery.is_none() => {
                result.recovery = Some(utf8(value(&mut args)?)?.into());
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
