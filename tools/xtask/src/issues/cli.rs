use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
};

use super::{identity::NoteId, version::VersionMode};
use crate::error::TaskError;

pub(super) const USAGE: &str = concat!(
    "cargo xtask issue note --input <local.json>\n",
    "cargo xtask issue prepare|search --input <json> [--version-mode head|commit|actual|none]\n",
    "cargo xtask issue export --input <json> [--version-mode head|commit|actual|none] [--note <uuid>]\n",
    "cargo xtask issue export --input <json> [--version-mode head|commit|actual|none] --output <body.md>\n",
    "cargo xtask issue close --input <draft.json> --resolution <text>\n",
    "cargo xtask issue reopen --input <draft.json>\n",
    "cargo xtask issue index\n",
    "cargo xtask issue create --input <json> [--note <uuid>] [--version-mode head|commit|actual|none] [--new] [--confirmed-not-created]\n",
    "cargo xtask issue link --note <uuid> --url <issue-url>\n",
    "公开输入：title、type 与 record.yml 字段 ID，均为字符串，须显式 --version-mode；create 须指定既有 --note。\n",
    "受管理 JSON：格式版本、完整 UUID、file_stem、version_mode、created_at、updated_at、status、input；模式和 note 自动读取，显式参数须一致。\n",
    "head: version 留空，读取当前 HEAD 并展示提交标题（完整哈希）；commit: version 必填完整提交哈希，独立于当前 HEAD 并核验远端可取得；actual: version 必填实际版本；none: version 留空，不读 HEAD。\n",
    "prepare 离线校验并返回 JSON；默认 export 保存 issues/<短ID>.json 和可读 MD，自动按时间刷新分表索引。\n",
    "close/reopen 仅管理尚未发布到 GitHub 的本地草稿留档状态；已关联远端 Issue 的状态由 GitHub 管理，已关闭本地草稿不可直接 create。\n",
    "默认导出可复用 --note，缺省则创建新本地身份；已有事项使用其受管理 JSON 或 --note 继续导出。\n",
    "--output 仅导出最终正文，已有文件保留，父目录须存在，相对路径按调用目录解析。\n",
    "index 从权威 JSON 重建阅读稿和索引；请编辑 JSON。Type、权限、仓库状态及 head 可取得性在发布时核验。\n",
    "note 私有输入：title、note、private.discoverer、private.recovery；允许未知。私有暂记不生成公开内容。\n",
    "相关 diff 由记录者核对；工具不采集 branch/dirty。Priority 留空。\n",
    "候选需 --new 明确新建；Publishing 无可靠身份时，经查证确未创建才用 --confirmed-not-created；已有 URL 用 link。输入保留，POST 不自动重试。"
);

pub(super) enum Command {
    Note {
        input: PathBuf,
    },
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
        note: NoteId,
        url: String,
    },
}

pub(super) enum Action {
    Prepare,
    Export {
        output: Option<PathBuf>,
        note: Option<NoteId>,
    },
    Search,
    Create {
        note: Option<NoteId>,
        choose_new: bool,
        confirmed_not_created: bool,
    },
}

#[derive(Default)]
struct Arguments {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    version_mode: Option<VersionMode>,
    note: Option<NoteId>,
    url: Option<String>,
    resolution: Option<String>,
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
                "note"
                    | "prepare"
                    | "export"
                    | "close"
                    | "reopen"
                    | "index"
                    | "search"
                    | "create"
                    | "link"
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
        "note"
            if arguments.output.is_none()
                && arguments.note.is_none()
                && arguments.url.is_none()
                && arguments.resolution.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Note {
                input: arguments.input.ok_or(TaskError::InvalidInput(USAGE))?,
            }))
        }
        "close"
            if arguments.output.is_none()
                && arguments.note.is_none()
                && arguments.url.is_none()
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
                && arguments.note.is_none()
                && arguments.url.is_none()
                && arguments.resolution.is_none()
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
                && arguments.input.is_none()
                && arguments.resolution.is_none()
                && arguments.version_mode.is_none()
                && !arguments.choose_new
                && !arguments.confirmed_not_created =>
        {
            Ok(Some(Command::Link {
                note: arguments.note.ok_or(TaskError::InvalidInput(USAGE))?,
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
                && arguments.note.is_none()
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
                && (arguments.output.is_none() || arguments.note.is_none()) =>
        {
            Action::Export {
                output: arguments.output,
                note: arguments.note,
            }
        }
        "create" if arguments.output.is_none() => Action::Create {
            note: arguments.note,
            choose_new: arguments.choose_new,
            confirmed_not_created: arguments.confirmed_not_created,
        },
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
            Some("--note") if result.note.is_none() => {
                result.note = Some(NoteId::parse(utf8(value(&mut args)?)?)?);
            }
            Some("--url") if result.url.is_none() => {
                result.url = Some(utf8(value(&mut args)?)?.into());
            }
            Some("--resolution") if result.resolution.is_none() => {
                result.resolution = Some(utf8(value(&mut args)?)?.into());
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
