use std::ffi::OsString;
use std::path::PathBuf;

use crate::error::IssueError;

pub(super) const USAGE: &str = concat!(
    "cargo issue template\n",
    "cargo issue prepare|search --input <文件.md>\n",
    "cargo issue create --input <文件.md> [--new] [--confirmed-not-created]\n",
    "cargo issue status --input <文件.md> | --id <标识>\n",
    "cargo issue link (--input <文件.md> | --id <标识>) --url <GitHub Issue URL>\n",
    "cargo issue backlog init|detach"
);

pub(super) enum Command<'a> {
    Help,
    BacklogInit,
    BacklogDetach,
    Template,
    Manuscript {
        path: PathBuf,
        action: Action,
    },
    State {
        source: IdentitySource<'a>,
        url: Option<&'a str>,
    },
}

pub(super) enum IdentitySource<'a> {
    File(PathBuf),
    Id(&'a str),
}

#[derive(Clone, Copy)]
pub(super) enum Action {
    Prepare,
    Search,
    Create {
        choose_new: bool,
        confirmed_not_created: bool,
    },
}

fn invalid() -> IssueError {
    IssueError::InvalidInput(USAGE)
}

pub(super) fn parse(args: &[OsString]) -> Result<Command<'_>, IssueError> {
    let Some((command, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match (command.to_str(), rest) {
        (Some("--help" | "-h"), []) => Ok(Command::Help),
        (Some("template"), []) => Ok(Command::Template),
        (Some("backlog"), [operation]) => match operation.to_str() {
            Some("init") => Ok(Command::BacklogInit),
            Some("detach") => Ok(Command::BacklogDetach),
            _ => Err(invalid()),
        },
        (Some("prepare" | "search" | "create"), [flag, path, flags @ ..])
            if flag == "--input" && !path.is_empty() =>
        {
            let action = match command.to_str() {
                Some("prepare") if flags.is_empty() => Action::Prepare,
                Some("search") if flags.is_empty() => Action::Search,
                Some("create") => create_flags(flags)?,
                _ => return Err(invalid()),
            };
            Ok(Command::Manuscript {
                path: path.into(),
                action,
            })
        }
        (Some("status"), [flag, value]) => Ok(Command::State {
            source: identity(flag, value)?,
            url: None,
        }),
        (Some("link"), [flag, value, url_flag, url]) if url_flag == "--url" => Ok(Command::State {
            source: identity(flag, value)?,
            url: Some(url.to_str().ok_or_else(invalid)?),
        }),
        _ => Err(invalid()),
    }
}

fn identity<'a>(flag: &OsString, value: &'a OsString) -> Result<IdentitySource<'a>, IssueError> {
    match flag.to_str() {
        Some("--input") if !value.is_empty() => Ok(IdentitySource::File(value.into())),
        Some("--id") => Ok(IdentitySource::Id(value.to_str().ok_or_else(invalid)?)),
        _ => Err(invalid()),
    }
}

fn create_flags(flags: &[OsString]) -> Result<Action, IssueError> {
    let mut choose_new = false;
    let mut confirmed_not_created = false;
    for flag in flags {
        match flag.to_str() {
            Some("--new") if !choose_new => choose_new = true,
            Some("--confirmed-not-created") if !confirmed_not_created => {
                confirmed_not_created = true;
            }
            _ => return Err(invalid()),
        }
    }
    Ok(Action::Create {
        choose_new,
        confirmed_not_created,
    })
}
