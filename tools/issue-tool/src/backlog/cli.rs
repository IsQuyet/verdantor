use std::ffi::OsString;

use crate::error::IssueError;

pub(super) const USAGE: &str = concat!(
    "cargo issue init|detach|template\n",
    "cargo issue prepare|search|status <任务 ID>\n",
    "cargo issue create <任务 ID> [--new] [--confirmed-not-created]\n",
    "cargo issue link <任务 ID> --url <GitHub Issue URL>"
);

pub(super) enum Command<'a> {
    Help,
    Init,
    Detach,
    Template,
    Task { id: &'a str, action: Action<'a> },
}

#[derive(Clone, Copy)]
pub(super) enum Action<'a> {
    Prepare,
    Search,
    Status,
    Create {
        choose_new: bool,
        confirmed_not_created: bool,
    },
    Link(&'a str),
}

pub(super) fn parse(args: &[OsString]) -> Result<Command<'_>, IssueError> {
    let strings = args
        .iter()
        .map(|arg| arg.to_str().ok_or(IssueError::InvalidInput(USAGE)))
        .collect::<Result<Vec<_>, _>>()?;
    let (action, id) = match strings.as_slice() {
        [] | ["--help" | "-h"] => return Ok(Command::Help),
        ["init"] => return Ok(Command::Init),
        ["detach"] => return Ok(Command::Detach),
        ["template"] => return Ok(Command::Template),
        ["prepare", id] => (Action::Prepare, *id),
        ["search", id] => (Action::Search, *id),
        ["status", id] => (Action::Status, *id),
        ["link", id, "--url", url] => (Action::Link(url), *id),
        ["create", id, flags @ ..] => (create_flags(flags)?, *id),
        _ => return Err(IssueError::InvalidInput(USAGE)),
    };
    if id.starts_with('-') || id.trim().is_empty() {
        return Err(IssueError::InvalidInput(USAGE));
    }
    Ok(Command::Task { id, action })
}

fn create_flags(flags: &[&str]) -> Result<Action<'static>, IssueError> {
    let mut choose_new = false;
    let mut confirmed_not_created = false;
    for flag in flags {
        match *flag {
            "--new" if !choose_new => choose_new = true,
            "--confirmed-not-created" if !confirmed_not_created => confirmed_not_created = true,
            _ => return Err(IssueError::InvalidInput(USAGE)),
        }
    }
    Ok(Action::Create {
        choose_new,
        confirmed_not_created,
    })
}
