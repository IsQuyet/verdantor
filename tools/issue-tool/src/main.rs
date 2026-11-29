//! Verdantor 的本地事项装配与 GitHub 发布入口。

mod backlog;
mod cli;
mod error;
mod form;
mod git;
mod github;
mod github_create;
mod identity;
mod input;
mod limits;
mod local;
mod manuscript;
mod publish;
mod sections;
mod version;
mod workflow;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let result = std::env::current_dir()
        .map_err(|error| error::IssueError::Issue(format!("读取当前目录失败：{error}")))
        .and_then(|directory| workflow::run(&directory, &args));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("事项操作失败：{error}");
            ExitCode::FAILURE
        }
    }
}
