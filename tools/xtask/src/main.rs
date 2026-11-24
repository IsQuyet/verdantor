//! Verdantor 项目级开发任务入口。

mod ast_grep;
mod command;
mod error;
mod issues;
mod profiling;
mod source_loc;
mod workspace_package;

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match command::run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("任务失败：{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
