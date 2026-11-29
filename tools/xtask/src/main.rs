//! Verdantor 仓库验证入口：静态门禁与 package 定向验收。

mod ast_grep;
mod command;
mod error;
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
