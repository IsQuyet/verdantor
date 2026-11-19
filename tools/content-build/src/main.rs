//! 内容编译命令行入口，文件系统职责不进入 content 核心。

mod command;
mod error;

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match command::run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("内容构建失败：{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
