//! Cargo workspace 清单约定检查器入口。

mod checks;
mod command;
mod error;
mod metadata;

fn main() -> std::process::ExitCode {
    match command::run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("清单检查工具失败：{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
