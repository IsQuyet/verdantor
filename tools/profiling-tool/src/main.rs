//! 本地 Tracy 工具核验、受限采集与离线证据入口。

mod build;
mod cli;
mod collect;
mod error;
mod evidence;
mod limits;
mod native;
mod process;
mod workflow;

use std::{path::Path, process::ExitCode};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    match workflow::run(&root, &args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("剖析任务失败：{error}");
            ExitCode::FAILURE
        }
    }
}
