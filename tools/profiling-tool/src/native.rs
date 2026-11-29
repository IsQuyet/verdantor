use std::{
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use serde::Serialize;

use crate::error::TaskError;

use super::{
    cli::Options,
    process::{self, Budget},
};

#[derive(Serialize)]
pub(super) struct Tool {
    pub path: PathBuf,
    pub version: String,
    pub banner: String,
    pub blake3: String,
}

#[derive(Serialize)]
pub(super) struct Tools {
    pub capture: Tool,
    pub csvexport: Tool,
}

pub(super) fn inspect(
    root: &Path,
    output: &Path,
    native_version: &str,
    options: &Options,
    budget: &Budget,
) -> Result<Tools, TaskError> {
    let suffix = if cfg!(windows) { ".exe" } else { "" };
    let cache = root
        .join("target/m0-tracy-tools")
        .join(if cfg!(windows) { "win" } else { "bin" });
    let capture = options
        .capture_tool
        .clone()
        .unwrap_or_else(|| cache.join(format!("tracy-capture{suffix}")));
    let csvexport = options
        .csvexport_tool
        .clone()
        .unwrap_or_else(|| cache.join(format!("tracy-csvexport{suffix}")));
    Ok(Tools {
        capture: inspect_one(
            &capture,
            output,
            "tracy-capture",
            native_version,
            options,
            budget,
        )?,
        csvexport: inspect_one(
            &csvexport,
            output,
            "tracy-csvexport",
            native_version,
            options,
            budget,
        )?,
    })
}

fn inspect_one(
    path: &Path,
    output: &Path,
    name: &str,
    version: &str,
    options: &Options,
    budget: &Budget,
) -> Result<Tool, TaskError> {
    if !path.is_file() {
        return Err(TaskError::Profiling(format!(
            "缺少 {name}：{}。请手动准备官方 Tracy {version} 的便携 {name}，用 --capture-tool / --csvexport-tool 指定；工具不会联网安装。",
            path.display()
        )));
    }
    let path = path.canonicalize().map_err(TaskError::Io)?;
    let label = format!("{name}-help");
    let status = process::execute(
        Command::new(&path).arg("--help"),
        output,
        &label,
        Duration::from_secs(options.connect_seconds),
        budget,
    )?;
    // 官方 capture 的 --help 返回 1；版本和参数合同仍由完整 banner 核验。
    if !(status.success() || name == "tracy-capture" && status.code() == Some(1)) {
        return Err(TaskError::CommandFailed {
            command: label,
            status,
        });
    }
    let stdout = process::read_text(&output.join(format!("{label}.stdout.log")), 65536)?;
    let stderr = process::read_text(&output.join(format!("{label}.stderr.log")), 65536)?;
    let help = format!("{stdout}\n{stderr}");
    let (actual_version, banner) = tool_version(&help, name)?;
    if actual_version != version {
        return Err(TaskError::Profiling(format!(
            "{name} 原生版本 {actual_version} 与锁定 sys 源码 {version} 不匹配"
        )));
    }
    let required: &[&str] = if name == "tracy-capture" {
        &["-o", "-a", "-p", "-s", "-m"]
    } else {
        &[
            "--unwrap",
            "--gpu",
            "--messages",
            "--plot",
            "--filter",
            "--sep",
        ]
    };
    if required.iter().any(|flag| !help.contains(flag)) {
        return Err(TaskError::Profiling(format!(
            "{name} 帮助未包含所需原生参数"
        )));
    }
    Ok(Tool {
        blake3: process::hash(&path)?,
        path,
        version: actual_version,
        banner,
    })
}

fn tool_version(help: &str, name: &str) -> Result<(String, String), TaskError> {
    let prefix = format!("{name} ");
    let banners = help
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .collect::<Vec<_>>();
    if banners.len() != 1 {
        return Err(TaskError::Profiling(format!("{name} 缺少唯一版本 banner")));
    }
    let version = banners[0]
        .strip_prefix(&prefix)
        .and_then(|tail| tail.split_whitespace().next())
        .ok_or_else(|| TaskError::Profiling(format!("{name} 缺少版本")))?;
    if version.split('.').count() != 3
        || version.split('.').any(|part| part.parse::<u32>().is_err())
    {
        return Err(TaskError::Profiling(format!("{name} 版本格式无效")));
    }
    Ok((version.into(), banners[0].into()))
}

pub(super) fn collector(
    tools: &Tools,
    output: &Path,
    port: u16,
    seconds: u64,
    memory_percent: u8,
) -> Command {
    let mut command = Command::new(&tools.capture.path);
    command
        .args(["-o"])
        .arg(output.join("capture.tracy"))
        .args([
            "-a",
            "127.0.0.1",
            "-p",
            &port.to_string(),
            "-s",
            &seconds.to_string(),
            "-m",
            &memory_percent.to_string(),
        ]);
    command
}

pub(super) fn connected(output: &Path) -> Result<bool, TaskError> {
    Ok(collector_log(output)?.contains("Timer resolution:"))
}

pub(super) fn saved(output: &Path) -> Result<bool, TaskError> {
    let log = collector_log(output)?;
    Ok(log.contains("Saving trace...") && log.contains("done!") && log.contains("Trace size"))
}

fn collector_log(output: &Path) -> Result<String, TaskError> {
    let mut text = process::read_text(&output.join("collector.stdout.log"), 8 * 1024 * 1024)?;
    text.push_str(&process::read_text(
        &output.join("collector.stderr.log"),
        8 * 1024 * 1024,
    )?);
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 版本须来自带工具身份的唯一 banner，拒绝无关版本文本和重复输出。
    #[test]
    fn version_requires_the_native_tool_banner() {
        assert_eq!(
            tool_version("tracy-capture 2.3.4 / abc\nUsage", "tracy-capture")
                .unwrap()
                .0,
            "2.3.4"
        );
        assert!(tool_version("unrelated 2.3.4", "tracy-capture").is_err());
        assert!(tool_version("tracy-capture 2.3.4\ntracy-capture 2.3.4", "tracy-capture").is_err());
    }

    // 已退出或文件非空尚未构成保存完成证据。
    #[test]
    fn native_save_requires_the_official_completion_log() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("collector.stdout.log"),
            "Connecting to 127.0.0.1:1...\nTimer resolution: 1 ns\nSaving trace... interrupted",
        )
        .unwrap();
        std::fs::write(root.path().join("collector.stderr.log"), "").unwrap();
        assert!(!saved(root.path()).unwrap());
    }
}
