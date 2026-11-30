use std::{collections::BTreeSet, ffi::OsString, path::PathBuf};

use crate::error::TaskError;

use super::limits;

pub(super) const USAGE: &str = "cargo profile doctor [options]\ncargo profile run --output <new-directory> [--scenario app|cpu-128m|walk-128m|gpu-offscreen] [options] [-- <app-arguments>...]\ncargo profile capture --output <new-directory> --exe <running-executable> --pid <pid> --capture-id <uuid> --port <port> [options]\n\noptions:\n  --capture-tool <path> --csvexport-tool <path>\n  --profile <cargo-profile> (default: profiling)\n  --default-features --memory --detailed\n  --connect-seconds <n> (30) --run-seconds <n> (300)\n  --finish-seconds <n> (30) --build-seconds <n> (1800)\n  --seconds <n> (capture window: 60; run collector upper bound: run-seconds)\n  --memory-percent <1..100> (25) --max-bytes <n> (8589934592)\n  --min-free-bytes <n> (1073741824) --plot <name> (repeatable)\n  --port <1..65535> (run: automatically selects an unused loopback port)\n  --output <new-directory> (doctor: generated under target/profiles)\n\nrun app default arguments: --smoke-frames 120 --view-distance 128\ncapture verifies a bounded window and leaves the existing application running.";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    Doctor,
    Run,
    Capture,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Scenario {
    App,
    Cpu128m,
    Walk128m,
    GpuOffscreen,
}

#[derive(Debug)]
pub(super) struct Options {
    pub mode: Mode,
    pub scenario: Scenario,
    pub output: Option<PathBuf>,
    pub capture_tool: Option<PathBuf>,
    pub csvexport_tool: Option<PathBuf>,
    pub executable: Option<PathBuf>,
    pub pid: Option<u32>,
    pub capture_id: Option<String>,
    pub port: Option<u16>,
    pub profile: String,
    pub default_features: bool,
    pub memory: bool,
    pub detailed: bool,
    pub connect_seconds: u64,
    pub run_seconds: u64,
    pub finish_seconds: u64,
    pub build_seconds: u64,
    pub seconds: Option<u64>,
    pub memory_percent: u8,
    pub max_bytes: u64,
    pub min_free_bytes: u64,
    pub plots: Vec<String>,
    pub app_args: Vec<OsString>,
}

impl Options {
    pub fn features(&self) -> Vec<&'static str> {
        let mut features = vec!["profiling"];
        if self.memory {
            features.push("profiling-memory");
        }
        if self.detailed {
            features.push("profiling-detailed");
        }
        if self.scenario == Scenario::GpuOffscreen {
            features.push("telemetry");
        }
        features
    }
}

pub(super) fn parse(args: &[OsString]) -> Result<Option<Options>, TaskError> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") && !args.iter().any(|arg| arg == "--")
    {
        return Ok(None);
    }
    let mode = match args.first().and_then(|arg| arg.to_str()) {
        Some("doctor") => Mode::Doctor,
        Some("run") => Mode::Run,
        Some("capture") => Mode::Capture,
        _ => return Err(TaskError::InvalidInput(USAGE)),
    };
    let mut options = Options {
        mode,
        scenario: Scenario::App,
        output: None,
        capture_tool: None,
        csvexport_tool: None,
        executable: None,
        pid: None,
        capture_id: None,
        port: None,
        profile: "profiling".into(),
        default_features: false,
        memory: false,
        detailed: false,
        connect_seconds: limits::CONNECT_SECONDS,
        run_seconds: limits::RUN_SECONDS,
        finish_seconds: limits::FINISH_SECONDS,
        build_seconds: limits::BUILD_SECONDS,
        seconds: None,
        memory_percent: limits::MEMORY_PERCENT,
        max_bytes: limits::MAX_BYTES,
        min_free_bytes: limits::MIN_FREE_BYTES,
        plots: Vec::new(),
        app_args: Vec::new(),
    };
    let mut seen = BTreeSet::new();
    let mut index = 1;
    while index < args.len() {
        let key = args[index].to_str().ok_or(TaskError::InvalidInput(USAGE))?;
        if key == "--" {
            options.app_args.extend_from_slice(&args[index + 1..]);
            break;
        }
        if key != "--plot" && !seen.insert(key) {
            return Err(TaskError::Profiling(format!("重复参数 {key}")));
        }
        match key {
            "--default-features" => options.default_features = true,
            "--memory" => options.memory = true,
            "--detailed" => options.detailed = true,
            _ => {
                index += 1;
                let value = args
                    .get(index)
                    .filter(|arg| !arg.is_empty())
                    .ok_or(TaskError::InvalidInput(USAGE))?;
                let text = || value.to_str().ok_or(TaskError::InvalidInput(USAGE));
                match key {
                    "--output" => options.output = Some(value.into()),
                    "--capture-tool" => options.capture_tool = Some(value.into()),
                    "--csvexport-tool" => options.csvexport_tool = Some(value.into()),
                    "--exe" => options.executable = Some(value.into()),
                    "--pid" => options.pid = Some(number(text()?, key)?),
                    "--capture-id" => {
                        options.capture_id = Some(
                            uuid::Uuid::parse_str(text()?)
                                .map_err(|error| TaskError::Profiling(error.to_string()))?
                                .to_string(),
                        );
                    }
                    "--port" => options.port = Some(number(text()?, key)?),
                    "--profile" => options.profile = text()?.into(),
                    "--scenario" => {
                        options.scenario = match text()? {
                            "app" => Scenario::App,
                            "cpu-128m" => Scenario::Cpu128m,
                            "walk-128m" => Scenario::Walk128m,
                            "gpu-offscreen" => Scenario::GpuOffscreen,
                            _ => return Err(TaskError::InvalidInput(USAGE)),
                        }
                    }
                    "--connect-seconds" => options.connect_seconds = number(text()?, key)?,
                    "--run-seconds" => options.run_seconds = number(text()?, key)?,
                    "--finish-seconds" => options.finish_seconds = number(text()?, key)?,
                    "--build-seconds" => options.build_seconds = number(text()?, key)?,
                    "--seconds" => options.seconds = Some(number(text()?, key)?),
                    "--memory-percent" => options.memory_percent = number(text()?, key)?,
                    "--max-bytes" => options.max_bytes = number(text()?, key)?,
                    "--min-free-bytes" => options.min_free_bytes = number(text()?, key)?,
                    "--plot" => options.plots.push(text()?.into()),
                    _ => return Err(TaskError::InvalidInput(USAGE)),
                }
            }
        }
        index += 1;
    }
    validate(&options)?;
    Ok(Some(options))
}

fn validate(options: &Options) -> Result<(), TaskError> {
    let mode = options.mode;
    if options.memory_percent > 100 || options.connect_seconds.checked_mul(1000).is_none() {
        return Err(TaskError::InvalidInput(USAGE));
    }
    if mode != Mode::Doctor && options.output.is_none() {
        return Err(TaskError::Profiling(
            "run/capture 要求 --output 指定新的产物目录".into(),
        ));
    }
    if mode == Mode::Capture
        && (options.executable.is_none()
            || options.pid.is_none()
            || options.capture_id.is_none()
            || options.port.is_none())
    {
        return Err(TaskError::Profiling(
            "capture 要求 --exe、--pid、--capture-id 与 --port".into(),
        ));
    }
    if mode != Mode::Run && (!options.app_args.is_empty() || options.scenario != Scenario::App) {
        return Err(TaskError::InvalidInput(USAGE));
    }
    if mode != Mode::Capture
        && (options.executable.is_some() || options.pid.is_some() || options.capture_id.is_some())
    {
        return Err(TaskError::InvalidInput(USAGE));
    }
    if options.scenario != Scenario::App && !options.app_args.is_empty() {
        return Err(TaskError::Profiling(
            "测试场景使用实际产物声明的精确测试路径，不接收 app 参数".into(),
        ));
    }
    if mode == Mode::Run
        && options
            .seconds
            .is_some_and(|seconds| seconds < options.run_seconds)
    {
        return Err(TaskError::Profiling(
            "run 的 --seconds 必须覆盖 --run-seconds，避免 collector 提前截断生命周期".into(),
        ));
    }
    Ok(())
}

fn number<T: std::str::FromStr + PartialEq + Default>(
    text: &str,
    key: &str,
) -> Result<T, TaskError> {
    let value = text
        .parse::<T>()
        .map_err(|_| TaskError::Profiling(format!("{key} 要求范围内正整数")))?;
    if value == T::default() {
        return Err(TaskError::Profiling(format!("{key} 要求正整数")));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    // CLI 在启动任何进程前拒绝缺失身份和重复选项。
    #[test]
    fn capture_requires_identity_and_unique_options() {
        assert!(parse(&["capture".into(), "--output".into(), "new".into()]).is_err());
        assert!(parse(&["doctor".into(), "--memory".into(), "--memory".into()]).is_err());
    }

    // 参数后的应用选项按原始 OsString 保留，不重新解释为工具参数。
    #[test]
    fn application_arguments_are_preserved() {
        let args = ["run", "--output", "new", "--", "--smoke-frames", "3"].map(OsString::from);
        let options = parse(&args).unwrap().unwrap();
        assert_eq!(options.app_args, ["--smoke-frames", "3"]);
    }

    // 生命周期采集拒绝主动提前结束的 collector 窗口。
    #[test]
    fn run_rejects_a_truncated_collector_window() {
        let args = ["run", "--output", "new", "--seconds", "1"].map(OsString::from);
        assert!(parse(&args).is_err());
    }
}
