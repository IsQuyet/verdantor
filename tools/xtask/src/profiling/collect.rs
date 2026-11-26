use std::{
    net::TcpListener,
    path::Path,
    process::Command,
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;

use crate::error::TaskError;

use super::{
    build::Contract,
    cli::{self, Mode, Options, Scenario},
    limits, native,
    process::{self, Budget, ManagedChild},
};

#[derive(Default, Serialize)]
pub(super) struct Session {
    pub(super) capture_id: String,
    pub(super) pid: u32,
    pub(super) port: u16,
    pub(super) requested_seconds: u64,
    pub(super) connected: bool,
    pub(super) connected_elapsed_seconds: Option<f64>,
    pub(super) collector_success: bool,
    pub(super) native_save_complete: bool,
    pub(super) program_exit: Option<String>,
    pub(super) program_success: Option<bool>,
    pub(super) orchestration_failures: Vec<String>,
}

pub(super) fn collect(
    root: &Path,
    output: &Path,
    options: &Options,
    budget: &Budget,
    tools: &native::Tools,
    contract: &Contract,
    executable: &Path,
) -> Result<Session, TaskError> {
    let reservation = if options.mode == Mode::Run {
        Some(
            TcpListener::bind(("127.0.0.1", options.port.unwrap_or(0)))
                .map_err(|error| TaskError::Profiling(format!("本次回环端口不可用：{error}")))?,
        )
    } else {
        None
    };
    let port = if let Some(listener) = &reservation {
        listener.local_addr().map_err(TaskError::Io)?.port()
    } else {
        options.port.ok_or(TaskError::InvalidInput(cli::USAGE))?
    };
    let seconds = options.seconds.unwrap_or(if options.mode == Mode::Capture {
        limits::CAPTURE_SECONDS
    } else {
        options.run_seconds
    });
    let mut session = Session {
        capture_id: options
            .capture_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
        pid: options.pid.unwrap_or(0),
        port,
        requested_seconds: seconds,
        ..Session::default()
    };
    process::write_json(&output.join("session.json"), &session)?;
    // 多留两个身份周期，让原生消息时间跨度直接证明所请求窗口，写盘时间不计入。
    let collector_seconds = if options.mode == Mode::Capture {
        contract
            .identity_interval_ms
            .checked_mul(2)
            .and_then(|milliseconds| milliseconds.checked_add(999))
            .map(|milliseconds| milliseconds / 1_000)
            .and_then(|margin| seconds.checked_add(margin))
            .ok_or_else(|| TaskError::Profiling("采集窗口与身份周期相加溢出".into()))?
    } else {
        seconds
    };
    record_target_log_filter(output, options.mode)?;
    let mut collector = ManagedChild::spawn(
        &mut native::collector(
            tools,
            output,
            port,
            collector_seconds,
            options.memory_percent,
        ),
        output,
        "collector",
    )?;
    drop(reservation);
    let mut application =
        match start_application(root, output, options, contract, executable, &mut session) {
            Ok(child) => child,
            Err(error) => {
                session.orchestration_failures.push(error.to_string());
                None
            }
        };
    if let Err(error) = observe_capture(
        output,
        options,
        budget,
        &mut collector,
        &mut application,
        &mut session,
        collector_seconds,
    ) {
        session.orchestration_failures.push(error.to_string());
    }
    if let Some(application) = &mut application {
        if application.poll()?.is_none() {
            application.stop()?;
            session.program_success = Some(false);
            session.program_exit = application.poll()?.map(|status| status.to_string());
        } else {
            application.stop()?;
        }
    }
    match collector.wait(Duration::from_secs(options.finish_seconds), budget) {
        Ok(status) => session.collector_success = status.success(),
        Err(error) => {
            session.orchestration_failures.push(error.to_string());
            collector.stop()?;
        }
    }
    session.connected = session.connected || native::connected(output)?;
    session.native_save_complete = native::saved(output)?;
    process::write_json(&output.join("session-final.json"), &session)?;
    Ok(session)
}

fn record_target_log_filter(output: &Path, mode: Mode) -> Result<(), TaskError> {
    let setting = if mode == Mode::Run {
        let value = std::env::var_os("RUST_LOG");
        serde_json::json!({
            "name": "RUST_LOG", "source": "inherited_from_xtask_environment_without_override",
            "is_set": value.is_some(), "value": value.as_deref().map(record_filter_value)
        })
    } else {
        serde_json::json!({"name": "RUST_LOG", "source": "unknown_existing_process", "is_set": null, "value": null})
    };
    process::write_json(&output.join("target-log-filter.json"), &setting)
}

fn record_filter_value(value: &std::ffi::OsStr) -> serde_json::Value {
    if let Some(value) = value.to_str() {
        return serde_json::json!({"encoding": "utf-8", "value": value});
    }
    // 保留非 Unicode OS 值；留档不改变子进程的继承行为，也不解释过滤器语法。
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        serde_json::json!({"encoding": "windows-utf16", "units": value.encode_wide().collect::<Vec<_>>()})
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        serde_json::json!({"encoding": "unix-bytes", "units": value.as_bytes()})
    }
}

fn start_application(
    root: &Path,
    output: &Path,
    options: &Options,
    contract: &Contract,
    executable: &Path,
    session: &mut Session,
) -> Result<Option<ManagedChild>, TaskError> {
    if options.mode == Mode::Run {
        let mut command = Command::new(executable);
        command
            .current_dir(root)
            .env("TRACY_PORT", session.port.to_string())
            .env("TRACY_NO_SYS_TRACE", "1")
            .env("TRACY_NO_SAMPLING", "1")
            .env(&contract.environment.capture_id, &session.capture_id)
            .env(
                &contract.environment.connect_wait_ms,
                (options.connect_seconds * 1000).to_string(),
            );
        match options.scenario {
            Scenario::App => {
                if options.app_args.is_empty() {
                    command.args(["--smoke-frames", "120", "--view-distance", "128"]);
                } else {
                    command.args(&options.app_args);
                }
            }
            Scenario::Cpu128m | Scenario::GpuOffscreen => {
                command.args([
                    contract.scenario_test(options.scenario)?,
                    "--exact",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ]);
            }
        }
        match ManagedChild::spawn(&mut command, output, "application") {
            Ok(child) => {
                session.pid = child.id();
                Ok(Some(child))
            }
            Err(error) => Err(error),
        }
    } else {
        Ok(None)
    }
}

fn observe_capture(
    output: &Path,
    options: &Options,
    budget: &Budget,
    collector: &mut ManagedChild,
    application: &mut Option<ManagedChild>,
    session: &mut Session,
    collector_seconds: u64,
) -> Result<(), TaskError> {
    let started = Instant::now();
    let run_limit = (options.mode == Mode::Run)
        .then(|| {
            options
                .connect_seconds
                .checked_add(options.run_seconds)
                .map(Duration::from_secs)
                .ok_or_else(|| TaskError::Profiling("应用握手与运行预算相加溢出".into()))
        })
        .transpose()?;
    if options.mode == Mode::Run && application.is_none() {
        return Err(TaskError::Profiling("应用未启动，无法监督本次运行".into()));
    }
    let mut connected_at = None;
    let result = (|| {
        loop {
            budget.check()?;
            // 已有进程的 capture 路径仍要求实时日志可见；run 的握手由应用合同约束。
            if options.mode == Mode::Capture && connected_at.is_none() && native::connected(output)?
            {
                connected_at = Some(Instant::now());
                session.connected = true;
            }
            if let Some(application) = application
                && let Some(status) = application.poll()?
            {
                session.program_exit = Some(status.to_string());
                session.program_success = Some(status.success());
                break;
            }
            if let Some(status) = collector.poll()? {
                session.collector_success = status.success();
                if options.mode == Mode::Run {
                    return Err(TaskError::Profiling(
                        "collector 在应用退出前结束，生命周期采集被截断".into(),
                    ));
                }
                break;
            }
            if options.mode == Mode::Capture
                && connected_at.is_none()
                && started.elapsed() >= Duration::from_secs(options.connect_seconds)
            {
                return Err(TaskError::Profiling(
                    "collector 连接超时，未取得原生握手证据".into(),
                ));
            }
            if run_limit.is_some_and(|limit| started.elapsed() >= limit)
                || connected_at.is_some_and(|at| {
                    at.elapsed()
                        >= Duration::from_secs(
                            collector_seconds.saturating_add(options.finish_seconds),
                        )
                })
            {
                return Err(TaskError::Profiling(
                    if options.mode == Mode::Run {
                        "应用运行超时"
                    } else {
                        "collector 窗口或收尾超时"
                    }
                    .into(),
                ));
            }
            thread::sleep(limits::POLL);
        }
        Ok::<(), TaskError>(())
    })();
    session.connected_elapsed_seconds = connected_at.map(|at| at.elapsed().as_secs_f64());
    result
}
