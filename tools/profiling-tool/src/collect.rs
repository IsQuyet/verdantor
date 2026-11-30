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
        ObserveTiming {
            collector_seconds,
            teardown_grace: limits::TEARDOWN_GRACE.min(Duration::from_secs(options.finish_seconds)),
        },
    ) {
        session.orchestration_failures.push(error.to_string());
    }
    if let Some(application) = &mut application {
        if let Some(status) = application.poll()? {
            if session.program_exit.is_none() {
                session.program_exit = Some(status.to_string());
                session.program_success = Some(status.success());
            }
            application.stop()?;
        } else {
            application.stop()?;
            session.program_success = Some(false);
            session.program_exit = application.poll()?.map(|status| status.to_string());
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
        // 沿用命令迁移前的来源标记，便于按同一字段比较历史采集产物。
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
            Scenario::Cpu128m | Scenario::Walk128m | Scenario::GpuOffscreen => {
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

#[derive(Clone, Copy)]
struct ObserveTiming {
    collector_seconds: u64,
    teardown_grace: Duration,
}

fn observe_capture(
    output: &Path,
    options: &Options,
    budget: &Budget,
    collector: &mut ManagedChild,
    application: &mut Option<ManagedChild>,
    session: &mut Session,
    timing: ObserveTiming,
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
                    // 应用在进程退出阶段可能先断开 Tracy 连接，使 collector 在驱动 DLL 卸载前先行落盘退出；
                    // 仅在 collector 正常退出时给应用短暂收尾宽限，真正缺失结束标记仍由离线证据门禁拦住。
                    if status.success()
                        && let Some(application) = application.as_mut()
                        && let Some(app_status) = wait_application_teardown(
                            application,
                            budget,
                            started,
                            run_limit,
                            timing.teardown_grace,
                        )?
                    {
                        session.program_exit = Some(app_status.to_string());
                        session.program_success = Some(app_status.success());
                        break;
                    }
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
                            timing
                                .collector_seconds
                                .saturating_add(options.finish_seconds),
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

fn wait_application_teardown(
    application: &mut ManagedChild,
    budget: &Budget,
    started: Instant,
    run_limit: Option<Duration>,
    grace: Duration,
) -> Result<Option<std::process::ExitStatus>, TaskError> {
    let deadline = Instant::now() + grace;
    loop {
        budget.check()?;
        if let Some(status) = application.poll()? {
            return Ok(Some(status));
        }
        if run_limit.is_some_and(|limit| started.elapsed() >= limit) || Instant::now() >= deadline {
            return Ok(None);
        }
        thread::sleep(limits::POLL);
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;

    fn run_fixture() -> (tempfile::TempDir, Options, Budget) {
        let root = tempfile::tempdir().unwrap();
        let mut options = cli::parse(&["run", "--output", "out"].map(OsString::from))
            .unwrap()
            .unwrap();
        options.min_free_bytes = 1;
        let budget = Budget::new(root.path(), &options);
        (root, options, budget)
    }

    fn spawn_fixture_process(
        root: &Path,
        label: &str,
        sleep_ms: u64,
        exit_code: i32,
    ) -> ManagedChild {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "collect::tests::sleep_and_exit_fixture",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("XTASK_COLLECT_FIXTURE_SLEEP_MS", sleep_ms.to_string())
            .env("XTASK_COLLECT_FIXTURE_EXIT_CODE", exit_code.to_string());
        ManagedChild::spawn(&mut command, root, label).unwrap()
    }

    // 供监督状态机测试复用的跨平台子进程夹具，按约定休眠后以指定退出码退出。
    #[test]
    #[ignore = "由 profiling::collect 单元测试启动"]
    fn sleep_and_exit_fixture() {
        let sleep_ms = std::env::var("XTASK_COLLECT_FIXTURE_SLEEP_MS")
            .unwrap()
            .parse::<u64>()
            .unwrap();
        let exit_code = std::env::var("XTASK_COLLECT_FIXTURE_EXIT_CODE")
            .unwrap()
            .parse::<i32>()
            .unwrap();
        if sleep_ms > 0 {
            thread::sleep(Duration::from_millis(sleep_ms));
        }
        if exit_code != 0 {
            std::process::exit(exit_code);
        }
    }

    // collector 在应用进程退出收尾前正常结束时，在短暂宽限内完成退出的应用仍按正常收尾记录。
    #[test]
    fn collector_exiting_just_before_application_teardown_completes_cleanly() {
        let (root, options, budget) = run_fixture();
        let mut collector = spawn_fixture_process(root.path(), "collector", 0, 0);
        let mut application = Some(spawn_fixture_process(root.path(), "application", 200, 0));
        let mut session = Session::default();

        observe_capture(
            root.path(),
            &options,
            &budget,
            &mut collector,
            &mut application,
            &mut session,
            ObserveTiming {
                collector_seconds: options.run_seconds,
                teardown_grace: Duration::from_secs(5),
            },
        )
        .unwrap();

        assert!(session.collector_success);
        assert_eq!(session.program_success, Some(true));
        assert!(session.program_exit.is_some());
    }

    // collector 正常退出后若应用在宽限内仍未结束，仍按生命周期被截断报错。
    #[test]
    fn collector_exiting_while_application_keeps_running_reports_truncation() {
        let (root, options, budget) = run_fixture();
        let mut collector = spawn_fixture_process(root.path(), "collector", 0, 0);
        let mut application = Some(spawn_fixture_process(root.path(), "application", 5_000, 0));
        let mut session = Session::default();

        let error = observe_capture(
            root.path(),
            &options,
            &budget,
            &mut collector,
            &mut application,
            &mut session,
            ObserveTiming {
                collector_seconds: options.run_seconds,
                teardown_grace: Duration::from_millis(150),
            },
        )
        .unwrap_err();

        assert!(error.to_string().contains("生命周期采集被截断"));
        assert!(session.collector_success);
        assert_eq!(session.program_success, None);
    }

    // collector 非零退出时不进入收尾宽限，直接按采集截断失败处理。
    #[test]
    fn collector_failure_does_not_wait_for_application_teardown() {
        let (root, options, budget) = run_fixture();
        let mut collector = spawn_fixture_process(root.path(), "collector", 0, 1);
        let mut application = Some(spawn_fixture_process(root.path(), "application", 5_000, 0));
        let mut session = Session::default();

        let started = Instant::now();
        let error = observe_capture(
            root.path(),
            &options,
            &budget,
            &mut collector,
            &mut application,
            &mut session,
            ObserveTiming {
                collector_seconds: options.run_seconds,
                teardown_grace: Duration::from_secs(5),
            },
        )
        .unwrap_err();

        assert!(error.to_string().contains("生命周期采集被截断"));
        assert!(!session.collector_success);
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
