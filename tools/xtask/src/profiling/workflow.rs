use std::{
    ffi::OsString,
    fs,
    net::TcpListener,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::Serialize;

use crate::error::TaskError;

use super::{
    build::{self, Contract},
    cli::{self, Mode, Options, Scenario},
    evidence::{self, Evidence},
    limits, native,
    process::{self, Budget, ManagedChild},
};

#[derive(Default, Serialize)]
struct Session {
    capture_id: String,
    pid: u32,
    port: u16,
    requested_seconds: u64,
    connected: bool,
    connected_elapsed_seconds: Option<f64>,
    collector_success: bool,
    native_save_complete: bool,
    program_exit: Option<String>,
    program_success: Option<bool>,
    orchestration_failures: Vec<String>,
}

#[derive(Eq, PartialEq, Serialize)]
struct SourceFile {
    path: String,
    blake3: String,
}

#[derive(Eq, PartialEq, Serialize)]
struct SourceSnapshot {
    head: String,
    worktree_status: String,
    hash_algorithm: &'static str,
    files: Vec<SourceFile>,
    cargo_lock_blake3: String,
    content_identity: &'static str,
}

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    mode: &'static str,
    hash_algorithm: &'static str,
    lifecycle_complete: bool,
    window_complete: bool,
    pipeline_coverage: &'static str,
    allocation_evidence: &'static str,
    program_exit_success: Option<bool>,
    succeeded: bool,
    session: Session,
    evidence: Evidence,
}

pub(crate) fn run(root: &Path, args: &[OsString]) -> Result<(), TaskError> {
    let Some(options) = cli::parse(args)? else {
        println!("{}", cli::USAGE);
        return Ok(());
    };
    let root = root.canonicalize().map_err(TaskError::Io)?;
    let output = options.output.clone().unwrap_or_else(|| {
        root.join("target/profiles")
            .join(format!("doctor-{}", uuid::Uuid::new_v4()))
    });
    let output = if output.is_absolute() {
        output
    } else {
        root.join(output)
    };
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(TaskError::Io)?;
    }
    // 独占创建根目录同时拒绝文件、现有目录和同名并发任务。
    fs::create_dir(&output).map_err(|error| {
        TaskError::Profiling(format!("创建新产物目录 {} 失败：{error}", output.display()))
    })?;
    let output = output.canonicalize().map_err(TaskError::Io)?;
    println!("剖析产物：{}", output.display());
    let budget = Budget::new(&output, &options);
    let result = run_at(&root, &output, &options, &budget);
    if let Err(error) = &result {
        let failure = serde_json::json!({"schema_version": 1, "error": error.to_string(), "artifacts": output});
        if let Err(write_error) = process::write_json(&output.join("failure.json"), &failure) {
            eprintln!("保存失败报告失败：{write_error}");
        }
    }
    result
}

fn run_at(root: &Path, output: &Path, options: &Options, budget: &Budget) -> Result<(), TaskError> {
    budget.check()?;
    process::write_json(
        &output.join("request.json"),
        &serde_json::json!({
            "schema_version": 1, "hash_algorithm": "BLAKE3", "workspace": root,
            "requested_at_unix_ms": SystemTime::now().duration_since(UNIX_EPOCH).map_err(|error| TaskError::Profiling(error.to_string()))?.as_millis(),
            "profile": options.profile, "features": options.features(), "default_features": options.default_features,
            "scenario": format!("{:?}", options.scenario), "app_arguments": options.app_args,
            "limits": {"connect_seconds": options.connect_seconds, "run_seconds": options.run_seconds,
                "collector_finish_seconds": options.finish_seconds, "build_seconds": options.build_seconds,
                "memory_percent": options.memory_percent, "max_bytes": options.max_bytes, "min_free_bytes": options.min_free_bytes},
            "plot_filters": options.plots,
            "capture_provenance": if options.mode == Mode::Capture { "existing process: supplied executable hash and streamed PID/capture_id; current workspace snapshot is recorded independently" } else { "Cargo JSON artifact" }
        }),
    )?;
    let source_before = source_snapshot(root, output, options, budget, "source")?;
    let graph = build::graph(root, output, options, budget)?;
    process::write_json(&output.join("feature-graph.json"), &graph)?;
    let tools = native::inspect(root, output, &graph.native_version, options, budget)?;
    process::write_json(&output.join("tools.json"), &tools)?;
    let (executable, contract) = prepare_application(root, output, options, budget)?;
    if options.mode != Mode::Capture {
        let source_after = source_snapshot(root, output, options, budget, "source-after-build")?;
        let content_snapshots_match = source_before.files == source_after.files
            && source_before.cargo_lock_blake3 == source_after.cargo_lock_blake3;
        process::write_json(
            &output.join("source-comparison.json"),
            &serde_json::json!({
                "content_snapshots_match": content_snapshots_match,
                "head_changed": source_before.head != source_after.head,
                "worktree_status_changed": source_before.worktree_status != source_after.worktree_status,
                "observation": "compares two observations; building requires stable source throughout; equal endpoints do not establish immutable inputs"
            }),
        )?;
        if !content_snapshots_match {
            return Err(TaskError::Profiling("构建前后源码内容或锁文件快照发生变化，本次产物的源码来源待核实；已保留两个观察点与构建产物来源，未启动collector".into()));
        }
    }
    if options.mode == Mode::Doctor {
        process::write_json(
            &output.join("doctor.json"),
            &serde_json::json!({"succeeded": true, "native_version": graph.native_version,
            "profiling": contract.profiling_compiled, "memory": contract.memory_compiled, "detailed": contract.detailed_compiled,
            "gpu_timeline_alignment": contract.gpu_timeline_alignment, "runtime_capture": "not performed"}),
        )?;
        println!("doctor 通过：锁图、原生版本、工具及实际应用合同一致；尚未执行运行采集。");
        return Ok(());
    }
    let session = collect(
        root,
        output,
        options,
        budget,
        &tools,
        &contract,
        &executable,
    )?;
    let evidence = evidence::export(
        output,
        &tools,
        options,
        budget,
        &contract,
        &session.capture_id,
        session.pid,
    );
    let report = assess(options, session, evidence);
    process::write_json(&output.join("report.json"), &report)?;
    inventory(output)?;
    budget.check()?;
    if !report.succeeded {
        return Err(TaskError::Profiling(format!(
            "采集未满足所请求证据；readable={} lifecycle_complete={} window_complete={} program_success={:?}，详见 {}",
            report.evidence.readable,
            report.lifecycle_complete,
            report.window_complete,
            report.program_exit_success,
            output.join("report.json").display()
        )));
    }
    println!(
        "采集通过：readable={} lifecycle_complete={} window_complete={}，程序退出={:?}",
        report.evidence.readable,
        report.lifecycle_complete,
        report.window_complete,
        report.program_exit_success
    );
    Ok(())
}

fn prepare_application(
    root: &Path,
    output: &Path,
    options: &Options,
    budget: &Budget,
) -> Result<(PathBuf, Contract), TaskError> {
    let executable = if options.mode == Mode::Capture {
        let executable = options
            .executable
            .as_ref()
            .ok_or(TaskError::InvalidInput(cli::USAGE))?;
        let executable = if executable.is_absolute() {
            executable.clone()
        } else {
            root.join(executable)
        };
        let executable = executable.canonicalize().map_err(TaskError::Io)?;
        let pdb = executable.with_extension("pdb");
        let pdb = pdb.is_file().then_some(pdb);
        process::write_json(
            &output.join("external-executable.json"),
            &serde_json::json!({"executable": executable, "executable_blake3": process::hash(&executable)?,
                "pdb": pdb, "pdb_blake3": pdb.as_deref().map(process::hash).transpose()?,
                "cargo_artifact_provenance": "not available for an already running external process"}),
        )?;
        executable
    } else {
        let artifact = build::build(root, output, options, false, budget)?;
        process::write_json(&output.join("application-artifact.json"), &artifact)?;
        artifact.executable
    };
    let contract = build::contract(&executable, output, options, budget)?;
    let executable = if options.mode == Mode::Run && options.scenario != Scenario::App {
        let artifact = build::build(root, output, options, true, budget)?;
        process::write_json(&output.join("scenario-artifact.json"), &artifact)?;
        build::verify_scenario_test(
            &artifact.executable,
            contract.scenario_test(options.scenario)?,
            output,
            options,
            budget,
        )?;
        artifact.executable
    } else {
        executable
    };
    Ok((executable, contract))
}

fn assess(options: &Options, session: Session, evidence: Evidence) -> Report {
    let lifecycle_complete = evidence.readable
        && evidence.lifecycle_complete
        && session.collector_success
        && session.native_save_complete;
    let window_complete = options.mode == Mode::Capture
        && evidence.readable
        && evidence.identity_matches > 0
        && session.collector_success
        && session.native_save_complete
        && Duration::from_nanos(evidence.identity_span_ns)
            >= Duration::from_secs(session.requested_seconds)
        && session.orchestration_failures.is_empty();
    let scenario_evidence = evidence.cpu_zones > 0
        && evidence.cpu_zones_with_fields > 0
        && !evidence.threads.is_empty()
        && (options.scenario != Scenario::GpuOffscreen || evidence.gpu_zones > 0);
    let succeeded = if options.mode == Mode::Run {
        lifecycle_complete
            && session.program_success == Some(true)
            && evidence.lifecycle_outcome.as_deref() == Some("succeeded")
            && scenario_evidence
            && session.orchestration_failures.is_empty()
    } else {
        window_complete && scenario_evidence
    };
    Report {
        schema_version: 1,
        mode: if options.mode == Mode::Run {
            "run"
        } else {
            "capture"
        },
        hash_algorithm: "BLAKE3",
        lifecycle_complete: options.mode == Mode::Run && lifecycle_complete,
        window_complete,
        pipeline_coverage: "not asserted by xtask; integration acceptance compares owner stages, task associations and named GPU passes with the frozen source",
        allocation_evidence: if options.memory {
            "compiled; allocation events not verified by the native CSV exporter"
        } else {
            "disabled"
        },
        program_exit_success: session.program_success,
        succeeded,
        session,
        evidence,
    }
}

fn source_snapshot(
    root: &Path,
    output: &Path,
    options: &Options,
    budget: &Budget,
    phase: &str,
) -> Result<SourceSnapshot, TaskError> {
    let timeout = Duration::from_secs(options.connect_seconds);
    let head = process::query(
        Command::new("git")
            .current_dir(root)
            .args(["rev-parse", "HEAD"]),
        output,
        &format!("{phase}-head"),
        timeout,
        budget,
    )?;
    let status = process::query(
        Command::new("git").current_dir(root).args([
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ]),
        output,
        &format!("{phase}-status"),
        timeout,
        budget,
    )?;
    let files = process::query(
        Command::new("git").current_dir(root).args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ]),
        output,
        &format!("{phase}-files"),
        timeout,
        budget,
    )?;
    let mut hashes = Vec::new();
    for name in files.split('\0').filter(|name| !name.is_empty()) {
        budget.check()?;
        let path = root.join(name);
        if path.is_file() {
            hashes.push(SourceFile {
                path: name.into(),
                blake3: process::hash(&path)?,
            });
        }
    }
    hashes.sort_by(|left, right| left.path.cmp(&right.path));
    let snapshot = SourceSnapshot {
        head: head.trim().into(),
        worktree_status: status,
        hash_algorithm: "BLAKE3",
        files: hashes,
        cargo_lock_blake3: process::hash(&root.join("Cargo.lock"))?,
        content_identity: "repository content files are included in this inventory; selected input and runtime settings are retained in application arguments/messages; external inputs require their own supplied identity",
    };
    process::write_json(&output.join(format!("{phase}.json")), &snapshot)?;
    Ok(snapshot)
}

fn inventory(output: &Path) -> Result<(), TaskError> {
    let mut artifacts = Vec::new();
    for entry in fs::read_dir(output).map_err(TaskError::Io)? {
        let entry = entry.map_err(TaskError::Io)?;
        if entry.file_type().map_err(TaskError::Io)?.is_file() {
            artifacts.push(serde_json::json!({"path": entry.file_name(), "bytes": entry.metadata().map_err(TaskError::Io)?.len(), "blake3": process::hash(&entry.path())?}));
        }
    }
    process::write_json(
        &output.join("artifacts.json"),
        &serde_json::json!({"hash_algorithm": "BLAKE3", "files": artifacts}),
    )
}

fn collect(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence() -> Evidence {
        Evidence {
            readable: true,
            cpu_zones: 1,
            cpu_zones_with_fields: 1,
            threads: ["worker".to_owned()].into_iter().collect(),
            identity_matches: 2,
            ..Evidence::default()
        }
    }

    // 写盘耗时和collector存活时间不能补足缺失的原生窗口证据。
    #[test]
    fn capture_window_requires_native_identity_duration() {
        let options = cli::parse(
            &[
                "capture",
                "--output",
                "new",
                "--exe",
                "application",
                "--pid",
                "7",
                "--capture-id",
                "00000000-0000-0000-0000-000000000007",
                "--port",
                "8086",
            ]
            .map(OsString::from),
        )
        .unwrap()
        .unwrap();
        let session = || Session {
            requested_seconds: 60,
            collector_success: true,
            native_save_complete: true,
            connected_elapsed_seconds: Some(600.0),
            ..Session::default()
        };
        let mut short = evidence();
        short.identity_span_ns = 59_000_000_000;
        assert!(!assess(&options, session(), short).window_complete);
        let mut complete = evidence();
        complete.identity_span_ns = 60_000_000_000;
        let report = assess(&options, session(), complete);
        assert!(report.window_complete && report.succeeded);
        assert!(!report.lifecycle_complete);
        assert_eq!(report.program_exit_success, None);
    }

    // 失败程序仍可留下完整可读生命周期，程序成功与采集完整性分别报告。
    #[test]
    fn failed_program_retains_readable_complete_lifecycle() {
        let options = cli::parse(&["run", "--output", "new"].map(OsString::from))
            .unwrap()
            .unwrap();
        let session = Session {
            collector_success: true,
            native_save_complete: true,
            program_success: Some(false),
            ..Session::default()
        };
        let mut evidence = evidence();
        evidence.lifecycle_complete = true;
        evidence.lifecycle_outcome = Some("failed".into());
        let report = assess(&options, session, evidence);
        assert!(report.evidence.readable && report.lifecycle_complete);
        assert!(!report.succeeded);
        assert_eq!(report.program_exit_success, Some(false));
    }
}
