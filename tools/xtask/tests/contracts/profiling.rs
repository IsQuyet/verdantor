use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Output},
    sync::{Mutex, MutexGuard, OnceLock},
    thread,
    time::Duration,
};

use serde_json::Value;

use crate::support::process_watchdog;

struct CompiledFixture {
    _directory: tempfile::TempDir,
    executable: PathBuf,
}

fn fixture_executable() -> &'static Path {
    static FIXTURE: OnceLock<CompiledFixture> = OnceLock::new();
    &FIXTURE
        .get_or_init(|| {
            let directory = tempfile::tempdir().unwrap();
            let executable = directory
                .path()
                .join(format!("fixture{}", std::env::consts::EXE_SUFFIX));
            let status = Command::new("rustc")
                .arg("--edition=2024")
                .arg("-Cdebuginfo=0")
                .arg(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/fixtures/profiling_process.rs"),
                )
                .arg("-o")
                .arg(&executable)
                .status()
                .unwrap();
            assert!(status.success(), "标准库子进程夹具应独立编译成功");
            CompiledFixture {
                _directory: directory,
                executable,
            }
        })
        .executable
}

pub(super) struct Fixture {
    directory: tempfile::TempDir,
    pub(super) tools: PathBuf,
    pub(super) output: PathBuf,
}

pub(super) struct ExistingApplication(pub(super) Child);

impl Drop for ExistingApplication {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

// 工作流包含多个真实OS进程；串行夹具避免调度拥塞干扰一秒级超时场景。
pub(super) fn workflow_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Fixture {
    pub(super) fn new(mode: &str) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let tools = directory.path().join("tools");
        fs::create_dir_all(tools.join("sys/tracy/common")).unwrap();
        fs::create_dir_all(tools.join("bevy")).unwrap();
        fs::create_dir_all(tools.join("client")).unwrap();
        fs::write(tools.join("mode"), mode).unwrap();
        fs::write(tools.join("client/source.rs"), "source A").unwrap();
        fs::write(tools.join("sys/Cargo.toml"), "").unwrap();
        fs::write(
            tools.join("sys/tracy/common/TracyVersion.hpp"),
            "constexpr int Major = 2;\nconstexpr int Minor = 3;\nconstexpr int Patch = 4;",
        )
        .unwrap();
        fs::write(
            tools.join("bevy/Cargo.toml"),
            "[features]\ntrace = ['bevy_new?/trace']",
        )
        .unwrap();
        for name in ["cargo", "rustc", "git", "app", "capture", "export"] {
            fs::copy(fixture_executable(), executable(&tools, name)).unwrap();
        }
        let output = directory.path().join("capture-output");
        Self {
            directory,
            tools,
            output,
        }
    }

    pub(super) fn run(&self, extra: &[&str]) -> Output {
        self.run_with_log_filter(extra, None)
    }

    pub(super) fn run_with_log_filter(&self, extra: &[&str], filter: Option<&str>) -> Output {
        let _guard = workflow_lock();
        let mut paths = vec![self.tools.clone()];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let mut command = Command::new(env!("CARGO_BIN_EXE_xtask"));
        command.env_remove("RUST_LOG").env(
            "XTASK_FIXTURE_UNRELATED_SECRET",
            "do-not-archive-this-fixture-secret",
        );
        if let Some(filter) = filter {
            command.env("RUST_LOG", filter);
        }
        command
            .env("PATH", std::env::join_paths(paths).unwrap())
            .args(["profile", "run", "--output"])
            .arg(&self.output)
            .arg("--capture-tool")
            .arg(executable(&self.tools, "capture"))
            .arg("--csvexport-tool")
            .arg(executable(&self.tools, "export"))
            .args([
                "--connect-seconds",
                "1",
                "--run-seconds",
                "1",
                "--finish-seconds",
                "1",
                "--build-seconds",
                "5",
                "--min-free-bytes",
                "1",
            ])
            .args(extra);
        process_watchdog::Running::spawn(&mut command, "xtask profile run")
            .unwrap_or_else(|error| panic!("failed to start profiling CLI watchdog: {error}"))
            .finish(Duration::from_mins(2))
            .unwrap_or_else(|error| panic!("profiling CLI watchdog failed: {error}"))
    }

    pub(super) fn report(&self) -> Value {
        serde_json::from_slice(&fs::read(self.output.join("report.json")).unwrap()).unwrap()
    }

    fn assert_logs(&self) {
        assert!(self.output.join("collector.stdout.log").is_file());
        assert!(self.output.join("collector.stderr.log").is_file());
        assert!(self.output.join("application.stdout.log").is_file());
        assert!(self.output.join("application.stderr.log").is_file());
    }
}

pub(super) fn executable(root: &Path, name: &str) -> PathBuf {
    root.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

// 完整CLI工作流通过Cargo JSON定位夹具、核对合同、采集并离线读取四类证据。
#[test]
fn profiling_workflow_records_provenance_and_complete_lifecycle() {
    let fixture = Fixture::new("success");
    let result = fixture.run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = fixture.report();
    assert_eq!(report["evidence"]["readable"], true);
    assert_eq!(report["lifecycle_complete"], true);
    assert_eq!(report["window_complete"], false);
    assert_eq!(report["program_exit_success"], true);
    assert_eq!(report["evidence"]["cpu_zones_with_fields"], 1);
    assert!(
        report["pipeline_coverage"]
            .as_str()
            .unwrap()
            .contains("not asserted")
    );
    for file in [
        "source.json",
        "tools.json",
        "application-artifact.json",
        "artifacts.json",
        "cpu.csv",
        "gpu.csv",
        "messages.csv",
        "plots.csv",
    ] {
        assert!(fixture.output.join(file).is_file(), "缺少 {file}");
    }
    fixture.assert_logs();
}

// 缺失工具在构建前报告匹配版本的准备方式，保留失败元数据。
#[test]
fn missing_tool_fails_before_the_application_build() {
    let fixture = Fixture::new("success");
    fs::remove_file(executable(&fixture.tools, "capture")).unwrap();
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("缺少 tracy-capture"));
    assert!(!fixture.tools.join("build-invoked").exists());
    assert!(fixture.output.join("failure.json").is_file());
}

// 工具原生版本与锁定sys源码的差异必须阻止启动被测应用。
#[test]
fn mismatched_native_version_fails_before_the_application_build() {
    let fixture = Fixture::new("version-mismatch");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("不匹配"));
    assert!(!fixture.tools.join("build-invoked").exists());
}

// 权威trace数组新增实际组件时，工具自动识别其覆盖缺口。
#[test]
fn missing_component_trace_fails_the_graph_check() {
    let fixture = Fixture::new("coverage-missing");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("bevy_new/trace"));
    assert!(!fixture.tools.join("build-invoked").exists());
}

// 连接超时清理collector和等待连接的应用，并保存各自输出。
#[test]
fn connection_timeout_cleans_both_owned_processes() {
    let fixture = Fixture::new("connection-timeout");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    let report = fixture.report();
    assert_eq!(report["succeeded"], false);
    assert_eq!(report["session"]["connected"], false);
    assert_eq!(report["program_exit_success"], false);
    assert!(
        fs::read_to_string(fixture.output.join("application.stderr.log"))
            .unwrap()
            .contains("application handshake timed out")
    );
    fixture.assert_logs();
}

// collector日志只在退出时落盘，已完成握手的应用仍能越过连接预算正常结束。
#[test]
fn buffered_collector_output_does_not_terminate_a_connected_application() {
    let fixture = Fixture::new("buffered-collector");
    let result = fixture.run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = fixture.report();
    assert_eq!(report["session"]["connected"], true);
    assert!(report["session"]["connected_elapsed_seconds"].is_null());
    assert_eq!(report["program_exit_success"], true);
    assert_eq!(report["lifecycle_complete"], true);
    assert!(
        report["session"]["orchestration_failures"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

// 应用运行超时与collector收尾超时分别保留，部分产物保持失败状态。
#[test]
fn runtime_and_finish_timeouts_are_reported_independently() {
    let fixture = Fixture::new("runtime-timeout");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    let report = fixture.report();
    let failures = report["session"]["orchestration_failures"].to_string();
    assert!(failures.contains("应用运行超时"));
    assert!(failures.contains("collector 超时"));
    assert_eq!(report["program_exit_success"], false);
    fixture.assert_logs();
}

// 正常失败应用留下可读trace与完整有序结尾，退出结果继续为失败。
#[test]
fn nonzero_application_preserves_readable_trace() {
    let fixture = Fixture::new("app-nonzero");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    let report = fixture.report();
    assert_eq!(report["evidence"]["readable"], true);
    assert_eq!(report["lifecycle_complete"], true);
    assert_eq!(report["program_exit_success"], false);
    assert_eq!(report["succeeded"], false);
    assert!(fixture.output.join("capture.tracy").is_file());
}

// collector退出零、保存日志与非空文件仍须经过官方接口离线校验。
#[test]
fn corrupted_trace_is_not_marked_readable() {
    let fixture = Fixture::new("corrupt-trace");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    let report = fixture.report();
    assert_eq!(report["session"]["collector_success"], true);
    assert_eq!(report["session"]["native_save_complete"], true);
    assert_eq!(report["evidence"]["readable"], false);
    assert_eq!(
        fs::read(fixture.output.join("capture.tracy")).unwrap(),
        b"broken"
    );
}

// exporter非零和非法CSV均明确保留为离线可读性失败。
#[test]
fn exporter_failure_and_corrupt_csv_remain_failures() {
    for mode in ["export-nonzero", "malformed-csv", "tab-collision"] {
        let fixture = Fixture::new(mode);
        let result = fixture.run(&[]);
        assert!(!result.status.success(), "{mode}");
        let report = fixture.report();
        assert_eq!(report["evidence"]["readable"], false, "{mode}");
        assert!(
            !report["evidence"]["failures"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }
}

// collector写盘失败与中断都不会被归为成功运行。
#[test]
fn collector_write_failure_and_interruption_remain_failures() {
    for mode in ["write-failure", "collector-interrupted", "finish-timeout"] {
        let fixture = Fixture::new(mode);
        let result = fixture.run(&[]);
        assert!(!result.status.success(), "{mode}");
        let report = fixture.report();
        assert_eq!(report["succeeded"], false, "{mode}");
        assert_eq!(report["session"]["collector_success"], false, "{mode}");
        fixture.assert_logs();
    }
}

// 应用根进程退出后，其仍在运行的子孙进程也在任务清理边界内。
#[test]
fn completed_application_reaps_its_living_descendant() {
    let fixture = Fixture::new("descendant");
    let result = fixture.run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let heartbeat = fixture.tools.join("heartbeat");
    let stopped = fs::metadata(&heartbeat).unwrap().len();
    thread::sleep(Duration::from_millis(200));
    assert_eq!(
        fs::metadata(heartbeat).unwrap().len(),
        stopped,
        "子孙进程必须已停止写入"
    );
}

// 双通道大量输出持续写盘，collector与应用退出不会被管道容量阻塞。
#[test]
fn stdout_and_stderr_are_drained_without_backpressure() {
    let fixture = Fixture::new("stdout-heavy");
    let result = fixture.run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        fs::metadata(fixture.output.join("application.stdout.log"))
            .unwrap()
            .len()
            >= 1024 * 1024
    );
    assert!(
        fs::metadata(fixture.output.join("application.stderr.log"))
            .unwrap()
            .len()
            >= 1024 * 1024
    );
}

// 已有输出在任何子命令启动前拒绝，原文件内容保持不变。
#[test]
fn existing_output_is_rejected_before_any_subprocess() {
    let fixture = Fixture::new("success");
    fs::create_dir(&fixture.output).unwrap();
    fs::write(fixture.output.join("original"), b"keep").unwrap();
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    assert_eq!(fs::read(fixture.output.join("original")).unwrap(), b"keep");
    assert!(!fixture.tools.join("build-invoked").exists());
    assert!(fixture.directory.path().is_dir());
}

// CPU场景使用实际合同路径及标准harness参数，并记录独立测试产物。
#[test]
fn cpu_scenario_uses_the_actual_contract_test_path() {
    let fixture = Fixture::new("success");
    let result = fixture.run(&["--scenario", "cpu-128m"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let command: Value =
        serde_json::from_slice(&fs::read(fixture.output.join("application.command.json")).unwrap())
            .unwrap();
    assert_eq!(
        command["args"],
        serde_json::json!([
            "fixture::cpu",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1"
        ])
    );
    let artifact: Value =
        serde_json::from_slice(&fs::read(fixture.output.join("scenario-artifact.json")).unwrap())
            .unwrap();
    assert_eq!(artifact["compiler_profile"]["test"], true);
}

// 合同场景名必须出现在实际harness清单，避免零测试成功延迟到末尾才发现。
#[test]
fn missing_scenario_test_is_rejected_before_collection() {
    let fixture = Fixture::new("missing-scenario-test");
    let result = fixture.run(&["--scenario", "cpu-128m"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("harness 清单"));
    assert!(!fixture.output.join("collector.command.json").exists());
    assert!(fixture.output.join("scenario-tests.stdout.log").is_file());
}

// 未编入请求能力的实际产物在启动collector前被拒绝。
#[test]
fn application_contract_rejects_uncompiled_capabilities() {
    let fixture = Fixture::new("success");
    let result = fixture.run(&["--memory"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("实际应用合同"));
    assert!(!fixture.output.join("collector.command.json").exists());
}

// 正常退出保留双通道输出，根进程退出后仍活着的后代由外层所有者回收。
#[test]
fn outer_watchdog_preserves_output_and_reaps_living_descendants() {
    let _guard = workflow_lock();
    let mut normal = Command::new(fixture_executable());
    normal.arg("--outer-normal");
    let output = process_watchdog::Running::spawn(&mut normal, "normal fixture")
        .unwrap()
        .finish(Duration::from_secs(5))
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("watchdog normal stdout"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("watchdog normal stderr"));

    let mut descendant = Command::new(fixture_executable());
    descendant.arg("--outer-descendant");
    let output = process_watchdog::Running::spawn(&mut descendant, "descendant fixture")
        .unwrap()
        .finish(Duration::from_secs(5))
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("watchdog descendant stdout"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("watchdog descendant stderr"));

    let heartbeat = fixture_executable().parent().unwrap().join("heartbeat");
    let stopped = fs::metadata(&heartbeat).unwrap().len();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(fs::metadata(heartbeat).unwrap().len(), stopped);
}

// 永不结束的进程在外层期限内失败并带出阶段、命令及完整输出，进程树被清理。
#[test]
fn outer_watchdog_bounds_hung_process_and_reports_context() {
    let _guard = workflow_lock();
    let mut command = Command::new(fixture_executable());
    command.arg("--outer-hang");
    let error = process_watchdog::Running::spawn(&mut command, "hanging fixture")
        .unwrap()
        .finish(Duration::from_secs(3))
        .unwrap_err();
    assert!(error.contains("hanging fixture timed out"), "{error}");
    assert!(error.contains("--outer-hang"), "{error}");
    assert!(error.contains("watchdog hanging stdout"), "{error}");
    assert!(error.contains("watchdog hanging stderr"), "{error}");

    let heartbeat = fixture_executable().parent().unwrap().join("heartbeat");
    let stopped = fs::metadata(&heartbeat).unwrap().len();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(fs::metadata(heartbeat).unwrap().len(), stopped);
}

// 帮助列出可执行场景和相互独立的资源限额。
#[test]
fn profiling_help_lists_bounded_capture_and_scenarios() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args([OsString::from("profile"), "--help".into()])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    for value in [
        "doctor",
        "capture",
        "cpu-128m",
        "gpu-offscreen",
        "--memory-percent",
        "--min-free-bytes",
    ] {
        assert!(help.contains(value));
    }
}
