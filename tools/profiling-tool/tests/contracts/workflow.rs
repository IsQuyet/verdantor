use std::{fs, process::Command, thread, time::Duration};

use serde_json::Value;

use crate::support::process_watchdog;

use super::fixture::{Fixture, executable, fixture_executable, workflow_lock};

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
    for (scenario, test) in [("cpu-128m", "fixture::cpu"), ("walk-128m", "fixture::walk")] {
        let fixture = Fixture::new("success");
        let result = fixture.run(&["--scenario", scenario]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let command: Value = serde_json::from_slice(
            &fs::read(fixture.output.join("application.command.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            command["args"],
            serde_json::json!([
                test,
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1"
            ])
        );
        let artifact: Value = serde_json::from_slice(
            &fs::read(fixture.output.join("scenario-artifact.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(artifact["compiler_profile"]["test"], true);
    }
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
    let output = Command::new(env!("CARGO_BIN_EXE_profiling-tool"))
        .arg("--help")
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
