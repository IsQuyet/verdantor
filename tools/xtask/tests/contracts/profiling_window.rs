use std::{fs, process::Command, thread, time::Duration};

use super::profiling::{ExistingApplication, Fixture, executable, workflow_lock};

// attach只证明请求窗口，采集结束后原有应用继续运行且不宣称完整生命周期。
#[test]
fn bounded_capture_preserves_the_existing_application() {
    let _guard = workflow_lock();
    let fixture = Fixture::new("attached");
    let id = "00000000-0000-0000-0000-000000000007";
    let mut application = ExistingApplication(
        Command::new(executable(&fixture.tools, "app"))
            .env("FIXTURE_CAPTURE_ID", id)
            .spawn()
            .unwrap(),
    );
    let mut paths = vec![fixture.tools.clone()];
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    let result = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .env("PATH", std::env::join_paths(paths).unwrap())
        .env("RUST_LOG", "tool-filter-value-not-target")
        .args(["profile", "capture", "--output"])
        .arg(&fixture.output)
        .arg("--exe")
        .arg(executable(&fixture.tools, "app"))
        .arg("--pid")
        .arg(application.0.id().to_string())
        .args(["--capture-id", id, "--port", "8086", "--seconds", "1"])
        .arg("--capture-tool")
        .arg(executable(&fixture.tools, "capture"))
        .arg("--csvexport-tool")
        .arg(executable(&fixture.tools, "export"))
        .args([
            "--connect-seconds",
            "1",
            "--finish-seconds",
            "1",
            "--build-seconds",
            "5",
            "--min-free-bytes",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = fixture.report();
    assert_eq!(report["window_complete"], true);
    assert_eq!(report["lifecycle_complete"], false);
    assert_eq!(report["program_exit_success"], serde_json::Value::Null);
    assert!(application.0.try_wait().unwrap().is_none());
    assert!(!fixture.tools.join("build-invoked").exists());
    let filter_text = fs::read_to_string(fixture.output.join("target-log-filter.json")).unwrap();
    let filter: serde_json::Value = serde_json::from_str(&filter_text).unwrap();
    assert_eq!(filter["source"], "unknown_existing_process");
    assert!(filter["is_set"].is_null());
    assert!(!filter_text.contains("tool-filter-value-not-target"));
}

// 超时路径也回收应用的活跃后代，心跳文件在工具返回后保持稳定。
#[test]
fn timed_out_application_reaps_its_living_descendant() {
    let fixture = Fixture::new("descendant-timeout");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    let heartbeat = fixture.tools.join("heartbeat");
    let stopped = fs::metadata(&heartbeat).unwrap().len();
    thread::sleep(Duration::from_millis(200));
    assert_eq!(fs::metadata(heartbeat).unwrap().len(), stopped);
}

// 采集期间超过产物容量限制时停止本次进程，同时保留失败报告与日志。
#[test]
fn output_capacity_limit_stops_collection() {
    let fixture = Fixture::new("stdout-heavy");
    let result = fixture.run(&["--max-bytes", "30000"]);
    assert!(!result.status.success());
    let report = fixture.report();
    assert_eq!(report["succeeded"], false);
    assert!(
        report["session"]["orchestration_failures"]
            .to_string()
            .contains("产物容量")
    );
    assert!(fixture.output.join("failure.json").is_file());
}

// 磁盘保留量不足在启动工具或应用之前报错。
#[test]
fn insufficient_free_disk_fails_before_subprocesses() {
    let fixture = Fixture::new("success");
    // 此用例直接调用CLI以替换夹具默认的磁盘阈值。
    let result = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["profile", "run", "--output"])
        .arg(&fixture.output)
        .args(["--min-free-bytes", &u64::MAX.to_string()])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("磁盘剩余"));
    assert!(!fixture.tools.join("build-invoked").exists());
}

// GPU场景要求正时长原生样本，CPU关联字段缺失也保留为证据缺口。
#[test]
fn valid_native_samples_and_association_fields_are_required() {
    let gpu = Fixture::new("zero-gpu");
    assert!(!gpu.run(&["--scenario", "gpu-offscreen"]).status.success());
    let report = gpu.report();
    assert_eq!(report["evidence"]["readable"], true);
    assert_eq!(report["evidence"]["gpu_zones"], 0);
    assert_eq!(report["evidence"]["gpu_zero_duration_zones"], 1);
    let cpu = Fixture::new("missing-association");
    assert!(!cpu.run(&[]).status.success());
    let report = cpu.report();
    assert_eq!(report["evidence"]["cpu_zones_with_fields"], 0);
    assert_eq!(report["succeeded"], false);
}

// run精确留档并实际继承已知过滤设置，无关环境变量不进入产物。
#[test]
fn inherited_log_filter_is_recorded_without_dumping_the_environment() {
    let fixture = Fixture::new("success");
    let value = "verdantor::profiling=info,bevy=off";
    let result = fixture.run_with_log_filter(&[], Some(value));
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let filter: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.output.join("target-log-filter.json")).unwrap())
            .unwrap();
    assert_eq!(
        filter["source"],
        "inherited_from_xtask_environment_without_override"
    );
    assert_eq!(filter["is_set"], true);
    assert_eq!(filter["value"]["encoding"], "utf-8");
    assert_eq!(filter["value"]["value"], value);
    assert_eq!(
        fs::read_to_string(fixture.tools.join("inherited-rust-log")).unwrap(),
        value
    );
    let secret = b"do-not-archive-this-fixture-secret";
    for entry in fs::read_dir(&fixture.output).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            let bytes = fs::read(&path).unwrap();
            assert!(
                !bytes.windows(secret.len()).any(|window| window == secret),
                "无关环境值进入 {}",
                path.display()
            );
        }
    }
}

// 未设置与显式空过滤值分别留档，不改变应用继承行为。
#[test]
fn unset_and_empty_log_filters_remain_distinct() {
    let unset = Fixture::new("success");
    assert!(unset.run_with_log_filter(&[], None).status.success());
    let filter: serde_json::Value =
        serde_json::from_slice(&fs::read(unset.output.join("target-log-filter.json")).unwrap())
            .unwrap();
    assert_eq!(filter["is_set"], false);
    assert!(filter["value"].is_null());
    assert_eq!(
        fs::read_to_string(unset.tools.join("inherited-rust-log")).unwrap(),
        "<unset>"
    );
    let empty = Fixture::new("success");
    assert!(empty.run_with_log_filter(&[], Some("")).status.success());
    let filter: serde_json::Value =
        serde_json::from_slice(&fs::read(empty.output.join("target-log-filter.json")).unwrap())
            .unwrap();
    assert_eq!(filter["is_set"], true);
    assert_eq!(filter["value"]["value"], "");
    assert_eq!(
        fs::read_to_string(empty.tools.join("inherited-rust-log")).unwrap(),
        ""
    );
}

// 构建期间临时源码内容变化被双快照发现，产物保留且来源验收保持失败。
#[test]
fn changed_source_content_is_detected_after_build() {
    let fixture = Fixture::new("source-changed");
    let result = fixture.run(&[]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("源码内容或锁文件快照发生变化"));
    let before: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.output.join("source.json")).unwrap()).unwrap();
    let after: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.output.join("source-after-build.json")).unwrap())
            .unwrap();
    assert_ne!(before["files"], after["files"]);
    assert!(fixture.output.join("application-artifact.json").is_file());
    assert!(!fixture.output.join("collector.command.json").exists());
}

// 仅HEAD或暂存状态变化单独留档，内容快照相同继续执行。
#[test]
fn metadata_only_changes_do_not_masquerade_as_source_content_changes() {
    let fixture = Fixture::new("metadata-only-change");
    let result = fixture.run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let comparison: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.output.join("source-comparison.json")).unwrap())
            .unwrap();
    assert_eq!(comparison["content_snapshots_match"], true);
    assert_eq!(comparison["head_changed"], true);
    assert_eq!(comparison["worktree_status_changed"], true);
}

// 已占用端口在启动collector前失败，避免连接到无关进程。
#[test]
fn occupied_loopback_port_fails_before_starting_collection() {
    let fixture = Fixture::new("success");
    let occupied = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    let result = fixture.run(&["--port", &port]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("回环端口不可用"));
    assert!(!fixture.output.join("collector.command.json").exists());
}
