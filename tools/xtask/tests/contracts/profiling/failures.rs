use std::{fs, thread, time::Duration};

use super::fixture::Fixture;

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
