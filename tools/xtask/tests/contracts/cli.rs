use std::process::Command;

// 项目任务入口应向使用者列出两个可执行工作流。
#[test]
fn help_lists_available_tasks() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .arg("--help")
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("verify-package"));
    assert!(stdout.contains("ast-grep"));
}

// package 验收缺少变更路径时应在启动子命令前拒绝输入。
#[test]
fn verify_package_requires_a_changed_path() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["verify-package", "-p", "xtask"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("workspace-relative-path"));
}
