use std::process::Command;

// 验证入口列出检查命令，剖析由独立工具提供。
#[test]
fn help_lists_available_tasks() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .arg("--help")
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("verify-package"));
    assert!(stdout.contains("static-check"));
    assert!(stdout.contains("ast-grep"));
    assert!(stdout.contains("source-loc"));
    assert!(!stdout.contains("profile"));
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

// 行数门禁收到未知 package 时应在扫描前报告选择错误。
#[test]
fn source_loc_rejects_unknown_package_names() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["source-loc", "-p", "unknown-package"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("不存在名为 unknown-package"));
}

// AST 门禁收到未知 package 时应在启动 ast-grep 前报告选择错误。
#[test]
fn ast_grep_rejects_unknown_package_names() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["ast-grep", "-p", "unknown-package"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("不存在名为 unknown-package"));
}

// 静态约定门禁收到未知 package 时应在启动外部工具前报告选择错误。
#[test]
fn static_check_rejects_unknown_package_names() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["static-check", "-p", "unknown-package"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("不存在名为 unknown-package"));
}
