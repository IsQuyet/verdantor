use std::process::Command;

// 命令行入口必须检查当前 workspace 并以成功状态报告无违规清单。
#[test]
fn checks_the_current_workspace_successfully() {
    let output = Command::new(env!("CARGO_BIN_EXE_manifest-check"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).starts_with("Cargo 清单检查通过："));
}

// package 运行只检查目标 package 与 workspace 根共享规则。
#[test]
fn checks_a_selected_workspace_package_successfully() {
    let output = Command::new(env!("CARGO_BIN_EXE_manifest-check"))
        .args(["--package", "manifest-check"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("package manifest-check"));
}

// package 运行必须拒绝不存在的 workspace package。
#[test]
fn rejects_an_unknown_workspace_package() {
    let output = Command::new(env!("CARGO_BIN_EXE_manifest-check"))
        .args(["-p", "unknown-package"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("不存在名为 unknown-package"));
}
