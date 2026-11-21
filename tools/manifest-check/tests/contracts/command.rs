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
