//! 核对精确分配合同已核定的实际 Rust 工具链。

use std::{env, error::Error, process::Command};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-env-changed=RUSTC");
    let compiler = env::var_os("RUSTC").ok_or("Cargo 未提供实际 RUSTC")?;
    let output = Command::new(compiler)
        .arg("--version")
        .arg("--verbose")
        .output()?;
    if !output.status.success() {
        return Err("无法核对实际 Rust 编译器版本".into());
    }
    let version = String::from_utf8(output.stdout)?;
    let release = version
        .lines()
        .find_map(|line| line.strip_prefix("release: "));
    // 精确 Vec 容量的先验来自已核定的标准库实现，升级工具链时必须重新核定。
    if release != Some("1.97.1") {
        return Err(
            format!("replication 精确分配合同只核定 Rust 1.97.1，实际版本为 {release:?}").into(),
        );
    }
    Ok(())
}
