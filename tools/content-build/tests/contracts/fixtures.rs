//! 真实命令进程与内容源目录的构造。

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use content::SOURCE_FORMAT_VERSION;

pub(super) fn run(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_content-build"))
        .args(args)
        .output()
        .unwrap()
}

pub(super) fn source(root: &Path, directory: &str, id: &str, name: &str) {
    let path = root.join(directory);
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("manifest.json"),
        format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"{id}","dependencies":[]}}"#),
    )
    .unwrap();
    fs::write(
        path.join("definitions.json"),
        format!(r#"[{{"operation":"define","id":"{name}","definition":{{"kind":"natural"}}}}]"#),
    )
    .unwrap();
}
