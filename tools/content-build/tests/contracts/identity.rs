//! 机器路径、目录顺序与产物版本的公开合同。

use std::{fs, path::Path};

use content::{CompileError, CompiledContent};
use tempfile::TempDir;

use super::fixtures::{run, source};

// 目录顺序与机器路径不会进入内容身份且产物可加载。
#[test]
fn directory_order_and_machine_paths_preserve_loadable_content_identity() {
    let temp = TempDir::new().unwrap();
    let left = temp.path().join("left");
    let right = temp.path().join("right");
    source(&left, "first", "a", "a:rock");
    source(&left, "second", "b", "b:soil");
    source(&right, "z-last", "a", "a:rock");
    source(&right, "a-first", "b", "b:soil");
    let output_left = temp.path().join("left.json");
    let output_right = temp.path().join("right.json");
    for (root, output) in [(&left, &output_left), (&right, &output_right)] {
        let result = run(&[Path::new("build"), root, output]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let bytes = fs::read(output_left).unwrap();
    assert_eq!(bytes, fs::read(output_right).unwrap());
    let compiled = CompiledContent::from_artifact_json(&bytes).unwrap();
    assert!(compiled.natural_id("a:rock").is_some());
    assert!(compiled.natural_id("b:soil").is_some());

    let mut old_artifact: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    old_artifact["format_version"] = 1.into();
    assert!(matches!(
        CompiledContent::from_artifact_json(&serde_json::to_vec(&old_artifact).unwrap()),
        Err(CompileError::UnsupportedArtifactVersion(1))
    ));
}
