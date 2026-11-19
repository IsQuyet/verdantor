//! 编译失败及路径别名下的旧产物和源文件保护。

use std::{fs, path::Path};

use content::CompiledContent;
use tempfile::TempDir;

use super::fixtures::{run, source};

// 失败的包编译不覆盖已存在的产物且诊断指出包和字段。
#[test]
fn failed_compilation_preserves_existing_output_and_reports_conflicting_definitions() {
    let temp = TempDir::new().unwrap();
    let root = temp.path().join("source");
    source(&root, "a", "a", "base:rock");
    source(&root, "b", "b", "base:rock");
    let output = temp.path().join("existing.json");
    fs::write(&output, b"previous artifact").unwrap();
    let result = run(&[Path::new("build"), &root, &output]);
    assert!(!result.status.success());
    assert_eq!(fs::read(&output).unwrap(), b"previous artifact");
    let error = String::from_utf8(result.stderr).unwrap();
    assert!(error.contains("base:rock"), "{error}");
    assert!(error.contains("重复定义"), "{error}");
}

// 产物不能覆盖源包文件或写入源树的新目录。
#[test]
fn artifacts_cannot_overwrite_source_files_or_create_output_inside_source_trees() {
    let temp = TempDir::new().unwrap();
    let root = temp.path().join("source");
    source(&root, "base", "base", "base:rock");
    let definitions = root.join("base/definitions.json");
    let before = fs::read(&definitions).unwrap();
    for output in [
        definitions.clone(),
        root.join("generated/nested/result.json"),
    ] {
        let result = run(&[Path::new("build"), &root, &output]);
        assert!(
            !result.status.success(),
            "产物路径不应被接受：{}",
            output.display()
        );
        assert_eq!(fs::read(&definitions).unwrap(), before);
    }
    assert!(!root.join("generated").exists());
}

// 产物替换不修改与源文件共享的硬链接内容。
#[test]
fn artifact_replacement_preserves_hard_linked_source_file_contents() {
    let temp = TempDir::new().unwrap();
    let root = temp.path().join("source");
    source(&root, "base", "base", "base:rock");
    let definitions = root.join("base/definitions.json");
    let before = fs::read(&definitions).unwrap();
    let output = temp.path().join("artifact.json");
    fs::hard_link(&definitions, &output).unwrap();
    let result = run(&[Path::new("build"), &root, &output]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(fs::read(definitions).unwrap(), before);
    assert!(CompiledContent::from_artifact_json(&fs::read(output).unwrap()).is_ok());
}

// 源树的符号链接别名不能成为产物目录。
#[cfg(unix)]
#[test]
fn source_tree_symlink_aliases_cannot_be_output_directories() {
    let temp = TempDir::new().unwrap();
    let root = temp.path().join("source");
    source(&root, "base", "base", "base:rock");
    let alias = temp.path().join("source-alias");
    std::os::unix::fs::symlink(&root, &alias).unwrap();
    let output = alias.join("base/definitions.json");
    let before = fs::read(&output).unwrap();
    let result = run(&[Path::new("build"), &root, &output]);
    assert!(!result.status.success());
    assert_eq!(fs::read(output).unwrap(), before);
}

// 源目录的不同大小写仍指向同一输入树。
#[cfg(windows)]
#[test]
fn case_insensitive_source_paths_still_resolve_to_the_same_input_tree() {
    let temp = TempDir::new().unwrap();
    let root = temp.path().join("source");
    source(&root, "base", "base", "base:rock");
    let original = root.join("base/definitions.json");
    let output = temp.path().join("SOURCE/base/definitions.json");
    let before = fs::read(&original).unwrap();
    let result = run(&[Path::new("build"), &root, &output]);
    assert!(!result.status.success());
    assert_eq!(fs::read(original).unwrap(), before);
}
