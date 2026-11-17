//! 从真实命令行验证包目录、Schema 生成与编译失败的输出保护。

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use content::{CompileError, CompiledContent, PackSource, compile};
use tempfile::TempDir;

fn run(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_content-build"))
        .args(args)
        .output()
        .unwrap()
}
fn source(root: &Path, directory: &str, id: &str, name: &str) {
    let path = root.join(directory);
    fs::create_dir_all(&path).unwrap();
    fs::write(
        path.join("manifest.json"),
        format!(r#"{{"format_version":4,"id":"{id}","dependencies":[]}}"#),
    )
    .unwrap();
    fs::write(
        path.join("definitions.json"),
        format!(r#"[{{"operation":"define","id":"{name}","definition":{{"kind":"natural"}}}}]"#),
    )
    .unwrap();
}

#[test]
fn 目录顺序与机器路径不会进入内容身份且产物可加载() {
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

#[test]
fn 失败的包编译不覆盖已存在的产物且诊断指出包和字段() {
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

#[test]
fn 产物不能覆盖源包文件或写入源树的新目录() {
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

#[test]
fn 产物替换不修改与源文件共享的硬链接内容() {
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

#[cfg(unix)]
#[test]
fn 源树的符号链接别名不能成为产物目录() {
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

#[cfg(windows)]
#[test]
fn 源目录的不同大小写仍指向同一输入树() {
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

#[test]
fn 源_schema_可以由真实命令生成且基础内容包能编译() {
    let temp = TempDir::new().unwrap();
    let result = run(&[Path::new("schema"), temp.path()]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for name in [
        "manifest.schema.json",
        "definitions.schema.json",
        "compiled.schema.json",
    ] {
        let schema: serde_json::Value =
            serde_json::from_slice(&fs::read(temp.path().join(name)).unwrap()).unwrap();
        assert!(schema["$schema"].is_string());
    }
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let compiled = compile(&[source]).unwrap();
    assert!(compiled.natural_id("verdantor:rock").is_some());
    assert!(compiled.natural_id("verdantor:sand").is_some());
    let cube = compiled.block_id("verdantor:stone_cube").unwrap();
    assert!(compiled.cube(cube).is_some());
    for name in ["stone_stair", "stone_thin_wall", "stone_window_frame"] {
        let block = compiled.block_id(&format!("verdantor:{name}")).unwrap();
        assert!(matches!(
            compiled.block(block),
            Some(content::CompiledBlock::Template(_))
        ));
        assert!(!compiled.block_shape(block).unwrap().boxes().is_empty());
    }
    assert_eq!(
        compiled.id().to_string(),
        "6b8523407d37df020aee8d758e1613040570c0d697be5a30179db5079258fecb"
    );
}
