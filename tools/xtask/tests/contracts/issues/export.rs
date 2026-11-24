use std::fs;

use serde_json::json;

use super::support::{FORM, Fixture, output_json, stderr, valid_input};

// 三种版本模式的导出正文与预览逐字节相同，head 正文也与实际创建载荷一致。
#[test]
fn export_matches_prepare_and_create_body_without_network() {
    let fixture = Fixture::new("ok");
    let mut head_body = String::new();
    for (index, mode) in ["head", "actual", "none"].into_iter().enumerate() {
        let mut input = valid_input();
        input["description"] = json!("中文说明\n\n```text\n保留 & 原始内容\n```");
        if mode == "actual" {
            input["version"] = json!("build-1.2.3");
        }
        fixture.write_input(&input);
        let prepare = fixture.run_mode("prepare", mode, &[]);
        assert!(prepare.status.success(), "{}", stderr(&prepare));
        let prepare = output_json(&prepare);
        let path = fixture.tools.join(format!("导出 空格 中文 {index}.md"));
        let output = fixture.run_mode("export", mode, &["--output", path.to_str().unwrap()]);
        assert!(output.status.success(), "{}", stderr(&output));
        let exported = output_json(&output);
        assert_eq!(exported["status"], "exported");
        assert_eq!(exported["title"], input["title"]);
        assert_eq!(exported["type"], input["type"]);
        assert_eq!(exported["output"], path.to_str().unwrap());
        assert_eq!(exported["version_mode"], mode);
        assert_eq!(exported["type_verified"], false);
        assert_eq!(exported["version_remote_verified"], false);
        let body = fs::read_to_string(&path).unwrap();
        assert_eq!(body, prepare["body"].as_str().unwrap());
        if mode == "head" {
            head_body = body;
        }
    }
    assert!(!fixture.tools.join("calls").exists());
    let output = fixture.run_mode("create", "head", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        fs::read_to_string(fixture.tools.join("body")).unwrap(),
        head_body
    );
}

// 校验失败时保留原 JSON，目标文件和临时文件均未产生。
#[test]
fn invalid_export_input_preserves_input_and_creates_no_output() {
    let fixture = Fixture::new("ok");
    let mut input = valid_input();
    input["verification"] = json!("未知选项");
    fixture.write_input(&input);
    let original = fs::read(&fixture.input).unwrap();
    let path = fixture.tools.join("invalid.md");
    let before = fs::read_dir(&fixture.tools).unwrap().count();
    let output = fixture.run_mode("export", "none", &["--output", path.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("verification"));
    assert_eq!(fs::read(&fixture.input).unwrap(), original);
    assert!(!path.exists());
    assert_eq!(fs::read_dir(&fixture.tools).unwrap().count(), before);
    assert!(!fixture.tools.join("calls").exists());
}

// 已有 Markdown 和输入自身都保持原样，失败后同目录临时文件自动回收。
#[test]
fn export_preserves_existing_files_and_the_input_itself() {
    let fixture = Fixture::new("ok");
    let path = fixture.tools.join("existing.md");
    fs::write(&path, "原有内容").unwrap();
    for target in [&path, &fixture.input] {
        let original = fs::read(target).unwrap();
        let directory = target.parent().unwrap();
        let before = fs::read_dir(directory).unwrap().count();
        let output = fixture.run_mode("export", "none", &["--output", target.to_str().unwrap()]);
        assert!(!output.status.success());
        assert!(stderr(&output).contains("保存 Markdown 导出文件失败"));
        assert_eq!(fs::read(target).unwrap(), original);
        assert_eq!(fs::read_dir(directory).unwrap().count(), before);
    }
    assert!(!fixture.tools.join("calls").exists());
}

// 相对目标从调用目录解析，保留与输入路径相同的命令行路径语义。
#[test]
fn relative_export_output_is_resolved_from_the_invocation_directory() {
    let fixture = Fixture::new("ok");
    let output = fixture.run_mode("export", "none", &["--output", "relative.md"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(fixture.repository.join("relative.md").is_file());
    assert_eq!(output_json(&output)["output"], "relative.md");
}

// 父目录缺失时报告具体目标，已有目录作为目标时保留目录及其中内容。
#[test]
fn export_reports_invalid_destination_and_preserves_directories() {
    let fixture = Fixture::new("ok");
    let missing = fixture.tools.join("missing").join("output.md");
    let output = fixture.run_mode("export", "none", &["--output", missing.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("output.md"));
    assert!(!missing.parent().unwrap().exists());
    let directory = fixture.tools.join("directory");
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join("retained"), "已有文件").unwrap();
    let output = fixture.run_mode("export", "none", &["--output", directory.to_str().unwrap()]);
    assert!(!output.status.success());
    assert_eq!(
        fs::read_to_string(directory.join("retained")).unwrap(),
        "已有文件"
    );
    assert!(!fixture.tools.join("calls").exists());
}

// 导出参数要求输出和版本模式完整，发布与关联参数各自只在所属命令生效。
#[test]
fn export_arguments_are_explicit_and_scoped_to_the_export_action() {
    let fixture = Fixture::new("ok");
    for extra in [
        vec!["--output"],
        vec!["--output", ""],
        vec!["--output", "a.md", "--output", "b.md"],
        vec!["--output", "a.md", "--new"],
        vec!["--output", "a.md", "--confirmed-not-created"],
        vec![
            "--output",
            "a.md",
            "--note",
            "00000000-0000-0000-0000-000000000001",
        ],
        vec![
            "--output",
            "a.md",
            "--url",
            "https://github.com/fixture-owner/fixture-repo/issues/17",
        ],
    ] {
        let output = fixture.run_mode("export", "none", &extra);
        assert!(!output.status.success(), "accepted {extra:?}");
    }
    let output = fixture
        .command()
        .args(["issue", "export", "--input"])
        .arg(&fixture.input)
        .args(["--output", "a.md"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    for action in ["prepare", "search", "create"] {
        let output = fixture.run_mode(action, "none", &["--output", "a.md"]);
        assert!(!output.status.success(), "accepted output for {action}");
    }
    let output = fixture
        .command()
        .args(["issue", "note", "--input"])
        .arg(&fixture.input)
        .args(["--output", "a.md"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let output = fixture
        .command()
        .args([
            "issue",
            "link",
            "--note",
            "00000000-0000-0000-0000-000000000001",
            "--url",
            "https://github.com/fixture-owner/fixture-repo/issues/17",
            "--output",
            "a.md",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!fixture.repository.join("a.md").exists());
    assert!(!fixture.tools.join("calls").exists());
}

// 导出实时读取表单，新增必填及字段渲染与既有预览共享同一合同。
#[test]
fn export_uses_the_current_form_for_validation_and_rendering() {
    let fixture = Fixture::new("ok");
    let additional = "  - type: input\n    id: context\n    attributes:\n      label: 补充上下文\n    validations:\n      required: true\n";
    fs::write(fixture.form(), format!("{FORM}{additional}")).unwrap();
    let path = fixture.tools.join("current-form.md");
    let output = fixture.run_mode("export", "none", &["--output", path.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("context"));
    assert!(!path.exists());
    let mut input = valid_input();
    input["context"] = json!("新表单内容");
    fixture.write_input(&input);
    let output = fixture.run_mode("export", "none", &["--output", path.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        fs::read_to_string(path)
            .unwrap()
            .contains("### 补充上下文\n\n> 新表单内容")
    );
    assert!(!fixture.tools.join("calls").exists());
}
