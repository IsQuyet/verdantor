use std::{fs, path::PathBuf};

use serde_json::json;

use super::{
    super::support::{FORM, Fixture, output_json, stderr, valid_input},
    support::{managed, read_json},
};

// 默认导出保留原始字段与本地发现者元数据，commit 自动冻结完整哈希，三种模式派生正文与 prepare 一致。
#[test]
fn managed_exports_preserve_source_fields_and_version_policy() {
    let fixture = Fixture::new("ok");
    let head = fixture.git(&["rev-parse", "HEAD"]);
    for mode in ["commit", "actual", "none"] {
        let mut input = valid_input();
        input["version"] = json!(match mode {
            "commit" => "head",
            "actual" => "build-1.2.3",
            _ => "",
        });
        input["description"] = json!("中文内容\n\n```text\n保留代码与换行\n```");
        fixture.write_input(&input);
        let original = fs::read(&fixture.input).unwrap();
        let output = fixture.run_mode(
            "export",
            mode,
            &["--discoverer", "subagent-a", "--recovery", "session-1"],
        );
        assert!(output.status.success(), "{}", stderr(&output));
        let exported = output_json(&output);
        let source = PathBuf::from(exported["json"].as_str().unwrap());
        let draft = read_json(&source);
        let mut expected_input = input.clone();
        if mode == "commit" {
            expected_input["version"] = json!(head);
        }
        assert_eq!(draft["input"], expected_input);
        assert_eq!(draft["version_mode"], mode);
        assert_eq!(draft["id"], exported["id"]);
        assert_eq!(draft["file_stem"], exported["short_id"]);
        assert_eq!(draft["file_stem"].as_str().unwrap().len(), 8);
        assert_eq!(draft["local"]["discoverer"], "subagent-a");
        assert_eq!(draft["local"]["recovery"], "session-1");
        assert_eq!(fs::read(&fixture.input).unwrap(), original);
        let prepared = managed(&fixture, "prepare", &source).output().unwrap();
        assert!(prepared.status.success(), "{}", stderr(&prepared));
        let prepared = output_json(&prepared);
        assert_eq!(prepared["status"], "prepared");
        assert_eq!(prepared["version_mode"], mode);
        assert!(!prepared["body"].as_str().unwrap().contains("subagent-a"));
        assert!(!prepared["body"].as_str().unwrap().contains("session-1"));
        let markdown = fs::read_to_string(exported["markdown"].as_str().unwrap()).unwrap();
        assert!(markdown.ends_with(prepared["body"].as_str().unwrap()));
        assert!(markdown.contains("# 偶发更新停顿"));
        assert!(markdown.contains("Type：Bug"));
        assert!(markdown.contains("发现者：subagent-a"));
        assert!(markdown.contains("本地恢复线索：session-1"));
        let record = fixture
            .repository
            .join(".git/xtask/issues/v2")
            .join(format!("{}.json", exported["id"].as_str().unwrap()));
        assert_eq!(read_json(&record)["state"]["status"], "pending");
    }
    assert!(!fixture.tools.join("calls").exists());
}

// 本地包裹层与公开字段分别严格拒绝未知、重复、损坏、未冻结 commit 和不匹配身份。
#[test]
fn managed_metadata_and_nested_fields_remain_strict() {
    let fixture = Fixture::new("ok");
    let exported = output_json(&fixture.run_mode("export", "commit", &[]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let original = fs::read(&source).unwrap();
    let original_draft = read_json(&source);
    let mut cases = Vec::new();
    for (field, value) in [
        ("format_version", json!(999)),
        ("unexpected", json!("value")),
        ("id", json!("00000000-0000-0000-0000-000000000000")),
        ("file_stem", json!("../escape")),
        ("version_mode", json!("unknown")),
        ("created_at", json!("not-a-timestamp")),
        ("updated_at", json!("1970-01-01T00:00:00Z")),
        ("local", json!({"discoverer": "  ", "recovery": "未知"})),
        (
            "status",
            json!({"state": "closed", "closed_at": "2026-11-26T14:40:00Z", "resolution": "   "}),
        ),
    ] {
        let mut draft = original_draft.clone();
        draft[field] = value;
        cases.push(serde_json::to_vec(&draft).unwrap());
    }
    for (field, value) in [
        ("private", json!("secret")),
        ("description", json!(12)),
        ("platform", json!("unknown")),
        ("version", json!("head")),
    ] {
        let mut draft = original_draft.clone();
        draft["input"][field] = value;
        cases.push(serde_json::to_vec(&draft).unwrap());
    }
    let text = String::from_utf8(original.clone()).unwrap();
    cases.push(
        text.replacen(
            "\"format_version\": 3",
            "\"format_version\": 3, \"format_version\": 3",
            1,
        )
        .into_bytes(),
    );
    let nested = original_draft["input"].as_object().unwrap();
    let key = nested.keys().next().unwrap();
    let duplicate = format!("\"input\": {{\"{key}\": \"duplicate\",");
    cases.push(text.replacen("\"input\": {", &duplicate, 1).into_bytes());
    cases.push(b"{broken".to_vec());
    for bytes in cases {
        fs::write(&source, &bytes).unwrap();
        let output = managed(&fixture, "prepare", &source).output().unwrap();
        assert!(
            !output.status.success(),
            "accepted {}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(fs::read(&source).unwrap(), bytes);
    }
    fs::write(&source, original).unwrap();
    assert!(!fixture.tools.join("calls").exists());
}

// 元数据提供默认策略，显式参数冲突时在联网或保存之前失败。
#[test]
fn managed_explicit_parameters_must_match_metadata() {
    let fixture = Fixture::new("ok");
    let exported = output_json(&fixture.run_mode("export", "none", &[]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let before = fs::read(&source).unwrap();
    let output = managed(&fixture, "prepare", &source)
        .args(["--version-mode", "commit"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("冲突"));
    let output = managed(&fixture, "prepare", &source)
        .args(["--version-mode", "none"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(fs::read(&source).unwrap(), before);
    assert!(!fixture.tools.join("calls").exists());
}

// 草稿仍按当前表单校验新增字段，不因保存过一次而绕过约束。
#[test]
fn managed_fields_follow_the_current_form() {
    let fixture = Fixture::new("ok");
    let exported = output_json(&fixture.run_mode("export", "none", &[]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let addition = "  - type: input\n    id: extra\n    attributes:\n      label: 补充\n    validations:\n      required: true\n";
    fs::write(fixture.form(), format!("{FORM}{addition}")).unwrap();
    let output = managed(&fixture, "prepare", &source).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("extra"));
    let mut draft = read_json(&source);
    draft["input"]["extra"] = json!("新字段");
    fs::write(&source, serde_json::to_vec(&draft).unwrap()).unwrap();
    let output = managed(&fixture, "prepare", &source).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        output_json(&output)["body"]
            .as_str()
            .unwrap()
            .contains("### 补充\n\n> 新字段")
    );
}

// 表单新增与管理元数据同名的字符串字段时，公开输入仍由其形态正确识别。
#[test]
fn public_field_names_do_not_get_reserved_by_the_draft_envelope() {
    let fixture = Fixture::new("ok");
    let addition = "  - type: input\n    id: format_version\n    attributes:\n      label: 内容格式\n    validations:\n      required: true\n";
    fs::write(fixture.form(), format!("{FORM}{addition}")).unwrap();
    let mut input = valid_input();
    input["format_version"] = json!("公开内容的版本描述");
    fixture.write_input(&input);
    let output = fixture.run("prepare", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        output_json(&output)["body"]
            .as_str()
            .unwrap()
            .contains("### 内容格式\n\n> 公开内容的版本描述")
    );
    let output = fixture.run("export", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let source = PathBuf::from(output_json(&output)["json"].as_str().unwrap());
    assert_eq!(read_json(&source)["input"], input);
    let output = managed(&fixture, "prepare", &source).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
}

// prepare 独立输出结构化结果，旧命令和 index 上的无关参数均明确拒绝。
#[test]
fn renamed_prepare_and_index_arguments_are_unambiguous() {
    let fixture = Fixture::new("ok");
    let output = fixture.run("preview", &[]);
    assert!(!output.status.success());
    let output = fixture.run("prepare", &[]);
    assert_eq!(output_json(&output)["status"], "prepared");
    assert!(!fixture.repository.join("issues").exists());
    for args in [
        vec!["--input", "a.json"],
        vec!["--version-mode", "none"],
        vec!["--new"],
    ] {
        let output = fixture
            .command()
            .args(["issue", "index"])
            .args(args)
            .output()
            .unwrap();
        assert!(!output.status.success());
    }
    assert!(!fixture.tools.join("calls").exists());
}
