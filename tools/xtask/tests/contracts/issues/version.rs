use std::fs;

use serde_json::json;

use super::support::{Fixture, output_json, stderr, valid_input};

// 版本模式必须明确选择，拒绝遗漏、重复、不支持模式和历史提交选择器。
#[test]
fn version_mode_is_explicit_and_has_no_history_selector() {
    let fixture = Fixture::new("ok");
    for extra in [
        vec![],
        vec!["--version-mode", "history"],
        vec!["--version-mode", "none", "--version-mode", "head"],
        vec!["--version-mode", "head", "--commit", "old"],
    ] {
        let output = fixture
            .command()
            .args(["issue", "preview", "--input"])
            .arg(&fixture.input)
            .args(extra)
            .output()
            .unwrap();
        assert!(!output.status.success());
    }
    assert!(!fixture.tools.join("calls").exists());
}

// head 填入当前完整提交，预览清楚声明尚未核验远端可取得性。
#[test]
fn head_preview_is_local_and_records_the_exact_commit() {
    let fixture = Fixture::new("ok");
    let head = fixture.git(&["rev-parse", "HEAD"]);
    let output = fixture.run_mode("preview", "head", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let preview = output_json(&output);
    assert_eq!(preview["version_mode"], "head");
    assert_eq!(preview["version_remote_verified"], false);
    assert!(
        preview["body"]
            .as_str()
            .unwrap()
            .contains(&format!("### 相关版本\n\n> {head}"))
    );
    assert!(!fixture.tools.join("calls").exists());
}

// actual 原样保留实际运行版本，none 与 actual 在未产生 HEAD 的仓库也可使用。
#[test]
fn actual_and_none_do_not_require_head() {
    let fixture = Fixture::new("ok");
    fixture.git(&["symbolic-ref", "HEAD", "refs/heads/unborn"]);
    let mut input = valid_input();
    input["version"] = json!("build-2026.11 用户实测版");
    input["platform"] = json!("Windows");
    fixture.write_input(&input);
    let output = fixture.run_mode("create", "actual", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        fs::read_to_string(fixture.tools.join("body"))
            .unwrap()
            .contains("> build-2026.11 用户实测版")
    );
    input.as_object_mut().unwrap().remove("version");
    fixture.write_input(&input);
    let output = fixture.run_mode("preview", "none", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        output_json(&output)["body"]
            .as_str()
            .unwrap()
            .contains("### 相关版本\n\n> 未提供")
    );
    let output = fixture.run_mode("preview", "head", &[]);
    assert!(!output.status.success());
    assert!(!fixture.calls().iter().any(|args| {
        args.last()
            .is_some_and(|endpoint| endpoint.contains("/commits/"))
    }));
}

// 模式与输入版本的关系按统一合同校验，与 Type 和发现方式无关。
#[test]
fn version_value_rules_are_independent_of_issue_kind() {
    let fixture = Fixture::new("ok");
    for kind in ["Bug", "Feature", "Task"] {
        for (mode, value, accepted) in [
            ("head", "", true),
            ("head", "manual", false),
            ("none", "", true),
            ("none", "manual", false),
            ("actual", "", false),
            ("actual", "运行构建 1.2.3", true),
        ] {
            let mut input = valid_input();
            input["type"] = json!(kind);
            input["version"] = json!(value);
            fixture.write_input(&input);
            let output = fixture.run_mode("preview", mode, &[]);
            assert_eq!(
                output.status.success(),
                accepted,
                "{kind}/{mode}/{value}: {}",
                stderr(&output)
            );
        }
    }
}

// head 创建先通过目标仓库 GET 核验提交；不可取得或身份不符均不发送。
#[test]
fn unavailable_or_mismatched_remote_commit_stops_creation() {
    for mode in ["commit-unavailable", "commit-mismatched"] {
        let fixture = Fixture::new(mode);
        let output = fixture.run_mode("create", "head", &[]);
        assert!(!output.status.success(), "{mode}");
        assert!(!fixture.tools.join("created").exists());
        assert!(fixture.calls().iter().any(|args| {
            args.last()
                .is_some_and(|endpoint| endpoint.contains("/commits/"))
        }));
    }
}

// 查询期间 HEAD 改变时停止发送，正文版本始终对应本次冻结基线。
#[test]
fn changed_head_before_send_is_rejected() {
    let fixture = Fixture::new("head-changed");
    let original = fixture.git(&["rev-parse", "HEAD"]);
    fixture.git(&["commit", "--allow-empty", "-m", "replacement"]);
    let replacement = fixture.git(&["rev-parse", "HEAD"]);
    fixture.git(&["reset", "--hard", &original]);
    fs::write(fixture.tools.join("new-head"), &replacement).unwrap();
    let output = fixture.run_mode("create", "head", &[]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("HEAD 在准备正文后发生变化"));
    assert!(!fixture.tools.join("created").exists());
    assert_eq!(fixture.git(&["rev-parse", "HEAD"]), replacement);
}
