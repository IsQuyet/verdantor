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
            .args(["issue", "prepare", "--input"])
            .arg(&fixture.input)
            .args(extra)
            .output()
            .unwrap();
        assert!(!output.status.success());
    }
    assert!(!fixture.tools.join("calls").exists());
}

// head 按标题和完整提交身份展示版本，中文标题保留，正文与远端核验状态分别处理。
#[test]
fn head_prepare_is_local_and_records_the_exact_commit() {
    let fixture = Fixture::new("ok");
    let title = "fix(mesh): 收敛接触证明";
    fixture.git(&[
        "commit",
        "--allow-empty",
        "-m",
        title,
        "-m",
        "提交正文不应进入版本",
    ]);
    let head = fixture.git(&["rev-parse", "HEAD"]);
    let output = fixture.run_mode("prepare", "head", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let prepare = output_json(&output);
    assert_eq!(prepare["version_mode"], "head");
    assert_eq!(prepare["version_remote_verified"], false);
    let body = prepare["body"].as_str().unwrap();
    assert!(body.contains(&format!("### 相关版本\n\n> {title}（{head}）\n")));
    assert!(!body.contains("提交正文不应进入版本"));
    assert!(!fixture.tools.join("calls").exists());
}

// 标题只参与正文展示，远端提交核验仍精确使用同一个完整哈希。
#[test]
fn head_creation_keeps_commit_identity_separate_from_its_title() {
    let fixture = Fixture::new("ok");
    let title = "test(mesh): 保留接触测量";
    fixture.git(&["commit", "--allow-empty", "-m", title]);
    let head = fixture.git(&["rev-parse", "HEAD"]);
    let output = fixture.run_mode("create", "head", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let endpoint = format!("repos/fixture-owner/fixture-repo/commits/{head}");
    assert!(
        fixture
            .calls()
            .iter()
            .any(|args| args.last() == Some(&endpoint))
    );
    let body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert!(body.contains(&format!("### 相关版本\n\n> {title}（{head}）\n")));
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
    let output = fixture.run_mode("prepare", "none", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        output_json(&output)["body"]
            .as_str()
            .unwrap()
            .contains("### 相关版本\n\n> 未提供")
    );
    let output = fixture.run_mode("prepare", "head", &[]);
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
            let output = fixture.run_mode("prepare", mode, &[]);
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

// commit 模式固定指向指定完整提交，本地继续产生新 HEAD 也不影响正文渲染与远端提交核验。
#[test]
fn commit_mode_targets_a_specific_commit_independently_of_local_head() {
    let fixture = Fixture::new("ok");
    let baseline_title = "fix(net): 修复旧基线问题";
    fixture.git(&["commit", "--allow-empty", "-m", baseline_title]);
    let baseline = fixture.git(&["rev-parse", "HEAD"]);
    fixture.git(&[
        "commit",
        "--allow-empty",
        "-m",
        "feat(local): 未推送的本地开发",
    ]);
    let local_head = fixture.git(&["rev-parse", "HEAD"]);
    assert_ne!(baseline, local_head);

    let mut input = valid_input();
    input["version"] = json!(baseline);
    fixture.write_input(&input);

    let prepared = fixture.run_mode("prepare", "commit", &[]);
    assert!(prepared.status.success(), "{}", stderr(&prepared));
    let prepared = output_json(&prepared);
    assert_eq!(prepared["version_mode"], "commit");
    assert_eq!(prepared["version_remote_verified"], false);
    assert!(prepared["body"].as_str().unwrap().contains(&format!(
        "### 相关版本\n\n> {baseline_title}（{baseline}）\n"
    )));
    assert!(!fixture.tools.join("calls").exists());

    let created = fixture.run_mode("create", "commit", &[]);
    assert!(created.status.success(), "{}", stderr(&created));
    let expected_endpoint = format!("repos/fixture-owner/fixture-repo/commits/{baseline}");
    let head_endpoint = format!("repos/fixture-owner/fixture-repo/commits/{local_head}");
    let calls = fixture.calls();
    assert!(
        calls
            .iter()
            .any(|args| args.last() == Some(&expected_endpoint))
    );
    assert!(!calls.iter().any(|args| args.last() == Some(&head_endpoint)));
    let body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert!(body.contains(&format!(
        "### 相关版本\n\n> {baseline_title}（{baseline}）\n"
    )));
}

// commit 模式拒绝空值、短哈希、移动引用与不存在提交，且远端不可取得时阻止创建。
#[test]
fn commit_mode_rejects_invalid_revisions_and_unavailable_remote_commits() {
    let fixture = Fixture::new("ok");
    let head = fixture.git(&["rev-parse", "HEAD"]);
    for invalid in [
        "",
        &head[..7],
        "HEAD",
        "0000000000000000000000000000000000000000",
    ] {
        let mut input = valid_input();
        input["version"] = json!(invalid);
        fixture.write_input(&input);
        let output = fixture.run_mode("prepare", "commit", &[]);
        assert!(!output.status.success(), "unexpectedly accepted {invalid}");
    }
    assert!(!fixture.tools.join("calls").exists());

    for mode in ["commit-unavailable", "commit-mismatched"] {
        let fixture = Fixture::new(mode);
        let target = fixture.git(&["rev-parse", "HEAD"]);
        let mut input = valid_input();
        input["version"] = json!(target);
        fixture.write_input(&input);
        let output = fixture.run_mode("create", "commit", &[]);
        assert!(!output.status.success(), "{mode}");
        assert!(!fixture.tools.join("created").exists());
        assert!(fixture.calls().iter().any(|args| {
            args.last()
                .is_some_and(|endpoint| endpoint.contains("/commits/"))
        }));
    }
}
