use std::fs;

use serde_json::json;

use super::support::{Fixture, output_json, stderr, valid_input};

// commit 模式允许无关 dirty 与 detached HEAD，导出时冻结当时提交，正文只带选定版本。
#[test]
fn git_snapshot_tracks_dirty_detached_and_frozen_commit() {
    let fixture = Fixture::new("ok");
    let head = fixture.git(&["rev-parse", "HEAD"]);
    let title = fixture.git(&["show", "--no-patch", "--format=%s", &head]);
    fixture.git(&["checkout", "--detach"]);
    fs::write(
        fixture.repository.join("private-untracked.txt"),
        "fixture-sensitive-file-content",
    )
    .unwrap();
    let output = fixture.run_mode("create", "commit", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert!(body.contains(&format!("### 相关版本\n\n> {title}（{head}）\n")));
    assert!(!body.contains("Branch:"));
    assert!(!body.contains("Working tree:"));
    assert!(!body.contains("fixture-sensitive-file-content"));
    assert!(!body.contains("private-untracked.txt"));
}

// Git 现场失败和非法远端都停止操作，避免投递到默认仓库。
#[test]
fn invalid_git_or_repository_identity_stops_before_network() {
    let fixture = Fixture::new("ok");
    for remote in [
        "https://example.invalid/owner/repo",
        "https://github.com/owner/repo/extra",
        "https://token@github.com/owner/repo",
        "git@github.com:owner/repo?query",
        "https://github.com/../repo",
    ] {
        fixture.git(&["remote", "set-url", "origin", remote]);
        let output = fixture.run("prepare", &[]);
        assert!(!output.status.success(), "accepted {remote}");
    }
    fixture.git(&["remote", "remove", "origin"]);
    let output = fixture.run("prepare", &[]);
    assert!(!output.status.success());
    assert!(!fixture.tools.join("calls").exists());
}

// 标准 HTTPS 与两种 SSH 远端均映射到同一个明确的仓库身份。
#[test]
fn supported_origin_urls_resolve_to_one_repository() {
    let fixture = Fixture::new("ok");
    for remote in [
        "https://github.com/fixture-owner/fixture-repo.git",
        "git@github.com:fixture-owner/fixture-repo.git",
        "ssh://git@github.com/fixture-owner/fixture-repo.git",
    ] {
        fixture.git(&["remote", "set-url", "origin", remote]);
        let output = fixture.run("prepare", &[]);
        assert!(output.status.success(), "{}", stderr(&output));
        assert_eq!(
            output_json(&output)["repository"],
            "fixture-owner/fixture-repo"
        );
    }
}

// 查重数量与状态范围明确，候选存在时默认保留输入并要求显式选择。
#[test]
fn candidates_require_an_explicit_create_decision() {
    let fixture = Fixture::new("candidates");
    let output = fixture.run("search", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["candidates"][0]["state"], "CLOSED");
    let output = fixture.run("create", &[]);
    assert!(!output.status.success());
    assert_eq!(
        output_json(&output)["status"],
        "candidates_require_decision"
    );
    assert!(!fixture.tools.join("created").exists());
    let output = fixture.run("create", &["--new"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["issue"]["number"], 17);
}

// 查重失败或返回结构损坏时不当成零候选，即使显式新建也停止。
#[test]
fn failed_search_never_becomes_zero_candidates() {
    for mode in ["search-failed", "search-malformed"] {
        let fixture = Fixture::new(mode);
        let original = fs::read(&fixture.input).unwrap();
        let output = fixture.run("create", &["--new"]);
        assert!(!output.status.success(), "mode {mode}");
        assert!(!fixture.tools.join("created").exists());
        assert_eq!(fs::read(&fixture.input).unwrap(), original);
    }
}

// 创建前读取目标仓库权限、Issues 开关与启用 Type 集合。
#[test]
fn remote_preconditions_are_required() {
    for mode in [
        "issues-disabled",
        "no-permission",
        "type-disabled",
        "invalid-types",
    ] {
        let fixture = Fixture::new(mode);
        let output = fixture.run("create", &[]);
        assert!(!output.status.success(), "mode {mode}");
        assert!(!fixture.tools.join("created").exists());
    }
    let fixture = Fixture::new("ok");
    let mut input = valid_input();
    input["type"] = json!("InventedType");
    fixture.write_input(&input);
    let prepare = fixture.run("prepare", &[]);
    assert!(prepare.status.success());
    assert_eq!(output_json(&prepare)["type_verified"], false);
    let output = fixture.run("create", &[]);
    assert!(!output.status.success());
    assert!(!fixture.tools.join("created").exists());
}

// 标题作为独立参数、正文通过 stdin 传递，特殊字符不触发 shell。
#[test]
fn creation_is_parameterized_and_success_requires_readback() {
    let fixture = Fixture::new("ok");
    let mut input = valid_input();
    input["title"] = json!("引号 \" & $(touch injected) ; %PATH% | > <");
    input["evidence"] = json!(
        "命令与原文\n```text\nC:\\data\\含空格目录 & \"quoted\"\n```\nhttps://example.invalid/reference"
    );
    input["location"] = json!("module state:closed repo:wrong/wrong");
    fixture.write_input(&input);
    let original = fs::read(&fixture.input).unwrap();
    let output = fixture.run("create", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let created = output_json(&output);
    assert_eq!(created["status"], "created_and_verified");
    assert_eq!(created["issue"]["repository"], "fixture-owner/fixture-repo");
    assert_eq!(created["issue"]["issue_type"], "Bug");
    assert_eq!(
        fs::read_to_string(fixture.tools.join("title")).unwrap(),
        input["title"].as_str().unwrap()
    );
    assert!(!fixture.repository.join("injected").exists());
    assert_eq!(fs::read(&fixture.input).unwrap(), original);
    let calls = fixture.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
    let search = calls
        .iter()
        .find(|args| args.get(1).is_some_and(|arg| arg == "list"))
        .unwrap();
    let query = &search[search.iter().position(|arg| arg == "--search").unwrap() + 1];
    assert!(!query.contains("repo:wrong"));
}

// Issue 回读 Type 的配置字段为可选，缺少 is_enabled 时仍按实际 Type 身份验收。
#[test]
fn readback_type_does_not_require_repository_configuration_fields() {
    let fixture = Fixture::new("type-without-enabled");
    let output = fixture.run("create", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let created = output_json(&output);
    assert_eq!(created["status"], "created_and_verified");
    assert_eq!(created["issue"]["number"], 17);
    assert_eq!(created["issue"]["issue_type"], "Bug");
}

// POST 结果未知与已返回 URL 的待核验状态明确区分，输入保留且不重试。
#[test]
fn uncertain_and_created_unverified_results_are_distinct() {
    for mode in [
        "uncertain",
        "readback-failed",
        "type-lost",
        "type-mismatched",
        "wrong-repository",
    ] {
        let fixture = Fixture::new(mode);
        let original = fs::read(&fixture.input).unwrap();
        let output = fixture.run("create", &[]);
        assert!(!output.status.success(), "mode {mode}");
        let error = stderr(&output);
        if mode == "uncertain" {
            assert!(error.contains("创建结果不确定"), "{error}");
        } else {
            assert!(error.contains("已创建、回读待核验"), "{error}");
            assert!(error.contains("/issues/17"));
        }
        assert_eq!(
            fixture
                .calls()
                .iter()
                .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
                .count(),
            1
        );
        assert_eq!(fs::read(&fixture.input).unwrap(), original);
    }
}

// 导出草稿时冻结当时 HEAD；后续继续产生新提交后发布仍精确指向冻结的发现提交。
#[test]
fn exported_commit_draft_stays_frozen_when_head_advances() {
    let fixture = Fixture::new("ok");
    let discovered = fixture.git(&["rev-parse", "HEAD"]);
    let draft = fixture.export_draft("commit", &[]);
    assert_eq!(draft.draft_json()["input"]["version"], discovered);
    fixture.git(&["commit", "--allow-empty", "-m", "later unrelated commit"]);
    let newer = fixture.git(&["rev-parse", "HEAD"]);
    assert_ne!(discovered, newer);
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert!(body.contains(&discovered));
    assert!(!body.contains(&newer));
}
