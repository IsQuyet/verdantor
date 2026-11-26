use std::fs;

use super::support::{Fixture, stderr};

const URL: &str = "https://github.com/fixture-owner/fixture-repo/issues/17";

// 成功发布只消费 draft.input；本地发现者、恢复线索与管理元数据绝不进入远端正文或调用参数。
#[test]
fn publication_ignores_local_discoverer_and_metadata() {
    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    let draft_before = fs::read(&draft.json).unwrap();
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let record = draft.journal_record();
    assert_eq!(record["state"]["status"], "linked");
    assert_eq!(record["state"]["issue"]["url"], URL);
    assert!(record["state"].get("submission").is_none());
    let body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    let calls = format!("{:?}", fixture.calls());
    for private in [
        "private-finder",
        "private-session",
        "discoverer",
        "file_stem",
        "format_version",
        &draft.id,
    ] {
        assert!(!body.contains(private), "body leaked {private}");
        assert!(!calls.contains(private), "calls leaked {private}");
    }
    assert_eq!(fs::read(&draft.json).unwrap(), draft_before);
    let retry = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!retry.status.success());
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
}

// create 要求使用受管理草稿，候选保留 Pending，可转为只读核验的 link。
#[test]
fn creation_requires_a_managed_draft_and_candidates_can_be_linked() {
    let fixture = Fixture::new("candidates");
    let missing = fixture
        .command()
        .args(["issue", "create", "--input"])
        .arg(&fixture.input)
        .args(["--version-mode", "none"])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    let draft = fixture.export_draft("none", &[]);
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    assert_eq!(draft.journal_record()["state"]["status"], "pending");
    let output = fixture.link(
        &draft,
        "https://github.com/fixture-owner/fixture-repo/issues/9",
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(draft.journal_record()["state"]["status"], "linked");
    assert!(!fixture.tools.join("created").exists());
}

// Publishing 首次落盘失败时不启动创建；之前的 Pending 数据仍由存储保留。
#[test]
fn publishing_must_be_durable_before_send() {
    let fixture = Fixture::new("publishing-write-failed");
    let draft = fixture.export_draft("none", &[]);
    let before = fs::read(&draft.journal).unwrap();
    fs::write(
        fixture.tools.join("record-target"),
        draft.journal.to_str().unwrap(),
    )
    .unwrap();
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    assert!(!fixture.tools.join("created").exists());
    assert!(
        !fixture
            .calls()
            .iter()
            .any(|args| args.get(1).is_some_and(|arg| arg == "create"))
    );
    // 假 gh 把目标换成目录以复现 rename 失败；原记录由夹具保存在旁路，工具未覆盖它。
    assert_eq!(
        fs::read(fixture.tools.join("retained-record.json")).unwrap(),
        before
    );
    assert_eq!(
        fs::read_dir(draft.journal.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry
                .path()
                .extension()
                .is_some_and(|extension| extension == "tmp"))
            .count(),
        0
    );
}

// 类型化的进程未启动结果恢复 Pending，后续显式创建可正常发送。
#[test]
fn not_started_requests_restore_pending_without_message_inference() {
    let fixture = Fixture::new("spawn-failed");
    let draft = fixture.export_draft("none", &[]);
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("尚未发送请求，已恢复 Pending"),
        "{}",
        stderr(&output)
    );
    assert_eq!(draft.journal_record()["state"]["status"], "pending");
    assert!(!fixture.tools.join("created").exists());
    let gh = fixture
        .tools
        .join(format!("gh{}", std::env::consts::EXE_SUFFIX));
    fs::remove_file(&gh).unwrap();
    fs::rename(fixture.tools.join("gh.disabled"), gh).unwrap();
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(draft.journal_record()["state"]["status"], "linked");
}

// 发送前提交核验失败且回退写入也失败时，明确区分未发送与持久恢复失败。
#[test]
fn failed_pending_restore_reports_the_unsent_request_and_retained_state() {
    let fixture = Fixture::new("rollback-write-failed");
    let draft = fixture.export_draft("commit", &[]);
    fs::write(
        fixture.tools.join("record-target"),
        draft.journal.to_str().unwrap(),
    )
    .unwrap();
    fixture.install_git_proxy();
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("尚未发送请求，恢复 Pending 写入失败"),
        "{}",
        stderr(&output)
    );
    assert!(!fixture.tools.join("created").exists());
    let retained: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.tools.join("retained-record.json")).unwrap())
            .unwrap();
    assert_eq!(retained["state"]["status"], "publishing");
    assert!(retained["state"]["known"].is_null());
    assert!(
        !fixture
            .calls()
            .iter()
            .any(|args| args.get(1).is_some_and(|arg| arg == "create"))
    );
}

// 无可靠身份的未知结果保持 Publishing，搜索和再次创建都不自动重发。
#[test]
fn uncertain_publication_requires_an_explicit_confirmed_recovery() {
    let fixture = Fixture::new("uncertain");
    let draft = fixture.export_draft("none", &[]);
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    let state = draft.journal_record();
    assert_eq!(state["state"]["status"], "publishing");
    assert!(state["state"]["known"].is_null());
    assert!(
        state["state"]["diagnostic"]
            .as_str()
            .unwrap()
            .contains("未取得唯一目标")
    );
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    assert!(fixture.run("search", &[]).status.success());
    let blocked = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!blocked.status.success());
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
    // 调用者查证确未创建后的显式恢复；夹具清除此远端对象模拟该确认前提。
    fs::remove_file(fixture.tools.join("created")).unwrap();
    let output = fixture
        .create_command(&draft, &["--confirmed-not-created"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(draft.journal_record()["state"]["status"], "linked");
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        2
    );
}

// 可靠编号 URL 在回读之前持久化，回读失败后只能核对和关联该身份。
#[test]
fn known_identity_survives_failed_readback_and_blocks_retry() {
    let fixture = Fixture::new("readback-failed");
    let draft = fixture.export_draft("none", &[]);
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    let record = draft.journal_record();
    assert_eq!(record["state"]["known"]["url"], URL);
    assert_eq!(record["state"]["known"]["number"], 17);
    assert!(
        !fixture
            .create_command(&draft, &["--confirmed-not-created"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        !fixture
            .link(
                &draft,
                "https://github.com/fixture-owner/fixture-repo/issues/9"
            )
            .status
            .success()
    );
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    let output = fixture.link(&draft, URL);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(draft.journal_record()["state"]["status"], "linked");
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
}

// 远端已成功且完整回读通过，本地关联替换失败时明确报告并保留阻止重发的身份。
#[test]
fn remote_success_with_failed_local_link_is_recoverable() {
    let fixture = Fixture::new("link-write-failed");
    let draft = fixture.export_draft("none", &[]);
    fs::write(
        fixture.tools.join("record-target"),
        draft.journal.to_str().unwrap(),
    )
    .unwrap();
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("远端成功、本地关联失败"),
        "{}",
        stderr(&output)
    );
    assert!(stderr(&output).contains(URL));
    fs::remove_dir(&draft.journal).unwrap();
    fs::rename(fixture.tools.join("retained-record.json"), &draft.journal).unwrap();
    assert_eq!(draft.journal_record()["state"]["status"], "publishing");
    assert_eq!(draft.journal_record()["state"]["known"]["url"], URL);
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    assert!(
        !fixture
            .create_command(&draft, &[])
            .output()
            .unwrap()
            .status
            .success()
    );
    let output = fixture.link(&draft, URL);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(draft.journal_record()["state"]["status"], "linked");
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
}

// 取得身份后本地保存失败仍返回编号 URL，Publishing 保持默认拦截并可通过 link 恢复。
#[test]
fn known_identity_storage_failure_preserves_the_recovery_url() {
    let fixture = Fixture::new("known-write-failed");
    let draft = fixture.export_draft("none", &[]);
    fs::write(
        fixture.tools.join("record-target"),
        draft.journal.to_str().unwrap(),
    )
    .unwrap();
    let output = fixture.create_command(&draft, &[]).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("已创建、回读待核验"));
    assert!(stderr(&output).contains(URL));
    fs::remove_dir(&draft.journal).unwrap();
    fs::rename(fixture.tools.join("retained-record.json"), &draft.journal).unwrap();
    assert_eq!(draft.journal_record()["state"]["status"], "publishing");
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    assert!(
        !fixture
            .create_command(&draft, &[])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(fixture.link(&draft, URL).status.success());
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
}

// link 只读核验当前仓库的真正 Issue，其他仓库、错误回读与 PR 均保留原事务状态。
#[test]
fn link_rejects_other_repositories_and_pull_requests() {
    for mode in ["ok", "wrong-repository", "link-pr"] {
        let fixture = Fixture::new(mode);
        let draft = fixture.export_draft("none", &[]);
        let url = if mode == "ok" {
            "https://github.com/other-owner/other-repository/issues/17"
        } else {
            URL
        };
        let output = fixture.link(&draft, url);
        assert!(!output.status.success(), "{mode}");
        assert_eq!(draft.journal_record()["state"]["status"], "pending");
        assert!(
            !fixture
                .calls()
                .iter()
                .any(|args| args.get(1).is_some_and(|arg| arg == "create"))
        );
    }
}
