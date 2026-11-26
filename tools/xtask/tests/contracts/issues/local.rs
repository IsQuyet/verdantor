use std::{fs, path::PathBuf};

use serde_json::json;

use super::support::{Fixture, output_json, stderr};

const EXISTING: &str = "https://github.com/fixture-owner/fixture-repo/issues/9";

// 导出离线草稿会自动在 Git common-dir 初始化发布事务，不访问网络且默认发现者记为未知。
#[test]
fn exported_drafts_initialize_internal_journal_in_git_common_directory() {
    let fixture = Fixture::new("ok");
    let output = fixture.run_mode("export", "none", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let exported = output_json(&output);
    let draft: serde_json::Value =
        serde_json::from_slice(&fs::read(exported["json"].as_str().unwrap()).unwrap()).unwrap();
    assert_eq!(draft["local"]["discoverer"], "未知");
    assert_eq!(draft["local"]["recovery"], "未知");

    let common =
        PathBuf::from(fixture.git(&["rev-parse", "--path-format=absolute", "--git-common-dir"]));
    let journal_path = common
        .join("xtask/issues/v2")
        .join(format!("{}.json", exported["id"].as_str().unwrap()));
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(&journal_path).unwrap()).unwrap();
    assert_eq!(record["state"]["status"], "pending");
    assert!(!fixture.tools.join("calls").exists());
    assert!(!fixture.repository.join("xtask").exists());
}

// 标准 worktree 共享同一个 common-dir 发布事务记录，可从主工作区执行 link 关联。
#[test]
fn worktrees_share_internal_publication_journals() {
    let fixture = Fixture::new("ok");
    let worktree = fixture
        .repository
        .parent()
        .unwrap()
        .join("another worktree 中文");
    fixture.git(&[
        "worktree",
        "add",
        "--detach",
        worktree.to_str().unwrap(),
        "HEAD",
    ]);
    let output = fixture
        .command()
        .current_dir(&worktree)
        .args(["issue", "export", "--input"])
        .arg(&fixture.input)
        .args(["--version-mode", "none"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let result = output_json(&output);
    let id = result["id"].as_str().unwrap();
    let draft_json = PathBuf::from(result["json"].as_str().unwrap());

    let output = fixture
        .command()
        .args(["issue", "link", "--input"])
        .arg(&draft_json)
        .args(["--url", EXISTING])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));

    let expected = fixture
        .repository
        .join(".git/xtask/issues/v2")
        .join(format!("{id}.json"));
    let record: serde_json::Value = serde_json::from_slice(&fs::read(&expected).unwrap()).unwrap();
    assert_eq!(record["state"]["status"], "linked");
}

// 非法格式版本、损坏状态、未知字段与身份不一致的发布事务都在联网前拒绝。
#[test]
fn invalid_record_identity_and_format_are_rejected() {
    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    let original = draft.journal_record();
    let mut wrong_version = original.clone();
    wrong_version["format_version"] = json!(original["format_version"].as_u64().unwrap() + 1);
    let mut wrong_id = original.clone();
    wrong_id["id"] = json!("00000000-0000-0000-0000-000000000000");
    let mut wrong_state = original.clone();
    wrong_state["state"]["status"] = json!("remote_open");
    let mut unknown = original.clone();
    unknown["unexpected"] = json!(true);
    for record in [wrong_version, wrong_id, wrong_state, unknown] {
        fs::write(&draft.journal, serde_json::to_vec(&record).unwrap()).unwrap();
        let output = fixture.link(&draft, EXISTING);
        assert!(!output.status.success(), "accepted {record}");
    }
    fs::write(&draft.journal, "truncated JSON").unwrap();
    assert!(!fixture.link(&draft, EXISTING).status.success());
    let output = fixture
        .command()
        .args(["issue", "link", "--input"])
        .arg(&fixture.input)
        .args(["--url", EXISTING])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!fixture.tools.join("calls").exists());
}

// 孤立临时文件不作为有效记录，成功关联只保留远端身份，本地草稿中的发现者保持完整。
#[test]
fn linked_records_keep_remote_identity_while_draft_retains_local_discoverer() {
    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    fs::write(
        draft.journal.parent().unwrap().join(".orphan.tmp"),
        "unfinished write",
    )
    .unwrap();
    let output = fixture.link(&draft, EXISTING);
    assert!(output.status.success(), "{}", stderr(&output));
    let record = draft.journal_record();
    assert_eq!(record["state"]["status"], "linked");
    assert_eq!(record["state"]["issue"]["number"], 9);
    assert!(record["state"].get("submission").is_none());
    assert_eq!(draft.draft_json()["local"]["discoverer"], "private-finder");
    assert!(fixture.link(&draft, EXISTING).status.success());
    assert!(
        !fixture
            .link(
                &draft,
                "https://github.com/fixture-owner/fixture-repo/issues/17"
            )
            .status
            .success()
    );
}

// 存储目录被阻塞时保留输入文件，不产生有效记录或网络请求。
#[test]
fn failed_journal_storage_preserves_the_input() {
    let fixture = Fixture::new("ok");
    fs::write(
        fixture.repository.join(".git/xtask"),
        "directory obstruction",
    )
    .unwrap();
    let original = fs::read(&fixture.input).unwrap();
    let output = fixture.run_mode("export", "none", &[]);
    assert!(!output.status.success());
    assert_eq!(fs::read(&fixture.input).unwrap(), original);
    assert!(!fixture.tools.join("calls").exists());
}

#[cfg(unix)]
// Unix 发布事务与锁限制为所有者读写，存储目录限制为所有者访问。
#[test]
fn unix_records_and_locks_have_private_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    assert_eq!(
        fs::metadata(&draft.journal).unwrap().permissions().mode() & 0o077,
        0
    );
    assert_eq!(
        fs::metadata(draft.journal.with_extension("lock"))
            .unwrap()
            .permissions()
            .mode()
            & 0o077,
        0
    );
    assert_eq!(
        fs::metadata(draft.journal.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o077,
        0
    );
}
