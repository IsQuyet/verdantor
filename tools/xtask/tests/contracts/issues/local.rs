use std::{fs, path::PathBuf};

use serde_json::json;

use super::support::{Fixture, output_json, stderr};

const EXISTING: &str = "https://github.com/fixture-owner/fixture-repo/issues/9";

// 不完整暂记离线保存到 common-dir，缺少表单、origin 和 HEAD 仍保留明确未知。
#[test]
fn incomplete_notes_need_only_the_git_common_directory() {
    let fixture = Fixture::new("ok");
    fixture.git(&["remote", "remove", "origin"]);
    fixture.git(&["symbolic-ref", "HEAD", "refs/heads/unborn"]);
    fs::remove_file(fixture.form()).unwrap();
    let note = fixture.note_with(&json!({}));
    let record = note.record();
    assert_eq!(record["state"]["status"], "pending");
    assert_eq!(record["state"]["note"]["private"]["discoverer"], "未知");
    assert_eq!(record["state"]["note"]["private"]["recovery"], "未知");
    let common =
        PathBuf::from(fixture.git(&["rev-parse", "--path-format=absolute", "--git-common-dir"]));
    let expected = common
        .join("xtask/issues")
        .join(format!("v{}", record["format_version"]))
        .join(format!("{}.json", note.id));
    assert_eq!(note.path, expected);
    assert!(!fixture.tools.join("calls").exists());
    assert!(!fixture.repository.join("xtask").exists());
}

// 标准 worktree 使用同一个 common-dir 暂记，并可从主工作区读取关联。
#[test]
fn worktrees_share_private_notes() {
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
    let input = fixture.tools.join("worktree-note.json");
    fs::write(&input, r#"{"note":"worktree observation"}"#).unwrap();
    let output = fixture
        .command()
        .current_dir(&worktree)
        .args(["issue", "note", "--input"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let result = output_json(&output);
    let id = result["note"].as_str().unwrap();
    let path = PathBuf::from(result["path"].as_str().unwrap());
    let output = fixture
        .command()
        .args(["issue", "link", "--note", id, "--url", EXISTING])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let record: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let expected = fixture
        .repository
        .join(".git/xtask/issues")
        .join(format!("v{}", record["format_version"]))
        .join(format!("{id}.json"));
    // Git 与临时目录夹具可能使用不同的大小写拼写，比较磁盘上的完整路径。
    assert_eq!(
        path.canonicalize().unwrap(),
        expected.canonicalize().unwrap()
    );
    assert_eq!(record["state"]["status"], "linked");
}

// 非法 UUID、未知记录版本、损坏状态和身份不一致都在联网前拒绝。
#[test]
fn invalid_record_identity_and_format_are_rejected() {
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    let original = note.record();
    let mut wrong_version = original.clone();
    wrong_version["format_version"] = json!(original["format_version"].as_u64().unwrap() + 1);
    let mut wrong_id = original.clone();
    wrong_id["id"] = json!("00000000-0000-0000-0000-000000000000");
    let mut wrong_state = original.clone();
    wrong_state["state"]["status"] = json!("remote_open");
    let mut unknown = original.clone();
    unknown["unexpected"] = json!(true);
    for record in [wrong_version, wrong_id, wrong_state, unknown] {
        fs::write(&note.path, serde_json::to_vec(&record).unwrap()).unwrap();
        let output = fixture.link(&note, EXISTING);
        assert!(!output.status.success(), "accepted {record}");
    }
    fs::write(&note.path, "truncated JSON").unwrap();
    assert!(!fixture.link(&note, EXISTING).status.success());
    let output = fixture
        .command()
        .args([
            "issue",
            "link",
            "--note",
            "../../outside",
            "--url",
            EXISTING,
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!fixture.tools.join("calls").exists());
}

// 孤立临时文件不作为有效记录，成功关联会移除暂记正文和冻结载荷。
#[test]
fn linked_records_keep_only_remote_identity_and_private_recovery() {
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    fs::write(
        note.path.parent().unwrap().join(".orphan.tmp"),
        "unfinished write",
    )
    .unwrap();
    let output = fixture.link(&note, EXISTING);
    assert!(output.status.success(), "{}", stderr(&output));
    let record = note.record();
    assert_eq!(record["state"]["status"], "linked");
    assert_eq!(record["state"]["issue"]["number"], 9);
    assert_eq!(record["state"]["private"]["discoverer"], "private-finder");
    assert!(record["state"].get("note").is_none());
    assert!(record["state"].get("submission").is_none());
    assert!(fixture.link(&note, EXISTING).status.success());
    assert!(
        !fixture
            .link(
                &note,
                "https://github.com/fixture-owner/fixture-repo/issues/17"
            )
            .status
            .success()
    );
}

// 本地输入继续保留，路径或写入失败不会产生有效暂记或网络请求。
#[test]
fn failed_note_storage_preserves_the_input() {
    let fixture = Fixture::new("ok");
    fs::write(
        fixture.repository.join(".git/xtask"),
        "directory obstruction",
    )
    .unwrap();
    let input = fixture.tools.join("local.json");
    fs::write(&input, "{}").unwrap();
    let output = fixture
        .command()
        .args(["issue", "note", "--input"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(fs::read_to_string(input).unwrap(), "{}");
    assert!(!fixture.tools.join("calls").exists());
}

#[cfg(unix)]
// Unix 暂记与锁限制为所有者读写，存储目录限制为所有者访问。
#[test]
fn unix_records_and_locks_have_private_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    assert_eq!(
        fs::metadata(&note.path).unwrap().permissions().mode() & 0o077,
        0
    );
    assert_eq!(
        fs::metadata(note.path.with_extension("lock"))
            .unwrap()
            .permissions()
            .mode()
            & 0o077,
        0
    );
    assert_eq!(
        fs::metadata(note.path.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o077,
        0
    );
}
