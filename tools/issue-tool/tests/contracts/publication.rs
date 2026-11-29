use std::fs;
use std::path::{Path, PathBuf};
use std::process::Output;

use serde_json::{Value, json};

use super::support::{CREATED, DESCRIPTION, Fixture, document, output_json, stderr};

const URL: &str = "https://github.com/fixture-owner/fixture-repo/issues/17";
const EXISTING: &str = "https://github.com/fixture-owner/fixture-repo/issues/9";
const RECORD: &str = ".git/xtask/issues/v2/backlog/TASK-1.json";

// Backlog 的小写优先级进入原生字段，并由工具按 GitHub 的实际选项回读核验。
#[test]
fn native_priority_is_previewed_created_and_verified() {
    let fixture = Fixture::new("known-with-errors");
    let path = write_with_priority(&fixture, "high");
    let before = fs::read(&path).unwrap();
    let preview = output_json(&run(&fixture, "prepare", &path, &[]));
    assert_eq!(preview["priority"], "high");
    assert!(!preview["body"].as_str().unwrap().contains("Priority"));
    assert!(fixture.calls().is_empty());
    let published = output_json(&run(&fixture, "create", &path, &[]));
    assert_eq!(published["status"], "created_and_verified");
    assert_eq!(published["issue"]["priority"], "High");
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(sends(&fixture), 1);
}

// 无匹配选项或无可读原生字段时，工具在创建前报错，保留 Pending。
#[test]
fn unsupported_priority_stops_before_create() {
    for (mode, value, diagnostic) in [
        ("ok", "not-configured", "Priority 没有这个选项"),
        (
            "priority-unavailable",
            "high",
            "没有可读的原生单选字段 Priority",
        ),
    ] {
        let fixture = Fixture::new(mode);
        let path = write_with_priority(&fixture, value);
        let result = run(&fixture, "create", &path, &[]);
        assert!(!result.status.success());
        assert!(stderr(&result).contains(diagnostic), "{}", stderr(&result));
        assert_eq!(
            output_json(&run(&fixture, "status", &path, &[]))["status"],
            "pending"
        );
        assert_eq!(sends(&fixture), 0);
    }
}

// Priority 回读不一致时保留远端身份，并拒绝再次创建同一事项。
#[test]
fn mismatched_priority_retains_the_issue_identity_without_resending() {
    let fixture = Fixture::new("priority-mismatched");
    let path = write_with_priority(&fixture, "high");
    let result = run(&fixture, "create", &path, &[]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("实际 Priority 缺失或与请求不一致"));
    let status = output_json(&run(&fixture, "status", &path, &[]));
    assert_eq!(status["status"], "publishing");
    assert_eq!(status["issue"]["url"], URL);
    let retry = run(&fixture, "create", &path, &["--confirmed-not-created"]);
    assert!(!retry.status.success());
    assert!(stderr(&retry).contains("已有远端身份"));
    assert_eq!(sends(&fixture), 1);
}

fn write_with_priority(fixture: &Fixture, priority: &str) -> PathBuf {
    let path = fixture.tools.join("priority.md");
    let text = document("Terrain", DESCRIPTION, CREATED).replacen(
        "type: bug\n",
        &format!("type: bug\npriority: '{priority}'\n"),
        1,
    );
    fs::write(&path, text).unwrap();
    path
}

// 文件查重与显式关联只依赖选中的文稿和 GitHub，候选存在时默认不创建。
#[test]
fn search_and_link_an_existing_issue_from_a_file() {
    let fixture = Fixture::new("candidates");
    let path = write_draft(&fixture, DESCRIPTION);
    let search = output_json(&run(&fixture, "search", &path, &[]));
    assert_eq!(search["candidates"][0]["url"], EXISTING);
    let decision = run(&fixture, "create", &path, &[]);
    assert!(!decision.status.success());
    assert_eq!(
        output_json(&decision)["status"],
        "candidates_require_decision"
    );
    let linked = run(&fixture, "link", &path, &["--url", EXISTING]);
    assert_eq!(output_json(&linked)["issue"]["url"], EXISTING);
    assert_eq!(sends(&fixture), 0);
}

// 发布身份随文件内容跨工作树移动，重用任务 ID 的新文件不会接管旧事务。
#[test]
fn publication_follows_the_identity_across_renames_and_worktrees() {
    let fixture = Fixture::new("ok");
    let path = write_draft(&fixture, DESCRIPTION);
    let published = output_json(&run(&fixture, "create", &path, &[]));
    assert_eq!(published["status"], "created_and_verified");
    assert_eq!(published["issue"]["url"], URL);
    let sent = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert!(sent.contains("观察到问题"));
    assert!(!sent.contains("DONOTEXPORT"));

    let other = fixture.tools.join("second worktree");
    fixture.git(&["worktree", "add", "--detach", other.to_str().unwrap()]);
    let renamed = other.join("renamed file.md");
    fs::rename(&path, &renamed).unwrap();
    fs::write(&renamed, document("Renamed", DESCRIPTION, CREATED)).unwrap();
    let in_other = |action: &str, extra: &[&str]| {
        fixture
            .command()
            .current_dir(&other)
            .args([action, "--input", "renamed file.md"])
            .args(extra)
            .output()
            .unwrap()
    };
    assert_eq!(output_json(&in_other("status", &[]))["issue"]["url"], URL);
    assert!(stderr(&in_other("create", &["--new"])).contains("已关联"));
    fs::write(
        &renamed,
        document("Recycled", DESCRIPTION, "2026-11-29T00:00:02Z"),
    )
    .unwrap();
    assert!(stderr(&in_other("create", &[])).contains("与原发布身份不一致"));
    assert_eq!(sends(&fixture), 1);
    assert!(!other.join(".backlog").exists());
}

// 旧目录和 JSON 字段中的状态仍可恢复，并对同一份 Markdown 保持防重发。
#[test]
fn previous_journal_is_recognized_without_backlog() {
    let fixture = Fixture::new("ok");
    let path = fixture.repository.join(RECORD);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    // 这里固定旧版本的磁盘合同，用来防止本次更名使已有记录失效。
    fs::write(
        &path,
        serde_json::to_vec(&json!({
            "format_version": 2, "backlog": {"task_id": "TASK-1", "created_at": CREATED},
            "state": {"status": "linked", "issue": {
                "repository": "fixture-owner/fixture-repo", "number": 17, "url": URL
            }}
        }))
        .unwrap(),
    )
    .unwrap();
    let state = fixture
        .command()
        .args(["status", "--id", "task-1"])
        .output()
        .unwrap();
    assert_eq!(output_json(&state)["issue"]["url"], URL);
    let draft = write_draft(&fixture, DESCRIPTION);
    assert!(stderr(&run(&fixture, "create", &draft, &[])).contains("已关联"));
    assert!(fixture.calls().is_empty());
}

// 回读失败后，即使文稿被移走也能按 ID 恢复关联，且只发送一次。
#[test]
fn publication_recovers_by_id_without_the_file() {
    let fixture = Fixture::new("readback-failed");
    let path = write_draft(&fixture, DESCRIPTION);
    assert!(!run(&fixture, "create", &path, &[]).status.success());
    assert!(
        !run(&fixture, "create", &path, &["--confirmed-not-created"])
            .status
            .success()
    );
    fs::remove_file(path).unwrap();
    let state = fixture
        .command()
        .args(["status", "--id", "TASK-1"])
        .output()
        .unwrap();
    let state = output_json(&state);
    assert_eq!(state["status"], "publishing");
    assert_eq!(state["issue"]["url"], URL);
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    let link = fixture
        .command()
        .args(["link", "--id", "TASK-1", "--url", URL])
        .output()
        .unwrap();
    assert_eq!(output_json(&link)["issue"]["url"], URL);
    assert_eq!(sends(&fixture), 1);
}

// 仅持有 ID 时可恢复已有事务，但不能为从未见过的事项建立新关联。
#[test]
fn id_only_cannot_link_an_unseen_manuscript() {
    let fixture = Fixture::new("ok");
    let result = fixture
        .command()
        .args(["link", "--id", "TASK-1", "--url", URL])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(stderr(&result).contains("首次关联请传入 --input"));
    assert!(!fixture.repository.join(RECORD).exists());
    assert!(fixture.calls().is_empty());
}

// 关联提交在本地存在但远端不可取得时，事务保持 Pending，且不发送创建请求。
#[test]
fn unavailable_commit_stops_publication_before_send() {
    let fixture = Fixture::new("commit-unavailable");
    let hash = fixture.git(&["rev-parse", "HEAD"]);
    let path = write_draft(
        &fixture,
        &format!("{DESCRIPTION}\n## 相关版本\n\ncommit: {hash}\n"),
    );
    assert_eq!(
        output_json(&run(&fixture, "prepare", &path, &[]))["version_mode"],
        "commit"
    );
    assert!(!run(&fixture, "create", &path, &[]).status.success());
    assert_eq!(
        output_json(&run(&fixture, "status", &path, &[]))["status"],
        "pending"
    );
    assert_eq!(sends(&fixture), 0);
}

// 结果不确定时保留 Publishing，只有明确确认后才允许再次发送。
#[test]
fn unknown_publication_requires_explicit_recovery() {
    let fixture = Fixture::new("uncertain");
    let path = write_draft(&fixture, DESCRIPTION);
    assert!(!run(&fixture, "create", &path, &[]).status.success());
    let state = output_json(&run(&fixture, "status", &path, &[]));
    assert_eq!(state["status"], "publishing");
    assert!(state["issue"].is_null());
    assert!(!run(&fixture, "create", &path, &["--new"]).status.success());
    assert_eq!(sends(&fixture), 1);
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    let recovered = run(&fixture, "create", &path, &["--confirmed-not-created"]);
    assert_eq!(output_json(&recovered)["status"], "created_and_verified");
    assert_eq!(sends(&fixture), 2);
}

// 写入 Publishing 失败时不发送请求，原 Pending 记录仍可核对。
#[test]
fn publishing_state_is_durable_before_send() {
    let fixture = Fixture::new("publishing-write-failed");
    let draft = write_draft(&fixture, DESCRIPTION);
    let path = fixture.repository.join(RECORD);
    fs::write(fixture.tools.join("record-target"), path.to_str().unwrap()).unwrap();
    let result = run(&fixture, "create", &draft, &[]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("原子保存发布事务"));
    assert_eq!(sends(&fixture), 0);
    let retained = fs::read(fixture.tools.join("retained-record.json")).unwrap();
    let record: Value = serde_json::from_slice(&retained).unwrap();
    assert_eq!(record["state"]["status"], "pending");
}

fn run(fixture: &Fixture, action: &str, file: &Path, flags: &[&str]) -> Output {
    fixture
        .command()
        .args([action, "--input"])
        .arg(file)
        .args(flags)
        .output()
        .unwrap()
}

fn write_draft(fixture: &Fixture, body: &str) -> PathBuf {
    let path = fixture.tools.join("任务 1.md");
    fs::write(&path, document("Terrain", body, CREATED)).unwrap();
    path
}

fn sends(fixture: &Fixture) -> usize {
    fixture
        .calls()
        .iter()
        .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
        .count()
}
