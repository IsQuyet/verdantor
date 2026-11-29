use std::fs;
use std::path::Path;
use std::process::Output;

use serde_json::{Value, json};

use super::support::{Fixture, output_json, stderr};

const URL: &str = "https://github.com/fixture-owner/fixture-repo/issues/17";
const DESCRIPTION: &str = "## 描述\n\n观察到问题。\n\n```text\n## 私有假标题是日志的一部分\n```\n\n## 发现方式\n\n代码检查\n\n## 验证程度\n\n已稳定复现或确认\n";
const CREATED: &str = "2026-11-29T00:00:01Z";

// 两个标准工作树共用同一数据目录，重复初始化或解除一处链接均保留共享数据。
#[test]
fn initialization_shares_existing_data_between_worktrees() {
    let fixture = Fixture::new("ok");
    fixture.install_backlog();
    fixture.git(&["add", ".gitignore", "backlog.config.yml"]);
    fixture.git(&["commit", "-m", "backlog configuration"]);
    let second = fixture.tools.join("other worktree");
    fixture.git(&["worktree", "add", "--detach", second.to_str().unwrap()]);
    let first = output_json(&run(&fixture, &["init"]));
    let mut command = fixture.command();
    let next = output_json(&command.current_dir(&second).arg("init").output().unwrap());
    assert_eq!(first["shared"], next["shared"]);
    fs::write(
        Path::new(first["checkout"].as_str().unwrap()).join("shared.txt"),
        "fixture",
    )
    .unwrap();
    assert_eq!(
        fs::read_to_string(second.join(".backlog/shared.txt")).unwrap(),
        "fixture"
    );
    assert_eq!(first, output_json(&run(&fixture, &["init"])));
    let detached = output_json(
        &fixture
            .command()
            .current_dir(&second)
            .arg("detach")
            .output()
            .unwrap(),
    );
    assert_eq!(detached["status"], "detached");
    assert!(fs::symlink_metadata(second.join(".backlog")).is_err());
    assert_eq!(
        fs::read_to_string(fixture.repository.join(".backlog/shared.txt")).unwrap(),
        "fixture"
    );
    assert!(fixture.git(&["status", "--porcelain"]).is_empty());
}

// 配置错误、跟踪文件和已有独立目录都在建立共享路径之前明确拒绝。
#[test]
fn initialization_refuses_unignored_or_occupied_paths() {
    let fixture = Fixture::new("ok");
    fixture.install_backlog();
    let ignore = fixture.repository.join(".gitignore");
    fs::write(&ignore, "").unwrap();
    let result = run(&fixture, &["init"]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("必须已被 Git 忽略"));
    let occupied = fixture.repository.join(".backlog");
    fs::create_dir_all(&occupied).unwrap();
    fs::write(occupied.join("private.md"), "keep me").unwrap();
    fixture.git(&["add", ".backlog/private.md"]);
    fs::write(&ignore, "/.backlog\n").unwrap();
    let tracked = run(&fixture, &["init"]);
    assert!(!tracked.status.success());
    assert!(stderr(&tracked).contains("无跟踪文件"));
    fixture.git(&["rm", "--cached", "--", ".backlog/private.md"]);
    let result = run(&fixture, &["init"]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("已保留"));
    assert_eq!(
        fs::read_to_string(occupied.join("private.md")).unwrap(),
        "keep me"
    );
    assert!(!fixture.repository.join(".git/xtask").exists());
}

// 预览复用运行时表单，保留章节里的代码，拒绝非法枚举和来历不明的章节。
#[test]
fn preview_validates_the_actual_form_without_consuming_private_fields() {
    let fixture = prepared("ok");
    let hash = fixture.git(&["rev-parse", "HEAD"]);
    let description = format!("{DESCRIPTION}\n## 相关版本\n\ncommit: {hash}\n");
    task(&fixture, "Terrain", &description, CREATED, false);
    let preview = output_json(&run(&fixture, &["prepare", "task-1"]));
    assert_eq!(preview["version_mode"], "commit");
    let body = preview["body"].as_str().unwrap();
    assert!(body.contains(&hash));
    assert!(body.contains("> ## 私有假标题是日志的一部分"));
    assert!(!body.contains("DONOTEXPORT"));
    let invalid = description.replace("代码检查", "任意观测");
    task(&fixture, "Terrain", &invalid, CREATED, false);
    assert!(stderr(&run(&fixture, &["prepare", "TASK-1"])).contains("字段 source 不在表单选项中"));
    let unknown = format!("{description}\n## 本地线索\n\nPRIVATE\n");
    task(&fixture, "Terrain", &unknown, CREATED, false);
    assert!(stderr(&run(&fixture, &["prepare", "TASK-1"])).contains("表单没有章节 本地线索"));
    let duplicate = format!("{description}\n## 描述\n\n重复\n");
    task(&fixture, "Terrain", &duplicate, CREATED, false);
    assert!(stderr(&run(&fixture, &["prepare", "TASK-1"])).contains("公开章节重复：描述"));
    assert!(!fixture.tools.join("calls").exists());
}

// 发布事务按任务 ID 共享，改名和归档保留关联，重用同一 ID 的新任务不会接管旧事务。
#[test]
fn publication_follows_the_task_across_rename_archive_and_worktrees() {
    let fixture = prepared("ok");
    fixture.git(&["add", ".gitignore", "backlog.config.yml"]);
    fixture.git(&["commit", "-m", "backlog configuration"]);
    let other = fixture.tools.join("other worktree");
    fixture.git(&["worktree", "add", "--detach", other.to_str().unwrap()]);
    let in_other = |args: &[&str]| {
        fixture
            .command()
            .current_dir(&other)
            .args(args)
            .output()
            .unwrap()
    };
    assert!(in_other(&["init"]).status.success());
    task(&fixture, "Terrain", DESCRIPTION, CREATED, false);
    let published = output_json(&run(&fixture, &["create", "TASK-1"]));
    assert_eq!(published["status"], "created_and_verified");
    assert_eq!(published["issue"]["url"], URL);
    assert!(
        !fs::read_to_string(fixture.tools.join("body"))
            .unwrap()
            .contains("DONOTEXPORT")
    );
    task(&fixture, "Renamed", DESCRIPTION, CREATED, true);
    let status = output_json(&in_other(&["status", "TASK-1"]));
    assert_eq!(status["issue"]["url"], URL);
    assert_eq!(status["archived"], true);
    assert!(stderr(&in_other(&["create", "TASK-1"])).contains("已归档"));
    task(&fixture, "Renamed", DESCRIPTION, CREATED, false);
    assert!(stderr(&in_other(&["create", "TASK-1", "--new"])).contains("已关联"));
    task(
        &fixture,
        "Recycled",
        DESCRIPTION,
        "2026-11-29T00:00:02Z",
        false,
    );
    assert!(stderr(&in_other(&["create", "TASK-1"])).contains("与原发布身份不一致"));
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
    assert!(!fixture.repository.join("issues").exists());
}

// 回读失败保留已知远端身份，重复创建被拒绝，可以用 link 恢复。
#[test]
fn backlog_publication_recovers_without_resending() {
    let fixture = prepared("readback-failed");
    task(&fixture, "Terrain", DESCRIPTION, CREATED, false);
    assert!(!run(&fixture, &["create", "TASK-1"]).status.success());
    let state = output_json(&run(&fixture, &["status", "TASK-1"]));
    assert_eq!(state["status"], "publishing");
    assert_eq!(state["issue"]["url"], URL);
    assert!(
        !run(&fixture, &["create", "TASK-1", "--confirmed-not-created"])
            .status
            .success()
    );
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    assert_eq!(
        output_json(&run(&fixture, &["link", "TASK-1", "--url", URL]))["issue"]["url"],
        URL
    );
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
}

// 来源提交在本地成立但远端不可取得时，工具保持 Pending，且不发送创建请求。
#[test]
fn unavailable_commit_stops_publication_before_send() {
    let fixture = prepared("commit-unavailable");
    let hash = fixture.git(&["rev-parse", "HEAD"]);
    let body = format!("{DESCRIPTION}\n## 相关版本\n\ncommit: {hash}");
    task(&fixture, "Terrain", &body, CREATED, false);
    assert_eq!(
        output_json(&run(&fixture, &["prepare", "TASK-1"]))["version_mode"],
        "commit"
    );
    assert!(!run(&fixture, &["create", "TASK-1"]).status.success());
    assert_eq!(
        output_json(&run(&fixture, &["status", "TASK-1"]))["status"],
        "pending"
    );
    assert!(!fixture.tools.join("created").exists());
}

// 结果不确定时保留 Publishing；默认重试被阻止，只有明确确认后才重新发送。
#[test]
fn unknown_publication_requires_explicit_recovery() {
    let fixture = prepared("uncertain");
    task(&fixture, "Terrain", DESCRIPTION, CREATED, false);
    assert!(!run(&fixture, &["create", "TASK-1"]).status.success());
    let state = output_json(&run(&fixture, &["status", "TASK-1"]));
    assert_eq!(state["status"], "publishing");
    assert!(state["issue"].is_null());
    assert!(
        !run(&fixture, &["create", "TASK-1", "--new"])
            .status
            .success()
    );
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    let recovered = run(&fixture, &["create", "TASK-1", "--confirmed-not-created"]);
    assert_eq!(output_json(&recovered)["status"], "created_and_verified");
}

// 更新 Publishing 文件失败时，工具不发送请求，原 Pending 记录仍可核对。
#[test]
fn publishing_state_is_durable_before_send() {
    let fixture = prepared("publishing-write-failed");
    task(&fixture, "Terrain", DESCRIPTION, CREATED, false);
    let path = fixture
        .repository
        .join(".git/xtask/issues/v2/backlog/TASK-1.json");
    fs::write(fixture.tools.join("record-target"), path.to_str().unwrap()).unwrap();
    let result = run(&fixture, &["create", "TASK-1"]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("原子保存发布事务"));
    assert!(!fixture.tools.join("created").exists());
    let retained = fs::read(fixture.tools.join("retained-record.json")).unwrap();
    let record: Value = serde_json::from_slice(&retained).unwrap();
    assert_eq!(record["state"]["status"], "pending");
}

fn run(fixture: &Fixture, args: &[&str]) -> Output {
    fixture
        .command()
        .env("BACKLOG_CWD", fixture.tools.join("unrelated"))
        .args(args)
        .output()
        .unwrap()
}

fn prepared(mode: &str) -> Fixture {
    let fixture = Fixture::new(mode);
    fixture.install_backlog();
    let setup = run(&fixture, &["init"]);
    assert!(setup.status.success(), "{}", stderr(&setup));
    fixture
}

fn task(fixture: &Fixture, title: &str, description: &str, created: &str, archived: bool) {
    let response = json!({"schemaVersion":1,"kind":"task-view","task":{
        "id":"TASK-1", "title":title, "description":description, "type":"bug",
        "archived":archived, "createdAt":created,
        "comments":[{"body":"DONOTEXPORT"}], "implementationNotes":"DONOTEXPORT"
    }});
    write_view(fixture, &response);
}

fn write_view(fixture: &Fixture, response: &Value) {
    fs::write(
        fixture.tools.join("task-view.json"),
        serde_json::to_vec(response).unwrap(),
    )
    .unwrap();
}
