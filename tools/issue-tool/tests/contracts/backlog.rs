use std::fs;
use std::path::Path;
use std::process::Output;

use super::support::{Fixture, output_json, stderr};

// 两个标准工作树共用同一数据目录，重复初始化或解除一处链接均保留共享数据。
#[test]
fn initialization_shares_existing_data_between_worktrees() {
    let fixture = Fixture::new("ok");
    fixture.configure_backlog();
    fixture.git(&["add", ".gitignore", "backlog.config.yml"]);
    fixture.git(&["commit", "-m", "backlog configuration"]);
    let second = fixture.tools.join("other worktree");
    fixture.git(&["worktree", "add", "--detach", second.to_str().unwrap()]);
    let first = output_json(&run(&fixture, "init"));
    let in_second = |action: &str| {
        fixture
            .command()
            .current_dir(&second)
            .args(["backlog", action])
            .output()
            .unwrap()
    };
    let next = output_json(&in_second("init"));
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
    assert_eq!(first, output_json(&run(&fixture, "init")));
    assert_eq!(output_json(&in_second("detach"))["status"], "detached");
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
    fixture.configure_backlog();
    let ignore = fixture.repository.join(".gitignore");
    fs::write(&ignore, "").unwrap();
    let result = run(&fixture, "init");
    assert!(!result.status.success());
    assert!(stderr(&result).contains("必须已被 Git 忽略"));
    let occupied = fixture.repository.join(".backlog");
    fs::create_dir_all(&occupied).unwrap();
    fs::write(occupied.join("private.md"), "keep me").unwrap();
    fixture.git(&["add", ".backlog/private.md"]);
    fs::write(&ignore, "/.backlog\n").unwrap();
    let tracked = run(&fixture, "init");
    assert!(!tracked.status.success());
    assert!(stderr(&tracked).contains("无跟踪文件"));
    fixture.git(&["rm", "--cached", "--", ".backlog/private.md"]);
    let result = run(&fixture, "init");
    assert!(!result.status.success());
    assert!(stderr(&result).contains("已保留"));
    assert_eq!(
        fs::read_to_string(occupied.join("private.md")).unwrap(),
        "keep me"
    );
    assert!(!fixture.repository.join(".git/xtask").exists());
}

fn run(fixture: &Fixture, action: &str) -> Output {
    fixture
        .command()
        .args(["backlog", action])
        .output()
        .unwrap()
}
