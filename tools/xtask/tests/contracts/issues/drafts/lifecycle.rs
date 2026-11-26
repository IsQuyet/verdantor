use std::{fs, path::PathBuf};

use serde_json::json;

use super::{
    super::support::{Fixture, output_json, stderr, valid_input},
    support::{managed, read_json},
};

// 后续编辑权威 JSON 会刷新阅读稿，标题变化不改变 UUID、短文件名或暂记。
#[test]
fn reexport_preserves_identity_and_refreshes_readable_material() {
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    let original_note = fs::read(&note.path).unwrap();
    let output = fixture.run_mode("export", "none", &["--note", &note.id]);
    assert!(output.status.success(), "{}", stderr(&output));
    let first = output_json(&output);
    let path = PathBuf::from(first["json"].as_str().unwrap());
    let mut draft = read_json(&path);
    draft["input"]["title"] = json!("新标题 [链接] | Type <测试>");
    draft["input"]["description"] = json!("修改后的正文");
    fs::write(&path, serde_json::to_vec(&draft).unwrap()).unwrap();
    let output = managed(&fixture, "export", &path).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let second = output_json(&output);
    for field in ["note", "short_id", "json", "markdown"] {
        assert_eq!(first[field], second[field]);
    }
    assert_eq!(fs::read(&note.path).unwrap(), original_note);
    let markdown = fs::read_to_string(second["markdown"].as_str().unwrap()).unwrap();
    assert!(markdown.contains("修改后的正文"));
    let index = fs::read_to_string(second["index"].as_str().unwrap()).unwrap();
    assert!(index.contains("新标题 \\[链接\\] \\| Type \\<测试\\>"));
    assert!(index.contains(&format!("]({}.md)", first["short_id"].as_str().unwrap())));
    assert!(!fixture.tools.join("calls").exists());
}

// JSON 是可恢复来源，删除派生文件和编辑来源后可统一重建，删除来源会移除索引入口。
#[test]
fn index_rebuilds_markdown_and_tracks_source_additions_and_removals() {
    let fixture = Fixture::new("ok");
    let first = output_json(&fixture.run_mode("export", "none", &[]));
    let second = output_json(&fixture.run_mode("export", "none", &[]));
    let first_path = PathBuf::from(first["json"].as_str().unwrap());
    let mut draft = read_json(&first_path);
    draft["input"]["title"] = json!("索引重建后的完整标题");
    fs::write(&first_path, serde_json::to_vec(&draft).unwrap()).unwrap();
    fs::remove_file(first["markdown"].as_str().unwrap()).unwrap();
    fs::remove_file(first["index"].as_str().unwrap()).unwrap();
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["count"], 2);
    let markdown = fs::read_to_string(first["markdown"].as_str().unwrap()).unwrap();
    assert!(markdown.contains("索引重建后的完整标题"));
    let index = fs::read_to_string(first["index"].as_str().unwrap()).unwrap();
    assert!(index.contains("索引重建后的完整标题"));
    fs::remove_file(second["json"].as_str().unwrap()).unwrap();
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["count"], 1);
    let index = fs::read_to_string(first["index"].as_str().unwrap()).unwrap();
    assert!(!index.contains(second["short_id"].as_str().unwrap()));
    assert!(PathBuf::from(second["markdown"].as_str().unwrap()).is_file());
}

// 受管理草稿提供原 note 与模式，实际发布载荷保持一致，元数据与私有线索不进入正文。
#[test]
fn managed_creation_uses_saved_identity_and_keeps_metadata_local() {
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    let exported = output_json(&fixture.run_mode("export", "head", &["--note", &note.id]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let original = fs::read(&source).unwrap();
    let expected = output_json(&managed(&fixture, "prepare", &source).output().unwrap());
    let output = managed(&fixture, "create", &source).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(note.record()["state"]["status"], "linked");
    assert_eq!(fs::read(&source).unwrap(), original);
    let body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert_eq!(body, expected["body"].as_str().unwrap());
    for private in ["file_stem", "format_version", "private-finder", &note.id] {
        assert!(!body.contains(private));
    }
    let output = managed(&fixture, "create", &source).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("已关联"));
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
}

// 缺失私有记录时只读准备仍可用，正式发布明确失败且不会重建 Pending 或发送请求。
#[test]
fn missing_private_note_is_not_recreated_for_publication() {
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    let exported = output_json(&fixture.run_mode("export", "none", &["--note", &note.id]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    fs::remove_file(&note.path).unwrap();
    let output = managed(&fixture, "prepare", &source).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let output = managed(&fixture, "create", &source).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("读取 note"));
    assert!(!note.path.exists());
    assert!(!fixture.tools.join("calls").exists());
}

// 无可靠身份的 Publishing 继续阻止默认重发，受管理草稿可以沿用原 link 恢复流程。
#[test]
fn managed_creation_preserves_uncertain_publication_barrier() {
    let fixture = Fixture::new("uncertain");
    let note = fixture.note();
    let exported = output_json(&fixture.run_mode("export", "none", &["--note", &note.id]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let first = managed(&fixture, "create", &source).output().unwrap();
    assert!(!first.status.success());
    assert_eq!(note.record()["state"]["status"], "publishing");
    let retry = managed(&fixture, "create", &source).output().unwrap();
    assert!(!retry.status.success());
    assert!(stderr(&retry).contains("Publishing"));
    assert_eq!(
        fixture
            .calls()
            .iter()
            .filter(|args| args.get(1).is_some_and(|arg| arg == "create"))
            .count(),
        1
    );
    fs::write(fixture.tools.join("mode"), "ok").unwrap();
    let output = fixture.link(
        &note,
        "https://github.com/fixture-owner/fixture-repo/issues/17",
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(note.record()["state"]["status"], "linked");
}

// head 策略始终保存原始空值，每次生成使用当次 HEAD 而保留同一草稿身份。
#[test]
fn head_policy_reloads_current_version_without_rewriting_source() {
    let fixture = Fixture::new("ok");
    let mut input = valid_input();
    input["version"] = json!("");
    fixture.write_input(&input);
    let exported = output_json(&fixture.run_mode("export", "head", &[]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let original = fs::read(&source).unwrap();
    let old = fixture.git(&["rev-parse", "HEAD"]);
    fixture.git(&["commit", "--allow-empty", "-m", "unrelated next version"]);
    let current = fixture.git(&["rev-parse", "HEAD"]);
    let output = managed(&fixture, "prepare", &source).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let body = output_json(&output)["body"].as_str().unwrap().to_owned();
    assert!(body.contains(&current));
    assert!(!body.contains(&old));
    assert_eq!(fs::read(&source).unwrap(), original);
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        fs::read_to_string(exported["markdown"].as_str().unwrap())
            .unwrap()
            .contains(&current)
    );
}

// 本地草稿可按提交号与结论关闭留档及重新打开；关闭后阻止误发布，已关联远端事项禁止本地改状态。
#[test]
fn local_draft_close_reopen_and_publication_boundaries() {
    let fixture = Fixture::new("ok");
    let note = fixture.note();
    let exported = output_json(&fixture.run_mode("export", "none", &["--note", &note.id]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let created_at = read_json(&source)["created_at"]
        .as_str()
        .unwrap()
        .to_owned();

    let empty = managed(&fixture, "close", &source)
        .args(["--resolution", "   "])
        .output()
        .unwrap();
    assert!(!empty.status.success());
    assert!(stderr(&empty).contains("--resolution"));

    let closed = managed(&fixture, "close", &source)
        .args(["--resolution", "commit abc1234：已在本地修完"])
        .output()
        .unwrap();
    assert!(closed.status.success(), "{}", stderr(&closed));
    let closed_json = output_json(&closed);
    assert_eq!(closed_json["status"], "closed");
    assert_eq!(closed_json["draft_status"]["state"], "closed");
    assert_eq!(read_json(&source)["created_at"], created_at);
    let markdown = fs::read_to_string(closed_json["markdown"].as_str().unwrap()).unwrap();
    assert!(markdown.contains("状态：Closed"));
    assert!(markdown.contains("commit abc1234：已在本地修完"));
    let index = fs::read_to_string(closed_json["index"].as_str().unwrap()).unwrap();
    assert!(index.contains("## 未解决（0）"));
    assert!(index.contains("## 已关闭留档（1）"));
    assert!(index.contains("commit abc1234：已在本地修完"));

    let blocked = managed(&fixture, "create", &source).output().unwrap();
    assert!(!blocked.status.success());
    assert!(stderr(&blocked).contains("已关闭留档"));
    assert!(!fixture.tools.join("calls").exists());

    let reopened = managed(&fixture, "reopen", &source).output().unwrap();
    assert!(reopened.status.success(), "{}", stderr(&reopened));
    assert_eq!(read_json(&source)["status"]["state"], "open");
    assert_eq!(read_json(&source)["created_at"], created_at);
    let index = fs::read_to_string(closed_json["index"].as_str().unwrap()).unwrap();
    assert!(index.contains("## 未解决（1）"));
    assert!(index.contains("## 已关闭留档（0）"));

    let published = managed(&fixture, "create", &source).output().unwrap();
    assert!(published.status.success(), "{}", stderr(&published));
    let after_link = managed(&fixture, "close", &source)
        .args(["--resolution", "不应覆盖远端状态"])
        .output()
        .unwrap();
    assert!(!after_link.status.success());
    assert!(stderr(&after_link).contains("远端状态由 GitHub 管理"));
}

// 索引按创建时间与关闭时间倒序分表展示，并保留稳定短文件名而非按 ID 字母序排列。
#[test]
fn index_orders_open_and_closed_drafts_by_timestamp_descending() {
    let fixture = Fixture::new("ok");
    let mut input = valid_input();
    input["title"] = json!("较早的未解决事项");
    fixture.write_input(&input);
    let older_open = output_json(&fixture.run_mode("export", "none", &[]));

    input["title"] = json!("最新的未解决事项");
    fixture.write_input(&input);
    let newer_open = output_json(&fixture.run_mode("export", "none", &[]));

    input["title"] = json!("较早关闭的留档事项");
    fixture.write_input(&input);
    let older_closed = output_json(&fixture.run_mode("export", "none", &[]));

    input["title"] = json!("最近关闭的留档事项");
    fixture.write_input(&input);
    let newer_closed = output_json(&fixture.run_mode("export", "none", &[]));

    let set_times = |path: &str, created: &str, updated: &str, closed: Option<(&str, &str)>| {
        let path = PathBuf::from(path);
        let mut draft = read_json(&path);
        draft["created_at"] = json!(created);
        draft["updated_at"] = json!(updated);
        if let Some((closed_at, resolution)) = closed {
            draft["status"] = json!({
                "state": "closed",
                "closed_at": closed_at,
                "resolution": resolution,
            });
        }
        fs::write(&path, serde_json::to_vec_pretty(&draft).unwrap()).unwrap();
    };
    set_times(
        older_open["json"].as_str().unwrap(),
        "2026-11-20T08:00:00Z",
        "2026-11-20T08:00:00Z",
        None,
    );
    set_times(
        newer_open["json"].as_str().unwrap(),
        "2026-11-26T10:00:00Z",
        "2026-11-26T10:00:00Z",
        None,
    );
    set_times(
        older_closed["json"].as_str().unwrap(),
        "2026-11-21T08:00:00Z",
        "2026-11-22T09:00:00Z",
        Some(("2026-11-22T09:00:00Z", "commit 1111111：较早完成")),
    );
    set_times(
        newer_closed["json"].as_str().unwrap(),
        "2026-11-19T08:00:00Z",
        "2026-11-26T12:00:00Z",
        Some(("2026-11-26T12:00:00Z", "commit 2222222：最新完成")),
    );

    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let indexed = output_json(&output);
    assert_eq!(indexed["count"], 4);
    assert_eq!(indexed["open"], 2);
    assert_eq!(indexed["closed"], 2);

    let index = fs::read_to_string(indexed["index"].as_str().unwrap()).unwrap();
    let newer_open_pos = index.find("最新的未解决事项").unwrap();
    let older_open_pos = index.find("较早的未解决事项").unwrap();
    let newer_closed_pos = index.find("最近关闭的留档事项").unwrap();
    let older_closed_pos = index.find("较早关闭的留档事项").unwrap();
    assert!(newer_open_pos < older_open_pos);
    assert!(older_open_pos < newer_closed_pos);
    assert!(newer_closed_pos < older_closed_pos);
}
