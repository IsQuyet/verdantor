use std::fs;

use serde_json::json;

use super::{
    super::support::{Fixture, stderr},
    support::read_json,
};

// 手工替换的 Markdown 文件在索引重建时保持原样，不覆盖非本事项生成的文件。
#[test]
fn regeneration_protects_unrelated_markdown_files() {
    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    fs::write(&draft.markdown, "保留手工替换内容").unwrap();
    let original = fs::read(&draft.json).unwrap();
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("保留非本事项生成的文件"));
    assert_eq!(
        fs::read_to_string(&draft.markdown).unwrap(),
        "保留手工替换内容"
    );
    assert_eq!(fs::read(&draft.json).unwrap(), original);
}

// 未知格式、损坏来源和重复身份会阻止重建，完整旧索引与阅读稿保持。
#[test]
fn corrupt_sources_and_duplicate_identity_do_not_replace_the_index() {
    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    let original = fs::read(&draft.json).unwrap();
    let old_index = fs::read(&draft.index).unwrap();
    let old_markdown = fs::read(&draft.markdown).unwrap();
    for bytes in [b"{broken".to_vec(), {
        let mut invalid = read_json(&draft.json);
        invalid["format_version"] = json!(999);
        serde_json::to_vec(&invalid).unwrap()
    }] {
        fs::write(&draft.json, bytes).unwrap();
        let output = fixture.command().args(["issue", "index"]).output().unwrap();
        assert!(!output.status.success());
        assert_eq!(fs::read(&draft.index).unwrap(), old_index);
        assert_eq!(fs::read(&draft.markdown).unwrap(), old_markdown);
    }
    fs::write(&draft.json, &original).unwrap();
    let mut duplicate = read_json(&draft.json);
    let stem = duplicate["id"].as_str().unwrap().replace('-', "")[..12].to_owned();
    duplicate["file_stem"] = json!(stem);
    fs::write(
        draft.json.parent().unwrap().join(format!("{stem}.json")),
        serde_json::to_vec(&duplicate).unwrap(),
    )
    .unwrap();
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("UUID 重复"));
    assert_eq!(fs::read(&draft.index).unwrap(), old_index);
}

// 普通文件占用草稿目录或手工索引占用目标时，源输入和既有对象都保留。
#[test]
fn invalid_directory_and_unowned_index_are_preserved() {
    let fixture = Fixture::new("ok");
    let directory = fixture.repository.join("issues");
    fs::write(&directory, "目录位置上的文件").unwrap();
    let original = fs::read(&fixture.input).unwrap();
    let output = fixture.run_mode("export", "none", &[]);
    assert!(!output.status.success());
    assert_eq!(fs::read_to_string(&directory).unwrap(), "目录位置上的文件");
    fs::remove_file(&directory).unwrap();
    fs::create_dir(&directory).unwrap();
    let index = directory.join("index.md");
    fs::write(&index, "手工索引").unwrap();
    let output = fixture.run_mode("export", "none", &[]);
    assert!(!output.status.success());
    assert_eq!(fs::read_to_string(index).unwrap(), "手工索引");
    assert_eq!(fs::read(&fixture.input).unwrap(), original);
    assert!(!fixture.tools.join("calls").exists());
}

// Windows 上派生替换失败时权威 JSON 已落盘，解除占用后可独立重建派生文件。
#[cfg(windows)]
#[test]
fn failed_markdown_replacement_retains_saved_json_for_recovery() {
    use std::os::windows::fs::OpenOptionsExt;

    use super::support::managed;

    let fixture = Fixture::new("ok");
    let draft = fixture.export_draft("none", &[]);
    let old_markdown = fs::read(&draft.markdown).unwrap();
    let old_index = fs::read(&draft.index).unwrap();
    let held = fs::OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(&draft.markdown)
        .unwrap();
    let mut updated = read_json(&draft.json);
    updated["input"]["title"] = json!("替换失败后已保存的标题");
    fs::write(&draft.json, serde_json::to_vec(&updated).unwrap()).unwrap();
    let output = managed(&fixture, "export", &draft.json).output().unwrap();
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("权威 JSON 已保存"),
        "{}",
        stderr(&output)
    );
    assert_eq!(
        read_json(&draft.json)["input"]["title"],
        "替换失败后已保存的标题"
    );
    assert_eq!(fs::read(&draft.markdown).unwrap(), old_markdown);
    assert_eq!(fs::read(&draft.index).unwrap(), old_index);
    drop(held);
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        fs::read_to_string(&draft.markdown)
            .unwrap()
            .contains("替换失败后已保存的标题")
    );
    assert_eq!(draft.journal_record()["state"]["status"], "pending");
}

// Unix 链接不会作为草稿目标或目录被跟随，外部对象保持原样。
#[cfg(unix)]
#[test]
fn symlinked_draft_directories_are_rejected() {
    use std::os::unix::fs::symlink;

    let fixture = Fixture::new("ok");
    let outside = fixture.tools.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("retained"), "保留").unwrap();
    symlink(&outside, fixture.repository.join("issues")).unwrap();
    let output = fixture.run_mode("export", "none", &[]);
    assert!(!output.status.success());
    assert_eq!(
        fs::read_to_string(outside.join("retained")).unwrap(),
        "保留"
    );
    assert_eq!(fs::read_dir(outside).unwrap().count(), 1);
}
