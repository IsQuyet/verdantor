use std::{fs, path::PathBuf};

use serde_json::json;

use super::{
    super::support::{Fixture, output_json, stderr},
    support::{fixed_note, managed, read_json},
};

// 前缀碰撞只延长新条目，后续移除碰撞源也保留已分配文件名。
#[test]
fn prefix_collisions_extend_only_the_new_identity() {
    let fixture = Fixture::new("ok");
    let first = fixed_note(&fixture, "12345678-1111-4111-8111-111111111111");
    let second = fixed_note(&fixture, "12345678-2222-4222-8222-222222222222");
    let first_export = output_json(&fixture.run_mode("export", "none", &["--note", &first.id]));
    let output = fixture.run_mode("export", "none", &["--note", &second.id]);
    assert!(output.status.success(), "{}", stderr(&output));
    let second_export = output_json(&output);
    assert_eq!(first_export["short_id"], "12345678");
    assert_eq!(second_export["short_id"], "123456782222");
    fs::remove_file(first_export["json"].as_str().unwrap()).unwrap();
    let source = PathBuf::from(second_export["json"].as_str().unwrap());
    let output = managed(&fixture, "export", &source).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(output_json(&output)["short_id"], "123456782222");
}

// 不属于工具的 Markdown 参与路径占用检查，并在重建时保持原样。
#[test]
fn allocation_and_regeneration_protect_unrelated_files() {
    let fixture = Fixture::new("ok");
    let note = fixed_note(&fixture, "12345678-1111-4111-8111-111111111111");
    let directory = fixture.repository.join("issues");
    fs::create_dir(&directory).unwrap();
    let retained = directory.join("12345678.md");
    fs::write(&retained, "用户已有文件").unwrap();
    let output = fixture.run_mode("export", "none", &["--note", &note.id]);
    assert!(output.status.success(), "{}", stderr(&output));
    let exported = output_json(&output);
    assert_eq!(exported["short_id"], "123456781111");
    assert_eq!(fs::read_to_string(&retained).unwrap(), "用户已有文件");
    let markdown = PathBuf::from(exported["markdown"].as_str().unwrap());
    fs::write(&markdown, "保留手工替换内容").unwrap();
    let original = fs::read(exported["json"].as_str().unwrap()).unwrap();
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("保留非本事项生成的文件"));
    assert_eq!(fs::read_to_string(markdown).unwrap(), "保留手工替换内容");
    assert_eq!(
        fs::read(exported["json"].as_str().unwrap()).unwrap(),
        original
    );
}

// 未知格式、损坏来源和重复身份会阻止重建，完整旧索引与阅读稿保持。
#[test]
fn corrupt_sources_and_duplicate_identity_do_not_replace_the_index() {
    let fixture = Fixture::new("ok");
    let exported = output_json(&fixture.run_mode("export", "none", &[]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let original = fs::read(&source).unwrap();
    let old_index = fs::read(exported["index"].as_str().unwrap()).unwrap();
    let old_markdown = fs::read(exported["markdown"].as_str().unwrap()).unwrap();
    for bytes in [b"{broken".to_vec(), {
        let mut draft = read_json(&source);
        draft["format_version"] = json!(999);
        serde_json::to_vec(&draft).unwrap()
    }] {
        fs::write(&source, bytes).unwrap();
        let output = fixture.command().args(["issue", "index"]).output().unwrap();
        assert!(!output.status.success());
        assert_eq!(
            fs::read(exported["index"].as_str().unwrap()).unwrap(),
            old_index
        );
        assert_eq!(
            fs::read(exported["markdown"].as_str().unwrap()).unwrap(),
            old_markdown
        );
    }
    fs::write(&source, &original).unwrap();
    let mut duplicate = read_json(&source);
    let stem = duplicate["id"].as_str().unwrap().replace('-', "")[..12].to_owned();
    duplicate["file_stem"] = json!(stem);
    fs::write(
        source.parent().unwrap().join(format!("{stem}.json")),
        serde_json::to_vec(&duplicate).unwrap(),
    )
    .unwrap();
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("UUID 重复"));
    assert_eq!(
        fs::read(exported["index"].as_str().unwrap()).unwrap(),
        old_index
    );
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

// 所有 UUID 前缀都被占用时明确失败，保留占用文件并报告可复用的 note 身份。
#[test]
fn exhausted_prefixes_fail_without_overwriting_any_target() {
    let fixture = Fixture::new("ok");
    let note = fixed_note(&fixture, "12345678-1111-4111-8111-111111111111");
    let compact = note.id.replace('-', "");
    let directory = fixture.repository.join("issues");
    fs::create_dir(&directory).unwrap();
    for length in (8..=32).step_by(4) {
        fs::write(directory.join(format!("{}.md", &compact[..length])), "保留").unwrap();
    }
    let output = fixture.run_mode("export", "none", &["--note", &note.id]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("所有短文件名均已占用"));
    assert!(stderr(&output).contains(&note.id));
    for length in (8..=32).step_by(4) {
        assert_eq!(
            fs::read_to_string(directory.join(format!("{}.md", &compact[..length]))).unwrap(),
            "保留"
        );
    }
}

// Windows 上派生替换失败时权威 JSON 已落盘，解除占用后可独立重建派生文件。
#[cfg(windows)]
#[test]
fn failed_markdown_replacement_retains_saved_json_for_recovery() {
    use std::os::windows::fs::OpenOptionsExt;

    let fixture = Fixture::new("ok");
    let note = fixture.note();
    let exported = output_json(&fixture.run_mode("export", "none", &["--note", &note.id]));
    let source = PathBuf::from(exported["json"].as_str().unwrap());
    let markdown = PathBuf::from(exported["markdown"].as_str().unwrap());
    let old_markdown = fs::read(&markdown).unwrap();
    let old_index = fs::read(exported["index"].as_str().unwrap()).unwrap();
    let held = fs::OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(&markdown)
        .unwrap();
    let mut input = super::super::support::valid_input();
    input["title"] = json!("替换失败后已保存的标题");
    fixture.write_input(&input);
    let output = fixture.run_mode("export", "none", &["--note", &note.id]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("权威 JSON 已保存"),
        "{}",
        stderr(&output)
    );
    assert_eq!(read_json(&source)["input"]["title"], input["title"]);
    assert_eq!(fs::read(&markdown).unwrap(), old_markdown);
    assert_eq!(
        fs::read(exported["index"].as_str().unwrap()).unwrap(),
        old_index
    );
    drop(held);
    let output = fixture.command().args(["issue", "index"]).output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        fs::read_to_string(&markdown)
            .unwrap()
            .contains("替换失败后已保存的标题")
    );
    assert_eq!(note.record()["state"]["status"], "pending");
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
