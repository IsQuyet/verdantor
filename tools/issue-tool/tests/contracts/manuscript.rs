use std::fs;

use super::support::{CREATED, DESCRIPTION, Fixture, document, output_json, stderr};

// 从子目录读取仓库外的中文路径时，按仓库表单离线预览，且只读取公开区域。
#[test]
fn preview_works_without_backlog_or_remote() {
    let fixture = Fixture::new("ok");
    let hash = fixture.git(&["rev-parse", "HEAD"]);
    fixture.git(&["remote", "remove", "origin"]);
    let body = format!("{DESCRIPTION}\n## 相关版本\n\ncommit: {hash}\n\n## 平台\n");
    let path = fixture.tools.join("公开 稿件.md");
    let cwd = fixture.repository.join("nested");
    fs::create_dir(&cwd).unwrap();
    let prepare = || {
        fixture
            .command()
            .current_dir(&cwd)
            .args(["prepare", "--input", "../../tools/公开 稿件.md"])
            .output()
            .unwrap()
    };
    fs::write(
        &path,
        document("Terrain", &body, CREATED).replace('\n', "\r\n"),
    )
    .unwrap();
    let output = prepare();
    assert!(output.status.success(), "{}", stderr(&output));
    let preview = output_json(&output);
    assert_eq!(preview["version_mode"], "commit");
    let rendered = preview["body"].as_str().unwrap();
    assert!(rendered.contains(&hash));
    assert!(rendered.contains("## 只是代码围栏里的标题"));
    assert!(rendered.contains("<!-- SECTION:DESCRIPTION:END -->"));
    assert!(rendered.contains("### 条件与步骤\n\n_No response_\n\n"));
    assert!(rendered.contains("### 平台\n\n_No response_\n\n"));
    assert!(!rendered.contains("DONOTEXPORT"));

    for (invalid, diagnostic) in [
        (
            body.replace("代码检查", "任意观测"),
            "字段 source 不在表单选项中",
        ),
        (
            format!("{body}\n## 本地线索\n\nPRIVATE\n"),
            "表单没有章节 本地线索",
        ),
        (format!("{body}\n## 描述\n\n重复\n"), "公开章节重复：描述"),
    ] {
        fs::write(&path, document("Terrain", &invalid, CREATED)).unwrap();
        let output = prepare();
        assert!(!output.status.success());
        assert!(stderr(&output).contains(diagnostic), "{}", stderr(&output));
    }
    assert!(!fixture.repository.join(".backlog").exists());
    assert!(!fixture.repository.join("backlog.config.yml").exists());
    assert!(fixture.calls().is_empty());
}

// 预览和查重只消费公开稿，写入或查询发布事务时仍要求有效身份。
#[test]
fn preview_and_search_do_not_require_publication_identity() {
    let fixture = Fixture::new("ok");
    let path = fixture.tools.join("identity.md");
    let original = document("Terrain", DESCRIPTION, CREATED);
    let no_date = original.replace(&format!("created_date: '{CREATED}'\n"), "");
    let run = |action: &str, flags: &[&str]| {
        fixture
            .command()
            .args([action, "--input"])
            .arg(&path)
            .args(flags)
            .output()
            .unwrap()
    };
    for (text, diagnostic) in [
        (
            no_date.replace("id: TASK-1\n", ""),
            "请检查 id 和 created_date",
        ),
        (no_date, "必须保留原始 created_date"),
        (
            original.replace("id: TASK-1", "id: [invalid]"),
            "请检查 id 和 created_date",
        ),
    ] {
        fs::write(&path, text).unwrap();
        let preview = output_json(&run("prepare", &[]));
        assert_eq!(preview["status"], "prepared");
        assert!(preview.get("id").is_none());
        assert!(!preview["body"].as_str().unwrap().contains("DONOTEXPORT"));
        let search = output_json(&run("search", &[]));
        assert_eq!(search["status"], "searched");
        assert!(search.get("id").is_none());
        let read_calls = fixture.calls().len();
        for (action, flags) in [
            ("create", [].as_slice()),
            ("status", [].as_slice()),
            (
                "link",
                [
                    "--url",
                    "https://github.com/fixture-owner/fixture-repo/issues/9",
                ]
                .as_slice(),
            ),
        ] {
            let result = run(action, flags);
            assert!(!result.status.success());
            assert!(stderr(&result).contains(diagnostic), "{}", stderr(&result));
        }
        assert_eq!(fixture.calls().len(), read_calls);
        assert!(!fixture.repository.join(".git/xtask").exists());
    }
}

// 缺少真实闭合标记、重复标记或边界越过私有评论区时，整份公开稿被拒绝。
#[test]
fn malformed_public_region_fails_closed() {
    let fixture = Fixture::new("ok");
    let end = "<!-- SECTION:DESCRIPTION:END -->";
    let source = document("Terrain", DESCRIPTION, CREATED);
    let closing = format!("\n{end}\n\n## Comments");
    let path = fixture.tools.join("unsafe.md");
    for invalid in [
        source.replace(&closing, "\n\n## Comments"),
        source.replace(&closing, &format!("\n> {end}\n\n## Comments")),
        source.replace(&closing, &format!("\n- {end}\n\n## Comments")),
        source.replace(&closing, &format!("\n{end}\n{end}\n\n## Comments")),
        format!("{}\n{end}\n", source.replace(&closing, "\n\n## Comments")),
    ] {
        fs::write(&path, invalid).unwrap();
        let output = fixture
            .command()
            .arg("prepare")
            .arg("--input")
            .arg(&path)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let diagnostic = stderr(&output);
        assert!(diagnostic.contains("Description"), "{diagnostic}");
        assert!(!diagnostic.contains("DONOTEXPORT"));
    }
}

// 独立稿可按稳定 ID 发布和查询，模板预留的本地记录始终留在原稿。
#[test]
fn standalone_template_is_a_fillable_manuscript() {
    let fixture = Fixture::new("ok");
    let generate = || {
        let output = fixture.command().arg("template").output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        String::from_utf8(output.stdout).unwrap()
    };
    let template = generate();
    let id = template
        .lines()
        .nth(1)
        .unwrap()
        .strip_prefix("id: ")
        .unwrap();
    assert!(id.starts_with("DRAFT-"));
    assert_ne!(template.lines().nth(1), generate().lines().nth(1));
    assert!(template.ends_with("\n## 本地记录\n\n"));
    assert!(!template.contains("<!-- COMMENTS:"));
    let filled = template
        .replace("title: ''", "title: '独立文稿'")
        .replace("## 发现方式\n\n", "## 发现方式\n\n代码检查\n\n")
        .replace("## 验证程度\n\n", "## 验证程度\n\n已稳定复现或确认\n\n")
        .replace("## 描述\n\n", "## 描述\n\n手写内容。\n\n");
    let filled = format!("{filled}- 恢复线索：DONOTEXPORT\n");
    let path = fixture.tools.join("standalone.md");
    fs::write(&path, &filled).unwrap();
    let run = |action: &str| {
        output_json(
            &fixture
                .command()
                .args([action, "--input"])
                .arg(&path)
                .output()
                .unwrap(),
        )
    };
    let preview = run("prepare");
    assert!(preview.get("id").is_none());
    assert_eq!(preview["title"], "独立文稿");
    assert_eq!(preview["type"], "Task");
    let preview_body = preview["body"].as_str().unwrap();
    assert!(preview_body.contains("手写内容。"));
    assert!(!preview_body.contains("DONOTEXPORT"));
    let pending = run("status");
    assert_eq!(pending["id"], id);
    assert_eq!(pending["status"], "pending");
    assert!(!fixture.repository.join(".git/xtask").exists());
    let published = run("create");
    assert_eq!(published["status"], "created_and_verified");
    let sent_body = fs::read_to_string(fixture.tools.join("body")).unwrap();
    assert!(!sent_body.contains("DONOTEXPORT"));
    assert_eq!(fs::read_to_string(&path).unwrap(), filled);
    let linked = fixture
        .command()
        .args(["status", "--id", id])
        .output()
        .unwrap();
    assert_eq!(
        output_json(&linked)["issue"]["url"],
        published["issue"]["url"]
    );
}
