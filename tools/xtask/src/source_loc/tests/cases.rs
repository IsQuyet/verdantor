use std::{ffi::OsStr, fs, path::Path, path::PathBuf};

use super::super::{
    classify::{LineCounts, count_lines},
    config::{AllowKey, Category, read_whitelist},
    policy::{CONFIG_PATH, Severity, severity},
    run::run,
};

// 物理行数按阈值边界区分提醒与白名单要求。
#[test]
fn thresholds_treat_three_hundred_and_five_hundred_as_inclusive_limits() {
    assert_eq!(severity(300), Severity::Quiet);
    assert_eq!(severity(301), Severity::Reminder);
    assert_eq!(severity(500), Severity::Reminder);
    assert_eq!(severity(501), Severity::WhitelistRequired);
}

// cfg(test) 模块内部的注释与空行整体计入测试行数。
#[test]
fn counts_cfg_test_module_as_test_including_comments_and_blank_lines() {
    let source = "fn production() {}\n\n#[cfg(test)]\nmod tests {\n    // 测试注释\n\n    #[test]\n    fn verifies_rule() {}\n}\n";
    let counts = count_lines(Path::new("src/example.rs"), source, &[]).unwrap();

    assert_eq!(counts.production, 2);
    assert_eq!(counts.test, 7);
    assert_eq!(counts.production + counts.test, source.lines().count());
}

// 独立测试 target 的入口与同目录模块统一归为测试代码。
#[test]
fn counts_test_target_module_tree_as_test_code() {
    let root = PathBuf::from("tests/suite.rs");
    let module = PathBuf::from("tests/suite/cases.rs");
    let source = "not valid rust\n";

    let root_counts = count_lines(&root, source, std::slice::from_ref(&root)).unwrap();
    let module_counts = count_lines(&module, source, std::slice::from_ref(&root)).unwrap();

    assert_eq!(
        root_counts,
        LineCounts {
            production: 0,
            test: 1
        }
    );
    assert_eq!(module_counts, root_counts);
}

// 只有要求测试构建的 cfg 表达式会把完整项计入测试。
#[test]
fn recognizes_test_only_cfg_without_misclassifying_other_cfgs() {
    let source = "#[cfg(all(test, feature = \"x\"))]\nfn test_helper() {}\n#[cfg(any(test, feature = \"x\"))]\nfn shared_helper() {}\n#[cfg(not(test))]\nfn production_only() {}\n";
    let counts = count_lines(Path::new("src/example.rs"), source, &[]).unwrap();

    assert_eq!(counts.test, 2);
    assert_eq!(counts.production, 4);
}

// 白名单要求精确路径、类别与理由，并拒绝目录和通配符范围。
#[test]
fn parses_only_exact_reasoned_whitelist_entries() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join(CONFIG_PATH),
        "[[allow]]\npath = \"crates/example/src/table.rs\"\ncategory = \"production\"\nreason = \"单一查找表\"\n",
    )
    .unwrap();
    let parsed = read_whitelist(directory.path()).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(
        parsed
            .get(&AllowKey {
                path: "crates/example/src/table.rs".to_owned(),
                category: Category::Production,
            })
            .unwrap()
            .reason,
        "单一查找表"
    );

    fs::write(
        directory.path().join(CONFIG_PATH),
        "[[allow]]\npath = \"crates/*/src/table.rs\"\ncategory = \"production\"\nreason = \"理由\"\n",
    )
    .unwrap();
    assert!(read_whitelist(directory.path()).is_err());
}

// package 模式只统计所选成员，其他 package 的超限文件不会阻断局部整理。
#[test]
fn package_gate_ignores_other_workspace_packages() {
    let directory = fixture_workspace_with_packages(301, 501, "");

    assert!(run(directory.path(), Some(OsStr::new("selected"))).is_ok());
}

// package 模式只校验所选目录内的白名单，其他 package 的条目留给全量检查。
#[test]
fn package_gate_ignores_stale_whitelist_entries_from_other_packages() {
    let config = "[[allow]]\npath = \"crates/other/src/lib.rs\"\ncategory = \"production\"\nreason = \"other package 的独立职责\"\n";
    let directory = fixture_workspace_with_packages(301, 300, config);

    assert!(run(directory.path(), Some(OsStr::new("selected"))).is_ok());
}

// package 模式仍检查所选目录中的白名单是否陈旧。
#[test]
fn package_gate_rejects_stale_whitelist_entries_in_selected_package() {
    let config = "[[allow]]\npath = \"crates/selected/src/lib.rs\"\ncategory = \"production\"\nreason = \"selected package 的独立职责\"\n";
    let directory = fixture_workspace_with_packages(300, 301, config);

    assert!(run(directory.path(), Some(OsStr::new("selected"))).is_err());
}

// 根目录 package 定向扫描时跳过其工作区内的嵌套 package。
#[test]
fn root_package_gate_excludes_nested_workspace_package_files() {
    let directory = fixture_root_package_workspace(301, 501, "");

    assert!(run(directory.path(), Some(OsStr::new("root-package"))).is_ok());
}

// 根目录 package 定向检查忽略嵌套 package 的白名单状态。
#[test]
fn root_package_gate_ignores_nested_package_whitelist_entries() {
    let config = "[[allow]]\npath = \"crates/child/src/lib.rs\"\ncategory = \"production\"\nreason = \"嵌套 package 的独立职责\"\n";
    let directory = fixture_root_package_workspace(301, 300, config);

    assert!(run(directory.path(), Some(OsStr::new("root-package"))).is_ok());
}

fn fixture_root_package_workspace(
    root_lines: usize,
    child_lines: usize,
    config: &str,
) -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("Cargo.toml"),
        "[package]\nname = \"root-package\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
         [workspace]\nmembers = [\"crates/child\"]\nresolver = \"3\"\n",
    )
    .unwrap();
    fs::create_dir(directory.path().join("src")).unwrap();
    fs::write(
        directory.path().join("src/lib.rs"),
        vec!["// 根 package 行"; root_lines].join("\n"),
    )
    .unwrap();
    let child_root = directory.path().join("crates/child");
    fs::create_dir_all(child_root.join("src")).unwrap();
    fs::write(
        child_root.join("Cargo.toml"),
        "[package]\nname = \"child-package\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        child_root.join("src/lib.rs"),
        vec!["// 子 package 行"; child_lines].join("\n"),
    )
    .unwrap();
    fs::write(directory.path().join(CONFIG_PATH), config).unwrap();
    directory
}

fn fixture_workspace_with_packages(
    selected_lines: usize,
    other_lines: usize,
    config: &str,
) -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/selected\", \"crates/other\"]\nresolver = \"3\"\n",
    )
    .unwrap();
    for (name, lines) in [("selected", selected_lines), ("other", other_lines)] {
        let package_root = directory.path().join("crates").join(name);
        fs::create_dir_all(package_root.join("src")).unwrap();
        fs::write(
            package_root.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
        )
        .unwrap();
        let source = vec!["// 物理行"; lines].join("\n");
        fs::write(package_root.join("src/lib.rs"), source).unwrap();
    }
    fs::write(directory.path().join(CONFIG_PATH), config).unwrap();
    directory
}

fn fixture_workspace(lines: usize, config: &str) -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("Cargo.toml"),
        "[package]\nname = \"source-loc-fixture\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::create_dir(directory.path().join("src")).unwrap();
    let source = vec!["// 物理行"; lines].join("\n");
    fs::write(directory.path().join("src/lib.rs"), source).unwrap();
    fs::write(directory.path().join(CONFIG_PATH), config).unwrap();
    directory
}

// 超过 300 行只产生提醒，命令仍返回成功。
#[test]
fn workspace_gate_allows_reminder_range() {
    let directory = fixture_workspace(301, "");

    assert!(run(directory.path(), None).is_ok());
}

// 未加入白名单的 501 行源文件使门禁失败。
#[test]
fn workspace_gate_rejects_unlisted_file_over_five_hundred_lines() {
    let directory = fixture_workspace(501, "");

    assert!(run(directory.path(), None).is_err());
}

// 精确路径、类别和理由齐全的白名单允许保留超限文件。
#[test]
fn workspace_gate_accepts_exact_reasoned_overflow_exception() {
    let config = "[[allow]]\npath = \"src/lib.rs\"\ncategory = \"production\"\nreason = \"单一职责的固定数据表\"\n";
    let directory = fixture_workspace(501, config);

    assert!(run(directory.path(), None).is_ok());
}

// 文件回落到提醒范围后，原白名单会被报告为陈旧条目。
#[test]
fn workspace_gate_rejects_stale_whitelist_entries() {
    let config = "[[allow]]\npath = \"src/lib.rs\"\ncategory = \"production\"\nreason = \"单一职责的固定数据表\"\n";
    let directory = fixture_workspace(300, config);

    assert!(run(directory.path(), None).is_err());
}
