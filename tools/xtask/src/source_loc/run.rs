use std::{collections::BTreeSet, ffi::OsStr, fs, path::Path};

use super::{
    classify::count_lines,
    config::{AllowKey, Category, read_whitelist},
    policy::{CONFIG_PATH, REMINDER_THRESHOLD, Severity, WHITELIST_THRESHOLD, severity},
    workspace::{PackageScope, discover_workspace_files, workspace_relative_path},
};

fn is_within(path: &str, prefix: &str) -> bool {
    prefix.is_empty()
        || path
            .strip_prefix(prefix)
            .is_some_and(|suffix| suffix.starts_with('/'))
}

fn in_scope(path: &str, package_scope: Option<&PackageScope>) -> bool {
    let Some(scope) = package_scope else {
        return true;
    };
    is_within(path, &scope.root_prefix)
        && !scope
            .excluded_prefixes
            .iter()
            .any(|prefix| is_within(path, prefix))
}

pub(crate) fn run(workspace_root: &Path, package: Option<&OsStr>) -> Result<(), String> {
    let package_name = package
        .map(|package| {
            package
                .to_str()
                .filter(|package| !package.is_empty())
                .ok_or_else(|| "package 名称必须是有效 UTF-8".to_owned())
        })
        .transpose()?;
    let workspace_root = workspace_root
        .canonicalize()
        .map_err(|error| format!("解析 workspace 根目录失败：{error}"))?;
    let discovered = discover_workspace_files(&workspace_root, package_name)?;
    let super::workspace::WorkspaceFiles {
        paths,
        test_target_roots,
        package_scope,
    } = discovered;
    let whitelist = read_whitelist(&workspace_root)?;
    let mut used_allow_entries = BTreeSet::new();
    let mut failed = false;
    let mut reminders = 0;
    let mut violations = 0;

    for path in paths {
        let relative = workspace_relative_path(&workspace_root, &path)?;
        let source =
            fs::read_to_string(&path).map_err(|error| format!("读取 {relative} 失败：{error}"))?;
        let counts = count_lines(&path, &source, &test_target_roots)?;

        for category in [Category::Production, Category::Test] {
            let count = counts.get(category);
            let key = AllowKey {
                path: relative.clone(),
                category,
            };
            match severity(count) {
                Severity::Quiet => {}
                Severity::Reminder => {
                    reminders += 1;
                    println!(
                        "行数提醒：{relative} 的{}为 {count} 行（超过 {REMINDER_THRESHOLD} 行）；检查职责边界，门禁继续通过。",
                        category.as_label()
                    );
                }
                Severity::WhitelistRequired => {
                    if let Some(entry) = whitelist.get(&key) {
                        used_allow_entries.insert(key);
                        println!(
                            "行数白名单：{relative} 的{}为 {count} 行；理由：{}",
                            category.as_label(),
                            entry.reason
                        );
                    } else {
                        failed = true;
                        violations += 1;
                        eprintln!(
                            "行数门禁失败：{relative} 的{}为 {count} 行，超过 {WHITELIST_THRESHOLD} 行；请审视职责边界，确认保留时在 {CONFIG_PATH} 为该路径和类别添加带理由的精确白名单。",
                            category.as_label()
                        );
                    }
                }
            }
        }
    }

    for key in whitelist.keys() {
        if in_scope(&key.path, package_scope.as_ref()) && !used_allow_entries.contains(key) {
            failed = true;
            eprintln!(
                "行数白名单已失效：{} 的 {} 类别当前未超过 {} 行，或文件不存在；请移除过期条目。",
                key.path,
                key.category.as_config_name(),
                WHITELIST_THRESHOLD
            );
        }
    }

    let scope = package_name.map_or("workspace".to_owned(), |package| {
        format!("package {package}")
    });
    println!(
        "Rust 行数检查完成（{scope}）：{reminders} 项提醒，{violations} 项未豁免超限。未测试代码与测试代码分别计数。",
    );
    if failed {
        Err("Rust 源文件行数检查未通过".to_owned())
    } else {
        Ok(())
    }
}
