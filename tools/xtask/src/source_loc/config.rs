use std::{
    collections::BTreeMap,
    path::{Component, Path},
};

use toml_edit::{DocumentMut, Item as TomlItem};

use super::policy::CONFIG_PATH;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Category {
    Production,
    Test,
}

impl Category {
    pub(super) fn as_config_name(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Test => "test",
        }
    }

    pub(super) fn as_label(self) -> &'static str {
        match self {
            Self::Production => "非测试代码",
            Self::Test => "测试代码",
        }
    }
}

#[derive(Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct AllowKey {
    pub(super) path: String,
    pub(super) category: Category,
}

#[derive(Debug)]
pub(super) struct AllowEntry {
    pub(super) reason: String,
}

pub(super) fn read_whitelist(
    workspace_root: &Path,
) -> Result<BTreeMap<AllowKey, AllowEntry>, String> {
    let path = workspace_root.join(CONFIG_PATH);
    let contents = std::fs::read_to_string(&path)
        .map_err(|error| format!("读取 {CONFIG_PATH} 失败：{error}"))?;
    let document: DocumentMut = contents
        .parse()
        .map_err(|error| format!("解析 {CONFIG_PATH} 失败：{error}"))?;

    if document.iter().any(|(key, _)| key != "allow") {
        return Err(format!("{CONFIG_PATH} 只允许包含 [[allow]] 条目"));
    }
    let Some(allow) = document.get("allow") else {
        return Ok(BTreeMap::new());
    };
    let tables = allow
        .as_array_of_tables()
        .ok_or_else(|| format!("{CONFIG_PATH} 的 allow 必须使用 [[allow]] 表"))?;

    let mut entries = BTreeMap::new();
    for (index, table) in tables.iter().enumerate() {
        if table
            .iter()
            .any(|(key, _)| !["path", "category", "reason"].contains(&key))
        {
            return Err(format!(
                "{CONFIG_PATH} 的第 {} 个 allow 条目含有未知字段",
                index + 1
            ));
        }
        let path = table
            .get("path")
            .and_then(TomlItem::as_str)
            .ok_or_else(|| format!("{CONFIG_PATH} 的第 {} 个 allow 条目缺少 path", index + 1))?;
        validate_whitelist_path(path)?;
        let category = match table.get("category").and_then(TomlItem::as_str) {
            Some("production") => Category::Production,
            Some("test") => Category::Test,
            _ => {
                return Err(format!(
                    "{CONFIG_PATH} 的第 {} 个 allow 条目的 category 必须是 production 或 test",
                    index + 1
                ));
            }
        };
        let reason = table
            .get("reason")
            .and_then(TomlItem::as_str)
            .filter(|reason| !reason.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "{CONFIG_PATH} 的第 {} 个 allow 条目缺少非空 reason",
                    index + 1
                )
            })?;
        let key = AllowKey {
            path: path.to_owned(),
            category,
        };
        if entries
            .insert(
                key,
                AllowEntry {
                    reason: reason.to_owned(),
                },
            )
            .is_some()
        {
            return Err(format!("{CONFIG_PATH} 存在重复白名单条目：{path}"));
        }
    }
    Ok(entries)
}

fn validate_whitelist_path(path: &str) -> Result<(), String> {
    if path.is_empty()
        || path.contains('\\')
        || path.contains('*')
        || !Path::new(path)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("rs"))
        || Path::new(path).is_absolute()
        || Path::new(path)
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(format!(
            "{CONFIG_PATH} 白名单路径必须是无通配符的 workspace-relative .rs 路径：{path}"
        ));
    }
    Ok(())
}
