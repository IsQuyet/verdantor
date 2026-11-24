//! 根据 Cargo metadata 解析唯一的 workspace package。

use std::collections::HashSet;

use serde_json::Value;

pub(super) fn select<'a>(metadata: &'a Value, package: &str) -> Result<&'a Value, String> {
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or_else(|| "cargo metadata 未返回 workspace_members".to_owned())?
        .iter()
        .filter_map(Value::as_str)
        .collect::<HashSet<_>>();
    let packages = metadata["packages"]
        .as_array()
        .ok_or_else(|| "cargo metadata 未返回 packages".to_owned())?;
    let matches = packages
        .iter()
        .filter(|candidate| {
            candidate["id"]
                .as_str()
                .is_some_and(|id| members.contains(id))
                && candidate["name"].as_str() == Some(package)
        })
        .collect::<Vec<_>>();

    match matches.as_slice() {
        [] => Err(format!("workspace 中不存在名为 {package} 的 package")),
        [selected] => Ok(selected),
        _ => Err(format!(
            "workspace 中有多个名为 {package} 的 package，无法唯一选择"
        )),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    // package 名称解析只选择 workspace 成员，不把依赖 package 当成候选。
    #[test]
    fn selects_a_unique_workspace_member_by_name() {
        let metadata = json!({
            "workspace_members": ["member-id"],
            "packages": [
                {"id": "dependency-id", "name": "sample"},
                {"id": "member-id", "name": "sample"}
            ]
        });

        let selected = select(&metadata, "sample").unwrap();
        assert_eq!(selected["id"], "member-id");
    }

    // 未知或重名 workspace package 必须报错，避免选错目录。
    #[test]
    fn rejects_unknown_and_ambiguous_package_names() {
        let metadata = json!({
            "workspace_members": ["first-id", "second-id"],
            "packages": [
                {"id": "first-id", "name": "sample"},
                {"id": "second-id", "name": "sample"}
            ]
        });

        assert!(select(&metadata, "missing").is_err());
        assert!(select(&metadata, "sample").is_err());
    }
}
