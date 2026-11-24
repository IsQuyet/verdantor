use std::{
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::Command,
};

use serde_json::Value;

pub(super) fn scan_path(
    workspace_root: &Path,
    package: Option<&OsStr>,
) -> Result<OsString, String> {
    let Some(package) = package else {
        return Ok(".".into());
    };
    let package = package
        .to_str()
        .filter(|package| !package.is_empty())
        .ok_or_else(|| "package 名称必须是有效 UTF-8".to_owned())?;
    let workspace_root = workspace_root
        .canonicalize()
        .map_err(|error| format!("解析 workspace 根目录失败：{error}"))?;
    let package_manifest = workspace_package_manifest(&workspace_root, package)?;
    relative_package_root(&workspace_root, &package_manifest, package)
}

fn relative_package_root(
    workspace_root: &Path,
    package_manifest: &Path,
    package: &str,
) -> Result<OsString, String> {
    let package_root = package_manifest
        .parent()
        .ok_or_else(|| format!("package {package} 的 Cargo.toml 没有父目录"))?
        .canonicalize()
        .map_err(|error| format!("解析 package {package} 根目录失败：{error}"))?;
    let relative = package_root
        .strip_prefix(workspace_root)
        .map_err(|_| format!("package {package} 位于 workspace 根目录之外"))?;
    if relative.as_os_str().is_empty() {
        Ok(".".into())
    } else {
        Ok(relative.as_os_str().to_owned())
    }
}

fn workspace_package_manifest(workspace_root: &Path, package: &str) -> Result<PathBuf, String> {
    let output = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version", "1", "--locked"])
        .current_dir(workspace_root)
        .output()
        .map_err(|error| format!("启动 cargo metadata 失败：{error}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata 失败：{}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let metadata: Value = serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("解析 cargo metadata 输出失败：{error}"))?;
    package_manifest_from_metadata(&metadata, package)
}

fn package_manifest_from_metadata(metadata: &Value, package: &str) -> Result<PathBuf, String> {
    crate::workspace_package::select(metadata, package)?["manifest_path"]
        .as_str()
        .map(PathBuf::from)
        .ok_or_else(|| format!("cargo metadata 未返回 package {package} 的 manifest_path"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    // package 名称解析只考虑 workspace 成员，不把依赖 package 当成候选。
    #[test]
    fn resolves_a_unique_workspace_member_by_name() {
        let metadata = json!({
            "workspace_members": ["member-id"],
            "packages": [
                {
                    "id": "dependency-id",
                    "name": "sample",
                    "manifest_path": "/external/sample/Cargo.toml"
                },
                {
                    "id": "member-id",
                    "name": "sample",
                    "manifest_path": "/workspace/crates/sample/Cargo.toml"
                }
            ]
        });

        assert_eq!(
            package_manifest_from_metadata(&metadata, "sample").unwrap(),
            PathBuf::from("/workspace/crates/sample/Cargo.toml")
        );
    }

    // 未知或重名 workspace package 必须报错，避免扫描错误目录。
    #[test]
    fn rejects_unknown_and_ambiguous_workspace_package_names() {
        let metadata = json!({
            "workspace_members": ["first-id", "second-id"],
            "packages": [
                {
                    "id": "first-id",
                    "name": "sample",
                    "manifest_path": "/workspace/first/Cargo.toml"
                },
                {
                    "id": "second-id",
                    "name": "sample",
                    "manifest_path": "/workspace/second/Cargo.toml"
                }
            ]
        });

        assert!(package_manifest_from_metadata(&metadata, "missing").is_err());
        assert!(package_manifest_from_metadata(&metadata, "sample").is_err());
    }

    // ast-grep 接收相对 workspace 根目录的 package 路径。
    #[test]
    fn returns_package_directory_relative_to_workspace_root() {
        let directory = tempfile::tempdir().unwrap();
        let package = directory.path().join("crates/sample");
        std::fs::create_dir_all(&package).unwrap();
        let manifest = package.join("Cargo.toml");
        std::fs::write(&manifest, "").unwrap();

        let workspace_root = directory.path().canonicalize().unwrap();

        let selected = relative_package_root(&workspace_root, &manifest, "sample").unwrap();
        assert_eq!(Path::new(&selected), Path::new("crates/sample"));
    }
}
