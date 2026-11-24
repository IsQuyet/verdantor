use std::{
    collections::{BTreeSet, HashSet},
    ffi::OsStr,
    fs,
    path::{Component, Path, PathBuf},
    process::Command,
};

#[derive(Debug)]
pub(super) struct WorkspaceFiles {
    pub(super) paths: Vec<PathBuf>,
    pub(super) test_target_roots: Vec<PathBuf>,
    pub(super) package_scope: Option<PackageScope>,
}

#[derive(Debug)]
pub(super) struct PackageScope {
    pub(super) root_prefix: String,
    pub(super) excluded_prefixes: Vec<String>,
}

pub(super) fn discover_workspace_files(
    workspace_root: &Path,
    selected_package: Option<&str>,
) -> Result<WorkspaceFiles, String> {
    let output = Command::new("cargo")
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(workspace_root)
        .output()
        .map_err(|error| format!("启动 cargo metadata 失败：{error}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata 失败：{}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("解析 cargo metadata 输出失败：{error}"))?;
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or_else(|| "cargo metadata 未返回 workspace_members".to_owned())?
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<HashSet<_>>();
    let packages = metadata["packages"]
        .as_array()
        .ok_or_else(|| "cargo metadata 未返回 packages".to_owned())?;
    let member_packages = packages
        .iter()
        .filter(|package| {
            package["id"]
                .as_str()
                .is_some_and(|id| members.contains(id))
        })
        .collect::<Vec<_>>();
    let all_package_roots = member_packages
        .iter()
        .map(|package| package_root(package))
        .collect::<Result<Vec<_>, _>>()?;
    let selected_packages = if let Some(name) = selected_package {
        vec![crate::workspace_package::select(&metadata, name)?]
    } else {
        member_packages
    };

    let mut package_roots = Vec::new();
    let mut test_target_roots = Vec::new();
    for package in selected_packages {
        let package_root = package_root(package)?;
        package_roots.push(package_root);

        let Some(targets) = package["targets"].as_array() else {
            continue;
        };
        for target in targets {
            let is_test_target = target["kind"].as_array().is_some_and(|kinds| {
                kinds
                    .iter()
                    .any(|kind| matches!(kind.as_str(), Some("test" | "bench")))
            });
            if !is_test_target {
                continue;
            }
            let Some(source_path) = target["src_path"].as_str() else {
                return Err("cargo metadata 中的测试 target 缺少 src_path".to_owned());
            };
            test_target_roots.push(PathBuf::from(source_path));
        }
    }

    let package_scope = if selected_package.is_some() {
        let selected_root = package_roots
            .first()
            .ok_or_else(|| "已选择 package，但 cargo metadata 未返回其目录".to_owned())?;
        let excluded_roots = all_package_roots
            .iter()
            .filter(|root| *root != selected_root && root.starts_with(selected_root))
            .collect::<Vec<_>>();
        Some(PackageScope {
            root_prefix: workspace_relative_path(workspace_root, selected_root)?,
            excluded_prefixes: excluded_roots
                .into_iter()
                .map(|root| workspace_relative_path(workspace_root, root))
                .collect::<Result<Vec<_>, _>>()?,
        })
    } else {
        None
    };

    let excluded_roots = package_scope
        .as_ref()
        .map(|scope| {
            scope
                .excluded_prefixes
                .iter()
                .map(|prefix| workspace_root.join(prefix))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut paths = BTreeSet::new();
    for package_root in package_roots {
        collect_rust_files(&package_root, &excluded_roots, &mut paths)?;
    }
    Ok(WorkspaceFiles {
        paths: paths.into_iter().collect(),
        test_target_roots,
        package_scope,
    })
}

fn package_root(package: &serde_json::Value) -> Result<PathBuf, String> {
    let id = package["id"]
        .as_str()
        .ok_or_else(|| "cargo metadata 中存在没有 id 的 package".to_owned())?;
    let manifest_path = package["manifest_path"]
        .as_str()
        .ok_or_else(|| format!("workspace package {id} 缺少 manifest_path"))?;
    Path::new(manifest_path)
        .parent()
        .ok_or_else(|| format!("无法从 manifest 路径解析 package 目录：{manifest_path}"))?
        .canonicalize()
        .map_err(|error| format!("解析 workspace package {id} 根目录失败：{error}"))
}

fn collect_rust_files(
    directory: &Path,
    excluded_roots: &[PathBuf],
    paths: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    let entries = fs::read_dir(directory)
        .map_err(|error| format!("读取目录 {} 失败：{error}", directory.display()))?;
    for entry in entries {
        let entry = entry.map_err(|error| format!("读取目录项失败：{error}"))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|error| format!("读取文件类型 {} 失败：{error}", path.display()))?;
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            let name = entry.file_name();
            if name == OsStr::new("target")
                || name == OsStr::new(".git")
                || excluded_roots.iter().any(|root| root == &path)
            {
                continue;
            }
            collect_rust_files(&path, excluded_roots, paths)?;
        } else if file_type.is_file() && path.extension() == Some(OsStr::new("rs")) {
            paths.insert(path);
        }
    }
    Ok(())
}

pub(super) fn workspace_relative_path(
    workspace_root: &Path,
    path: &Path,
) -> Result<String, String> {
    let canonical_path = path
        .canonicalize()
        .map_err(|error| format!("解析 Rust 文件路径 {} 失败：{error}", path.display()))?;
    canonical_path
        .strip_prefix(workspace_root)
        .map_err(|_| format!("Rust 文件不在 workspace 内：{}", path.display()))?
        .components()
        .try_fold(String::new(), |mut result, component| {
            let Component::Normal(part) = component else {
                return Err(format!("Rust 文件路径不规范：{}", path.display()));
            };
            if !result.is_empty() {
                result.push('/');
            }
            result.push_str(&part.to_string_lossy());
            Ok(result)
        })
}
