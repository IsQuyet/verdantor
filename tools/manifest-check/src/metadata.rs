use std::{collections::HashSet, path::PathBuf, process::Command};

use serde::Deserialize;

use crate::error::CheckError;

#[derive(Debug)]
pub(super) struct WorkspaceMetadata {
    pub(super) workspace_root: PathBuf,
    pub(super) members: Vec<Package>,
}

#[derive(Debug)]
pub(super) struct Package {
    pub(super) name: String,
    pub(super) manifest_path: PathBuf,
    pub(super) targets: Vec<Target>,
}

#[derive(Debug)]
pub(super) struct Target {
    pub(super) name: String,
    pub(super) kind: Vec<String>,
    pub(super) src_path: PathBuf,
}

#[derive(Deserialize)]
struct MetadataOutput {
    workspace_root: PathBuf,
    workspace_members: Vec<String>,
    packages: Vec<MetadataPackage>,
}

#[derive(Deserialize)]
struct MetadataPackage {
    id: String,
    name: String,
    manifest_path: PathBuf,
    targets: Vec<MetadataTarget>,
}

#[derive(Deserialize)]
struct MetadataTarget {
    name: String,
    kind: Vec<String>,
    src_path: PathBuf,
}

pub(super) fn load(package: Option<&str>) -> Result<WorkspaceMetadata, CheckError> {
    let output = Command::new("cargo")
        .args(["metadata", "--format-version=1", "--no-deps", "--locked"])
        .output()
        .map_err(CheckError::MetadataCommand)?;
    if !output.status.success() {
        return Err(CheckError::MetadataFailed {
            status: output.status,
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }

    let metadata: MetadataOutput =
        serde_json::from_slice(&output.stdout).map_err(CheckError::MetadataJson)?;
    let mut workspace = into_workspace(metadata)?;
    if let Some(package) = package {
        select_package(&mut workspace, package)?;
    }
    Ok(workspace)
}

fn into_workspace(metadata: MetadataOutput) -> Result<WorkspaceMetadata, CheckError> {
    let MetadataOutput {
        workspace_root,
        workspace_members,
        packages,
    } = metadata;
    let mut member_ids: HashSet<_> = workspace_members.into_iter().collect();
    let mut members = Vec::with_capacity(member_ids.len());

    for package in packages {
        if member_ids.remove(&package.id) {
            members.push(Package {
                name: package.name,
                manifest_path: package.manifest_path,
                targets: package
                    .targets
                    .into_iter()
                    .map(|target| Target {
                        name: target.name,
                        kind: target.kind,
                        src_path: target.src_path,
                    })
                    .collect(),
            });
        }
    }

    if let Some(id) = member_ids.into_iter().next() {
        return Err(CheckError::WorkspaceMemberMissing(id));
    }

    members.sort_by(|left, right| left.manifest_path.cmp(&right.manifest_path));
    Ok(WorkspaceMetadata {
        workspace_root,
        members,
    })
}

fn select_package(workspace: &mut WorkspaceMetadata, selected: &str) -> Result<(), CheckError> {
    let matching = workspace
        .members
        .iter()
        .filter(|package| package.name == selected)
        .count();
    match matching {
        0 => Err(CheckError::UnknownWorkspacePackage(selected.to_owned())),
        1 => {
            workspace.members.retain(|package| package.name == selected);
            Ok(())
        }
        _ => Err(CheckError::AmbiguousWorkspacePackage(selected.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Workspace 成员按 metadata 的身份筛选，依赖包不会进入检查集合。
    #[test]
    fn selects_only_declared_workspace_members() {
        let json = r#"{
            "workspace_root": "/repo",
            "workspace_members": ["member-id"],
            "packages": [
                {
                    "id": "dependency-id",
                    "name": "external",
                    "manifest_path": "/cache/external/Cargo.toml",
                    "targets": []
                },
                {
                    "id": "member-id",
                    "name": "member",
                    "manifest_path": "/repo/crates/member/Cargo.toml",
                    "targets": [
                        {
                            "name": "contracts",
                            "kind": ["test"],
                            "src_path": "/repo/crates/member/tests/contracts/mod.rs"
                        }
                    ]
                }
            ]
        }"#;
        let metadata: MetadataOutput = serde_json::from_str(json).unwrap();
        let workspace = into_workspace(metadata).unwrap();

        assert_eq!(workspace.members.len(), 1);
        assert_eq!(workspace.members[0].name, "member");
        assert_eq!(workspace.members[0].targets[0].kind, ["test".to_owned()]);
        assert!(
            workspace.members[0].targets[0]
                .src_path
                .ends_with("tests/contracts/mod.rs")
        );
    }

    // workspace_members 中缺失的 package 身份必须成为输入故障，不能静默漏检。
    #[test]
    fn reports_workspace_member_ids_missing_from_packages() {
        let json = r#"{
            "workspace_root": "/repo",
            "workspace_members": ["missing-id"],
            "packages": []
        }"#;
        let metadata: MetadataOutput = serde_json::from_str(json).unwrap();

        assert!(matches!(
            into_workspace(metadata),
            Err(CheckError::WorkspaceMemberMissing(id)) if id == "missing-id"
        ));
    }

    // package 过滤保留唯一匹配项，并拒绝未知或重名选择。
    #[test]
    fn filters_members_by_unique_package_name() {
        let mut workspace =
            workspace_with_names(&[("space", "crates/space"), ("mesh", "crates/mesh")]);
        select_package(&mut workspace, "space").unwrap();
        assert_eq!(workspace.members.len(), 1);
        assert_eq!(workspace.members[0].name, "space");

        let mut workspace = workspace_with_names(&[("space", "crates/space")]);
        assert!(matches!(
            select_package(&mut workspace, "missing"),
            Err(CheckError::UnknownWorkspacePackage(name)) if name == "missing"
        ));

        let mut workspace =
            workspace_with_names(&[("space", "crates/space-a"), ("space", "crates/space-b")]);
        assert!(matches!(
            select_package(&mut workspace, "space"),
            Err(CheckError::AmbiguousWorkspacePackage(name)) if name == "space"
        ));
    }

    fn workspace_with_names(packages: &[(&str, &str)]) -> WorkspaceMetadata {
        WorkspaceMetadata {
            workspace_root: PathBuf::from("/repo"),
            members: packages
                .iter()
                .map(|(name, directory)| Package {
                    name: (*name).to_owned(),
                    manifest_path: PathBuf::from("/repo").join(directory).join("Cargo.toml"),
                    targets: Vec::new(),
                })
                .collect(),
        }
    }
}
