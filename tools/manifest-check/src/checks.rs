use std::path::Path;

use semver::VersionReq;
use toml_edit::{DocumentMut, Item};

use crate::{
    error::CheckError,
    metadata::{Package, WorkspaceMetadata},
};

const DEPENDENCY_SECTIONS: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];

#[derive(Debug, Eq, PartialEq)]
pub(super) struct Finding {
    pub(super) rule: u8,
    pub(super) package: String,
    pub(super) manifest: String,
    pub(super) subject: String,
    pub(super) message: String,
}

pub(super) fn check(workspace: &WorkspaceMetadata) -> Result<Vec<Finding>, CheckError> {
    let root_manifest = workspace.workspace_root.join("Cargo.toml");
    let root_document = read_manifest(&root_manifest)?;
    let mut findings = Vec::new();

    check_workspace_dependencies(
        &root_document,
        &root_manifest,
        &workspace.workspace_root,
        &mut findings,
    )?;

    for package in &workspace.members {
        let document = read_manifest(&package.manifest_path)?;
        check_package_dependencies(&document, package, &workspace.workspace_root, &mut findings)?;
        check_library_bench(&document, package, &workspace.workspace_root, &mut findings);
        check_workspace_lints(&document, package, &workspace.workspace_root, &mut findings);
        check_test_targets(&document, package, &workspace.workspace_root, &mut findings);
    }

    findings.sort_by(|left, right| {
        (left.rule, &left.package, &left.manifest, &left.subject).cmp(&(
            right.rule,
            &right.package,
            &right.manifest,
            &right.subject,
        ))
    });
    Ok(findings)
}

fn read_manifest(path: &Path) -> Result<DocumentMut, CheckError> {
    let source = std::fs::read_to_string(path).map_err(|source| CheckError::ManifestRead {
        path: path.to_owned(),
        source,
    })?;
    source.parse().map_err(|source| CheckError::ManifestParse {
        path: path.to_owned(),
        source,
    })
}

fn check_workspace_dependencies(
    document: &DocumentMut,
    manifest: &Path,
    workspace_root: &Path,
    findings: &mut Vec<Finding>,
) -> Result<(), CheckError> {
    let Some(workspace) = document.get("workspace").and_then(Item::as_table_like) else {
        return Ok(());
    };
    let Some(dependencies) = workspace.get("dependencies") else {
        return Ok(());
    };

    check_dependency_table(
        dependencies,
        "workspace",
        "workspace.dependencies",
        false,
        manifest,
        workspace_root,
        findings,
    )
}

fn check_package_dependencies(
    document: &DocumentMut,
    package: &Package,
    workspace_root: &Path,
    findings: &mut Vec<Finding>,
) -> Result<(), CheckError> {
    for section in DEPENDENCY_SECTIONS {
        if let Some(dependencies) = document.get(section) {
            check_dependency_table(
                dependencies,
                &package.name,
                section,
                true,
                &package.manifest_path,
                workspace_root,
                findings,
            )?;
        }
    }

    if let Some(targets) = document.get("target").and_then(Item::as_table_like) {
        for (selector, target) in targets.iter() {
            for section in DEPENDENCY_SECTIONS {
                if let Some(dependencies) = target
                    .as_table_like()
                    .and_then(|target| target.get(section))
                {
                    let prefix = format!("target.{selector}.{section}");
                    check_dependency_table(
                        dependencies,
                        &package.name,
                        &prefix,
                        true,
                        &package.manifest_path,
                        workspace_root,
                        findings,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn check_dependency_table(
    item: &Item,
    package: &str,
    prefix: &str,
    allow_workspace_reference: bool,
    manifest: &Path,
    workspace_root: &Path,
    findings: &mut Vec<Finding>,
) -> Result<(), CheckError> {
    let Some(dependencies) = item.as_table_like() else {
        return Ok(());
    };

    for (name, dependency) in dependencies.iter() {
        let subject = format!("{prefix}.{name}.version");
        let version = if let Some(version) = dependency.as_str() {
            Some(version)
        } else if let Some(dependency) = dependency.as_table_like() {
            if allow_workspace_reference
                && dependency.get("workspace").and_then(Item::as_bool) == Some(true)
            {
                continue;
            }
            dependency.get("version").and_then(Item::as_str)
        } else {
            None
        };
        let Some(version) = version else {
            continue;
        };

        let requirement =
            VersionReq::parse(version).map_err(|source| CheckError::InvalidVersion {
                package: package.to_owned(),
                dependency: name.to_owned(),
                value: version.to_owned(),
                source,
            })?;
        if !has_full_precision(&requirement) {
            findings.push(Finding {
                rule: 10,
                package: package.to_owned(),
                manifest: display_path(workspace_root, manifest),
                subject,
                message: format!(
                    "版本约束必须显式包含 major、minor、patch，且各比较项都需写满三段；收到 {version:?}"
                ),
            });
        }
    }
    Ok(())
}

fn has_full_precision(requirement: &VersionReq) -> bool {
    !requirement.comparators.is_empty()
        && requirement
            .comparators
            .iter()
            .all(|comparator| comparator.minor.is_some() && comparator.patch.is_some())
}

fn check_library_bench(
    document: &DocumentMut,
    package: &Package,
    workspace_root: &Path,
    findings: &mut Vec<Finding>,
) {
    let has_library = package.targets.iter().any(|target| {
        target
            .kind
            .iter()
            .any(|kind| kind == "lib" || kind == "proc-macro")
    });
    let has_bench = package
        .targets
        .iter()
        .any(|target| target.kind.iter().any(|kind| kind == "bench"));
    if !has_library || !has_bench {
        return;
    }

    let bench_disabled = document
        .get("lib")
        .and_then(Item::as_table_like)
        .and_then(|lib| lib.get("bench"))
        .and_then(Item::as_bool)
        == Some(false);
    if !bench_disabled {
        findings.push(Finding {
            rule: 11,
            package: package.name.clone(),
            manifest: display_path(workspace_root, &package.manifest_path),
            subject: "lib.bench".to_owned(),
            message: "同时定义 library 与独立 bench target 时需显式设置为 false".to_owned(),
        });
    }
}

fn check_workspace_lints(
    document: &DocumentMut,
    package: &Package,
    workspace_root: &Path,
    findings: &mut Vec<Finding>,
) {
    let inherits_workspace = document
        .get("lints")
        .and_then(Item::as_table_like)
        .and_then(|lints| lints.get("workspace"))
        .and_then(Item::as_bool)
        == Some(true);
    if !inherits_workspace {
        findings.push(Finding {
            rule: 12,
            package: package.name.clone(),
            manifest: display_path(workspace_root, &package.manifest_path),
            subject: "lints.workspace".to_owned(),
            message: "workspace package 需设置为 true".to_owned(),
        });
    }
}

fn check_test_targets(
    document: &DocumentMut,
    package: &Package,
    workspace_root: &Path,
    findings: &mut Vec<Finding>,
) {
    let manifest_directory = package
        .manifest_path
        .parent()
        .unwrap_or_else(|| Path::new(""));
    for target in package
        .targets
        .iter()
        .filter(|target| target.kind.iter().any(|kind| kind == "test"))
    {
        let relative_path = target.src_path.strip_prefix(manifest_directory).ok();
        let single_file = Path::new("tests").join(format!("{}.rs", target.name));
        let multi_file = Path::new("tests").join(&target.name).join("mod.rs");
        let subject = format!("test.{}.path", target.name);
        let manifest = display_path(workspace_root, &package.manifest_path);

        if relative_path == Some(single_file.as_path()) {
            continue;
        }
        if relative_path == Some(multi_file.as_path()) {
            if is_explicit_test_target(document, &target.name, &multi_file) {
                continue;
            }
            findings.push(Finding {
                rule: 21,
                package: package.name.clone(),
                manifest,
                subject,
                message: format!(
                    "多文件测试入口 {} 需在 [[test]] 中显式登记相同的 name 与 path",
                    display_relative_path(&multi_file)
                ),
            });
            continue;
        }

        let actual_path = relative_path.map_or_else(
            || display_relative_path(&target.src_path),
            display_relative_path,
        );
        findings.push(Finding {
            rule: 21,
            package: package.name.clone(),
            manifest,
            subject,
            message: format!(
                "测试 target {} 的入口为 {actual_path:?}；应使用 {} 或 {}",
                target.name,
                display_relative_path(&single_file),
                display_relative_path(&multi_file)
            ),
        });
    }
}

fn is_explicit_test_target(document: &DocumentMut, name: &str, path: &Path) -> bool {
    document
        .get("test")
        .and_then(Item::as_array_of_tables)
        .is_some_and(|tests| {
            tests.iter().any(|test| {
                test.get("name").and_then(Item::as_str) == Some(name)
                    && test
                        .get("path")
                        .and_then(Item::as_str)
                        .is_some_and(|registered| Path::new(registered) == path)
            })
        })
}

fn display_path(workspace_root: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(workspace_root).unwrap_or(path);
    display_relative_path(relative)
}

fn display_relative_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;
    use crate::metadata::Target;

    // 版本精度规则依赖每个 comparator 都显式包含 minor 与 patch。
    #[test]
    fn version_requirements_must_include_all_three_components() {
        for value in ["*", "1", "1.2", ">=1.2, <2", "1.2.3, <2"] {
            let requirement = VersionReq::parse(value).unwrap();
            assert!(!has_full_precision(&requirement), "{value}");
        }

        for value in ["1.2.3", ">=1.2.3, <2.0.0", "1.2.3-alpha.1"] {
            let requirement = VersionReq::parse(value).unwrap();
            assert!(has_full_precision(&requirement), "{value}");
        }
    }

    // 正常继承、完整版本与显式多文件入口同时满足时不产生诊断。
    #[test]
    fn accepts_valid_workspace_manifest_rules() {
        let temp = TempDir::new().unwrap();
        let package = fixture(
            &temp,
            "[workspace]\nmembers = [\"crates/sample\"]\n\
             [workspace.dependencies]\nshared = \"1.2.3\"\n",
            "[package]\nname = \"sample\"\nversion = \"0.1.0\"\n\
             [lib]\nbench = false\n\
             [lints]\nworkspace = true\n\
             [dependencies]\nshared = { workspace = true }\npath-only = { path = \"../../local\" }\n\
             [target.'cfg(windows)'.dependencies]\nwindows-only = \"1.2.3\"\n\
             [[test]]\nname = \"contracts\"\npath = \"tests/contracts/mod.rs\"\n",
            vec![
                target(&temp, "sample", &["lib"], "crates/sample/src/lib.rs"),
                target(
                    &temp,
                    "sample",
                    &["bench"],
                    "crates/sample/benches/sample.rs",
                ),
                target(
                    &temp,
                    "contracts",
                    &["test"],
                    "crates/sample/tests/contracts/mod.rs",
                ),
            ],
        );
        let support = temp.path().join("crates/sample/tests/support/mod.rs");
        fs::create_dir_all(support.parent().unwrap()).unwrap();
        fs::write(support, "").unwrap();

        assert!(check(&package).unwrap().is_empty());
    }

    // 每个违规依赖和目标都产生可定位诊断，缺失的规则不会被互相掩盖。
    #[test]
    fn reports_version_bench_lint_and_test_layout_violations() {
        let temp = TempDir::new().unwrap();
        let workspace = fixture(
            &temp,
            "[workspace]\nmembers = [\"crates/sample\"]\n\
             [workspace.dependencies]\nshared = \"1.2\"\n",
            "[package]\nname = \"sample\"\nversion = \"0.1.0\"\n\
             [lib]\nbench = true\n\
             [dependencies]\nlocal = \"1\"\n\
             [target.'cfg(windows)'.dev-dependencies]\nwindows-only = \"1.2\"\n\
             [[test]]\nname = \"other\"\npath = \"tests/contracts/mod.rs\"\n",
            vec![
                target(&temp, "sample", &["lib"], "crates/sample/src/lib.rs"),
                target(
                    &temp,
                    "sample",
                    &["bench"],
                    "crates/sample/benches/sample.rs",
                ),
                target(
                    &temp,
                    "contracts",
                    &["test"],
                    "crates/sample/tests/contracts/mod.rs",
                ),
            ],
        );

        let findings = check(&workspace).unwrap();
        let rules: Vec<_> = findings.iter().map(|finding| finding.rule).collect();
        assert_eq!(rules, [10, 10, 10, 11, 12, 21]);
        assert!(
            findings
                .iter()
                .any(|finding| finding.subject == "workspace.dependencies.shared.version")
        );
        assert!(findings.iter().any(|finding| finding.subject
            == "target.cfg(windows).dev-dependencies.windows-only.version"));
        assert!(
            findings
                .iter()
                .any(|finding| finding.subject == "test.contracts.path")
        );
    }

    // 单 package 模式仍检查 workspace 根依赖版本规则。
    #[test]
    fn package_scoped_checks_keep_workspace_dependency_findings() {
        let temp = TempDir::new().unwrap();
        let package = fixture(
            &temp,
            "[workspace]\nmembers = [\"crates/sample\"]\n\
             [workspace.dependencies]\nshared = \"1.2\"\n",
            "[package]\nname = \"sample\"\nversion = \"0.1.0\"\n\
             [dependencies]\nshared = { workspace = true }\n\
             [lints]\nworkspace = true\n",
            vec![target(
                &temp,
                "sample",
                &["lib"],
                "crates/sample/src/lib.rs",
            )],
        );

        let findings = check(&package).unwrap();

        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].subject, "workspace.dependencies.shared.version");
    }

    fn fixture(
        temp: &TempDir,
        root_manifest: &str,
        package_manifest: &str,
        targets: Vec<Target>,
    ) -> WorkspaceMetadata {
        let package_directory = temp.path().join("crates/sample");
        fs::create_dir_all(&package_directory).unwrap();
        fs::write(temp.path().join("Cargo.toml"), root_manifest).unwrap();
        let manifest_path = package_directory.join("Cargo.toml");
        fs::write(&manifest_path, package_manifest).unwrap();
        WorkspaceMetadata {
            workspace_root: temp.path().to_owned(),
            members: vec![Package {
                name: "sample".to_owned(),
                manifest_path,
                targets,
            }],
        }
    }

    fn target(temp: &TempDir, name: &str, kind: &[&str], relative_path: &str) -> Target {
        Target {
            name: name.to_owned(),
            kind: kind.iter().map(|kind| (*kind).to_owned()).collect(),
            src_path: temp.path().join(relative_path),
        }
    }
}
