use std::{ffi::OsString, process::ExitCode};

use crate::{checks, metadata};

const USAGE: &str = "manifest-check [-p|--package <workspace-package>]";

#[derive(Debug, Eq, PartialEq)]
enum Invocation {
    Help,
    Check(Option<String>),
}

pub(super) fn run(args: &[OsString]) -> Result<ExitCode, crate::error::CheckError> {
    let Invocation::Check(package) = parse(args)? else {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    };
    let workspace = metadata::load(package.as_deref())?;
    let findings = checks::check(&workspace)?;

    if findings.is_empty() {
        if let Some(package) = package {
            println!("Cargo 清单检查通过：检查 workspace 共享依赖规则与 package {package}");
        } else {
            println!(
                "Cargo 清单检查通过：检查 {} 个 workspace package",
                workspace.members.len()
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    for finding in &findings {
        eprintln!(
            "规则 {} | {} | {} | {}：{}",
            finding.rule, finding.package, finding.manifest, finding.subject, finding.message
        );
    }
    eprintln!("共发现 {} 项 Cargo 清单问题", findings.len());
    Ok(ExitCode::FAILURE)
}

fn parse(args: &[OsString]) -> Result<Invocation, crate::error::CheckError> {
    match args {
        [] => Ok(Invocation::Check(None)),
        [flag] if flag == "--help" || flag == "-h" => Ok(Invocation::Help),
        [flag, package] if flag == "-p" || flag == "--package" => {
            let package = package
                .to_str()
                .filter(|package| !package.is_empty() && !package.starts_with('-'))
                .ok_or(crate::error::CheckError::InvalidArguments(USAGE))?;
            Ok(Invocation::Check(Some(package.to_owned())))
        }
        _ => Err(crate::error::CheckError::InvalidArguments(USAGE)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // package 筛选支持短长选项，默认模式不指定 package。
    #[test]
    fn parses_workspace_and_package_invocations() {
        assert_eq!(parse(&[]).unwrap(), Invocation::Check(None));
        for flag in ["-p", "--package"] {
            assert_eq!(
                parse(&[flag.into(), "space".into()]).unwrap(),
                Invocation::Check(Some("space".to_owned()))
            );
        }
        assert_eq!(parse(&["--help".into()]).unwrap(), Invocation::Help);
    }

    // package 参数缺失、重复或未知时应拒绝运行。
    #[test]
    fn rejects_malformed_package_invocations() {
        assert!(parse(&["-p".into()]).is_err());
        assert!(parse(&["--package".into(), "-h".into()]).is_err());
        assert!(parse(&["-p".into(), "space".into(), "-p".into(), "mesh".into()]).is_err());
        assert!(parse(&["--unknown".into()]).is_err());
    }
}
