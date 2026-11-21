use std::process::ExitCode;

use crate::{checks, metadata};

pub(super) fn run() -> Result<ExitCode, crate::error::CheckError> {
    let workspace = metadata::load()?;
    let findings = checks::check(&workspace)?;

    if findings.is_empty() {
        println!(
            "Cargo 清单检查通过：检查 {} 个 workspace package",
            workspace.members.len()
        );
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
