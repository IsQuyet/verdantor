use std::{
    path::{Path, PathBuf},
    process::Command,
};

use super::identity::Repository;
use crate::error::TaskError;

pub(super) struct Snapshot {
    pub(super) root: PathBuf,
    pub(super) repository: Repository,
    pub(super) head: String,
    pub(super) branch: Option<String>,
    pub(super) dirty: bool,
}

pub(super) fn collect(directory: &Path) -> Result<Snapshot, TaskError> {
    let root = line(directory, &["rev-parse", "--show-toplevel"])?;
    let root = PathBuf::from(root);
    let repository = Repository::from_remote(&line(&root, &["remote", "get-url", "origin"])?)?;
    let head = line(&root, &["rev-parse", "--verify", "HEAD"])?;
    if !matches!(head.len(), 40 | 64) || !head.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(TaskError::Issue("Git HEAD 返回无效对象 ID".into()));
    }
    let branch = line(&root, &["rev-parse", "--abbrev-ref", "HEAD"])?;
    let branch = if branch == "HEAD" { None } else { Some(branch) };
    let status = git(
        &root,
        &["status", "--porcelain=v1", "-z", "--untracked-files=normal"],
    )?;
    Ok(Snapshot {
        root,
        repository,
        head,
        branch,
        dirty: !status.is_empty(),
    })
}

fn line(directory: &Path, args: &[&str]) -> Result<String, TaskError> {
    let output = git(directory, args)?;
    let text = String::from_utf8(output)
        .map_err(|error| TaskError::Issue(format!("Git 文本并非 UTF-8：{error}")))?;
    let line = text.trim_end_matches(['\n', '\r']);
    if line.trim().is_empty() || line.contains(['\n', '\r', '\0']) {
        return Err(TaskError::Issue("Git 应返回单行非空结果".into()));
    }
    Ok(line.into())
}

fn git(directory: &Path, args: &[&str]) -> Result<Vec<u8>, TaskError> {
    let output = Command::new("git")
        .current_dir(directory)
        .args(args)
        .output()
        .map_err(|error| TaskError::Issue(format!("启动 Git 失败：{error}")))?;
    if !output.status.success() {
        return Err(TaskError::Issue(format!(
            "Git {} 失败（{}）：{}",
            args.join(" "),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(output.stdout)
}
