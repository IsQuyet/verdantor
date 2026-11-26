use std::{
    path::{Path, PathBuf},
    process::Command,
};

use super::identity::Repository;
use crate::error::TaskError;

pub(super) fn root(directory: &Path) -> Result<PathBuf, TaskError> {
    line(directory, &["rev-parse", "--show-toplevel"]).map(PathBuf::from)
}

pub(super) fn common_dir(directory: &Path) -> Result<PathBuf, TaskError> {
    let path = PathBuf::from(line(
        directory,
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
    )?);
    if !path.is_absolute() {
        return Err(TaskError::Issue(
            "Git common-dir 未返回绝对路径，未写入暂记".into(),
        ));
    }
    Ok(path)
}

pub(super) fn repository(root: &Path) -> Result<Repository, TaskError> {
    Repository::from_remote(&line(root, &["remote", "get-url", "origin"])?)
}

pub(super) fn head(root: &Path) -> Result<String, TaskError> {
    let head = line(root, &["rev-parse", "--verify", "HEAD"])?;
    if !is_full_commit_hash(&head) {
        return Err(TaskError::Issue("Git HEAD 返回无效对象 ID".into()));
    }
    Ok(head)
}

pub(super) fn commit(root: &Path, provided: &str) -> Result<String, TaskError> {
    if !is_full_commit_hash(provided) {
        return Err(TaskError::Issue(
            "commit 模式要求在 version 中填写完整 40 位或 64 位提交哈希".into(),
        ));
    }
    let query = format!("{provided}^{{commit}}");
    let resolved = line(root, &["rev-parse", "--verify", "--quiet", &query])?;
    if !is_full_commit_hash(&resolved) || !resolved.eq_ignore_ascii_case(provided) {
        return Err(TaskError::Issue(format!(
            "本地仓库中未找到对应提交：{provided}"
        )));
    }
    Ok(resolved)
}

pub(super) fn is_full_commit_hash(value: &str) -> bool {
    matches!(value.len(), 40 | 64) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

pub(super) fn commit_title(root: &Path, commit: &str) -> Result<String, TaskError> {
    line(
        root,
        &[
            "show",
            "--no-patch",
            "--encoding=UTF-8",
            "--format=%s",
            commit,
            "--",
        ],
    )
}

fn line(directory: &Path, args: &[&str]) -> Result<String, TaskError> {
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
    let text = String::from_utf8(output.stdout)
        .map_err(|error| TaskError::Issue(format!("Git 文本并非 UTF-8：{error}")))?;
    let line = text.trim_end_matches(['\n', '\r']);
    if line.trim().is_empty() || line.contains(['\n', '\r', '\0']) {
        return Err(TaskError::Issue("Git 应返回单行非空结果".into()));
    }
    Ok(line.into())
}
