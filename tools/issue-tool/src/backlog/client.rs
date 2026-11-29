use std::path::Path;
use std::process::Command;

use serde::Deserialize;

use super::setup;
use crate::error::IssueError;
use crate::form;
use crate::identity::BacklogId;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct View {
    schema_version: u32,
    kind: String,
    task: Task,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Task {
    id: String,
    pub(super) title: String,
    #[serde(rename = "type")]
    pub(super) issue_type: Option<String>,
    pub(super) description: String,
    pub(super) created_at: String,
    pub(super) archived: bool,
}

pub(super) fn view(root: &Path, id: &BacklogId) -> Result<Task, IssueError> {
    setup::require_link(root)?;
    let output = Command::new("backlog")
        .current_dir(root)
        .env_remove("BACKLOG_CWD")
        .args(["task", "view", id.as_str(), "--json"])
        .output()
        .map_err(|error| IssueError::Issue(format!("启动 Backlog CLI 失败：{error}")))?;
    if !output.status.success() {
        return Err(IssueError::Issue(format!(
            "Backlog 读取 {} 失败（{}）：{}",
            id.as_str(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let view: View = serde_json::from_slice(&output.stdout)
        .map_err(|error| IssueError::Issue(format!("Backlog 任务 JSON 无效：{error}")))?;
    if view.schema_version != 1
        || view.kind != "task-view"
        || BacklogId::parse(&view.task.id)? != *id
    {
        return Err(IssueError::Issue(
            "Backlog 返回了不同的任务或不支持的视图版本".into(),
        ));
    }
    form::single_line(&view.task.created_at, "Backlog createdAt")?;
    Ok(view.task)
}
