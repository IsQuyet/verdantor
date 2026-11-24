use std::fmt::Write;

use super::model::Draft;
use crate::{
    error::TaskError,
    issues::input::{Input, escape_label},
};

pub(super) const INDEX_MARKER: &str = "<!-- xtask issue index -->\n";

pub(super) fn marker(draft: &Draft) -> String {
    format!("<!-- xtask issue draft {} -->\n", draft.id)
}

pub(super) fn markdown(draft: &Draft, input: &Input, body: &str) -> String {
    format!(
        "{}# {}\n\nType：{}\n\n{}",
        marker(draft),
        escape_label(&input.title),
        escape_label(&input.issue_type),
        body
    )
}

pub(super) fn index(entries: &[(Draft, Input, String)]) -> Result<String, TaskError> {
    let mut output = format!(
        "{INDEX_MARKER}# 本地 Issue 草稿\n\n| ID | 完整标题 | Type | JSON |\n| --- | --- | --- | --- |\n"
    );
    for (draft, input, _) in entries {
        let stem = &draft.file_stem;
        writeln!(
            output,
            "| `{stem}` | [{}]({stem}.md) | {} | [JSON]({stem}.json) |",
            escape_label(&input.title),
            escape_label(&input.issue_type)
        )
        .map_err(|error| TaskError::Issue(format!("生成索引内容失败：{error}")))?;
    }
    Ok(output)
}
