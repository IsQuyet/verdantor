use std::fmt::Write;

use super::{
    model::{Draft, DraftStatus, UNKNOWN},
    time,
};
use crate::{
    error::TaskError,
    issues::input::{Input, escape_label},
};

pub(super) const INDEX_MARKER: &str = "<!-- xtask issue index -->\n";

pub(super) fn marker(draft: &Draft) -> String {
    format!("<!-- xtask issue draft {} -->\n", draft.id)
}

pub(super) fn markdown(draft: &Draft, input: &Input, body: &str) -> String {
    let discoverer = inline_text(&draft.local.discoverer);
    let mut header = match &draft.status {
        DraftStatus::Open => format!(
            "状态：Open | 发现者：{discoverer} | 创建：{} | 更新：{}",
            time::display_second(&draft.created_at),
            time::display_second(&draft.updated_at),
        ),
        DraftStatus::Closed {
            closed_at,
            resolution,
        } => format!(
            "状态：Closed | 发现者：{discoverer} | 创建：{} | 关闭：{}\n\n> 解决结论：{}",
            time::display_second(&draft.created_at),
            time::display_second(closed_at),
            inline_text(resolution),
        ),
    };
    if draft.local.recovery != UNKNOWN {
        let _ = write!(
            header,
            "\n\n> 本地恢复线索：{}",
            inline_text(&draft.local.recovery)
        );
    }
    format!(
        "{}# {}\n\nType：{}\n\n{header}\n\n{}",
        marker(draft),
        escape_label(&input.title),
        escape_label(&input.issue_type),
        body
    )
}

pub(super) fn index(entries: &[(Draft, Input, String)]) -> Result<String, TaskError> {
    let mut open = entries
        .iter()
        .filter(|(draft, _, _)| !draft.is_closed())
        .collect::<Vec<_>>();
    open.sort_by(|left, right| {
        right
            .0
            .created_at
            .cmp(&left.0.created_at)
            .then_with(|| left.0.file_stem.cmp(&right.0.file_stem))
    });

    let mut closed = entries
        .iter()
        .filter_map(|(draft, input, _)| match &draft.status {
            DraftStatus::Closed {
                closed_at,
                resolution,
            } => Some((draft, input, closed_at.as_str(), resolution.as_str())),
            DraftStatus::Open => None,
        })
        .collect::<Vec<_>>();
    closed.sort_by(|left, right| {
        right
            .2
            .cmp(left.2)
            .then_with(|| right.0.created_at.cmp(&left.0.created_at))
            .then_with(|| left.0.file_stem.cmp(&right.0.file_stem))
    });

    let mut output = format!("{INDEX_MARKER}# 本地 Issue 草稿\n\n");
    writeln!(output, "## 未解决（{}）\n", open.len())
        .map_err(|error| TaskError::Issue(format!("生成索引内容失败：{error}")))?;
    if open.is_empty() {
        output.push_str("_暂无_\n\n");
    } else {
        output.push_str(
            "| ID | 创建时间 | 发现者 | 完整标题 | Type | JSON |\n| --- | --- | --- | --- | --- | --- |\n",
        );
        for (draft, input, _) in &open {
            let stem = &draft.file_stem;
            writeln!(
                output,
                "| `{stem}` | {} | {} | [{}]({stem}.md) | {} | [JSON]({stem}.json) |",
                time::display_minute(&draft.created_at),
                escape_label(&inline_text(&draft.local.discoverer)),
                escape_label(&input.title),
                escape_label(&input.issue_type),
            )
            .map_err(|error| TaskError::Issue(format!("生成索引内容失败：{error}")))?;
        }
        output.push('\n');
    }

    writeln!(output, "## 已关闭留档（{}）\n", closed.len())
        .map_err(|error| TaskError::Issue(format!("生成索引内容失败：{error}")))?;
    if closed.is_empty() {
        output.push_str("_暂无_\n");
    } else {
        output.push_str(
            "| ID | 关闭时间 | 发现者 | 完整标题 | Type | 解决结论 | JSON |\n| --- | --- | --- | --- | --- | --- | --- |\n",
        );
        for (draft, input, closed_at, resolution) in &closed {
            let stem = &draft.file_stem;
            writeln!(
                output,
                "| `{stem}` | {} | {} | [{}]({stem}.md) | {} | {} | [JSON]({stem}.json) |",
                time::display_minute(closed_at),
                escape_label(&inline_text(&draft.local.discoverer)),
                escape_label(&input.title),
                escape_label(&input.issue_type),
                escape_label(&inline_text(resolution)),
            )
            .map_err(|error| TaskError::Issue(format!("生成索引内容失败：{error}")))?;
        }
    }
    Ok(output)
}

fn inline_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
