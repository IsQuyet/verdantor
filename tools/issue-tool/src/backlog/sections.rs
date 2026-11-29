use std::collections::BTreeMap;
use std::ops::Range;

use pulldown_cmark::{Event, HeadingLevel, Parser, Tag};

use crate::error::IssueError;
use crate::form::Form;
use crate::input::Fields;
use crate::version::VersionMode;

pub(super) fn template(form: &Form) -> String {
    let mut markdown = String::new();
    for field in &form.body {
        markdown.push_str("## ");
        markdown.push_str(&field.attributes.label);
        markdown.push_str("\n\n");
    }
    markdown
}

pub(super) fn public_fields(
    form: &Form,
    title: &str,
    issue_type: &str,
    markdown: &str,
) -> Result<(Fields, VersionMode), IssueError> {
    let mut sections = BTreeMap::from([
        ("title".to_owned(), title.to_owned()),
        ("type".to_owned(), public_type(issue_type)?.to_owned()),
    ]);
    let ranges = headings(markdown)?;
    let prefix_end = ranges.first().map_or(markdown.len(), |range| range.start);
    if !markdown[..prefix_end].trim().is_empty() {
        return Err(IssueError::Issue(
            "Backlog 描述须从公开表单章节开始；可用 issue backlog template 生成章节".into(),
        ));
    }
    for (i, range) in ranges.iter().enumerate() {
        let label = markdown[range.clone()]
            .trim_end()
            .strip_prefix("## ")
            .ok_or_else(|| IssueError::Issue("公开章节使用单行 `## 表单标签` 标题".into()))?;
        let field = form
            .body
            .iter()
            .find(|field| field.attributes.label == label)
            .ok_or_else(|| {
                IssueError::Issue(format!(
                    "表单没有章节 {label}；私有信息请放在 Backlog 评论等独立区域"
                ))
            })?;
        let end = ranges.get(i + 1).map_or(markdown.len(), |next| next.start);
        let value = markdown[range.end..end].trim_matches(['\r', '\n']);
        let value = if value.trim().is_empty() { "" } else { value };
        if sections.insert(field.id.clone(), value.into()).is_some() {
            return Err(IssueError::Issue(format!("Backlog 公开章节重复：{label}")));
        }
    }
    let mode = match sections.get_mut("version") {
        None => VersionMode::None,
        Some(value) => {
            let (mode, parsed) = parse_version(value)?;
            *value = parsed.into();
            mode
        }
    };
    Ok((Fields::from_map(sections), mode))
}

fn headings(markdown: &str) -> Result<Vec<Range<usize>>, IssueError> {
    let mut depth = 0;
    let mut result = Vec::new();
    for (event, span) in Parser::new(markdown).into_offset_iter() {
        match event {
            Event::Start(tag) => {
                if depth == 0
                    && let Tag::Heading { level, .. } = tag
                {
                    match level {
                        HeadingLevel::H1 => {
                            return Err(IssueError::Issue(
                                "Backlog 描述的公开章节使用二级标题；章节内可用三级或更深标题"
                                    .into(),
                            ));
                        }
                        HeadingLevel::H2 => result.push(span),
                        _ => {}
                    }
                }
                depth += 1;
            }
            Event::End(_) => depth -= 1,
            _ => {}
        }
    }
    Ok(result)
}

fn public_type(value: &str) -> Result<&'static str, IssueError> {
    match value {
        "bug" => Ok("Bug"),
        "feature" => Ok("Feature"),
        "task" => Ok("Task"),
        _ => Err(IssueError::Issue(
            "公开事项的 Backlog Type 请选 bug、feature 或 task".into(),
        )),
    }
}

fn parse_version(value: &str) -> Result<(VersionMode, &str), IssueError> {
    use crate::git;

    if value.is_empty() {
        return Ok((VersionMode::None, value));
    }
    if let Some(hash) = value.strip_prefix("commit: ")
        && git::is_full_commit_hash(hash)
    {
        return Ok((VersionMode::Commit, hash));
    }
    if let Some(actual) = value.strip_prefix("actual: ")
        && !actual.trim().is_empty()
    {
        return Ok((VersionMode::Actual, actual));
    }
    Err(IssueError::Issue(
        "相关版本请填写 `commit: <完整提交哈希>` 或 `actual: <程序版本>`，无版本时留空".into(),
    ))
}
