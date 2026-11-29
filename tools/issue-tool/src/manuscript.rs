use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use serde::Deserialize;

use crate::error::IssueError;
use crate::form::{self, Form};
use crate::identity::ManuscriptId;
use crate::sections;

const DESCRIPTION: &str = "## Description";
const BEGIN: &str = "<!-- SECTION:DESCRIPTION:BEGIN -->";
const END: &str = "<!-- SECTION:DESCRIPTION:END -->";

#[derive(Deserialize)]
struct PublicHeader {
    title: String,
    #[serde(rename = "type")]
    issue_type: String,
    priority: Option<String>,
}

#[derive(Deserialize)]
struct IdentityHeader {
    id: String,
    created_date: Option<String>,
}

pub(super) struct Document {
    path: PathBuf,
    markdown: String,
}

pub(super) struct PublicDraft<'a> {
    pub(super) title: String,
    pub(super) issue_type: String,
    pub(super) priority: Option<String>,
    pub(super) description: &'a str,
}

pub(super) struct PublicationIdentity {
    pub(super) id: ManuscriptId,
    pub(super) created_at: String,
}

pub(super) fn template(form: &Form) -> String {
    format!(
        "---\nid: {}\ntitle: ''\ntype: task\npriority: ''\n---\n\n{DESCRIPTION}\n\n{BEGIN}\n{}{END}\n\n## 本地记录\n\n",
        ManuscriptId::new().as_str(),
        sections::template(form)
    )
}

impl Document {
    pub(super) fn read(path: &Path) -> Result<Self, IssueError> {
        let markdown = fs::read_to_string(path).map_err(|error| {
            IssueError::Issue(format!("读取事项文稿 {} 失败：{error}", path.display()))
        })?;
        Ok(Self {
            path: path.into(),
            markdown,
        })
    }

    pub(super) fn public_draft(&self) -> Result<PublicDraft<'_>, IssueError> {
        self.parts()
            .and_then(|(yaml, content)| public_draft(yaml, content))
            .map_err(|error| self.invalid(&error))
    }

    pub(super) fn publication_identity(&self) -> Result<PublicationIdentity, IssueError> {
        self.parts()
            .and_then(|(yaml, _)| publication_identity(yaml))
            .map_err(|error| self.invalid(&error))
    }

    fn parts(&self) -> Result<(&str, &str), IssueError> {
        frontmatter(self.markdown.trim_start_matches('\u{feff}'))
    }

    fn invalid(&self, error: &IssueError) -> IssueError {
        IssueError::Issue(format!("事项文稿 {} 无效：{error}", self.path.display()))
    }
}

fn public_draft<'a>(yaml: &str, content: &'a str) -> Result<PublicDraft<'a>, IssueError> {
    let header: PublicHeader = serde_saphyr::from_str(yaml).map_err(|_| {
        IssueError::Issue("公开字段的 YAML 无效，请检查 title、type 和 priority".into())
    })?;
    let priority = header.priority.filter(|value| !value.trim().is_empty());
    if let Some(value) = &priority {
        form::single_line(value, "priority")?;
    }
    Ok(PublicDraft {
        title: header.title,
        issue_type: header.issue_type,
        priority,
        description: description(content)?,
    })
}

fn publication_identity(yaml: &str) -> Result<PublicationIdentity, IssueError> {
    let header: IdentityHeader = serde_saphyr::from_str(yaml)
        .map_err(|_| IssueError::Issue("发布身份的 YAML 无效，请检查 id 和 created_date".into()))?;
    let id = ManuscriptId::parse(&header.id)?;
    let created_at = match (header.created_date, id.is_generated()) {
        (None, true) => String::new(),
        (Some(value), false) => {
            form::single_line(&value, "created_date")?;
            value
        }
        (None, false) => {
            return Err(IssueError::Issue(
                "任务 ID 必须保留原始 created_date".into(),
            ));
        }
        (Some(_), true) => {
            return Err(IssueError::Issue(
                "模板生成的文稿 ID 不使用 created_date".into(),
            ));
        }
    };
    Ok(PublicationIdentity { id, created_at })
}

fn frontmatter(document: &str) -> Result<(&str, &str), IssueError> {
    let invalid = || IssueError::Issue("文件必须以完整的 `---` YAML 文件头开始".into());
    let (first, rest) = document.split_once('\n').ok_or_else(invalid)?;
    if first.trim_end_matches('\r') != "---" {
        return Err(invalid());
    }
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end_matches(['\r', '\n']) == "---" {
            return Ok((&rest[..offset], &rest[offset + line.len()..]));
        }
        offset += line.len();
    }
    Err(invalid())
}

fn description(content: &str) -> Result<&str, IssueError> {
    let mut depth = 0;
    let mut heading = None;
    let mut begin = None;
    let mut end = None;
    // 只认 Markdown 顶层标记。代码围栏、引用和列表中的相同文本都属于正文。
    for (event, span) in Parser::new(content).into_offset_iter() {
        match event {
            Event::Start(Tag::HtmlBlock) | Event::End(TagEnd::HtmlBlock) => {}
            Event::Start(tag) => {
                if depth == 0
                    && matches!(tag, Tag::Heading { .. })
                    && content[span.clone()].trim_end_matches(['\r', '\n']) == DESCRIPTION
                {
                    unique(&mut heading, span)?;
                }
                depth += 1;
            }
            Event::End(_) => depth -= 1,
            Event::Html(_) if depth == 0 => {
                match content[span.clone()].trim_end_matches(['\r', '\n']) {
                    BEGIN => unique(&mut begin, span)?,
                    END => unique(&mut end, span)?,
                    comment
                        if begin.is_some()
                            && end.is_none()
                            && (comment.starts_with("<!-- SECTION:")
                                || comment.starts_with("<!-- COMMENTS:")) =>
                    {
                        return Err(IssueError::Issue(
                            "公开 Description 包含其他区域的标记".into(),
                        ));
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    if let (Some(heading), Some(begin), Some(end)) = (heading, begin, end)
        && heading.end <= begin.start
        && begin.end <= end.start
        && content[heading.end..begin.start].trim().is_empty()
    {
        return Ok(&content[begin.end..end.start]);
    }
    Err(IssueError::Issue(
        "需要一个边界完整的 `## Description` 公开区域；请使用 `cargo issue template`".into(),
    ))
}

fn unique(slot: &mut Option<Range<usize>>, span: Range<usize>) -> Result<(), IssueError> {
    if slot.replace(span).is_some() {
        return Err(IssueError::Issue(
            "公开 Description 的标题或边界重复".into(),
        ));
    }
    Ok(())
}
