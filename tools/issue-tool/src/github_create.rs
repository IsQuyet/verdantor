use std::io::Write;
use std::process::{Output, Stdio};
use std::thread;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::error::{IssueCreateError, IssueError};
use crate::github::Github;
use crate::identity::IssueIdentity;
use crate::input::Submission;

const DISCOVER: &str = r"
query PublicationFields($owner: String!, $repo: String!, $priority: Boolean!) {
  repository(owner: $owner, name: $repo) {
    id nameWithOwner
    issueTypes(first: 100) { pageInfo { hasNextPage } nodes { id name isEnabled } }
    issueFields(first: 100) @include(if: $priority) {
      pageInfo { hasNextPage }
      nodes { ... on IssueFieldSingleSelect { id name options { id name } } }
    }
  }
}";
const CREATE: &str = r"
mutation PublishIssue($input: CreateIssueInput!) {
  createIssue(input: $input) { issue { number url repository { nameWithOwner } } }
}";
const READ: &str = r"
query PublishedIssue($owner: String!, $repo: String!, $number: Int!, $priority: Boolean!) {
  repository(owner: $owner, name: $repo) {
    issue(number: $number) {
      number url repository { nameWithOwner }
      title body issueType { name }
      issueFieldValues(first: 100) @include(if: $priority) {
        pageInfo { hasNextPage }
        nodes { ... on IssueFieldSingleSelectValue {
          name optionId field { ... on IssueFieldSingleSelect { id } }
        } }
      }
    }
  }
}";

#[derive(Deserialize)]
struct Response<T> {
    data: Option<T>,
    errors: Option<Vec<Value>>,
}

#[derive(Deserialize)]
struct InRepository<T> {
    repository: T,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Connection<T> {
    nodes: Vec<T>,
    page_info: PageInfo,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PageInfo {
    has_next_page: bool,
}

impl<T> Connection<T> {
    fn complete(self) -> Result<Vec<T>, IssueError> {
        if self.page_info.has_next_page {
            return Err(IssueError::Issue(
                "远端字段数量超出查询范围，无法完整核验".into(),
            ));
        }
        Ok(self.nodes)
    }
}

#[derive(Deserialize)]
struct NamedId {
    id: String,
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RemoteType {
    #[serde(flatten)]
    named: NamedId,
    is_enabled: bool,
}

#[derive(Deserialize)]
struct SelectField {
    #[serde(flatten)]
    named: NamedId,
    options: Vec<NamedId>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RemoteMetadata {
    id: String,
    name_with_owner: String,
    issue_types: Option<Connection<RemoteType>>,
    // 只请求单选字段；其他类型在 GraphQL 的内联片段结果中为空对象。
    issue_fields: Option<Connection<SelectNode<SelectField>>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SelectNode<T> {
    Selected(T),
    Other(Empty),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct NamedRepository {
    name_with_owner: String,
}

#[derive(Deserialize)]
struct RemoteIdentity {
    number: u64,
    url: String,
    repository: NamedRepository,
}

#[derive(Deserialize)]
struct RemoteIssue<T> {
    issue: T,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Mutation {
    create_issue: RemoteIssue<RemoteIdentity>,
}

#[derive(Deserialize)]
struct Name {
    name: String,
}

#[derive(Deserialize)]
struct FieldId {
    id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SelectedValue {
    name: String,
    option_id: Option<String>,
    field: FieldId,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Readback {
    #[serde(flatten)]
    identity: RemoteIdentity,
    title: String,
    body: String,
    issue_type: Option<Name>,
    issue_field_values: Option<Connection<SelectNode<SelectedValue>>>,
}

pub(super) struct Destination {
    repository_id: String,
    type_id: String,
    priority: Option<Priority>,
}

struct Priority {
    field_id: String,
    option: NamedId,
}

pub(super) struct Sent {
    pub(super) issue: IssueIdentity,
    pub(super) diagnostic: Option<String>,
}

#[derive(Serialize)]
pub(super) struct Created {
    number: u64,
    url: String,
    repository: String,
    issue_type: String,
    priority: Option<String>,
}

impl Github<'_> {
    pub(super) fn destination(&self, input: &Submission) -> Result<Destination, IssueError> {
        self.check_writable()?;
        let data: InRepository<RemoteMetadata> =
            self.query(DISCOVER, &self.variables(input.priority.is_some()))?;
        let metadata = data.repository;
        if !metadata
            .name_with_owner
            .eq_ignore_ascii_case(&self.repository.slug())
        {
            return Err(IssueError::Issue("远端仓库身份与本地 origin 不一致".into()));
        }
        let issue_type = metadata
            .issue_types
            .map(Connection::complete)
            .transpose()?
            .unwrap_or_default()
            .into_iter()
            .find(|kind| kind.is_enabled && kind.named.name == input.issue_type)
            .ok_or_else(|| {
                IssueError::Issue(format!("目标仓库未启用 Issue Type：{}", input.issue_type))
            })?;
        let priority = input
            .priority
            .as_deref()
            .map(|name| resolve_priority(metadata.issue_fields, name))
            .transpose()?;
        Ok(Destination {
            repository_id: metadata.id,
            type_id: issue_type.named.id,
            priority,
        })
    }

    pub(super) fn send(
        &self,
        destination: &Destination,
        input: &Submission,
    ) -> Result<Sent, IssueCreateError> {
        let mut mutation = json!({
            "repositoryId": destination.repository_id, "issueTypeId": destination.type_id,
            "title": input.title, "body": input.body
        });
        if let Some(priority) = &destination.priority {
            mutation["issueFields"] =
                json!([{"fieldId": priority.field_id, "singleSelectOptionId": priority.option.id}]);
        }
        let (output, written) = self.graphql(CREATE, &json!({"input": mutation}))?;
        let response: Response<Mutation> =
            serde_json::from_slice(&output.stdout).map_err(|error| {
                IssueCreateError::Uncertain {
                    detail: format!(
                        "创建响应无法解析：{error}；{}",
                        String::from_utf8_lossy(&output.stderr)
                    ),
                }
            })?;
        let identity = response
            .data
            .and_then(|data| self.identity(data.create_issue.issue).ok());
        let issue = identity.ok_or_else(|| IssueCreateError::Uncertain {
            detail: format!(
                "未取得可靠的目标 Issue 身份（{}）：{:?}；{}",
                output.status,
                response.errors,
                String::from_utf8_lossy(&output.stderr)
            ),
        })?;
        // 有可靠的 Issue 身份就先保存它，即使响应同时包含错误。
        let diagnostic = (!output.status.success()
            || !written
            || response
                .errors
                .as_ref()
                .is_some_and(|errors| !errors.is_empty()))
        .then(|| {
            format!(
                "创建响应附带诊断（{}，stdin 完成：{written}）：{:?}；{}",
                output.status,
                response.errors,
                String::from_utf8_lossy(&output.stderr)
            )
        });
        Ok(Sent { issue, diagnostic })
    }

    pub(super) fn verify(
        &self,
        expected: &IssueIdentity,
        input: &Submission,
        destination: &Destination,
    ) -> Result<Created, IssueError> {
        let mut args = self.variables(destination.priority.is_some());
        args["number"] = json!(expected.number);
        let data: InRepository<RemoteIssue<Readback>> = self.query(READ, &args)?;
        let issue = data.repository.issue;
        let identity = self.identity(issue.identity)?;
        if &identity != expected {
            return Err(IssueError::Issue("Issue 回读身份与创建结果不一致".into()));
        }
        let kind = issue
            .issue_type
            .filter(|kind| kind.name == input.issue_type)
            .ok_or_else(|| {
                IssueError::Issue("已创建 Issue 的实际 Type 丢失或与请求不一致".into())
            })?;
        if issue.title != input.title || issue.body != input.body {
            return Err(IssueError::Issue(
                "已创建 Issue 的标题或正文与本次提交不一致".into(),
            ));
        }
        let priority = destination
            .priority
            .as_ref()
            .map(|expected| verify_priority(issue.issue_field_values, expected))
            .transpose()?;
        Ok(Created {
            number: identity.number,
            url: identity.url,
            repository: self.repository.slug(),
            issue_type: kind.name,
            priority,
        })
    }

    fn variables(&self, priority: bool) -> Value {
        let (owner, repo) = self.repository.components();
        json!({"owner": owner, "repo": repo, "priority": priority})
    }

    fn identity(&self, identity: RemoteIdentity) -> Result<IssueIdentity, IssueError> {
        if !identity
            .repository
            .name_with_owner
            .eq_ignore_ascii_case(&self.repository.slug())
            || self.repository.issue_number(&identity.url)? != identity.number
        {
            return Err(IssueError::Issue(
                "响应 Issue 与目标仓库或编号不一致".into(),
            ));
        }
        Ok(IssueIdentity {
            repository: self.repository.clone(),
            number: identity.number,
            url: identity.url,
        })
    }

    fn query<T: DeserializeOwned>(&self, query: &str, variables: &Value) -> Result<T, IssueError> {
        let (output, written) = self
            .graphql(query, variables)
            .map_err(|error| IssueError::Issue(error.to_string()))?;
        let response: Response<T> = serde_json::from_slice(&output.stdout).map_err(|error| {
            IssueError::Issue(format!(
                "GitHub 查询响应无法解析：{error}；{}",
                String::from_utf8_lossy(&output.stderr)
            ))
        })?;
        if !output.status.success()
            || !written
            || response
                .errors
                .as_ref()
                .is_some_and(|errors| !errors.is_empty())
        {
            return Err(IssueError::Issue(format!(
                "GitHub 查询失败（{}）：{:?}；{}",
                output.status,
                response.errors,
                String::from_utf8_lossy(&output.stderr)
            )));
        }
        response
            .data
            .ok_or_else(|| IssueError::Issue("GitHub 查询缺少 data".into()))
    }

    fn graphql(&self, query: &str, variables: &Value) -> Result<(Output, bool), IssueCreateError> {
        let payload = json!({"query": query, "variables": variables}).to_string();
        let mut child = self
            .command()
            .args(["api", "graphql", "--input", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| IssueCreateError::NotStarted {
                detail: error.to_string(),
            })?;
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(IssueCreateError::Uncertain {
                detail: "GitHub 进程未提供 stdin".into(),
            });
        };
        let (output, written) = thread::scope(|scope| {
            let writer = scope.spawn(move || stdin.write_all(payload.as_bytes()));
            let output = child.wait_with_output();
            (output, writer.join())
        });
        let output = output.map_err(|error| IssueCreateError::Uncertain {
            detail: format!("等待 GitHub 响应失败：{error}"),
        })?;
        Ok((output, matches!(written, Ok(Ok(())))))
    }
}

fn resolve_priority(
    fields: Option<Connection<SelectNode<SelectField>>>,
    name: &str,
) -> Result<Priority, IssueError> {
    let mut fields = fields
        .map(Connection::complete)
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .filter_map(|node| match node {
            SelectNode::Selected(field) if field.named.name == "Priority" => Some(field),
            _ => None,
        });
    let field = fields
        .next()
        .ok_or_else(|| IssueError::Issue("目标仓库没有可读的原生单选字段 Priority".into()))?;
    if fields.next().is_some() {
        return Err(IssueError::Issue(
            "目标仓库存在多个 Priority，无法确定目标字段".into(),
        ));
    }
    let mut options = field
        .options
        .into_iter()
        .filter(|option| option.name.eq_ignore_ascii_case(name));
    let option = options
        .next()
        .ok_or_else(|| IssueError::Issue(format!("目标仓库的 Priority 没有这个选项：{name}")))?;
    if options.next().is_some() {
        return Err(IssueError::Issue(format!(
            "目标仓库的 Priority 有多个匹配选项：{name}"
        )));
    }
    Ok(Priority {
        field_id: field.named.id,
        option,
    })
}

fn verify_priority(
    values: Option<Connection<SelectNode<SelectedValue>>>,
    expected: &Priority,
) -> Result<String, IssueError> {
    let mut by_field = values
        .map(Connection::complete)
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .filter_map(|node| match node {
            SelectNode::Selected(value) if value.field.id == expected.field_id => Some(value),
            _ => None,
        });
    match (by_field.next(), by_field.next()) {
        (Some(value), None)
            if value.option_id.as_deref() == Some(expected.option.id.as_str())
                && value.name == expected.option.name =>
        {
            Ok(value.name)
        }
        _ => Err(IssueError::Issue(
            "已创建 Issue 的实际 Priority 缺失或与请求不一致".into(),
        )),
    }
}
