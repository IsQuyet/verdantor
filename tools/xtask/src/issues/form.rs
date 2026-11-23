use std::{collections::BTreeSet, fs, path::Path};

use serde::Deserialize;

use crate::error::TaskError;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Form {
    name: String,
    description: String,
    pub(super) body: Vec<Field>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Field {
    #[serde(rename = "type")]
    pub(super) kind: Control,
    pub(super) id: String,
    pub(super) attributes: Attributes,
    #[serde(default)]
    pub(super) validations: Validations,
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Control {
    Input,
    Textarea,
    Dropdown,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Attributes {
    pub(super) label: String,
    description: Option<String>,
    placeholder: Option<String>,
    options: Option<Vec<String>>,
    multiple: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Validations {
    #[serde(default)]
    pub(super) required: bool,
}

impl Form {
    pub(super) fn load(root: &Path) -> Result<Self, TaskError> {
        let path = root.join(".github/ISSUE_TEMPLATE/record.yml");
        let bytes = fs::read(&path).map_err(|error| {
            TaskError::Issue(format!("读取表单 {} 失败：{error}", path.display()))
        })?;
        let form: Self = serde_saphyr::from_slice(&bytes)
            .map_err(|error| TaskError::Issue(format!("Issue 表单无效：{error}")))?;
        form.validate()?;
        Ok(form)
    }

    fn validate(&self) -> Result<(), TaskError> {
        nonblank(&self.name, "表单 name")?;
        nonblank(&self.description, "表单 description")?;
        let mut ids = BTreeSet::new();
        let mut labels = BTreeSet::new();
        for field in &self.body {
            if field.id.is_empty()
                || !field
                    .id
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
                || matches!(field.id.as_str(), "title" | "type")
                || !ids.insert(field.id.as_str())
            {
                return Err(TaskError::Issue(format!(
                    "表单字段 ID 无效、重复或占用信封字段：{}",
                    field.id
                )));
            }
            single_line(&field.attributes.label, "表单 label")?;
            if !labels.insert(&field.attributes.label) {
                return Err(TaskError::Issue("表单 label 重复".into()));
            }
            field.validate_shape()?;
        }
        // 三个绑定分别承担现场追加、发现者记录与查重提示；其余约束全部来自表单。
        for (id, control) in [
            ("environment", Control::Textarea),
            ("discoverer", Control::Textarea),
            ("location", Control::Input),
        ] {
            let field = self
                .body
                .iter()
                .find(|field| field.id == id)
                .ok_or_else(|| TaskError::Issue(format!("表单缺少工具绑定字段 {id}")))?;
            if field.kind != control || (id == "discoverer" && !field.validations.required) {
                return Err(TaskError::Issue(format!(
                    "表单字段 {id} 与工具绑定形态不一致"
                )));
            }
        }
        Ok(())
    }
}

impl Field {
    fn validate_shape(&self) -> Result<(), TaskError> {
        let attributes = &self.attributes;
        if let Some(description) = &attributes.description {
            nonblank(description, "字段 description")?;
        }
        if let Some(placeholder) = &attributes.placeholder {
            nonblank(placeholder, "字段 placeholder")?;
        }
        match self.kind {
            Control::Dropdown => {
                if attributes.multiple == Some(true) || attributes.placeholder.is_some() {
                    return Err(TaskError::Issue(format!(
                        "不支持的 dropdown 形态：{}",
                        self.id
                    )));
                }
                let options = attributes
                    .options
                    .as_ref()
                    .filter(|options| !options.is_empty())
                    .ok_or_else(|| TaskError::Issue(format!("dropdown 缺少选项：{}", self.id)))?;
                let mut unique = BTreeSet::new();
                for option in options {
                    single_line(option, "dropdown 选项")?;
                    if !unique.insert(option) {
                        return Err(TaskError::Issue(format!("dropdown 重复选项：{}", self.id)));
                    }
                }
            }
            Control::Input | Control::Textarea
                if attributes.options.is_some() || attributes.multiple.is_some() =>
            {
                return Err(TaskError::Issue(format!(
                    "文本控件带有 dropdown 规则：{}",
                    self.id
                )));
            }
            Control::Input | Control::Textarea => {}
        }
        Ok(())
    }

    pub(super) fn validate_value(&self, value: &str) -> Result<(), TaskError> {
        if self.validations.required && value.trim().is_empty() {
            return Err(TaskError::Issue(format!("必填字段为空：{}", self.id)));
        }
        if value.is_empty() {
            return Ok(());
        }
        match self.kind {
            Control::Input => single_line(value, &self.id),
            Control::Textarea => text(value, &self.id),
            Control::Dropdown => {
                if self
                    .attributes
                    .options
                    .as_ref()
                    .is_some_and(|options| options.iter().any(|option| option == value))
                {
                    Ok(())
                } else {
                    Err(TaskError::Issue(format!("字段 {} 不在表单选项中", self.id)))
                }
            }
        }
    }
}

pub(super) fn text(value: &str, name: &str) -> Result<(), TaskError> {
    if value
        .chars()
        .any(|character| character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
    {
        return Err(TaskError::Issue(format!("{name} 包含控制字符")));
    }
    Ok(())
}

pub(super) fn single_line(value: &str, name: &str) -> Result<(), TaskError> {
    nonblank(value, name)?;
    if value.contains(['\n', '\r', '\t']) {
        return Err(TaskError::Issue(format!("{name} 必须为单行文本")));
    }
    Ok(())
}

fn nonblank(value: &str, name: &str) -> Result<(), TaskError> {
    text(value, name)?;
    if value.trim().is_empty() {
        return Err(TaskError::Issue(format!("{name} 为空")));
    }
    Ok(())
}
