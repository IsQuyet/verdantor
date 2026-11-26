use std::{collections::BTreeMap, fmt};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, MapAccess, Visitor},
};

use super::{
    form::{Form, single_line},
    version::Version,
};
use crate::error::TaskError;

pub(super) struct Input {
    pub(super) title: String,
    pub(super) issue_type: String,
    fields: BTreeMap<String, String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Submission {
    pub(super) title: String,
    pub(super) issue_type: String,
    pub(super) body: String,
}

#[derive(Clone, Serialize)]
pub(super) struct Fields(BTreeMap<String, String>);

impl Fields {
    pub(super) fn version_field(&self) -> &str {
        self.0.get("version").map_or("", String::as_str)
    }

    pub(super) fn set_version(&mut self, value: String) {
        self.0.insert("version".into(), value);
    }
}

impl<'de> Deserialize<'de> for Fields {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldsVisitor;
        impl<'de> Visitor<'de> for FieldsVisitor {
            type Value = Fields;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("字段 ID 到字符串的 JSON 对象")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut fields = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, String>()? {
                    if fields.insert(key.clone(), value).is_some() {
                        return Err(de::Error::custom(format!("重复输入字段：{key}")));
                    }
                }
                Ok(Fields(fields))
            }
        }
        deserializer.deserialize_map(FieldsVisitor)
    }
}

impl Input {
    pub(super) fn from_fields(
        source: &Fields,
        form: &Form,
        version: &Version,
    ) -> Result<Self, TaskError> {
        let Fields(mut fields) = source.clone();
        let title = fields
            .remove("title")
            .ok_or_else(|| TaskError::Issue("缺少 title".into()))?;
        let issue_type = fields
            .remove("type")
            .ok_or_else(|| TaskError::Issue("缺少 type".into()))?;
        single_line(&title, "title")?;
        single_line(&issue_type, "type")?;
        for key in fields.keys() {
            if !form.body.iter().any(|field| field.id == *key) {
                return Err(TaskError::Issue(format!("表单未定义输入字段：{key}")));
            }
        }
        let effective_version = version.value(fields.get("version").map_or("", String::as_str))?;
        fields.insert("version".into(), effective_version);
        for field in &form.body {
            field.validate_value(fields.get(&field.id).map_or("", String::as_str))?;
        }
        Ok(Self {
            title,
            issue_type,
            fields,
        })
    }

    pub(super) fn location(&self) -> Option<&str> {
        self.fields
            .get("location")
            .map(String::as_str)
            .filter(|value| !value.trim().is_empty())
    }

    pub(super) fn render(&self, form: &Form) -> String {
        let mut body = String::new();
        for field in &form.body {
            body.push_str("### ");
            body.push_str(&escape_label(&field.attributes.label));
            body.push_str("\n\n");
            let value = self.fields.get(&field.id).map_or("", String::as_str);
            // 引用层将输入 Markdown 限定在当前表单节，保留日志与代码块的原始内容。
            quote(
                &mut body,
                if value.trim().is_empty() {
                    "未提供"
                } else {
                    value
                },
            );
            body.push('\n');
        }
        body
    }
}

fn quote(output: &mut String, value: &str) {
    let normalized = value.replace("\r\n", "\n").replace('\r', "\n");
    for line in normalized.lines() {
        output.push_str("> ");
        output.push_str(line);
        output.push('\n');
    }
}

pub(super) fn escape_label(label: &str) -> String {
    let mut escaped = String::new();
    for character in label.chars() {
        if character.is_ascii_punctuation() {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}
