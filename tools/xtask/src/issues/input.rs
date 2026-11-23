use std::{collections::BTreeMap, fmt, fs, path::Path};

use serde::{
    Deserialize, Deserializer,
    de::{self, MapAccess, Visitor},
};

use super::{
    form::{Form, single_line},
    git::Snapshot,
};
use crate::error::TaskError;

pub(super) struct Input {
    pub(super) title: String,
    pub(super) issue_type: String,
    fields: BTreeMap<String, String>,
}

struct UniqueFields(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for UniqueFields {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldsVisitor;
        impl<'de> Visitor<'de> for FieldsVisitor {
            type Value = UniqueFields;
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
                Ok(UniqueFields(fields))
            }
        }
        deserializer.deserialize_map(FieldsVisitor)
    }
}

impl Input {
    pub(super) fn load(path: &Path, form: &Form) -> Result<Self, TaskError> {
        let bytes = fs::read(path).map_err(|error| {
            TaskError::Issue(format!("读取输入 {} 失败：{error}", path.display()))
        })?;
        let UniqueFields(mut fields) = serde_json::from_slice(&bytes)
            .map_err(|error| TaskError::Issue(format!("Issue 输入无效：{error}")))?;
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

    pub(super) fn render(&self, form: &Form, snapshot: &Snapshot) -> String {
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
            if field.id == "environment" {
                body.push('\n');
                quote(
                    &mut body,
                    &format!(
                        "工具采集的本次 Git 现场\nRepository: {}\nHEAD: {}\nBranch: {}\nWorking tree: {}",
                        snapshot.repository.slug(),
                        snapshot.head,
                        snapshot.branch.as_deref().unwrap_or("detached HEAD"),
                        if snapshot.dirty {
                            "dirty（仅记录状态，未采集文件内容或 diff）"
                        } else {
                            "clean"
                        }
                    ),
                );
            }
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

fn escape_label(label: &str) -> String {
    let mut escaped = String::new();
    for character in label.chars() {
        if character.is_ascii_punctuation() {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}
