use serde::{Deserialize, Serialize};

use crate::{Action, Bindings, ConfigError, Trigger};

/// 配置解码前的最大输入字节数，文件适配器可以直接使用同一个限额。
pub const MAX_CONFIG_BYTES: usize = 32 * 1024;
const VERSION: u32 = 1;

#[derive(Deserialize)]
struct Header {
    version: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Document<T> {
    version: u32,
    bindings: Vec<Entry<T>>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Entry<T> {
    action: Action,
    triggers: T,
}

/// 从有界 JSON 读取完整配置；文档未覆盖的动作沿用默认值。
///
/// # Errors
///
/// 文件超限、版本不受支持、字段不合法或完整绑定冲突时拒绝整份文件。
pub fn decode(bytes: &[u8]) -> Result<Bindings, ConfigError> {
    if bytes.len() > MAX_CONFIG_BYTES {
        return Err(ConfigError::TooLarge);
    }
    let Header { version } = serde_json::from_slice(bytes)?;
    if version != VERSION {
        return Err(ConfigError::Version(version));
    }
    let document: Document<Vec<Trigger>> = serde_json::from_slice(bytes)?;
    let mut seen = [false; Action::ALL.len()];
    let mut entries = Vec::with_capacity(document.bindings.len());
    for Entry { action, triggers } in document.bindings {
        if std::mem::replace(&mut seen[action as usize], true) {
            return Err(ConfigError::RepeatedAction(action));
        }
        entries.push((action, triggers));
    }
    Ok(Bindings::from_overrides(entries)?)
}

/// 按稳定的动作顺序编码偏离默认值的绑定，供文件适配器原子保存。
///
/// # Errors
///
/// 无法序列化或结果超出本格式上限时返回错误，不产生部分文档。
pub fn encode(bindings: &Bindings) -> Result<Vec<u8>, ConfigError> {
    let document = Document {
        version: VERSION,
        bindings: Action::ALL
            .iter()
            .copied()
            .filter_map(|action| {
                let triggers = bindings.triggers(action);
                (triggers != action.defaults()).then_some(Entry { action, triggers })
            })
            .collect(),
    };
    let mut bytes = serde_json::to_vec_pretty(&document)?;
    bytes.push(b'\n');
    if bytes.len() > MAX_CONFIG_BYTES {
        return Err(ConfigError::TooLarge);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use bevy_input::{keyboard::KeyCode, mouse::MouseButton};

    use super::*;
    use crate::BindingError;

    // 保存并恢复更改过的触发器，未覆盖动作继续使用完整默认绑定。
    #[test]
    fn encoded_overrides_round_trip_and_keep_default_alternates() {
        let bindings = Bindings::default()
            .replacing(
                Action::Use,
                &[
                    Trigger::Key(KeyCode::KeyE),
                    Trigger::Mouse(MouseButton::Forward),
                ],
            )
            .unwrap();
        let encoded = encode(&bindings).unwrap();
        let restored = decode(&encoded).unwrap();
        assert_eq!(restored, bindings);
        assert_eq!(
            restored.triggers(Action::Confirm),
            [
                Trigger::Key(KeyCode::Enter),
                Trigger::Key(KeyCode::NumpadEnter)
            ]
        );
        assert_eq!(encode(&restored).unwrap(), encoded);
    }

    // 文件中的两项修改作为一个快照校验，互换键位不经过冲突中间态。
    #[test]
    fn complete_override_can_swap_two_keys_without_an_intermediate_conflict() {
        let bytes = br#"{"version":1,"bindings":[
            {"action":"forward","triggers":[{"key":"KeyS"}]},
            {"action":"backward","triggers":[{"key":"KeyW"}]}
        ]}"#;
        let bindings = decode(bytes).unwrap();
        assert_eq!(
            bindings.triggers(Action::Forward),
            [Trigger::Key(KeyCode::KeyS)]
        );
        assert_eq!(
            bindings.triggers(Action::Backward),
            [Trigger::Key(KeyCode::KeyW)]
        );
    }

    // 重复动作、重合动作和拼写错误都使整份配置被拒绝。
    #[test]
    fn malformed_or_conflicting_changes_reject_the_entire_file() {
        let repeated = br#"{"version":1,"bindings":[
            {"action":"forward","triggers":[{"key":"KeyE"}]},
            {"action":"forward","triggers":[{"key":"KeyR"}]}
        ]}"#;
        assert!(matches!(
            decode(repeated),
            Err(ConfigError::RepeatedAction(Action::Forward))
        ));
        let conflict =
            br#"{"version":1,"bindings":[{"action":"forward","triggers":[{"key":"KeyS"}]}]}"#;
        assert!(matches!(
            decode(conflict),
            Err(ConfigError::Binding(BindingError::Conflict { .. }))
        ));
        assert!(matches!(
            decode(br#"{"version":1,"bindings":[],"typo":true}"#),
            Err(ConfigError::Json(_))
        ));
    }

    // 过大文档不解析，未知版本的内容不按当前版本解释。
    #[test]
    fn checks_size_and_version_before_interpreting_bindings() {
        let big = vec![b' '; MAX_CONFIG_BYTES + 1];
        assert!(matches!(decode(&big), Err(ConfigError::TooLarge)));
        assert!(matches!(
            decode(br#"{"version":2,"future_schema":true}"#),
            Err(ConfigError::Version(2))
        ));
    }
}
