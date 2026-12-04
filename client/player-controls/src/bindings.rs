use bevy_input::{ButtonInput, keyboard::KeyCode, mouse::MouseButton};

use crate::{Action, BindingError, Trigger};

/// 一份完整且有效的玩家操作绑定，供输入与提示共同读取。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bindings {
    entries: [Vec<Trigger>; Action::ALL.len()],
}

impl Default for Bindings {
    fn default() -> Self {
        Self {
            entries: std::array::from_fn(|index| Action::ALL[index].defaults().to_vec()),
        }
    }
}

impl Bindings {
    /// 每个动作可以同时拥有的物理触发器上限；至少保留一个可用触发器。
    pub const MAX_PER_ACTION: usize = 4;

    /// 以用户配置的顺序读取当前动作的全部触发器。
    #[must_use]
    pub fn triggers(&self, action: Action) -> &[Trigger] {
        &self.entries[action as usize]
    }

    /// 用候选列表替换指定动作，返回完整且已经验证的新配置。
    ///
    /// # Errors
    ///
    /// 候选列表不合法或与其它可同时响应的动作冲突时拒绝，原配置保持可用。
    pub fn replacing(&self, action: Action, triggers: &[Trigger]) -> Result<Self, BindingError> {
        let mut candidate = self.clone();
        candidate.entries[action as usize] = triggers.to_vec();
        candidate.validate()?;
        Ok(candidate)
    }

    /// 将所有绑定显示为同一个动作的备选输入，菜单与帮助可直接使用。
    #[must_use]
    pub fn hint(&self, action: Action, cjk: bool) -> String {
        self.triggers(action)
            .iter()
            .map(|trigger| trigger.label(cjk))
            .collect::<Vec<_>>()
            .join(" / ")
    }

    /// 测试动作的键盘绑定；调用方可以按住、边沿或同帧短按采样。
    #[must_use]
    pub fn any_key(&self, action: Action, mut accepts: impl FnMut(KeyCode) -> bool) -> bool {
        self.triggers(action)
            .iter()
            .any(|&trigger| matches!(trigger, Trigger::Key(key) if accepts(key)))
    }

    /// 测试键盘或鼠标绑定在这一帧是否产生按下边沿。
    #[must_use]
    pub fn just_pressed(
        &self,
        action: Action,
        keys: Option<&ButtonInput<KeyCode>>,
        buttons: Option<&ButtonInput<MouseButton>>,
    ) -> bool {
        self.triggers(action).iter().any(|&trigger| match trigger {
            Trigger::Key(key) => keys.is_some_and(|keys| keys.just_pressed(key)),
            Trigger::Mouse(button) => buttons.is_some_and(|buttons| buttons.just_pressed(button)),
        })
    }

    /// 消费该动作所有键盘绑定的当前帧按下边沿，维持捕获与玩法的先后关系。
    pub fn clear_key_press(&self, action: Action, keys: &mut ButtonInput<KeyCode>) {
        for &trigger in self.triggers(action) {
            if let Trigger::Key(key) = trigger {
                keys.clear_just_pressed(key);
            }
        }
    }

    pub(crate) fn from_overrides(
        entries: impl IntoIterator<Item = (Action, Vec<Trigger>)>,
    ) -> Result<Self, BindingError> {
        let mut result = Self::default();
        for (action, triggers) in entries {
            result.entries[action as usize] = triggers;
        }
        result.validate()?;
        Ok(result)
    }

    fn validate(&self) -> Result<(), BindingError> {
        for &action in Action::ALL {
            let triggers = self.triggers(action);
            if triggers.is_empty() || triggers.len() > Self::MAX_PER_ACTION {
                return Err(BindingError::Count {
                    action,
                    count: triggers.len(),
                });
            }
            for (index, &trigger) in triggers.iter().enumerate() {
                if !action.accepts(trigger) {
                    return Err(BindingError::Unsupported { action, trigger });
                }
                if triggers[..index].contains(&trigger) {
                    return Err(BindingError::Duplicate { action, trigger });
                }
            }
        }
        for (index, &first) in Action::ALL.iter().enumerate() {
            for &second in &Action::ALL[index + 1..] {
                if first.coexists_with(second)
                    && let Some(&trigger) = self
                        .triggers(first)
                        .iter()
                        .find(|trigger| self.triggers(second).contains(trigger))
                {
                    return Err(BindingError::Conflict {
                        first,
                        second,
                        trigger,
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 默认快照通过同一套校验，空格按互斥的运动方式分别触发。
    #[test]
    fn defaults_are_valid_and_share_space_only_between_modes() {
        let defaults = Bindings::default();
        assert_eq!(defaults.validate(), Ok(()));
        let space = [Trigger::Key(KeyCode::Space)];
        assert_eq!(defaults.triggers(Action::Jump), space);
        assert_eq!(defaults.triggers(Action::Ascend), space);
        assert!(Action::Jump.available_in_game(true));
        assert!(!Action::Jump.available_in_game(false));
        assert!(!Action::Ascend.available_in_game(true));
        assert!(Action::Ascend.available_in_game(false));
    }

    // 同时可用的动作争用同一个键时，拒绝候选并保留原快照。
    #[test]
    fn overlapping_action_conflict_preserves_the_active_snapshot() {
        let defaults = Bindings::default();
        let trigger = Trigger::Key(KeyCode::Space);
        assert_eq!(
            defaults.replacing(Action::Forward, &[trigger]),
            Err(BindingError::Conflict {
                first: Action::Forward,
                second: Action::Jump,
                trigger
            })
        );
        assert_eq!(
            defaults.triggers(Action::Forward),
            [Trigger::Key(KeyCode::KeyW)]
        );
    }

    // 重开确认与游戏角色移动互斥，可独立使用同一物理键。
    #[test]
    fn disjoint_recovery_panel_can_reuse_a_game_input() {
        let trigger = Trigger::Key(KeyCode::KeyW);
        let bindings = Bindings::default()
            .replacing(Action::Confirm, &[trigger])
            .unwrap();
        assert_eq!(
            bindings.triggers(Action::Confirm),
            bindings.triggers(Action::Forward)
        );
    }

    // 编辑动作的键盘和鼠标边沿均来自有效快照，提示显示全部绑定。
    #[test]
    fn editing_accepts_both_devices_and_reports_all_active_inputs() {
        let mut keys = ButtonInput::default();
        let mut buttons = ButtonInput::default();
        let bindings = Bindings::default()
            .replacing(
                Action::Attack,
                &[
                    Trigger::Key(KeyCode::KeyQ),
                    Trigger::Mouse(MouseButton::Back),
                ],
            )
            .unwrap();
        keys.press(KeyCode::KeyQ);
        buttons.press(MouseButton::Back);
        assert!(bindings.just_pressed(Action::Attack, Some(&keys), None));
        assert!(bindings.just_pressed(Action::Attack, None, Some(&buttons)));
        assert_eq!(bindings.hint(Action::Attack, false), "Q / Mouse back");
        bindings.clear_key_press(Action::Attack, &mut keys);
        assert!(!bindings.just_pressed(Action::Attack, Some(&keys), None));
    }

    // 菜单须始终可通过键盘访问，保留键和不适用的设备应被拒绝。
    #[test]
    fn cannot_remove_the_only_menu_binding_or_capture_reserved_inputs() {
        let defaults = Bindings::default();
        assert!(matches!(
            defaults.replacing(Action::Menu, &[]),
            Err(BindingError::Count { .. })
        ));
        for trigger in [
            Trigger::Key(KeyCode::F3),
            Trigger::Key(KeyCode::Escape),
            Trigger::Mouse(MouseButton::Back),
        ] {
            assert_eq!(
                defaults.replacing(Action::Forward, &[trigger]),
                Err(BindingError::Unsupported {
                    action: Action::Forward,
                    trigger
                })
            );
        }
    }
}
