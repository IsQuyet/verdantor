//! 设置界面的键位编辑和输入隔离。完整配置的验证与写入分别交给领域和文件适配层。

use bevy::prelude::{ButtonInput, KeyCode, MouseButton};
use player_controls::{Action, BindingError, Bindings, Trigger};

use crate::{control_config::ControlConfig, controls::Controls};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlIntent {
    Capture(Slot),
    Remove { action: Action, index: usize },
    Reset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) action: Action,
    pub(crate) target: Target,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    Replace(usize),
    Add,
}

#[derive(Default)]
enum Capture {
    #[default]
    Idle,
    AwaitRelease(Slot),
    Listening(Slot),
    Drain,
}

pub(super) enum Problem {
    MultipleInputs,
    Binding(BindingError),
    Save(String),
}

#[derive(Default)]
pub(super) struct ControlSettings {
    capture: Capture,
    problem: Option<Problem>,
}

impl ControlSettings {
    pub(super) fn recording(&self) -> Option<(Action, bool)> {
        match self.capture {
            Capture::AwaitRelease(slot) => Some((slot.action, false)),
            Capture::Listening(slot) => Some((slot.action, true)),
            Capture::Idle | Capture::Drain => None,
        }
    }

    pub(super) fn problem(&self) -> Option<&Problem> {
        self.problem.as_ref()
    }

    pub(super) fn busy(&self) -> bool {
        !matches!(self.capture, Capture::Idle)
    }

    pub(super) fn leave(&mut self) {
        self.capture = Capture::Drain;
    }

    /// 返回本帧是否归捕获或释放守卫使用。即使本帧结束捕获，下游也只在下一帧恢复输入。
    pub(super) fn step(
        &mut self,
        active: bool,
        keys: &ButtonInput<KeyCode>,
        buttons: &ButtonInput<MouseButton>,
        controls: &mut Controls,
        config: &mut ControlConfig,
    ) -> bool {
        match self.capture {
            Capture::Idle => return false,
            Capture::Drain => {
                if neutral(keys, buttons) {
                    self.capture = Capture::Idle;
                }
            }
            Capture::AwaitRelease(_) | Capture::Listening(_)
                if !active || keys.just_pressed(KeyCode::Escape) =>
            {
                self.leave();
                self.problem = None;
            }
            Capture::AwaitRelease(slot) => {
                if neutral(keys, buttons) {
                    self.capture = Capture::Listening(slot);
                }
            }
            Capture::Listening(slot) => {
                let mut presses = keys
                    .get_just_pressed()
                    .copied()
                    .map(Trigger::Key)
                    .chain(buttons.get_just_pressed().copied().map(Trigger::Mouse));
                if let Some(first) = presses.next() {
                    if presses.next().is_some() {
                        self.problem = Some(Problem::MultipleInputs);
                        self.capture = Capture::AwaitRelease(slot);
                    } else {
                        self.capture = Capture::Drain;
                        self.capture_binding(slot, first, controls, config);
                    }
                }
            }
        }
        true
    }

    pub(super) fn apply(
        &mut self,
        intent: ControlIntent,
        controls: &mut Controls,
        config: &mut ControlConfig,
    ) {
        self.problem = None;
        match intent {
            ControlIntent::Capture(slot) => self.capture = Capture::AwaitRelease(slot),
            ControlIntent::Remove { action, index } => {
                let mut list = controls.0.triggers(action).to_vec();
                if index < list.len() {
                    list.remove(index);
                    self.save(controls.0.replacing(action, &list), controls, config);
                }
            }
            ControlIntent::Reset => self.save(Ok(Bindings::default()), controls, config),
        }
    }

    fn capture_binding(
        &mut self,
        slot: Slot,
        trigger: Trigger,
        controls: &mut Controls,
        config: &mut ControlConfig,
    ) {
        let mut list = controls.0.triggers(slot.action).to_vec();
        match slot.target {
            Target::Replace(index) => {
                let Some(entry) = list.get_mut(index) else {
                    return;
                };
                *entry = trigger;
            }
            Target::Add => list.push(trigger),
        }
        self.save(controls.0.replacing(slot.action, &list), controls, config);
    }

    fn save(
        &mut self,
        candidate: Result<Bindings, BindingError>,
        controls: &mut Controls,
        config: &mut ControlConfig,
    ) {
        self.problem = match candidate {
            Ok(candidate) => config
                .apply(controls, candidate)
                .err()
                .map(|error| Problem::Save(error.to_string())),
            Err(error) => Some(Problem::Binding(error)),
        };
    }
}

fn neutral(keys: &ButtonInput<KeyCode>, buttons: &ButtonInput<MouseButton>) -> bool {
    keys.get_pressed().next().is_none()
        && buttons.get_pressed().next().is_none()
        && keys.get_just_pressed().next().is_none()
        && buttons.get_just_pressed().next().is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    // 打开捕获的点击和同时按下的多个键都不会被记成新绑定；采纳后仍等释放。
    #[test]
    fn capture_waits_for_neutral_input_and_one_unique_edge() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("controls.json");
        let (mut config, mut controls) = ControlConfig::open(Some(path.clone()));
        let mut settings = ControlSettings::default();
        settings.apply(
            ControlIntent::Capture(Slot {
                action: Action::Attack,
                target: Target::Add,
            }),
            &mut controls,
            &mut config,
        );
        let mut keys = ButtonInput::default();
        let mut mouse = ButtonInput::default();
        mouse.press(MouseButton::Left);
        assert!(settings.step(true, &keys, &mouse, &mut controls, &mut config));
        assert_eq!(settings.recording(), Some((Action::Attack, false)));
        mouse.release(MouseButton::Left);
        mouse.clear();
        assert!(settings.step(true, &keys, &mouse, &mut controls, &mut config));
        assert_eq!(settings.recording(), Some((Action::Attack, true)));

        keys.press(KeyCode::KeyX);
        mouse.press(MouseButton::Middle);
        assert!(settings.step(true, &keys, &mouse, &mut controls, &mut config));
        assert!(matches!(settings.problem(), Some(Problem::MultipleInputs)));
        assert!(!path.exists());
        keys.reset_all();
        mouse.reset_all();
        settings.step(true, &keys, &mouse, &mut controls, &mut config);
        mouse.press(MouseButton::Middle);
        settings.step(true, &keys, &mouse, &mut controls, &mut config);
        assert_eq!(
            controls.0.triggers(Action::Attack),
            &[
                Trigger::Mouse(MouseButton::Left),
                Trigger::Mouse(MouseButton::Middle)
            ]
        );
        mouse.clear();
        assert!(settings.step(true, &keys, &mouse, &mut controls, &mut config));
        assert!(settings.busy());
        mouse.release(MouseButton::Middle);
        assert!(settings.step(true, &keys, &mouse, &mut controls, &mut config));
        assert!(!settings.step(true, &keys, &mouse, &mut controls, &mut config));
    }
}
