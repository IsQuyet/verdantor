//! 操作设置面板。按实际绑定绘制动作列表，并将修改意图交给输入路由。

use bevy::prelude::MessageWriter;
use bevy_egui::egui;
use player_controls::{Action, BindingError, Bindings};

use super::{
    contract::MenuIntent,
    control_settings::{ControlIntent, ControlSettings, Problem, Slot, Target},
    view::label,
};

pub(super) fn draw(
    ui: &mut egui::Ui,
    bindings: &Bindings,
    settings: &ControlSettings,
    load_issue: Option<&str>,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    if let Some(issue) = load_issue {
        ui.label(label(
            cjk,
            "配置读取失败，正在使用默认键位。",
            "Could not load controls. Using defaults.",
        ));
        ui.label(issue);
    }
    if let Some(problem) = settings.problem() {
        ui.colored_label(ui.visuals().error_fg_color, problem_text(problem, cjk));
    }
    if let Some((action, listening)) = settings.recording() {
        ui.label(action.label(cjk));
        ui.label(if listening {
            label(
                cjk,
                "按一个键或鼠标按钮；Esc 取消。",
                "Press one key or mouse button; Esc cancels.",
            )
        } else {
            label(
                cjk,
                "先松开已按住的键和按钮；Esc 取消。",
                "Release held keys and buttons first; Esc cancels.",
            )
        });
        return;
    }
    ui.label(label(
        cjk,
        "点击已有键位替换；更改成功后立即保存。",
        "Click a binding to replace it. Changes are saved immediately.",
    ));
    ui.add_enabled_ui(!settings.busy(), |ui| {
        egui::ScrollArea::vertical()
            .max_height((ui.ctx().viewport_rect().height() * 0.53).min(435.0))
            .show(ui, |ui| {
                for &action in Action::ALL {
                    binding_row(ui, action, bindings, cjk, intents);
                }
            });
        if ui
            .button(label(cjk, "恢复默认", "Restore defaults"))
            .clicked()
        {
            intents.write(MenuIntent::Control(ControlIntent::Reset));
        }
        if ui.button(label(cjk, "返回", "Back")).clicked() {
            intents.write(MenuIntent::Back);
        }
    });
}

fn binding_row(
    ui: &mut egui::Ui,
    action: Action,
    bindings: &Bindings,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    let triggers = bindings.triggers(action);
    ui.push_id(action as usize, |ui| {
        ui.label(action.label(cjk));
        ui.horizontal_wrapped(|ui| {
            for (index, &trigger) in triggers.iter().enumerate() {
                ui.push_id(index, |ui| {
                    if ui.button(trigger.label(cjk)).clicked() {
                        intents.write(MenuIntent::Control(ControlIntent::Capture(Slot {
                            action,
                            target: Target::Replace(index),
                        })));
                    }
                    if triggers.len() > 1 && ui.small_button(label(cjk, "移除", "Remove")).clicked()
                    {
                        intents.write(MenuIntent::Control(ControlIntent::Remove { action, index }));
                    }
                });
            }
            if triggers.len() < Bindings::MAX_PER_ACTION
                && ui.small_button(label(cjk, "添加", "Add")).clicked()
            {
                intents.write(MenuIntent::Control(ControlIntent::Capture(Slot {
                    action,
                    target: Target::Add,
                })));
            }
        });
        ui.separator();
    });
}

fn problem_text(problem: &Problem, cjk: bool) -> String {
    match problem {
        Problem::MultipleInputs => label(
            cjk,
            "请一次只按一个键或按钮。",
            "Press only one key or button at a time.",
        )
        .to_owned(),
        Problem::Save(detail) => format!(
            "{}: {detail}",
            label(
                cjk,
                "保存设置失败，原有设置继续生效",
                "Could not save controls; existing bindings are still active"
            )
        ),
        Problem::Binding(BindingError::Conflict {
            first,
            second,
            trigger,
        }) => format!(
            "{}: {} / {} — {}",
            label(cjk, "绑定冲突", "Binding conflict"),
            first.label(cjk),
            second.label(cjk),
            trigger.label(cjk)
        ),
        Problem::Binding(BindingError::Count { .. }) => format!(
            "{}: 1–{}",
            label(cjk, "每个动作的键位数量", "Allowed bindings per action"),
            Bindings::MAX_PER_ACTION
        ),
        Problem::Binding(BindingError::Unsupported { trigger, .. }) => format!(
            "{}: {}",
            label(
                cjk,
                "该动作不支持此键位",
                "This input is unavailable for the action"
            ),
            trigger.label(cjk)
        ),
        Problem::Binding(BindingError::Duplicate { trigger, .. }) => format!(
            "{}: {}",
            label(cjk, "已绑定", "Already bound"),
            trigger.label(cjk)
        ),
    }
}
