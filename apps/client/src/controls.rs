//! 客户端进程持有的有效玩家键位。各输入系统和玩家提示均读取同一快照。

use bevy::prelude::{ButtonInput, KeyCode, Mut, Resource, World};
use player_controls::{Action, Bindings};

#[derive(Default, Resource)]
pub(crate) struct Controls(pub(crate) Bindings);

/// 消费菜单键沿，供后续退出和重开处理共享同一输入优先级。
pub(crate) fn consume_menu(world: &mut World) {
    world.resource_scope(|world, controls: Mut<Controls>| {
        controls.0.clear_key_press(
            Action::Menu,
            &mut world.resource_mut::<ButtonInput<KeyCode>>(),
        );
    });
}
