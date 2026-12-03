---
type: C4 Actor
title: 玩家
status: stable
groma:
  id: player
---

玩家在游戏窗口探索和编辑世界，也可以确认重开当前世界。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [玩家](player.md "player") | [apps/client/src/world_switch.rs](../../apps/client/src/world_switch.rs) | 确认重开世界 | F8 或菜单 |
| [玩家](player.md "player") | [apps/client/src/edit_interaction.rs](../../apps/client/src/edit_interaction.rs) | 编辑指向的地形 | 游戏工具输入 |
| [玩家](player.md "player") | [apps/client/src/runtime/walking.rs](../../apps/client/src/runtime/walking.rs) | 控制角色行走 | 键盘与相机朝向 |
