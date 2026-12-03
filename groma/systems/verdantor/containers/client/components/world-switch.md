---
type: C4 Component
title: 世界切换
status: stable
groma:
  id: world-switch
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/world_switch.rs
description: 在游戏窗口内重开世界，协调旧世界退役和新世界启用。
---

接收玩家确认，存档世界完成排空后隐藏旧场景。CPU 关闭与渲染资源退役各给出完成凭证；两条路径均完成后才能启动新世界。新世界装配后，取得当前世界首个确认场景结果才恢复操作，空场景结果也有效。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/world_switch.rs](../../../../../../apps/client/src/world_switch.rs) | [apps/client/src/world_owner.rs](../../../../../../apps/client/src/world_owner.rs) | 协调世界生命周期 | 保存排空、关闭与启动凭证 |
| [apps/client/src/world_switch.rs](../../../../../../apps/client/src/world_switch.rs) | [client/render/src/scene/retirement.rs](../../../../../../client/render/src/scene/retirement.rs) | 等待场景完成退役 | 按帧推进与完成凭证 |
