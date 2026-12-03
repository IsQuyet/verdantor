---
type: C4 Component
title: 表现需求应用
status: stable
groma:
  id: demand
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/runtime/demand.rs
description: 把视图变化交给获准的显示范围。
---

暂存并合并尚未交给渲染的变化。按当前获准范围安装显示目标，或向现有目标组交接更新；新会话尚无确认切点时保留旧显示输入。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/runtime/demand.rs](../../../../../../apps/client/src/runtime/demand.rs) | [client/render/src/display/targets.rs](../../../../../../client/render/src/display/targets.rs) | 交接显示输入和目标 | NaturalDisplay |
| [apps/client/src/runtime/demand.rs](../../../../../../apps/client/src/runtime/demand.rs) | [client/terrain-display/src/display/targets.rs](../../../../../../client/terrain-display/src/display/targets.rs) | 交接显示输入和目标 | NaturalDisplay |
