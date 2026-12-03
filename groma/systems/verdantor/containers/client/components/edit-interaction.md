---
type: C4 Component
title: 地形编辑操作
status: stable
groma:
  id: edit-interaction
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/edit_interaction.rs
description: 解释玩家的工具和指向，提交选取意图并展示反馈。
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/edit_interaction.rs](../../../../../../apps/client/src/edit_interaction.rs) | [client/replica/src/connection/prediction.rs](../../../../../../client/replica/src/connection/prediction.rs) | 提交意图并取得预测 | 选取证据与操作号 |
