---
type: C4 Component
title: 行走输入与碰撞准备
status: stable
groma:
  id: walking
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/runtime/walking.rs
description: 采样玩家输入，根据开放目标步交接意图并准备预测碰撞数据。
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/runtime/walking.rs](../../../../../../apps/client/src/runtime/walking.rs) | [client/replica/src/connection/motion_stream.rs](../../../../../../client/replica/src/connection/motion_stream.rs) | 交接目标步输入和碰撞几何 | 目标步编号与确认地形 |
