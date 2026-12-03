---
type: C4 Component
title: 世界运行所有权
status: stable
groma:
  id: world-owner
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/world_owner.rs
description: 独占单轮世界的宿主槽位和关闭责任。
---

请求旧宿主停止，把宿主和 CPU 显示关闭凭证移交工作线程。新启动结果到达后保留宿主，只把会话和显示交给游戏窗口。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/world_owner.rs](../../../../../../apps/client/src/world_owner.rs) | [apps/client/src/retirement.rs](../../../../../../apps/client/src/retirement.rs) | 委托 CPU 回收和启动 | 工作线程请求和回报 |
