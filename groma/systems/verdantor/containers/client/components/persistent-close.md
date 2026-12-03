---
type: C4 Component
title: 持久世界保存排空
status: stable
groma:
  id: persistent-close
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/persistent_close.rs
description: 协调重开和关闭窗口前的保存完成、失败反馈及重试。
---

观察宿主保存状态，持久化成功才推进正常重开。保存失败留住旧世界与错误说明，可按原关闭流程重试；重开排空期间可接收窗口退出要求。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/persistent_close.rs](../../../../../../apps/client/src/persistent_close.rs) | [apps/client/src/world_owner.rs](../../../../../../apps/client/src/world_owner.rs) | 读取保存排空进度 | 宿主状态回报 |
| [apps/client/src/persistent_close.rs](../../../../../../apps/client/src/persistent_close.rs) | [apps/client/src/world_switch.rs](../../../../../../apps/client/src/world_switch.rs) | 推进保存后的重开 | 排空完成后开始退役 |
