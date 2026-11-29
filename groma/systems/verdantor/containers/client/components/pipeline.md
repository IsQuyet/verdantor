---
type: C4 Component
title: 确认批次调度
status: stable
groma:
  id: pipeline
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/runtime/pipeline.rs
description: 在客户端运行时调度副本安装。
---

连接在线且运行未故障时，应用准备候选批次和配套交互状态。采用成功后提交交互确认状态，随后收集表现变化。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [apps/client/src/runtime/pipeline.rs](../../../../../../apps/client/src/runtime/pipeline.rs) | [client/replica/src/connection/adopt.rs](../../../../../../client/replica/src/connection/adopt.rs) | 采用已准备批次 | ClientSession::adopt |
| [apps/client/src/runtime/pipeline.rs](../../../../../../apps/client/src/runtime/pipeline.rs) | [apps/client/src/runtime/demand.rs](../../../../../../apps/client/src/runtime/demand.rs) | 收集表现视图变化 | capture_view_changes |
