---
type: C4 Component
title: 编辑预测
status: stable
groma:
  id: prediction
  parent: client
  code:
    - scanner: rust
      file: client/replica/src/connection/prediction.rs
description: 在确认副本上生成可丢弃的本地表现覆盖。
---

客户端先根据同一意图生成即时反馈，收到宿主结果和新的确认副本后重新对齐。预测几何准备与真实上屏是不同阶段。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [client/replica/src/connection/prediction.rs](../../../../../../client/replica/src/connection/prediction.rs) | [client/replica/src/connection/edit.rs](../../../../../../client/replica/src/connection/edit.rs) | 排队选取意图 | 客户端会话编辑队列 |
