---
type: C4 Component
title: 行走步进与预测回放
status: stable
groma:
  id: motion-stream
  parent: client
  code:
    - scanner: rust
      file: client/replica/src/connection/motion_stream.rs
description: 保存已提交的输入槽，按权威姿势与所对应的确认地形回放。
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [client/replica/src/connection/motion_stream.rs](../../../../../../client/replica/src/connection/motion_stream.rs) | [server/host/src/motion_runtime.rs](../../../../../../server/host/src/motion_runtime.rs) | 提交固定步行走意图 | 本地传输与宿主会话 |
