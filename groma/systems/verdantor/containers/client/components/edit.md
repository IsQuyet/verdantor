---
type: C4 Component
title: 编辑请求交接
status: stable
groma:
  id: edit
  parent: client
  code:
    - scanner: rust
      file: client/replica/src/connection/edit.rs
description: 以操作号排队和发送编辑请求，接收宿主处理回执。
---

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [client/replica/src/connection/edit.rs](../../../../../../client/replica/src/connection/edit.rs) | [server/host/src/editing.rs](../../../../../../server/host/src/editing.rs) | 提交编辑并接收回执 | 本地传输与宿主会话 |
