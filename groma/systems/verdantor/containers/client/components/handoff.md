---
type: C4 Component
title: 存档提交
status: stable
groma:
  id: handoff
  parent: client
  code:
    - scanner: rust
      file: server/storage/src/save/handoff.rs
    - scanner: rust
      file: server/storage/src/save/worker.rs
description: 管理保存容量、提交交接、SQLite 写入和已保存水位。
---
