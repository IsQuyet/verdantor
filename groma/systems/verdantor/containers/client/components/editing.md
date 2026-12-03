---
type: C4 Component
title: 权威编辑
status: stable
groma:
  id: editing
  parent: client
  code:
    - scanner: rust
      file: server/host/src/editing.rs
description: 重新核验选取和意图，调度计算并发布宿主提交。
---

持久世界先取得保存许可，再发布权威提交并移交受许可的数据。Applied 回执表示内存提交已经生效，保存水位由存档写入单独推进。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [server/host/src/editing.rs](../../../../../../server/host/src/editing.rs) | [server/storage/src/save/handoff.rs](../../../../../../server/storage/src/save/handoff.rs) | 预留并交付保存数据 | 保存许可与提交包 |
