---
type: C4 Component
title: 权威行走求解
status: stable
groma:
  id: motion-runtime
  parent: client
  code:
    - scanner: rust
      file: server/host/src/motion_runtime.rs
description: 在宿主固定步上采用当步意图，以权威地形求解角色姿势。
---

会话报告结束水位和成功采样的姿势；已经结束的步不保证有新姿势。客户端按姿势绑定的地形提交切点回放。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [server/host/src/motion_runtime.rs](../../../../../../server/host/src/motion_runtime.rs) | [client/replica/src/connection/motion_stream.rs](../../../../../../client/replica/src/connection/motion_stream.rs) | 回送权威姿势和水位 | 宿主会话步进回报 |
