---
type: C4 Component
title: 副本组采用
status: stable
groma:
  id: connection-adopt
  parent: client
  code:
    - scanner: rust
      file: client/replica/src/connection/adopt.rs
description: 原子采用已准备的副本批次。
---

会话先检查安装事实的身份和容量，再调用订阅组副本采用候选。成功后记录安装事实并协调本地编辑预测。
