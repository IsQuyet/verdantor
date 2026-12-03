---
type: C4 Component
title: 世界回收工作线程
status: stable
groma:
  id: world-retirement-worker
  parent: client
  code:
    - scanner: rust
      file: apps/client/src/retirement.rs
description: 在 Bevy 帧外等待旧宿主及显示任务关闭并启动新一轮世界。
---

等待关闭凭证并归集失败，完成后供主帧轮询。收到后续启动请求才调用世界工厂，返回新运行的装配结果。
