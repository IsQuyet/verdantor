---
type: C4 Container
title: 客户端应用
status: stable
groma:
  id: client
  parent: verdantor
description: 运行游戏窗口并编排副本同步和地形显示。
---

应用层在 Bevy 调度中采用确认批次、交接表现输入；副本和渲染分别执行各自的领域规则。
