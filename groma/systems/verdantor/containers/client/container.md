---
type: C4 Container
title: 客户端应用
status: stable
groma:
  id: client
  parent: verdantor
description: 运行游戏窗口并编排副本同步和地形显示。
---

Bevy 应用采用确认副本和交接表现输入。当前正式入口同时装配进程内宿主与存档；宿主拥有权威状态，存档写入独立持有数据库资源。
