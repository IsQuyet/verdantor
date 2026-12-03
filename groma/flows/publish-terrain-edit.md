---
type: Groma Flow
title: 从地形编辑到确认和保存
groma:
  id: publish-terrain-edit
---

本地预测提供即时反馈；宿主发布给出权威结果，客户端通过确认副本刷新表现，持久世界通过保存水位确认已写入。

## Steps

| From | To | Action |
| --- | --- | --- |
| [玩家](../actors/player.md "player") | [地形编辑操作](../systems/verdantor/containers/client/components/edit-interaction.md "edit-interaction") | 确认工具和指向后发起编辑 |
| [地形编辑操作](../systems/verdantor/containers/client/components/edit-interaction.md "edit-interaction") | [编辑预测](../systems/verdantor/containers/client/components/prediction.md "prediction") | 申请操作号并尝试即时表现覆盖 |
| [编辑预测](../systems/verdantor/containers/client/components/prediction.md "prediction") | [编辑请求交接](../systems/verdantor/containers/client/components/edit.md "edit") | 排队发送同一份选取意图 |
| [编辑请求交接](../systems/verdantor/containers/client/components/edit.md "edit") | [权威编辑](../systems/verdantor/containers/client/components/editing.md "editing") | 经宿主会话提交，重新核验并发布权威变化 |
| [权威编辑](../systems/verdantor/containers/client/components/editing.md "editing") | [存档提交](../systems/verdantor/containers/client/components/handoff.md "handoff") | 持久世界消费已预留的保存许可，写入后推进保存水位 |
