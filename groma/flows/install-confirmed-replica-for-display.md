---
type: Groma Flow
title: 确认副本变更进入渲染
groma:
  id: install-confirmed-replica-for-display
---

客户端采用已准备的副本批次，收集确认视图和预测覆盖的变化，再交给渲染。步骤表达职责交接；显示目标安装和网格计算由各自的调度阶段推进。

## Steps

| From | To | Action |
| --- | --- | --- |
| [确认批次调度](../systems/verdantor/containers/client/components/pipeline.md "pipeline") | [副本组采用](../systems/verdantor/containers/client/components/connection-adopt.md "connection-adopt") | 准备候选批次并采用；成功后记录安装事实 |
| [确认批次调度](../systems/verdantor/containers/client/components/pipeline.md "pipeline") | [表现需求应用](../systems/verdantor/containers/client/components/demand.md "demand") | 收集表现视图及变化范围 |
| [表现需求应用](../systems/verdantor/containers/client/components/demand.md "demand") | [CPU 地形显示](../systems/verdantor/containers/client/components/targets.md "targets") | 应用获准显示范围，安装目标或刷新受影响条目 |
