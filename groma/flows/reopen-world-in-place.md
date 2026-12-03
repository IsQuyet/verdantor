---
type: Groma Flow
title: 同一窗口内重开世界
groma:
  id: reopen-world-in-place
---

玩家在同一窗口重开。存档世界先保存排空，临时世界可直接退役。CPU 关闭和场景退役并行推进；新世界装配后，以首个确认场景结果恢复操作，后续显示可在更多帧中补齐。

## Steps

| From | To | Action |
| --- | --- | --- |
| [玩家](../actors/player.md "player") | [世界切换](../systems/verdantor/containers/client/components/world-switch.md "world-switch") | 确认在当前窗口重开世界 |
| [世界切换](../systems/verdantor/containers/client/components/world-switch.md "world-switch") | [世界运行所有权](../systems/verdantor/containers/client/components/world-owner.md "world-owner") | 持久世界请求停止接纳新持久变更并排空保存 |
| [持久世界保存排空](../systems/verdantor/containers/client/components/persistent-close.md "persistent-close") | [世界切换](../systems/verdantor/containers/client/components/world-switch.md "world-switch") | 保存成功后进入退役；保存失败保留旧世界及错误 |
| [世界切换](../systems/verdantor/containers/client/components/world-switch.md "world-switch") | [世界运行所有权](../systems/verdantor/containers/client/components/world-owner.md "world-owner") | 隐藏旧场景后取走旧运行，开始关闭宿主和 CPU 显示 |
| [世界运行所有权](../systems/verdantor/containers/client/components/world-owner.md "world-owner") | [世界回收工作线程](../systems/verdantor/containers/client/components/world-retirement-worker.md "world-retirement-worker") | 在帧外等待旧 CPU 任务和宿主退出 |
| [世界切换](../systems/verdantor/containers/client/components/world-switch.md "world-switch") | [场景资源退役](../systems/verdantor/containers/client/components/retirement.md "retirement") | 分帧排空旧场景的打包及资源 |
| [场景资源退役](../systems/verdantor/containers/client/components/retirement.md "retirement") | [GPU 资产释放确认](../systems/verdantor/containers/client/components/scene-gpu-release.md "scene-gpu-release") | 有渲染器时等待相关资产卸载和已提交 GPU 工作 |
| [世界切换](../systems/verdantor/containers/client/components/world-switch.md "world-switch") | [世界运行所有权](../systems/verdantor/containers/client/components/world-owner.md "world-owner") | 两条退役路径都完成后启动新世界，再接收客户端装配结果 |
