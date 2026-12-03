---
type: C4 Component
title: 场景资源退役
status: stable
groma:
  id: retirement
  parent: client
  code:
    - scanner: rust
      file: client/render/src/scene/retirement.rs
description: 隐藏旧世界后分帧排空打包与图形资源。
---

轮询旧打包回报，分批撤下场景的资产组，再等渲染器卸载引用与已提交 GPU 工作结束。只有 CPU 和场景两方面的退出义务都履行，客户端才会移交到新世界。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [client/render/src/scene/retirement.rs](../../../../../../client/render/src/scene/retirement.rs) | [client/render/src/scene/release.rs](../../../../../../client/render/src/scene/release.rs) | 等待释放完成 | 资产卸载与 GPU 队列凭证 |
