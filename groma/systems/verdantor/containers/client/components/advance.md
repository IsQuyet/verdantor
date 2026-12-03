---
type: C4 Component
title: 地形场景推进
status: stable
groma:
  id: advance
  parent: client
  code:
    - scanner: rust
      file: client/render/src/scene/advance.rs
description: 在帧预算内接纳并采用图形打包结果。
---

优先复核来源，撤下已失效的表现，再在周转额度内派发打包。设备资产和图形句柄只在场景侧绑定，适用的旧确认画面可以等新版本追上。

## Relationships

| Source | Target | Description | Technology |
| --- | --- | --- | --- |
| [client/render/src/scene/advance.rs](../../../../../../client/render/src/scene/advance.rs) | [client/terrain-display/src/display/targets.rs](../../../../../../client/terrain-display/src/display/targets.rs) | 读取可采用的显示记录 | NaturalDisplay |
