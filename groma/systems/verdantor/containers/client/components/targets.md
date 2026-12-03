---
type: C4 Component
title: CPU 地形显示
status: stable
groma:
  id: targets
  parent: client
  code:
    - scanner: rust
      file: client/terrain-display/src/display/targets.rs
    - scanner: rust
      file: client/terrain-display/src/lib.rs
description: 按区块需求和冻结视图派生可提交的地形记录。
---

接收已获准的显示范围、确认数据与预测覆盖。局部变化按记录的实际邻域依赖使显示结果失效；有界后台工作交回带票号和来源的几何。场景采用前还会核对显示实例与当前来源。
