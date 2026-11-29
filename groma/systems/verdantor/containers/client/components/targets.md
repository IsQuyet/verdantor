---
type: C4 Component
title: 显示目标消费
status: stable
groma:
  id: targets
  parent: client
  code:
    - scanner: rust
      file: client/render/src/display/targets.rs
description: 替换显示组输入并刷新受影响的显示条目。
---

校验退役故障和会话运行身份。全量重查覆盖整个显示组；局部变化通过反向依赖索引定位受影响的目标。
