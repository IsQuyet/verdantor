---
type: C4 Component
title: GPU 资产释放确认
status: stable
groma:
  id: scene-gpu-release
  parent: client
  code:
    - scanner: rust
      file: client/render/src/scene/release.rs
description: 确认渲染侧卸载和已提交 GPU 工作完成。
---

主世界记录移除的资产；渲染提取观察最后一个强句柄释放事件。待所有相关释放被观察，再通过渲染队列的完成回调结束等待。设备更换或跟踪失败时反馈错误。
