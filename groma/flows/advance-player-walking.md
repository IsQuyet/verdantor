---
type: Groma Flow
title: 玩家行走与权威固定步
groma:
  id: advance-player-walking
---

客户端按呈现帧采样，宿主以自身固定步推进；画面可用确认地形上的预测持续更新，权威姿势仍来自宿主。

## Steps

| From | To | Action |
| --- | --- | --- |
| [玩家](../actors/player.md "player") | [行走输入与碰撞准备](../systems/verdantor/containers/client/components/walking.md "walking") | 按下行走键并选择方向 |
| [行走输入与碰撞准备](../systems/verdantor/containers/client/components/walking.md "walking") | [行走步进与预测回放](../systems/verdantor/containers/client/components/motion-stream.md "motion-stream") | 将输入交给仍开放的目标固定步 |
| [行走步进与预测回放](../systems/verdantor/containers/client/components/motion-stream.md "motion-stream") | [权威行走求解](../systems/verdantor/containers/client/components/motion-runtime.md "motion-runtime") | 通过本地传输和宿主会话交付，当步求解碰撞和移动 |
| [权威行走求解](../systems/verdantor/containers/client/components/motion-runtime.md "motion-runtime") | [行走步进与预测回放](../systems/verdantor/containers/client/components/motion-stream.md "motion-stream") | 上传权威姿势、对应地形切点和已结束输入步；客户端据此回放未确认输入 |
