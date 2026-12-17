# 11: 【实验分支】无裂缝水密主构网器对照（Transvoxel vs 无裙边 SurfaceNets）

**What to build:** 在独立实验分支上撤除无差别预制裙边（`L8`），实现充分优化的 `Marching Cubes + Transvoxel` 过渡单元并与无裙边 `SurfaceNets` 边界缝合方案在同一多地形与自然-硬块交界场景下做全面对照；基于**诚实基准**与硬件 GPU 时间戳产出量化裁决报告，单轨定型全引擎唯一水密无裂缝主构网器，合入主干并补写对应 ADR。

**Blocked by:** 01: 诚实基准口径校准, 02: 现代三层观测底座（Tier 1 环形回溯三段耗时 + Tier 2 工业剖析桥）

**Status:** ready-for-agent

- [ ] 在独立实验分支完成 `Marching Cubes + Transvoxel` 过渡单元（含顶点复用、零多余堆分配与 1:2 LOD 邻接面无缝拼接），并打通**交界裁剪面**与渲染/碰撞共享同一**表面几何**
- [ ] 同场景对照基准（含裙边现行路线）、`MC + Transvoxel` 与无裙边 `SurfaceNets` 边界缝合，实测平原/丘陵/洞穴/复杂硬块交界单块构网耗时（复杂块 `< 2 ms`）、2K 稳态/移动帧率、分 Pass GPU 毫秒耗时、顶点数与几何显存
- [ ] 通过自动化水密几何校验与视觉对照确认跨 LOD 边界悬崖、倒挂洞口、硬块交界与阴影贴图均无裂缝、无挂帘裙边伪影
- [ ] 经维护者依据实测账本拍板唯一胜出方案后，清理实验分支、单轨合入主干（绝不并行保留两套生产构网器）并新增架构决策记录（ADR）
- [ ] 合入前全仓 `cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 全绿，且至少形成 1 个原子提交
