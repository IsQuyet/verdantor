# 15: M9.1b — GPU Compute 垂直天光列扫描与近景 0.5m 3D 光照泛洪

**What to build:** 在渲染图中落地 GPU Compute 光照核心管线（ADR-0002）：基于工单 `14` 的 `0.5m` 遮挡与发光缓冲，先执行垂直天光列扫描，再通过双缓冲 Ping-Pong Compute 通道在近景 `0.5m` 3D 环形光照体中迭代传播天光与彩色方块光；切换地形着色器直接采样该近景 `0.5m` **三维光照体**，彻底根治 `0.5m` 单砖墙/错位双墙漏光，并把主线程深洞穴同步算光耗时归零。

**Blocked by:** 14: M9.1a — 0.5m 遮挡与发光掩码管线及粗天光摘要

**Status:** ready-for-agent

- [ ] 渲染图内新增带规范调试标签的 Compute 垂直天光列扫描通道与近景 `0.5m` 3D Ping-Pong 泛洪通道，全部由 GPU 原地计算、零 CPU→GPU 大块光照纹理回传
- [ ] 放置与破坏发光方块、挖穿或封死洞顶均在极短帧数内平滑且准确收敛，编辑端到端延迟继续保持 `< 16 ms`
- [ ] 视觉与自动化采样验证：单层 `0.5m` 砖墙、楼板、屋顶及错位 `1.0m` 双砖墙两侧严格阻光，彻底消除放置灯源穿墙漏光
- [ ] 通过 Tier 2 硬件 GPU 时间戳实测汇报垂直扫描与 Ping-Pong Compute 通道的真实 GPU 毫秒耗时、显存占用及 2K 稳态/高速穿洞移动帧率（主线程同步光照尖刺彻底清零）
- [ ] 全仓 `cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 全绿，且至少形成 1 个原子提交
