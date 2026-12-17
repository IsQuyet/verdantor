# 16: M9.1c — 两级 3D 光照 Clipmap 远近衔接与跨硬件自适应预算

**What to build:** 将近景 `0.5m` GPU 光照体扩展为完整的两级 3D 环形 Clipmap（近景 `0.5m` 1:1 精度 + 远景粗级联），实现两级边界平滑无缝过渡，并按硬件档位/实时帧耗自适应每帧 Compute 迭代预算（不针对单一显卡硬编码参数）；验证通过后正式退役旧版主线程 CPU 同步光照 BFS 求解器与残留迁移路径。

**Blocked by:** 15: M9.1b — GPU Compute 垂直天光列扫描与近景 0.5m 3D 光照泛洪

**Status:** ready-for-agent

- [ ] 远景粗级联光照体覆盖大范围中远景并随观察焦点无跳变滑动，着色器在近景 `0.5m` 与远景粗级联交界处平滑混合，肉眼与截图无亮度断层
- [ ] Compute 每帧传播迭代预算支持跨硬件档位自适应（兼顾旗舰独显高刷与中端笔记本/核显稳定帧时），并可通过设置或质量档位控制
- [ ] 正式删除已由 GPU Compute 完全取代的旧版主线程 CPU 同步光照 BFS 求解逻辑与无用 3D 纹理回传代码，保持零死代码
- [ ] 完成 2K 前台诚实基准复测（稳态、高速穿洞移动、编辑延迟与分 Pass GPU 硬件时间戳）并更新性能账本数据
- [ ] 全仓 `cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 全绿，且至少形成 1 个原子提交
