# 23: M10 — 统一开发者调试面板、Perfetto 导出、流式负载档位与模块化收口

**What to build:** 完成**三层观测体系**的 Tier 3 收口与架构减脂整理：将所有开发向调试开关与空间覆盖视图（LOD 网格、光照遮挡切片、流体活跃区、Hi-Z 剔除统计、冻结视锥、时间控制与 GPU Pass 实时表）统一收口进唯一可折叠开发者面板（保持 `F3` 玩家性能卡简洁，告别散落热键）；支持导出标准 Perfetto / Chrome Trace JSON 时间轴；在设置界面新增跨硬件流式 CPU 负载档位（`Low / Balanced / High`）；同时收口 UI 文本折行排版，并在坚守 4 Crate 边界下将超大单文件按子目录分层模块化、抽离常驻基准代码。

**Blocked by:** 02: 现代三层观测底座（Tier 1 环形回溯三段耗时 + Tier 2 工业剖析桥）, 06: 画质设置单一权威写路径与渲染策略解耦

**Status:** ready-for-agent

- [ ] 新增统一可折叠开发者调试面板，集中承载所有空间 Buffer Visualization 视图切换、GPU Pass 明细、视锥冻结与诊断导出入口；`F3` 精简为稳定玩家级性能卡
- [ ] 诊断回溯支持导出标准 Perfetto / Chrome Trace JSON 格式，拖入 `ui.perfetto.dev` 可直接浏览跨帧/跨线程时间轴
- [ ] 设置界面新增流式 CPU 负载档位（`Low / Balanced / High`）并经设置单一权威写路径持久化，实时生效控制后台并发负载
- [ ] 解决菜单与 HUD 文本折行及响应式排版问题，确保不同分辨率与缩放比下布局整洁无截断
- [ ] 严格保持 4 Crate 边界，将非测试行破千的超大单文件按职责拆分为清晰子目录模块，并将常驻基准入口与生产客户端代码干净分离
- [ ] 全仓 `cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 全绿，2K 基准无退化，且至少形成 1 个原子提交
