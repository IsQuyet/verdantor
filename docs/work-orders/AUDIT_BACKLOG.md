# 审计非阻塞观察台账（Audit Backlog）

> 本文件专门沉淀各工单在 **Claude Code + 协调者双审** 过程中发现、但经评估属于**非阻塞 / 超出当期工单边界**而主动过滤延后的观察项与小改进建议。  
> **使用原则**：执行期工单严守垂直切片边界、拒绝画蛇添足；所有有价值的边缘发现统一记录于此，供后续专项清理、关联工单顺手收口或结构性重构时择优采纳。

---

## 状态约定

- `open`：待后续择机处理
- `planned`：已归口到具体后续工单
- `done`：已收口解决（附 commit）
- `wontfix`：经复评确认无需修改

---

## Wave 1（工单 `01` / `02`）

| 编号 | 来源工单 | 位置 | 观察内容与影响 | 当期过滤理由 | 建议归口 / 状态 |
| --- | --- | --- | --- | --- | --- |
| AB-001 | `01` | `crates/client/src/bench.rs`（`summarize`） | 空样本切片返回全 `0.0` 的 `FrameSummary` 兜底；当前所有调用方均非空，若未来漏采样本，全零兜底可能把缺陷伪装成 `0.00 ms`。 | 不影响当前全部基准与测试路径，避免为防御分支再拉一轮返工。 | `open`（后续改回 `Option<FrameSummary>` 或 `debug_assert!(!samples.is_empty())`） |
| AB-002 | `01` | `crates/client/src/bench.rs`（`EditBenchPhase::ColdLoad`）、`crates/client/src/persist.rs`（`PersistPhase::ColdLoad`） | `resolve_bench_burst_budget` 已对编辑与持久化基准默认初始化 `burst_load_budget = false`，两处冷载结束后的 `sync.burst_load_budget = false` 赋值属于冗余语句。 | 行为完全无害，无需扩大改动面。 | `open`（后续触碰两文件时顺手清理） |
| AB-003 | `02` | `crates/client/src/diagnostics.rs`（`handle_debug_hotkeys`） | `F10` 导出文件名使用秒级 Unix 时间戳（`diag-<ts>.toml` / `ring-<ts>.csv`），同一秒内连按两次会覆盖前一次导出。 | 属导出体验润色，避免在工单 02 扩展命名防重机制。 | `planned` → 工单 `23`（M10 统一 Dev 面板与导出收口） |
| AB-004 | `02` | `crates/client/src/diagnostics.rs`（`build_diagnostic_snapshot`） | TOML `[perf]` 同时包含环形缓冲末行（帧 `N`）的三段耗时与当前帧（帧 `N+1`）的 `sync.queue_snapshot()` 实时队列状态，语义上跨 1 帧。 | 保持现有 TOML 结构兼容与最小改动，未阻塞排障主链路。 | `planned` → 工单 `23`（统一诊断快照数据源与字段分组） |
| AB-005 | `02` | `crates/client/src/camera.rs`（`RenderScalePresenter`） | `<100%` 渲染缩放与暂停态 30 FPS 离屏合成纹理（`Rgba8UnormSrgb`）尚未配置专有 GPU 调试标签（RenderDoc 下为默认名）。 | `camera.rs` 不在工单 02 最小文件边界内，严控跨文件扩散。 | `planned` → 工单 `06`（修改 `camera.rs` 时顺手加 `label`） |
| AB-006 | `02` | `crates/client/src/world_sync.rs`（`record_render_cpu_end`） | `render_cpu_ms` 量度 `RenderApp` 从 `First` 到 `RenderSystems::PostCleanup` 的调度墙钟，在 VSync 或背压下会包含交换链获取/呈现等待（`bevy_render::view::window`）。 | 已在代码文档明确口径；拆分 `prepare/encode` 与 `present` 等待属更细粒度剖析需求。 | `open`（若 M10 需细拆呈现等待再评估） |
| AB-007 | `02` | `crates/client/Cargo.toml`、`crates/client/src/diagnostics.rs` | Bevy 0.20.1 中 `bevy/trace_tracy` 已传递开启 `bevy/trace` 且 `RenderPlugin` 自动挂载 `RenderDiagnosticsPlugin`，当前显式声明与防重挂载存在轻微冗余。 | 显式声明对读者与未来升级 Bevy 版本更安全、零运行开销。 | `open`（升级 Bevy 时复核） |
| AB-008 | Wave 1 合流验证 | `crates/client/src/radial_ui.rs:1020`（`radial_wheel_shared_dock_context_sculpt_and_zero_arbitrage_loop`） | 82 路测试并发跑满共享 Rayon 池时偶发一次超时失败（碰撞网格尚未就绪即执行 `raycast().unwrap()`），重跑稳定通过。 | 既有测试并发时序脆弱性，与工单 01/02 改动无关。 | `planned` → 工单 `08`（局部碰撞就绪改造时顺手收紧测试等待条件） |
