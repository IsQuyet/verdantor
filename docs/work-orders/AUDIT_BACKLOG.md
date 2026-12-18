# 审计把关台账（Audit Backlog & Rejection Log）

> 本文件分类沉淀各工单在 **Claude Code + 协调者双审** 过程中经严格把关后未纳入当期修复的条目，分为两大分区：
> 1. **延后非阻塞观察项（Deferred Non-Blocking）**：有实际改进价值、但超出当期垂直切片边界或低优先级的条目，供后续关联工单顺手收口或专项整理；
> 2. **明确拒绝的过度设计 / 越界建议（Rejected Over-Engineering & Scope Creep）**：经核实违背 `AGENTS.md` 铁律、强行引入虚假抽象或超出需求边界的提议，永久记录拒绝依据，防止后续会话重复提出。

---

## 状态约定

- `open`：待后续择机评估/处理
- `planned`：已归口到具体后续工单
- `done`：已收口解决（附 commit）
- `rejected`：已正式拒绝（永久留档作工程品味护栏）

---

## 一、延后非阻塞观察项（Deferred Non-Blocking）

| 编号 | 来源 | 位置 | 观察内容与影响 | 当期过滤理由 | 建议归口 / 状态 |
| --- | --- | --- | --- | --- | --- |
| AB-001 | Wave 1 · `01` | `crates/client/src/bench.rs`（`summarize`） | 空样本切片返回全 `0.0` 的 `FrameSummary` 兜底；当前所有调用方均非空，若未来漏采样本，全零兜底可能把缺陷伪装成 `0.00 ms`。 | 不影响当前全部基准与测试路径，避免为防御分支再拉一轮返工。 | `open`（后续改回 `Option<FrameSummary>` 或 `debug_assert!(!samples.is_empty())`） |
| AB-002 | Wave 1 · `01` | `crates/client/src/bench.rs`（`EditBenchPhase::ColdLoad`）、`crates/client/src/persist.rs`（`PersistPhase::ColdLoad`） | `resolve_bench_burst_budget` 已对编辑与持久化基准默认初始化 `burst_load_budget = false`，两处冷载结束后的 `sync.burst_load_budget = false` 赋值属于冗余语句。 | 行为完全无害，无需扩大改动面。 | `open`（后续触碰两文件时顺手清理） |
| AB-003 | Wave 1 · `02` | `crates/client/src/diagnostics.rs`（`handle_debug_hotkeys`） | `F10` 导出文件名使用秒级 Unix 时间戳（`diag-<ts>.toml` / `ring-<ts>.csv`），同一秒内连按两次会覆盖前一次导出。 | 属导出体验润色，避免在工单 02 扩展命名防重机制。 | `planned` → 工单 `25 (FR-01)`（同秒触发/并发导出防重，复用于 `23`） |
| AB-004 | Wave 1 · `02` | `crates/client/src/diagnostics.rs`（`build_diagnostic_snapshot`） | TOML `[perf]` 同时包含环形缓冲末行（帧 `N`）的三段耗时与当前帧（帧 `N+1`）的 `sync.queue_snapshot()` 实时队列状态，语义上跨 1 帧。 | 保持现有 TOML 结构兼容与最小改动，未阻塞排障主链路。 | `planned` → 工单 `25 (FR-01)`（统一事实源与区分事件当帧/导出时状态，复用于 `23`） |
| AB-005 | Wave 1 · `02` | `crates/client/src/camera.rs`（`RenderScalePresenter`） | `<100%` 渲染缩放与暂停态 30 FPS 离屏合成纹理（`Rgba8UnormSrgb`）尚未配置专有 GPU 调试标签（RenderDoc 下为默认名）。 | `camera.rs` 不在工单 02 最小文件边界内，严控跨文件扩散。 | `done`（工单 `06` · `9b33d85` 已补齐 `verdantor_render_scale_*` 调试标签） |
| AB-006 | Wave 1 · `02` | `crates/client/src/world_sync.rs`（`record_render_cpu_end`） | `render_cpu_ms` 量度 `RenderApp` 从 `First` 到 `RenderSystems::PostCleanup` 的调度墙钟，在 VSync 或背压下会包含交换链获取/呈现等待（`bevy_render::view::window`）。 | 已在代码文档明确口径；拆分 `prepare/encode` 与 `present` 等待属更细粒度剖析需求。 | `open`（若 M10 需细拆呈现等待再评估） |
| AB-007 | Wave 1 · `02` | `crates/client/Cargo.toml`、`crates/client/src/diagnostics.rs` | Bevy 0.20.1 中 `bevy/trace_tracy` 已传递开启 `bevy/trace` 且 `RenderPlugin` 自动挂载 `RenderDiagnosticsPlugin`，当前显式声明与防重挂载存在轻微冗余。 | 显式声明对读者与未来升级 Bevy 版本更安全、零运行开销。 | `open`（升级 Bevy 时复核） |
| AB-008 | Wave 1 合流 | `crates/client/src/radial_ui.rs:1020`（`radial_wheel_shared_dock_context_sculpt_and_zero_arbitrage_loop`） | 82 路测试并发跑满共享 Rayon 池时偶发一次超时失败（碰撞网格尚未就绪即执行 `raycast().unwrap()`），重跑稳定通过。 | 既有测试并发时序脆弱性，与工单 01/02 改动无关。 | `done`（工单 `08` · `f4facfa`/`6eb5dfa` 已去除全局 `is_idle()` 依赖，改为确定性等待局部碰撞就绪与双射线命中） |
| AB-009 | Wave 2 · `03` | `crates/client/src/title.rs`（`sanitize_ascii_display`） | 外部手动放入 `saves/` 的非 ASCII 世界目录名（例如两个不同中文名目录 `甲`、`乙`）按单字符替换为 `?` 后，列表显示与删除确认弹窗文案相同，不利于肉眼区分。 | 正常建档入口已强制纯 ASCII；外部目录区分属边缘体验优化。 | `open`（后续改用可区分 ASCII 十六进制转义或保留短哈希后缀） |
| AB-010 | Wave 2 · `04` | `crates/client/src/menu.rs`、`crates/client/src/main.rs` | 通过 `--repro-pose` 启动的无盘内存世界（`streamer.storage().is_none()`）仍复用 `Save & Title` 按钮文案，实际执行无盘退回。 | 仅限开发者复现命令模式，不涉及玩家数据安全。 | `planned` → 工单 `23`（统一 Dev/复现态文案区分） |
| AB-011 | Wave 3 · `09` | `crates/world/src/storage.rs`（`inspect_world_storage`） | 只读检查接口当前尚未同步检查并报告 `META_TABLE` 中 `world_instance_id` 长度异常（`open()` 会拒开该异常）。 | 不影响运行期数据安全与正常检查，留作后续顺手补齐。 | `open`（后续触碰 `storage.rs` 时顺手补充异常摘要项） |
| AB-012 | Wave 3 · `09` | `crates/world/src/storage.rs`（`SharedState::pending`） | 持续磁盘写故障期间，FIFO `VecDeque<PendingBatch>` 持续积压载荷与 `pending_dirty_count` 逐次遍历统计尚无专项高压上限测量。 | 正常磁盘与常规故障恢复下队列极短，持续断盘场景归后续专项长跑/压力评估。 | `open`（后续可在 `34 (BM-08)` 或持久化压力复核时评估） |
| AB-013 | Wave 4 · `08` | `crates/world/src/streamer.rs`（`cache_restored_l0`） | 若某 L0 块通过 `mesh_cache` 恢复且 `ChunkData` 尚未异步生成期间，已加载邻块在边界体素同步编辑，该块 `Gen` 回包重构前的极短窗口内 `is_chunk_collision_ready` 仍依据旧缓存返回 `true`。 | 既有边界微窗口，不阻塞主链路；后续触碰 `streamer.rs` 时顺手为该邻块补记 `needs_mesh`。 | `open` |
| AB-014 | Wave 4 · `08` | `crates/world/src/streamer.rs`（`record_faulted_chunk_and_refresh_neighbors`） | 若此前通过 `mesh_cache` 写入 `staged_meshes`/`collider` 的块随后被标为故障，`is_chunk_collision_ready` 已立即返回 `false`，顺手同步清理残留 `staged_meshes` 与 `collider` 槽位可使射线拾取态更彻底干净。 | 低风险防卫性润色，不阻塞当前验收。 | `open` |
| AB-015 | Wave 5 · `07` | `crates/client/src/mesh_pack.rs`（`align_triangle_materials`） | `if id == 0 || weight <= 0.0` 对异常合成输入中的 `NaN` 权重会跳过过滤分支，改为 `!weight.is_finite() || weight <= 0.0` 更稳健。 | 正常网格权重均为有限非负数，低风险防御润色。 | `open` |
| AB-016 | Wave 5 · `07` | `crates/world/src/streamer.rs`（`update_focus`） | `update_focus` 形参仍命名 `load_radius: i64`，而 `update_focus_with_projection` 与 `LodViewParams` 已统一为 `root_radius`。 | 纯参数命名统一，不影响公开调用语义。 | `open` |

---

## 二、明确拒绝的过度设计 / 越界建议（Rejected Over-Engineering & Scope Creep）

| 编号 | 来源 | 提议内容 | 拒绝依据（铁律 / 工程原则） | 状态 |
| --- | --- | --- | --- | --- |
| REJ-001 | Wave 2 · `03`（实现初稿） | 在 `saves.rs` 的 `WORLD_ARTIFACT_FILES` 中额外加入仓内并无生产者的 `world.db` 文件名作为坏档/删除判定标识。 | **画蛇添足 / 脱离权威 ADR**：`ADR-0001` 仅确立 `world.redb`（及现有 `chunks.log`），仓内不存在 `world.db` 生产者；无依据放宽删除白名单会扩大误删无关目录风险，已在 `660588c` 中移除。 | `rejected` |
| REJ-002 | Wave 2 · `03`（审计首轮） | 为从黑盒测试证明 `list_worlds` 未曾尝试 `File::open("chunks.log")`，引入可观测文件打开尝试的注入层/间谍机制。 | **违反 `AGENTS.md` 铁律 #1**：`WorldStorage::saved_chunk_count_in_dir` 已彻底从源码删除且 `list_worlds` 仅调用 `WorldStorage::read_meta`；严禁仅为单测窥探系统调用而引入单一消费者的虚假 `Fs` trait / DI 抽象层。 | `rejected` |
| REJ-003 | 前期架构评审 #05 | 将 `8m` 视图防抖死区与 `LodTree` 根格变化合并判断，使跨根格边界 `0.2m` 即绕过 `8m` 防抖。 | **得不偿失的边缘抖动**：绕过 `8m` 死区会在根格边界重新引入往返重算抖动，而远景根格 `0.2m` 偏差肉眼无感；保留现有 `8m` 防抖机制。 | `rejected` |
