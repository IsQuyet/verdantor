# ADR-0006：统一多尺度自然地形滤波金字塔、解耦视图刷新节拍与单层原子换挡契约

- **状态**：已采纳（Accepted，`ISQ-11` / `M8.10`，关联 `ISQ-38`）
- **日期**：2026-12-20
- **实测依据**：
  - 最终收口实测：分支 `25ad325fdece18ca2588627b993b6a0d427cefc4`（`git_dirty = false`，`build_features = ["gpu-timing"]`，`artifact_id = sha256:c9d7bc19d53120281e5e0657661598b93a94d031b19aa914f0e786c47fbb5a54:bytes=79553024`，产物位于 `.local/benchmarks/isq11-25ad325-final/`）。
  - 过程对照实测：无节流对照 `5c9231a`（`artifact_id = sha256:c59921468c61b1f14a50f5f1e0afed72125294adf35a1c4beea1b2b655c10153:bytes=79343616`，运行于 `ISQ-39` 落地前，故其 TOML `meta.runner` 由旧脚本记录为主仓 `3a164b3` / `git_dirty = true`）与主干基线 `a9bf75b`（`artifact_id = sha256:1bb5073df4f93d56d8353137308325ee26b46112157410bfab929f195e40827b:bytes=79312896`）。

## 背景与待决问题

1. **远景特权与双轨分叉（`L3`/`L4`/`L5`/`N1`）**：旧实现在 L2+ 硬关地下洞穴（`L3`）、按粗步长加厚表层草土（`L4`）、仅对编辑区保留 1 格细柱（`L5`），且程序化直接点采样与 `LodOverlay` 脏块降采样使用两套不同算子（`N1`），导致相同体素内容在程序化与编辑路径下远景几何/材质不一致。
2. **全局 `8m` 视图防抖（`N4`）**：客户端 `WorldSyncState::sync_streamer_view` 长期保留 `pos_dist_sq >= 64.0`（`8m`）全局硬防抖，需实测撤除后的增量观察树 CPU 开销与边界抖动帧时，并据此定型最终刷新策略。
3. **双层重复换挡栅栏与跨邻块分组丢失（`N5` / `ISQ-38`）**：`WorldStreamer` 计算完含跨邻块 `TransitionSpec` 的原子换挡簇后，拆散为 `MeshReady` + `MeshUnloaded` 散装事件；客户端被迫重建一套 `superseded` / 子树计数树按父子空间重叠猜测换挡时机，既冗余又丢失跨邻块同帧绑定。

## 核心架构决策

1. **唯一自然地形多尺度滤波算子（`filter_natural_27tap`，消除 `L3`/`L4`/`L5`/`N1`）**：
   - 程序化 `TerrainGenerator::fill_lod_halo_impl`、过渡板条 `sample_lod_natural_point` 与编辑覆写 `LodOverlay` 共同使用同一 **3×3×3 中心对齐二项式滤波核（`[1,2,1]³ / 64`，采样偏移 `[-half, 0, +half]`，零相位偏移）**，在 L0 截断距离域内滤波，并以**表层实体优先（`0 < d < 128`）加权计票**替代 `L4` 粗格地层加厚。
   - 彻底移除 `L3`（粗层按级禁洞）与 `L5`（仅编辑区保细柱）：窄细洞穴在粗尺度自然衰减，大溶洞与石拱自然保留；未改动程序化块注入 `LodOverlay` 后在 L1–L4 与纯程序化路径**逐位完全一致**。
   - *已知权衡与后续跟踪*：当前 L1–L4 为保证与编辑路径逐位一致且暂不引入独立粗体素缓存，直接从 L0 半步长网格采样 `73³` 点阵（高度柱 `4.1×`、3D 点 `8.3×`），推高了 2048m 冷加载耗时；后续优化路线（解析频带限制 + 稀疏脏块真 Mip 金字塔）已记入 `ISQ-54`。
2. **以解耦“空间门 + 时间门”替代 `8m` 全局硬防抖（`N4` 最终定型）**：
   - 无节流对照（`5c9231a`，`> 1mm` 即刷）在 48 m/s 持续高速折返（`turnaround`）下导致每帧重算 `LodTree`，将主线程 `main_cpu` 推高至 `6.098 / 14.335 ms`（`moving p50 / p99 = 7.469 / 15.175 ms`）。
   - 经维护者拍板，客户端 `WorldSyncState::sync_streamer_view_at` 定型为与具体根格边界解耦的复合门控：`immediate || (位移 >= 1.5m && 间隔 >= 33ms)`（即 **1.5m 空间门 + 30Hz 时间门**），配置/投影变化与瞬移（`>= 16m`）走 `immediate` 立即生效，原地 360° 转向与 `< 1.5m` 微抖动天然零开销跳过。
   - 最终实测（`25ad325`）：2K `turnaround` `main_cpu p50 / p99` 从 `6.098 / 14.335 ms` 降至 **`4.325 / 12.248 ms`**（`moving p50 / p99 = 6.673 / 13.256 ms`，`0 severe`、`0 bad_probes`）；2K `root_jitter` 16 次 `0.20m` 往复实现 **`0` 安装 / `0` 卸载 / `0` LRU 颠簸**（`moving p50 / p99 = 5.729 / 6.982 ms`，`main_cpu p50 / p99 = 1.115 / 2.875 ms`）。
3. **单一权威换挡交接契约（`WorldEvent::MeshSwap(MeshSwapBatch)`，收口 `N5` 并覆盖 `ISQ-38`）**：
   - `WorldStreamer::try_release_cluster` 将含多事件原子簇（父子细化/粗化 + 跨邻块 `TransitionSpec` 更新）打包为 `WorldEvent::MeshSwap(MeshSwapBatch { install, unload })`。
   - 客户端移除 `superseded`、`pending_subtree_counts`、`superseded_subtree_counts` 等重复空间树猜测逻辑，改为按 `PendingSwapBatch` 追踪打包倒计数，待整批就绪后单帧一次性安装并退役旧网格；对尚未提交的跨批次祖先/后代重叠与即时编辑自动并入原换挡批次，彻底消除父子重叠、白洞与跨邻块单边缝。

## 诚实量化账本（RTX 4060 Laptop / `SMAA High` / `lod_max=4` / `pbr_ok=true`）

### 整体综合变化与撤除 `L3` 的 GPU Hi-Z 前基准输入（供 `ISQ-18` / `M9.7` 使用）

> 注：下表 2K 基线取 `a9bf75b` `turnaround`（`Windowed 2560×1440`）冷加载与静止段，2K 最终候选取 `25ad325` `turnaround`（`Borderless 2560×1440`，`gpu-timing`）同视角静止段；1080p 双方均为 `Windowed 1920×1080` `straight`。三角形与 GPU 几何显存增量主要由撤除 `L3` 后未剔除的 L2/L3 地下洞穴几何贡献。

| 指标（2048m `Medium` 固定场景） | 基线 `a9bf75b`（含 `L3` 关洞） | `ISQ-11` 最终 (`25ad325`，`gpu-timing`) | 净增量（由原值相减） |
| --- | ---: | ---: | ---: |
| 总渲染三角形 | `10,225,431` | **`16,405,677`** | **`+6,180,246` (`+60.4%`)** |
| GPU 几何显存（`gpu_geom_mib`） | `194.66 MiB` | **`321.72 MiB`** | **`+127.06 MiB` (`+65.3%`)** |
| 非空网格数（L2 网格数） | `2,894` (`317`) | **`2,933` (`356`)** | `+39` (`+39`) |
| 2K 静止帧时 `p50 / p99`（GPU 总耗时 `p50`） | `4.834 / 6.777 ms` (`206.9 FPS`) | **`5.807 / 7.312 ms`**（GPU `5.376 ms`） | **`+0.973 / +0.535 ms`** |
| 1080p 静止帧时 `p50 / p99`（GPU 总耗时 `p50`） | `3.855 / 5.983 ms` (`259.4 FPS`) | **`5.119 / 6.861 ms`**（GPU `4.183 ms`） | **`+1.265 / +0.878 ms`** |
| 2K 冷加载耗时 | `5,459.34 ms` | **`11,508.59 ms`**（`straight` `15.76s`） | **`+6,049.25 ms`**（`73³` 粗滤波 + 洞穴网格） |

### 移动与换挡稳定性实测（`25ad325`，`1.5m + 30Hz` 节流 vs `5c9231a` 无节流对照）

> 注：`main_cpu` 百分位统一采用 `bench.rs` 最近秩公式 `idx = ceil(p * n) - 1`；`straight` 路线不执行 `delivery_probe`，故 `bad_probes` 与 `cov_recovery` 记为 `—`；全部 4 组 `25ad325` 均启用 `--features gpu-timing` 且 `git_dirty = false`。

| 路线（`25ad325`，`valid=true`） | `moving p50 / p99 / max` | `main_cpu p50 / p99`（最近秩） | `gpu_total p50`（`moving`） | `severe` / `bad_probes` | `superseded_max` / `cov_recovery` |
| --- | ---: | ---: | ---: | :---: | ---: |
| 2K `turnaround`（Borderless，`384m` 往返） | **`6.673 / 13.256 / 21.570 ms`** | **`4.325 / 12.248 ms`** | `4.942 ms` | `0` / `0` | `49`（`8` LRU） / `0.00 ms` |
| *对照：2K `turnaround`（`5c9231a` 无节流）* | *`7.469 / 15.175 / 25.957 ms`* | *`6.098 / 14.335 ms`* | *`—`* | *`0` / `0`* | *`33` / `0.00 ms`* |
| 2K `root_jitter`（Borderless，16 次跨根） | **`5.729 / 6.982 / 9.495 ms`** | **`1.115 / 2.875 ms`** | `5.321 ms` | `0` / `0` | **`0`（`0` 安装/卸载）** / `0.00 ms` |
| 2K `straight`（Borderless） | `7.411 / 12.352 / 13.075 ms` | `4.143 / 11.395 ms` | `4.565 ms` | `0` / `—` | `26` / `—` |
| 1080p `straight`（Windowed） | `8.196 / 14.346 / 14.653 ms` | `4.612 / 12.374 ms` | `3.374 ms` | `0` / `—` | `26` / `—` |
