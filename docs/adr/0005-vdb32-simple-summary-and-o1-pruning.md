# ADR-0005：采用 `VDB-32³ + SimpleRegionSummary` 宽分支稀疏空间目录并移除固定海拔带（`O1`）

- **状态**：已采纳（Accepted，`ISQ-10` / `M8.9`）
- **日期**：2026-12-19
- **实验依据**：[exp-b-vdb-page-size-report.md](../experiments/exp-b-vdb-page-size-report.md)（实测快照 `4be4525`）

## 背景与待决问题

1. 既有体素驻留层采用平铺 `HashMap<ChunkCoord, Arc<ChunkData>>`，纯空天与纯深岩块仍占根表槽位，且缺少解耦于显示树（`LodTree`）的分层单态摘要与活跃位（面向 M9.1 GPU 光照 `EMISSIVE` 与 M9.4 流体 `FLUID_ACTIVE`）。
2. `LodTree` 此前硬编码固定海拔带 `TERRAIN_BAND_MIN_Y_M = -128.0` / `TERRAIN_BAND_MAX_Y_M = 255.0`（`O1`），高空浮岛或深地矿洞会导致垂直根栈膨胀，正常地面冷加载亦多加载大量纯空 L0 块。
3. 需在公平口径下对比：`16³` vs `32³` 写页粒度、`SimpleRegionSummary` vs `DirectionalSummary` 汇总策略，并收口唯一最优布局。

## 最终决策

1. **选定唯一写页布局：`VDB-32³`（`Root HashMap -> SuperNode(4³) -> MidNode(4³) -> ChunkData(32³)`）**，**不引入 `16³` 写页**，并依据工程铁律一在转正时剔除无第二消费者的 `Page16`、`Column8`、`VoxelPage` trait 与 `NodeSummary` trait。
   - **依据**：同用 `compact_touched` 增量压缩与 `EmissiveRules` 按列调色板预筛后，`VDB-32³ + Simple` 在 128m 真实地形+编辑场景下内存降至 **`0.2167 B/voxel`（`33.28 MiB`，优于平铺 `HashMap` `-0.36 MiB`，目录缩小 `81%` 至 `50.0 KiB`）**；`34³` 构网 Halo 吞吐两类集合全部第一（混合地表 `219.7 Mvox/s`，高于 `Flat` `+3.5%` / 高于 `16³` `+6.9%`；内域 `290.5 Mvox/s`，高于 `Flat` `+6.6%` / 高于 `16³` `+9.6%`）；`1×1` 编辑 `10.7–11.4 us` 与平铺持平，且与现有 `32³` 构网、redb 持久化键、`LightWorld` 1:1 坐标对齐。`16³` 在跨 8 页 `R=3m` 雕刻上仅快 `10.8 us`（`-5.9%`），不足以抵消 `+1.20 MiB` 内存、`6.7×` 目录膨胀、构网读取下降与 `~7.2×` 存档键拆分成本。
2. **选定唯一摘要策略：`RegionSummary`（`Empty / Solid / Mixed` + `FLUID_ACTIVE` + `EMISSIVE`）+ 显式 `EmissiveRules`**，**淘汰 `DirectionalSummary`**。
   - **依据**：`DirectionalSummary` 导致写时重封变慢 `7.9–8.6×` 且拖慢对齐 `32³` 查询 `+15.9%`；唯一构造函数 `VdbVolume::new(emissive: EmissiveRules)` 强制调用方显式传入自发光判定规则，避免静默漏标。
3. **撤销安全合同**：`EditUndo` 同时记录 `(world, before, after)` 与 `volume_id`，`apply_undo` 执行全量前置校验，发现目标体素已被后续编辑修改或卷不匹配时整批原子返回 `Err(UndoConflict)`，杜绝过期撤销静默覆写。
4. **彻底移除固定海拔带（`O1`）并引入 3D 局部保守 Lipschitz 裁剪**：
   - 删除 `TERRAIN_BAND_MIN_Y_M / MAX_Y_M`，改为 `LodContentBounds`（生成器解析非均匀区间 + 视窗内稀疏脏块区间）驱动根栈，并在 `TerrainGenerator::lod_may_be_non_uniform` 中叠加宏观倍频 5×5 局部采样 ± 解析 Lipschitz 界、高频倍频幅值包络与洞穴/海面带，使高起伏山脉旁的低洼平原上空也能 3D 剪枝。
   - `CAMERA_LOCAL_EDIT_RADIUS_M` 经产品确认收紧为 `CHUNK_SIZE_METERS`（`16.0m`，仅保活玩家近身 1 格邻域用于纯空/深岩首格建造）作为过渡态，避免强拆大范围冗余空域 L0 块；已立正式工单 **`ISQ-49`（`M8.11`）** 后续彻底解除 `edit_block` 对 L0 渲染切分的耦合后移除该近身球。
   - 已立正式工单 **`ISQ-50`（`M8.12`）** 将 `LodContentBounds` 泛化为 3D 每轴可选边界并统一生成器 3D 盒子分类接口，原生支持垂直/单轴无限与任意方向夹层空气裁剪；已立正式工单 **`ISQ-51`（`M8.13`）** 在 `VdbVolume` 接入 `WorldStreamer` 时将 `EmissiveRules` 升级为面向动态 `ContentRegistry` 的查找表。
