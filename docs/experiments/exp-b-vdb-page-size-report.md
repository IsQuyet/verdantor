# EXP-B（ISQ-10 / M8.9）：VDB 宽分支稀疏目录、16³ vs 32³ 写页对照与 O1 固定海拔带移除实验报告

> **实验分支**：`exp-12-vdb-page-size`（基线 `4bf472b31949e0c9b4b4757a3547b059f4e9aa83`，实测代码快照 `4be4525`，本次提交仅更新本报告文档、零 Rust 源码改动）
> **采集时间（UTC）**：`2026-12-19T16:03:26Z`
> **机器与工具链**：`rustc 1.97.1 (8bab26f4f 2026-07-14)` / `12th Gen Intel(R) Core(TM) i7-12650H (10C/16T)` / `15.8 GiB RAM` / `Windows 11 10.0.26200`
> **基准命令**：`cargo run -j 6 --locked --release -p world --example bench_vdb_pages`
> **约束核验**：严格 4 Crate（`voxel` / `mesher` / `world` / `client`）、0 新增依赖、0 自写 `unsafe`、仅触及 `crates/voxel/`、`crates/world/` 与本报告。

---

## 1. 架构设计与公平对照口径

1. **固定深度 OpenVDB 风格宽分支稀疏目录（`crates/voxel/src/vdb.rs`）**：
   - 层级：`Root HashMap<[i64; 3], RootEntry> -> SuperNode(4³=64) -> MidNode(4³=64) -> Page(16³ 或 32³)`。
   - 每个内部节点使用 `default_value + non_default_mask: u64 + child_mask: u64` 位图异常掩码与单指令 `POPCNT` 秩寻址：均匀区域折叠为 `uniform_tiles` 或直接消隐，绝不分配子节点/混合页；整节点恢复均匀时自动向上折叠并回收内存。
   - **叶子写页公平复用底层压缩原语**：`32³` 写页直接复用现有 `ChunkData`（`4³ = 64` 个 `8³` 压缩 Brick，`Column<B>` `u64` 位图）；`16³` 写页使用 `Page16`（`2³ = 8` 个 `8³` 压缩 Brick，`Column8<B>` `u8` 位图），两者共享完全一致的 `NaturalBrick`、`PaletteBrick<BlockId>` 与 `PaletteBrick<LiquidId>`。
   - **同口径写时压缩与自发光摘要**：
     - `Flat HashMap (32³)` 基线使用新增的 `ChunkEditor::finish_compacted()`，与 `VdbVolume::commit_edits` 执行**完全一致的增量触及砖压缩（`compact_touched`）**，消除此前基线做全块 `compacted()` 导致的口径偏差。
     - `VdbVolume` 提供 `EmissiveRules`（按列调色板预筛：均匀列 `O(1)` 跳过、非发光混合砖 `O(P)` 零解包快拒，仅当调色板命中候选发光 ID 时最坏 `O(512)` 校验压缩位码以兼容死条目且免密度解包，与 `ContentRegistry` 的 `block_emissive` / `natural_emissive` 模型一致）及 `EmissiveClassifier::General` 通用谓词；本报告使用 `EmissiveRules { block: Some(|b| b == BlockId(8)), .. }` 维持实时精确 `FLUID_ACTIVE` + `EMISSIVE` 摘要。
   - **双汇总策略同场对比**：
     - `SimpleRegionSummary`（`12 B`）：`RegionState(Empty | Solid(VoxelSample) | Mixed)` + `SummaryFlags(FLUID_ACTIVE | EMISSIVE)`，面向 M9.1 GPU 光照与 M9.4 流体元胞自动机预留活跃位。
     - `DirectionalSummary`（`20 B`）：在 `SimpleRegionSummary` 基础上增加 `DirectionalBounds`（6 轴 1/16 保守空域跨度 `empty_spans: [u8; 6]`、6 面全不透明掩码 `face_opaque: u8`、8 卦限非空掩码 `non_empty_octants: u8`）。
   - **调用方持有路径缓存访问器 `PathAccessor`**：缓存 `SuperNode -> MidNode -> Leaf`，使用无分支 XOR-位移坐标命中判定（兼容正负坐标）与 `(volume_id, generation)` 严格代次失效（`VdbVolume::clone` 为每个克隆体分配独立 `volume_id`，消除分叉克隆同代次误命中）；`read_box`、`query_region_summary` 与 `read_box_flat_hashmap` 均使用 `i128` 区间上界运算防止 `i64::MAX` 边界上溢。
   - **全口径可达内存统计 `MemoryBreakdown`**：平铺 `HashMap` 基线与所有 VDB 变体采用完全一致的 `hashmap_heap_bytes`（`hashbrown` 7/8 满载 + 控制字节）、`Arc` 控制块（`2 * size_of::<usize>()`）、内部节点向量容量、页头/列目录与 `8³` Brick 堆载荷统计。
2. **O1 固定海拔带彻底移除（`crates/world/`）**：
   - 删除 `crates/world/src/lod_tree.rs` 中硬编码的 `TERRAIN_BAND_MIN_Y_M = -128.0` 与 `TERRAIN_BAND_MAX_Y_M = 255.0`。
   - 改为 `TerrainGenerator::non_uniform_y_bounds_m()` 解析非均匀垂直区间（默认配置精确收敛至 `[-63.00m, +16.29m]`）+ `LodOverlay::dirty_y_bounds_in_range_m()`（仅查询落在相机垂直视窗内的稀疏脏块区间，防止地面旧编辑与高空浮岛跨数千米互相拉长根栈）+ `WorldStreamer` 48m 翻译不变相机近身可编辑邻域。

---

## 2. 128m 驻留世界内存实测（铁律 `<= 0.35 B/voxel`）

测试场景：`TerrainGenerator::new(TerrainConfig::default())` 生成 `17×17×17 = 4,913` 个 `32³` 块（`160,989,184` 体素），并叠加 `41,710` 次真实玩家编辑（120 处地表建筑含 20 盏自发光灯石 `core:lantern_stone`、40 次半径 3m 自然地形雕刻、15 处水池）。

### 2A. 纯自然地形

| 方案 | B/voxel | 总内存 (MiB) | 目录开销 (KiB) | 页头/列目录 (MiB) | Brick 载荷 (MiB) | Super | Mid | Mixed 页 | Uniform 瓦片 | 共享 Brick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Flat HashMap (32³)` | 0.2187 | 33.57 | 264.1 | 1.59 | 31.73 | 0 | 0 | 1,444 | 3,469 | 64,870 |
| `VDB-32³ + Simple` | **0.2163** | **33.21** | **50.0** | **1.44** | 31.73 | 8 | 59 | 1,444 | 148 | 64,870 |
| `VDB-32³ + Directional` | 0.2164 | 33.22 | 61.8 | 1.44 | 31.73 | 8 | 59 | 1,444 | 148 | 64,870 |
| `VDB-16³ + Simple` | 0.2241 | 34.41 | 333.6 | 2.36 | 31.73 | 18 | 277 | 10,382 | 1,242 | 64,870 |
| `VDB-16³ + Directional` | 0.2247 | 34.49 | 417.0 | 2.36 | 31.73 | 18 | 277 | 10,382 | 1,242 | 64,870 |

### 2B. 叠加真实玩家建造/雕刻/放水后（`41,710` 次编辑）

| 方案 | B/voxel | 总内存 (MiB) | 目录开销 (KiB) | 页头/列目录 (MiB) | Brick 载荷 (MiB) | Mixed 页 | 共享 Brick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Flat HashMap (32³)` | 0.2191 | 33.64 | 264.1 | 1.59 | 31.78 | 1,444 | 65,146 |
| `VDB-32³ + Simple` | **0.2167** | **33.28** | **50.0** | **1.44** | 31.78 | 1,444 | 65,146 |
| `VDB-32³ + Directional` | 0.2168 | 33.29 | 61.8 | 1.44 | 31.78 | 1,444 | 65,146 |
| `VDB-16³ + Simple` | 0.2246 | 34.48 | 333.8 | 2.37 | 31.78 | 10,391 | 65,146 |
| `VDB-16³ + Directional` | 0.2251 | 34.56 | 417.3 | 2.37 | 31.78 | 10,391 | 65,146 |

**内存结论**：
- 全部方案均大幅优于 `<= 0.35 B/voxel` 铁律（冗余裕度 > 35%）。
- `VDB-32³ + Simple` 比当前 `Flat HashMap` **更省内存（`-0.36 MiB` / `-1.07%`）**：3,469 个均匀天空/深岩块折叠为 `148` 个位图瓦片，省去全部均匀 `Arc<ChunkData>` 堆壳，目录从 `264.1 KiB` 降至 `50.0 KiB`（`-81%`）。
- `VDB-16³ + Simple` 相比 `VDB-32³ + Simple` 增加 **`+1.20 MiB`（`+3.6%`，`+0.0079 B/voxel`）**：底层共享 `8³` Brick 完全一致（`31.78 MiB`），增量全部来自 `10,391` 个混合 `16³` 页的 `Arc<FrozenPage16>` 页头/列目录（`+0.93 MiB`）与 `277` 个 `MidNode`（`+283.8 KiB`，目录体积为 `VDB-32³` 的 `6.7×`）。

---

## 3. 单笔刷编辑、重新封页与撤销/压缩延迟（`us`，`warmup=20, samples=201`）

注：`Flat HashMap (32³)` 与全部 VDB 方案均采用**按 `8³` 砖合批写入 + `compact_touched` 增量压缩**（`Flat` 调用 `ChunkEditor::finish_compacted()`）；VDB 同时维护 3 层稀疏目录折叠与 `EmissiveRules`（非发光砖 `O(P)` 快拒、命中候选砖最坏 `O(512)` 位码校验）/ `FLUID_ACTIVE` 摘要更新；每次球形雕刻涵盖 `925` 个体素（半径 `3m = 6` 格），撤销后逐字节核验内存 0 泄漏回归。

| 工作负载 | 方案 | Commit p50 (us) | Commit p95 (us) | Commit p99 (us) | Undo p50 (us) | Undo p95 (us) | Undo p99 (us) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1×1 方块 (页内)` | `Flat HashMap (32³)` | 10.30 | 13.90 | 20.80 | 9.30 | 12.70 | 31.50 |
| | **`VDB-32³ + Simple`** | **11.40** | **15.60** | **23.30** | **10.40** | **12.90** | **21.30** |
| | `VDB-32³ + Directional` | 97.70 | 138.00 | 229.80 | 96.10 | 136.00 | 257.30 |
| | `VDB-16³ + Simple` | **10.40** | **10.70** | **11.20** | **9.40** | **9.70** | **9.80** |
| | `VDB-16³ + Directional` | 34.30 | 39.70 | 45.70 | 33.40 | 42.70 | 52.40 |
| `1×1 方块 (跨边界)` | `Flat HashMap (32³)` | 9.40 | 11.00 | 27.80 | 8.20 | 9.30 | 36.80 |
| | **`VDB-32³ + Simple`** | **10.70** | **21.80** | 137.30 | **9.40** | **19.20** | **28.10** |
| | `VDB-32³ + Directional` | 96.50 | 157.10 | 192.60 | 95.00 | 154.50 | 222.20 |
| | `VDB-16³ + Simple` | **9.30** | **9.60** | **17.90** | **8.10** | **8.40** | **11.10** |
| | `VDB-16³ + Directional` | 29.00 | 38.90 | 69.20 | 27.60 | 35.80 | 70.70 |
| `R=3m 球形雕刻 (页内, 925 格)` | `Flat HashMap (32³)` | 131.40 | 199.10 | 317.10 | 104.00 | 159.10 | 231.50 |
| | **`VDB-32³ + Simple`** | **171.60** | **258.00** | **312.80** | **114.20** | **159.30** | **272.80** |
| | `VDB-32³ + Directional` | 475.50 | 653.40 | 805.30 | 399.90 | 536.90 | 691.60 |
| | `VDB-16³ + Simple` | **160.80** | **187.50** | **237.40** | **106.20** | **115.30** | **133.10** |
| | `VDB-16³ + Directional` | 218.00 | 287.20 | 417.20 | 158.10 | 231.60 | 378.40 |
| `R=3m 球形雕刻 (跨 8 页角点, 925 格)` | `Flat HashMap (32³)` | 117.70 | 147.60 | 239.90 | 105.70 | 163.10 | 220.40 |
| | **`VDB-32³ + Simple`** | **183.00** | **250.30** | **316.80** | **121.40** | **168.00** | **281.10** |
| | `VDB-32³ + Directional` | 1,446.50 | 1,765.60 | 2,029.60 | 1,343.00 | 1,671.70 | 1,939.00 |
| | `VDB-16³ + Simple` | **172.20** | **233.60** | 351.70 | **110.70** | **162.30** | **218.10** |
| | `VDB-16³ + Directional` | 390.70 | 542.20 | 620.20 | 309.20 | 437.30 | 496.20 |

**编辑延迟结论（公平口径下的关键翻转）**：
- **公平对齐后，`VDB-32³ + Simple` 与 `Flat HashMap (32³)` 在常规单格建造上已基本持平**：`1×1` 编辑仅 `10.7–11.4 us`（Flat 为 `9.4–10.3 us`，目录+摘要附加成本约 `1.1–1.3 us`），远低于 `16 ms` 帧预算的 `0.1%`。
- **`16³` 写页的编辑优势收窄至 `~10.8 us`（`~6%`）**：在同口径 `compact_touched` + `EmissiveRules` 下，`R=3m` 页内雕刻 `VDB-16³` 仅比 `VDB-32³` 快 `10.8 us`（`160.8` vs `171.6 us`）；跨 8 页角点雕刻 `VDB-16³` 也仅比 `VDB-32³` 快 `10.8 us`（`172.2` vs `183.0 us`，`-5.9%`），而 `VDB-32³` 的 commit p99（`316.8 us`）反而略低于 `VDB-16³`（`351.7 us`）。
- `VDB-32³` 在跨 8 页球形雕刻上高于无摘要的 `Flat HashMap`（`183.0` vs `117.7 us`，净差 `+65.3 us`），两者在该路径上的结构差异在于 `VDB-32³` 需额外执行 8 个受触及页的 3 层目录摘要聚合、`MidNode`/`SuperNode` 紧凑向量维护（含 `shrink_to_fit`）与 `EditUndo` 封装（本实验未单独做逐函数火焰图拆分）；该 `+0.065 ms` 换取了全局只读单态摘要、`FLUID_ACTIVE` 与 `EMISSIVE` 活跃位实时精确可用。

---

## 4. 构网 `34³` Halo 吞吐与单点读取延迟

### 4A. `34³` Halo 读取吞吐（`39,304` 体素/块，10 轮均值）

| 方案 | 混合地表块 (`242` 块) `us/chunk` | 混合地表块 `Mvox/s` | 全部内域块 (`324` 块) `us/chunk` | 全部内域块 `Mvox/s` |
| --- | ---: | ---: | ---: | ---: |
| `Flat HashMap (32³)` | 185.16 | 212.3 | 144.29 | 272.4 |
| **`VDB-32³ (PathAccessor)`** | **178.89** | **219.7** | **135.29** | **290.5** |
| `VDB-32³ (uncached)` | 180.36 | 217.9 | 139.08 | 282.6 |
| `VDB-16³ (PathAccessor)` | 191.22 | 205.5 | 148.32 | 265.0 |
| `VDB-16³ (uncached)` | 191.47 | 205.3 | 144.69 | 271.6 |

### 4B. 单点查询延迟（`100,000` 点，`ns/lookup`）

| 访问模式 | `Flat HashMap` | `VDB-32³ (uncached)` | `VDB-32³ (PathAccessor)` | `VDB-16³ (uncached)` | `VDB-16³ (PathAccessor)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冷随机全 128m (`cold_random_128m`) | 161.5 ns | **146.9 ns** | 152.0 ns | 202.4 ns | 204.1 ns |
| 局部相干扫描 (`coherent_local_sweep`) | 37.5 ns | 51.2 ns | **16.1 ns** (`2.33×`) | 47.1 ns | **14.0 ns** (`2.68×`) |

**读取吞吐结论**：
- **`VDB-32³ (PathAccessor)` 在两类 `34³` 构网 Halo 集合上全部排名第一**：混合地表块 `178.89 us/chunk`（`219.7 Mvox/s`，吞吐高于 `Flat` `+3.5%`、高于 `VDB-16³` `+6.9%`），全部内域块 `135.29 us/chunk`（`290.5 Mvox/s`，吞吐高于 `Flat` `+6.6%`、高于 `VDB-16³` `+9.6%`），既享受到均匀块高位图短路，又避免 `16³` 跨页切分放大。
- **冷随机单点查询上，`VDB-32³ (uncached)`（`146.9 ns`）亦显著快于 `Flat HashMap`（`161.5 ns`）与 `VDB-16³`（`202.4 ns`）**：因为根表从 4,913 项缩小至 8 个 `SuperNode`，完全常驻 L1/L2 缓存；相干局部扫描时 `PathAccessor` 进一步将单点查询压缩至 `14–16 ns`（`2.33–2.68×` 加速）。

---

## 5. `SimpleRegionSummary` vs `DirectionalSummary` 增量对比

| 指标 | `VDB-32³` (`Simple` -> `Directional`) | Delta | `VDB-16³` (`Simple` -> `Directional`) | Delta |
| --- | --- | ---: | --- | ---: |
| 128m 驻留内存（纯自然） | `33.21 -> 33.22 MiB` (`+11.8 KiB`) | `+0.03%` | `34.41 -> 34.49 MiB` (`+83.4 KiB`) | `+0.24%` |
| `1×1` 编辑 p50 | `11.40 -> 97.70 us` | **`+757%` (`8.57×`)** | `10.40 -> 34.30 us` | **`+230%` (`3.30×`)** |
| `R=3m` 跨 8 页雕刻 p50 | `183.00 -> 1,446.50 us` | **`+690%` (`7.90×`)** | `172.20 -> 390.70 us` | **`+127%` (`2.27×`)** |
| 混合块内 `8³` 子盒查询 (10k 次, `2013` 空命中) | `3,667.7 -> 3,264.2 ns` | `-11.0%` | `3,297.5 -> 3,038.6 ns` | `-7.9%` |
| 对齐 `32³` 块查询 (10k 次, `2525` 空命中) | `79.7 -> 92.4 ns` | `+15.9%`（更慢） | `122.2 -> 160.5 ns` | `+31.3%`（更慢） |

**汇总策略结论**：
- 在 `EmissiveRules` 按列调色板预筛启用后，`DirectionalSummary` 的写时重封惩罚高达 **`7.9–8.6×`**，而仅在混合块 `8³` 子盒查询带来 `8–11%` 收益，且反而拖慢对齐 `32³` 块查询 `16–31%`。
- 因此主目录汇总明确拍板选用 **`SimpleRegionSummary`（`Empty / Solid / Mixed` + `FLUID_ACTIVE` + `EMISSIVE`）**；未来 M9.1 若需垂直天光遮挡掩码，应独立在光照子系统按需维护，不污染体素写热路径。

---

## 6. O1 固定海拔带移除：高空 `+4,000m` 与深地 `-1,000m` 对齐实证

测试配置：`max_lod = 4`、`root_radius = 8`（`2,048m` 视距，L4 根边长 `256m`），`TerrainGenerator::default()` 解析非均匀区间为 `[-63.00m, +16.29m]`。在 `+4,111.5m`（`+16` 根，携带默认地表 `0m` 生成器）与 `-1,008.5m`（`-4` 根）放置相同 3 块编辑浮岛/地堡结构：

| 场景海拔 | 旧硬编码 `[-128, 255]` 根范围与根数 | 新 O1-Free 根范围与根数 | 根数削减倍数 | 活跃叶子数 | 相对地面 Cut 逐项一致 |
| --- | --- | --- | ---: | ---: | :---: |
| 地面基准 (`+15.5m`) | `ry=[-1..=0]`（`578` 根） | `ry=[-1..=0]`（`578` 根） | `1.00×` | 606 | 基准 |
| 浮空岛 (`+4,111.5m`) | `ry=[-1..=16]`（`5,202` 根） | `ry=[15..=16]`（`578` 根） | **`9.00×`** | 606 | **`true`** |
| 深地矿洞 (`-1,008.5m`) | `ry=[-5..=0]`（`1,734` 根） | `ry=[-5..=-4]`（`578` 根） | **`3.00×`** | 606 | **`true`** |

同时，`WorldStreamer` 端到端测试（`streamer_o1_sky_island_at_4000m_and_deep_mine_at_minus_1000m`）验证了精确非对齐海拔 `y = +4,000.0m` 与 `y = -1,000.0m` 下均可保持 `<= 2` 层垂直根栈、就地放置方块并立即生成共享碰撞体，且 `high_plateau_above_default_terrain_band_never_false_positives_as_open_sky` 与 `open_air_above_terrain_band_is_ready_once_covering_sky_node_is_delivered` 全部通过。

---

## 7. 综合权衡与明确选型结论（待维护者拍板）

### 方案权衡总表

| 维度 | `VDB-32³ + Simple` | `VDB-16³ + Simple` |
| --- | --- | --- |
| 128m 驻留内存 | **胜出**（`0.2167 B/vox`，比 Flat 还省 `0.36 MiB`，目录小 `6.7×`） | `0.2246 B/vox`（`+1.20 MiB` / `+3.6%`，仍优于 `0.35` 铁律） |
| `1×1` 单格建造 p50 | **基本持平**（`10.7–11.4 us`，与 `Flat` 仅差 `~1 us`） | `9.3–10.4 us`（仅快 `~1 us`） |
| `R=3m` 球形雕刻 p50 / p99 | `171.6 us`（页内）/ `183.0 us`（跨 8 页，p99 **`316.8 us`**） | 仅快 `10.8 us`（`160.8` / `172.2 us`，跨 8 页 p99 `351.7 us`） |
| `34³` 构网 Halo 吞吐 | **全面第一**（混合 `219.7` / 内域 `290.5 Mvox/s`） | `205.5` / `265.0 Mvox/s`（吞吐低 `6.5%–8.8%`） |
| 对齐 `32³` 摘要查询 | **胜出**（`79.7 ns`） | `122.2 ns`（慢 `53%`） |
| 冷随机单点查询 | **胜出**（`146.9 ns`，优于 `Flat` `161.5 ns`） | `202.4 ns`（慢 `38%`） |
| 现有生态迁移成本 | **极低**：与 `32³` 构网块、`WorldStorage` redb 键、`LightWorld` 1:1 对齐 | **高**：持久化键膨胀 `~7.2×`，需维护双坐标映射 |

### 明确推荐结论（无悬念单胜出）

1. **写页布局选定：`VDB-32³ + SimpleRegionSummary`（放弃 `16³` 写页进入主干）**。
   - 经公平口径校准并启用 `EmissiveRules` 按列调色板预筛后，`16³` 写页在 `R=3m` 雕刻上仅领先 `~10.8 us`（耗时降 `5.9%–6.3%`），完全不足以抵消其带来的 **`+1.20 MiB` 内存、`6.7×` 目录膨胀、`34³` 构网读取吞吐低 `6.5%–8.8%`、冷随机查询耗时高 `37.8%`** 及 `7.2×` 持久化键重构成本。
   - `VDB-32³ + Simple` 在**内存净省 `0.36 MiB`、目录缩减 `81%`、两类 `34³` 构网读取全部第一（吞吐高于 `Flat` `+3.5%` / `+6.6%`）、冷随机查询耗时降 `9.0%`、相干扫描快 `2.33×`、`1×1` 编辑与 `Flat` 仅差 `1.1 us`** 的同时，与现有 `32³` 全链路 1:1 坐标对齐，是无可争议的最优唯一布局。
2. **汇总策略选定：`SimpleRegionSummary`（`Empty / Solid / Mixed` + `FLUID_ACTIVE` + `EMISSIVE`）+ `EmissiveRules` 按列调色板预筛规则**，彻底淘汰 `DirectionalSummary`。
3. **O1 移除结论**：`crates/world/` 的解析非均匀区间 + 视窗裁剪脏块区间方案已完整验证通过，可随 `ISQ-10` 结论直接合入主干。
4. **生产接入注意事项**：`PathAccessor` 仅应在只读 worker（构网/碰撞/光照）按 `thread_local!` 使用，主线程写路径不长期持有未清理的 `PathAccessor`，避免 `Arc::make_mut` 触发多余内部节点拷贝。

---

## 附录：原始基准输出归档（Verbatim Stdout @ `4be4525`）

```text
=== FINAL_IDLE_BENCH_AT_4BE4525 ===
git_head: 4be4525
timestamp_utc: 2026-12-19T16:03:26Z
rustc: rustc 1.97.1 (8bab26f4f 2026-07-14)
CPU: 12th Gen Intel(R) Core(TM) i7-12650H (10C/16T)
OS: Microsoft Windows 11 家庭版 中文版 10.0.26200
RAM_GB: 15.8
=== EXP-B: VDB Wide-Branch Directory & 16^3 vs 32^3 Write-Page Benchmark ===
128m Resident Cube: 17x17x17 = 4913 chunks (160989184 voxels), populated in 2419.6 ms
Surface/cave mixed sample chunks (interior [-4..4, -2..1, -4..4]): 242 mixed / 324 total

=== 1A. 128m Resident World Memory — Pure Natural Terrain (Iron Law <= 0.35 B/voxel) ===
Flat HashMap (32^3)        | 0.2187 B/vox |  33.57 MiB | dir=  264.1 KiB | hdr= 1.59 MiB | brick=31.73 MiB | sup=0   mid=0    mix=1444  uni=3469  sh_brk=64870
VDB-32^3 + Simple          | 0.2163 B/vox |  33.21 MiB | dir=   50.0 KiB | hdr= 1.44 MiB | brick=31.73 MiB | sup=8   mid=59   mix=1444  uni=148   sh_brk=64870
VDB-32^3 + Directional     | 0.2164 B/vox |  33.22 MiB | dir=   61.8 KiB | hdr= 1.44 MiB | brick=31.73 MiB | sup=8   mid=59   mix=1444  uni=148   sh_brk=64870
VDB-16^3 + Simple          | 0.2241 B/vox |  34.41 MiB | dir=  333.6 KiB | hdr= 2.36 MiB | brick=31.73 MiB | sup=18  mid=277  mix=10382 uni=1242  sh_brk=64870
VDB-16^3 + Directional     | 0.2247 B/vox |  34.49 MiB | dir=  417.0 KiB | hdr= 2.36 MiB | brick=31.73 MiB | sup=18  mid=277  mix=10382 uni=1242  sh_brk=64870

=== 1B. 128m Resident World Memory — After Realistic Player Edits (41710 edit ops) ===
Flat HashMap (32^3)        | 0.2191 B/vox |  33.64 MiB | dir=  264.1 KiB | hdr= 1.59 MiB | brick=31.78 MiB | sup=0   mid=0    mix=1444  uni=3469  sh_brk=65146
VDB-32^3 + Simple          | 0.2167 B/vox |  33.28 MiB | dir=   50.0 KiB | hdr= 1.44 MiB | brick=31.78 MiB | sup=8   mid=59   mix=1444  uni=148   sh_brk=65146
VDB-32^3 + Directional     | 0.2168 B/vox |  33.29 MiB | dir=   61.8 KiB | hdr= 1.44 MiB | brick=31.78 MiB | sup=8   mid=59   mix=1444  uni=148   sh_brk=65146
VDB-16^3 + Simple          | 0.2246 B/vox |  34.48 MiB | dir=  333.8 KiB | hdr= 2.37 MiB | brick=31.78 MiB | sup=18  mid=277  mix=10391 uni=1242  sh_brk=65146
VDB-16^3 + Directional     | 0.2251 B/vox |  34.56 MiB | dir=  417.3 KiB | hdr= 2.37 MiB | brick=31.78 MiB | sup=18  mid=277  mix=10391 uni=1242  sh_brk=65146

=== 2. Single-Brush Edit & Undo/Compaction Latency (warmup=20, samples=201, us) ===
sphere_voxels: interior=925 boundary=925
-- Workload: 1x1_block_interior --
  Flat HashMap (32^3)      | commit p50=  10.30 p95=  13.90 p99=  20.80 | undo p50=   9.30 p95=  12.70 p99=  31.50
  VDB-32^3 + Simple        | commit p50=  11.40 p95=  15.60 p99=  23.30 | undo p50=  10.40 p95=  12.90 p99=  21.30
  VDB-32^3 + Directional   | commit p50=  97.70 p95= 138.00 p99= 229.80 | undo p50=  96.10 p95= 136.00 p99= 257.30
  VDB-16^3 + Simple        | commit p50=  10.40 p95=  10.70 p99=  11.20 | undo p50=   9.40 p95=   9.70 p99=   9.80
  VDB-16^3 + Directional   | commit p50=  34.30 p95=  39.70 p99=  45.70 | undo p50=  33.40 p95=  42.70 p99=  52.40
-- Workload: 1x1_block_boundary --
  Flat HashMap (32^3)      | commit p50=   9.40 p95=  11.00 p99=  27.80 | undo p50=   8.20 p95=   9.30 p99=  36.80
  VDB-32^3 + Simple        | commit p50=  10.70 p95=  21.80 p99= 137.30 | undo p50=   9.40 p95=  19.20 p99=  28.10
  VDB-32^3 + Directional   | commit p50=  96.50 p95= 157.10 p99= 192.60 | undo p50=  95.00 p95= 154.50 p99= 222.20
  VDB-16^3 + Simple        | commit p50=   9.30 p95=   9.60 p99=  17.90 | undo p50=   8.10 p95=   8.40 p99=  11.10
  VDB-16^3 + Directional   | commit p50=  29.00 p95=  38.90 p99=  69.20 | undo p50=  27.60 p95=  35.80 p99=  70.70
-- Workload: sphere_r3m_interior --
  Flat HashMap (32^3)      | commit p50= 131.40 p95= 199.10 p99= 317.10 | undo p50= 104.00 p95= 159.10 p99= 231.50
  VDB-32^3 + Simple        | commit p50= 171.60 p95= 258.00 p99= 312.80 | undo p50= 114.20 p95= 159.30 p99= 272.80
  VDB-32^3 + Directional   | commit p50= 475.50 p95= 653.40 p99= 805.30 | undo p50= 399.90 p95= 536.90 p99= 691.60
  VDB-16^3 + Simple        | commit p50= 160.80 p95= 187.50 p99= 237.40 | undo p50= 106.20 p95= 115.30 p99= 133.10
  VDB-16^3 + Directional   | commit p50= 218.00 p95= 287.20 p99= 417.20 | undo p50= 158.10 p95= 231.60 p99= 378.40
-- Workload: sphere_r3m_boundary_8p --
  Flat HashMap (32^3)      | commit p50= 117.70 p95= 147.60 p99= 239.90 | undo p50= 105.70 p95= 163.10 p99= 220.40
  VDB-32^3 + Simple        | commit p50= 183.00 p95= 250.30 p99= 316.80 | undo p50= 121.40 p95= 168.00 p99= 281.10
  VDB-32^3 + Directional   | commit p50=1446.50 p95=1765.60 p99=2029.60 | undo p50=1343.00 p95=1671.70 p99=1939.00
  VDB-16^3 + Simple        | commit p50= 172.20 p95= 233.60 p99= 351.70 | undo p50= 110.70 p95= 162.30 p99= 218.10
  VDB-16^3 + Directional   | commit p50= 390.70 p95= 542.20 p99= 620.20 | undo p50= 309.20 p95= 437.30 p99= 496.20

=== 3A. Mesher 34^3 Halo Read Throughput (mixed surface chunks=242, all interior chunks=324) ===
-- Chunk Set: mixed_surface --
  Flat HashMap (32^3)        |  185.16 us/chunk |   212.3 Mvox/s
  VDB-32^3 (PathAccessor)    |  178.89 us/chunk |   219.7 Mvox/s
  VDB-32^3 (uncached)        |  180.36 us/chunk |   217.9 Mvox/s
  VDB-16^3 (PathAccessor)    |  191.22 us/chunk |   205.5 Mvox/s
  VDB-16^3 (uncached)        |  191.47 us/chunk |   205.3 Mvox/s
-- Chunk Set: all_interior --
  Flat HashMap (32^3)        |  144.29 us/chunk |   272.4 Mvox/s
  VDB-32^3 (PathAccessor)    |  135.29 us/chunk |   290.5 Mvox/s
  VDB-32^3 (uncached)        |  139.08 us/chunk |   282.6 Mvox/s
  VDB-16^3 (PathAccessor)    |  148.32 us/chunk |   265.0 Mvox/s
  VDB-16^3 (uncached)        |  144.69 us/chunk |   271.6 Mvox/s

=== 3B. Point Lookup Latency (100,000 samples, ns/lookup) ===
-- Pattern: cold_random_128m --
  Flat= 161.5 ns | VDB-32^3 uncached= 146.9 ns, cached= 152.0 ns | VDB-16^3 uncached= 202.4 ns, cached= 204.1 ns
-- Pattern: coherent_local_sweep --
  Flat=  37.5 ns | VDB-32^3 uncached=  51.2 ns, cached=  16.1 ns | VDB-16^3 uncached=  47.1 ns, cached=  14.0 ns

=== 4. SimpleRegionSummary vs DirectionalSummary Query Latency (10,000 queries) ===
  8^3 sub-box inside mixed 32^3 (empty_hits=2013/10000): VDB-32 Simple= 3667.7 ns vs Dir= 3264.2 ns | VDB-16 Simple= 3297.5 ns vs Dir= 3038.6 ns
  32^3 aligned chunk query     (empty_hits=2525/10000): VDB-32 Simple=   79.7 ns vs Dir=   92.4 ns | VDB-16 Simple=  122.2 ns vs Dir=  160.5 ns

=== 5. O1 Altitude Parity & Vertical Root-Stack Reduction (max_lod=4, root_radius=8) ===
  TerrainGenerator::default() analytical non_uniform_y_bounds_m = [-63.00m, 16.29m]
  ground (+15.5m)        | legacy ry=[-1..= 0] ( 578 roots) -> new ry=[-1..= 0] ( 578 roots, 1.00x reduction) | desired_leaves=606
  sky_island (+4111.5m)  | legacy ry=[-1..=16] (5202 roots) -> new ry=[15..=16] ( 578 roots, 9.00x reduction) | desired_leaves=606
  deep_mine (-1008.5m)   | legacy ry=[-5..= 0] (1734 roots) -> new ry=[-5..=-4] ( 578 roots, 3.00x reduction) | desired_leaves=606
  Relative LOD cut parity: sky_island=true, deep_mine=true
```
