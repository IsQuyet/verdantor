# Verdantor

**Verdantor** 是一款用 **Rust + Bevy 0.20** 构建的高性能体素沙盒引擎，聚焦在同一 **`0.5m` 实时可编辑世界**中统一融合**平滑自然地形、人工硬方块与（演进中的）体素流体**。

| 有效视距 | 原生 2K 稳态 (`Borderless`) | 主 / 阴影批次 | 几何显存 / 体素内存 | 工作区体量 |
| --- | --- | --- | --- | --- |
| **`2,048 m`** (`L0–L4`，归一化 SSE `0.007`) | **`227.8 FPS`** *(P50 `4.39 ms` · P99 `6.19 ms` · GPU `3.72 ms`)* | **`2` / `4`** 间接提交 | **`86.6 MiB` / `14.95 MiB`** (`0.295 B/v`) | **9 库 + `apps/client` + `benchmarks/`** |

> 以上为 **M9 封版（`b87f9be2`）**（九库架构重整 + 表面驱动惰性体积生成 + 6 套真 3D 地形预设与 `EpicOverworld` + 分辨率无关归一化 SSE + 权威近身活跃区驻留 + 确定性安全出生点 + 两阶段 POT Hi-Z 2-bit 异步反馈）在 RTX 4060 Laptop / Vulkan / `2560×1440 Borderless` / `2048m`（`L0–L4` 3,058 网格 / 531 万驻留三角形，冷加载 `4.70 s`，全 7 阶段 `valid=true accept=true`、`severe=0`）下的真机实测；历史里程碑（`v0 → M8 封版 → M9 封版`）完整对比见 [LEDGER.md](LEDGER.md)。

---

## 核心特性

- **能力导向的九库 Workspace，纯 Rust 核心域**：`crates/` 下按领域能力拆分为 `voxel`、`worldgen`、`world`、`mesher`、`physics`、`storage`、`content`、`simulation`、`renderer` 九个无循环依赖能力库，`apps/client`（`verdantor`）与 `benchmarks/`（`verdantor-bench`）均为独立二进制消费方，全仓零 `unsafe` 业务代码。
- **权威世界与物理/渲染彻底解耦**：`crates/world::VoxelWorld` 维护唯一权威多尺度体素数据与稀疏编辑覆盖；`crates/mesher` 提供纯无状态表面提取库（**Marching Cubes + Transvoxel** 1:2 水密过渡 + **BlockMesh** + **ContactSurface**，见 [ADR-0004](docs/adr/0004-mc-transvoxel-primary-mesher.md)）；`crates/physics::PhysicsWorld` 与 `crates/renderer::VisualStreamer` 各自独立按需从权威体素派生碰撞与视觉几何，不再跨消费者强制共享几何缓存或受视觉 LOD 生命周期绑架。
- **VDB 宽分支稀疏目录与单层原子换挡**：`32³` 写页宽分支稀疏目录与 O(1) 区间剪枝（见 [ADR-0005](docs/adr/0005-vdb32-simple-summary-and-o1-pruning.md)），配合统一多尺度滤波金字塔与单层原子换挡（见 [ADR-0006](docs/adr/0006-unified-filter-pyramid-and-single-layer-swap.md)），支持 `2,048m (L0–L4)` 360° 旋转无关流式加载、`crates/storage` 的 `redb` 单文件 ACID 持久化（见 [ADR-0001](docs/adr/0001-redb-domain-agnostic-persistence.md)）与跨重启可见的稀疏脏块远景叠加。
- **页式 GPU Arena + 两阶段 Hi-Z 间接绘制 + 光照解耦**：
  - `16 B/vertex` 紧凑 GPU 打包（`Uint32x4` 位置 + 八面体法线 + 材质权重）与 `u16`/`u32` 索引，支持 GPU Compute 视锥裁剪、两阶段 POT Hi-Z 遮挡剔除与 `multi_draw_indexed_indirect_count` 间接绘制；
  - 独立 **GPU 3D 环形光照体**（`256×192×256` = `60 MiB`）与硬件三线性防漏采样，修改光源/地形光照零重构网；
  - 动态全局渲染参数经 Bevy 0.20 原生持久 **`ShaderBuffer`** 原地更新，搭配 `DepthPrepass + SMAA High / TAA+CAS + HDR Bloom` 与 12 分钟连续昼夜循环。
- **数据驱动内容包与三层可观测体系**：`packs/core/` 零 Rust 改动扩展 15 种双形态 PBR 物质、配方与 10×8 空间背包 / Dock 轮盘；内置两态 `F3` 性能卡片、`F4` 地表 LOD/光照覆盖层、`F9` 连续帧 CSV 录制、`F10`/自动冻结诊断包、诚实多阶段基准脚本与可选 Tracy / GPU Pass 时间戳剖析（见 [ADR-0004（可观测性）](docs/adr/0004-three-tier-observability-and-honest-benchmarks.md)）。

---

## 快速开始

安装 [Rustup](https://rustup.rs/) 后，仓库通过 `rust-toolchain.toml` 自动选用指定工具链，开箱即编即跑：

```sh
git clone https://github.com/IsQuyet/verdantor.git
cd verdantor
cargo run --release -p client
```

### 安装官方 1K PBR 纹理包（可选）

为保持 Git 仓库纯净（零大体积二进制贴图），默认构建自带纯色回退渲染可直接运行。如需完整 15 套 1K CC0 PBR 贴图（反照率 / 法线 / 粗糙度 / AO）：

1. 前往本仓库 **GitHub Releases** 下载 `verdantor-core-textures-1k.zip`；
2. 解压至仓库根目录，确保贴图位于 `packs/core/textures/*.jpg`；
3. 重新运行 `cargo run --release -p client`，启动时将自动烘焙 `1024×1024 × 16` 层 `Texture2DArray` 与 11 级 Mipmap。

素材全部源自 [ambientCG](https://ambientcg.com/)（CC0 1.0），清单见 [packs/core/textures/CREDITS.md](packs/core/textures/CREDITS.md)。

### 常用按键

| 类别 | 按键 | 功能 |
| --- | --- | --- |
| **移动与建造** | `WASD` / `Space` / `Shift` / `F` | 移动 / 跳跃（飞行态升降） / 切换行走与飞行 |
| | `左键` / `右键` | 按硬度破坏 / 增量放置或 SDF 塑形（支持长按连续） |
| | `1–8` / `滚轮` / `Tab` | 切换 8 槽 Dock / 呼出快速轮盘 |
| | `E` / `C` / `R` | 10×8 空间背包与合成 / 形态与形状上下文 / 旋转 |
| **显示与诊断** | `F3` / `F4` | 切换性能卡片 HUD / 切换地表 LOD 与光照覆盖层 |
| | `F9` / `F10` | 开关连续帧时序 `.csv` 录制 / 导出诊断快照 `.toml` |
| | `F11` / `Esc` | 切换无边框全屏与窗口 / 暂停菜单与设置 |

---

## 实测性能基准（M9 封版 @ `b87f9be2`）

测试环境：`NVIDIA GeForce RTX 4060 Laptop GPU`（Vulkan，Driver `621.47`）/ `Intel Core i7-12650H` / Windows 11 / `--release` / `2560×1440 Borderless` / `2,048m (L0–L4)` / 归一化 SSE `0.007` + `100%` 渲染比例 + `SMAA High` + `DepthPrepass` + `HDR Bloom` + 15 套 1K PBR（`54/54` 贴图，VSync/帧率上限全关）。

| 基准阶段（7 阶段全量，`valid=true accept=true`） | P50 / P99 | 主 / 阴影批 | 备注 |
| --- | --- | --- | --- |
| `warmup_cold`（2048m 冷加载） | **`4.70 s`** | `2 / 4` | 3,058 网格 / 531 万三角；体素 `14.95 MiB`（`0.295 B/v`），几何显存 `86.60 MiB` |
| `steady`（10s 稳态，2,238 帧） | **`4.39 ms` (`227.8 FPS`)** / **`6.19 ms`** | `2 / 4` | 0 严重掉帧；GPU 总计 `3.72 ms`（`opaque 1.50` + `depth 0.16` + `shadow 0.64`） |
| `straight`（128m @ `48 m/s`） | **`4.84 ms` (`206.7 FPS`)** / `18.92 ms` | `2 / 4` | 0 严重掉帧；`gpu_peak = 87.00 MiB` |
| `turnaround`（768m 往返 @ `48 m/s`） | **`5.33 ms` (`187.8 FPS`)** / `22.49 ms` | `2 / 4` | 0 严重掉帧；`cov_recovery = 0.84 s`，`global_settle = 1.19 s` |
| `root_jitter`（16 次跨界） | **`5.17 ms` (`193.3 FPS`)** / `16.58 ms` | `2 / 4` | 0 严重掉帧；`cov_recovery = 0.00 ms`，零滞回抖动 |
| `edit`（12 硬砖 + 6 雕刻） | 硬砖 **`9.74 ms`** / 雕刻 **`15.63 ms`** | `2 / 4` | CPU `0.027 / 0.127 ms`，`integrity_passed = true` |
| `persist`（落盘 + 热重开 + 384m 淘汰） | `flush 50.04 ms` · `reopen 6.05 ms` | `2 / 4` | `redb = 72 KiB`，`l1 = true`，`integrity_passed = true` |

> 同机 `EpicOverworld`（`e9313f38`）2K 2048m 实测稳态 **`292.3 FPS`**（`3.42 / 4.80 ms`，GPU `2.17 ms`，几何显存 `40.44 MiB`，冷加载 `7.50 s`）；完整纵向演进（`v0 → M8 封版 → M9 封版`）见 [LEDGER.md](LEDGER.md)。

```sh
# 静态检查与全仓测试
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

# 前台真机多阶段基准（构建独立 verdantor-bench，PowerShell）
cargo build --release -p bench --bin verdantor-bench --features gpu-timing
# scripts/bench_runner.ps1 默认自动补传 --pack <repo>/packs/core（显式 --pack 优先）
./scripts/bench_runner.ps1 -Suite render -ProfileFeatures gpu-timing -ExtraArgs @("--bench-timeout-secs","420")
```

---

## Workspace 架构

```mermaid
flowchart LR
    voxel["crates/voxel\n32³ Chunk / 8³ Brick · VDB · 米制与 LOD 值类型"]
    worldgen["crates/worldgen\n程序化噪声 · 真 3D 地形预设 · 区间分类"]
    mesher["crates/mesher\nMarching Cubes + Transvoxel + BlockMesh + ContactSurface"]
    content["crates/content\n内容注册表 · packs/core 加载"]
    physics["crates/physics\n近身 L0 碰撞体 · 射线 · 角色胶囊"]
    storage["crates/storage\nredb ACID 持久化 · 存档元数据与玩家状态"]
    world["crates/world\n权威 VoxelWorld · 近身活跃驻留 · 脏集与撤销"]
    simulation["crates/simulation\n无头模拟规则 · 安全出生 · 背包 · 建造与 SDF 塑形"]
    renderer["crates/renderer\n视觉流式 LOD · 光照体 · 页式 GPU Arena · Hi-Z 间接绘制"]
    client["apps/client\n玩家端 verdantor · 输入 · 交互 · UI · 诊断"]
    bench["benchmarks/\n独立基准 verdantor-bench · 多阶段报告与校验"]

    voxel --> worldgen
    voxel --> mesher
    voxel --> content
    voxel --> physics
    mesher --> physics
    voxel --> storage
    content --> storage
    voxel --> world
    worldgen --> world
    voxel --> simulation
    content --> simulation
    physics --> simulation
    world --> simulation
    voxel --> renderer
    worldgen --> renderer
    mesher --> renderer
    content --> renderer
    world --> renderer
    simulation --> client
    storage --> client
    renderer --> client
    simulation --> bench
    storage --> bench
    renderer --> bench
```

- [`crates/voxel`](crates/voxel)：`32³` Chunk / `8³` Brick 三列压缩体素内核、宽分支 VDB 与基础空间/LOD 值类型（零依赖纯 Rust）。
- [`crates/worldgen`](crates/worldgen)：程序化地形生成、区域分类、多尺度求值与确定性安全出生查询（仅依赖 `voxel`）。
- [`crates/mesher`](crates/mesher)：无状态表面提取库（Marching Cubes + Transvoxel 1:2 水密过渡、BlockMesh 与 ContactSurface，仅依赖 `voxel`）。
- [`crates/content`](crates/content)：材质、方块、物品、配方注册表与核心内容包定位加载（依赖 `voxel`）。
- [`crates/physics`](crates/physics)：独立近身 L0 碰撞体缓存 `PhysicsWorld`、射线求交与角色胶囊运动（依赖 `voxel`、`mesher`）。
- [`crates/storage`](crates/storage)：唯一绑定 `redb` 的持久化能力库，负责世界元数据、结构化玩家状态、净差异脏块事务与坏档隔离（依赖 `voxel`、`content`）。
- [`crates/world`](crates/world)：纯净权威世界数据核 `VoxelWorld`，管理多尺度编辑覆盖、撤销与检查点脏集协议（仅依赖 `voxel`、`worldgen`）。
- [`crates/simulation`](crates/simulation)：可无头运行的玩法机制库，涵盖空间背包、Dock、多形状建造事务、SDF 塑形与体素拾取破坏（依赖 `voxel`、`content`、`physics`、`world`，零 Bevy/渲染/存储依赖）。
- [`crates/renderer`](crates/renderer)：完整视觉生产链，包含 360° 视口 SSE `LodTree`、独立视觉流式管线、GPU 3D 环形光照体、页式 GPU Arena、Compute 视锥/两阶段 Hi-Z 遮挡剔除与间接绘制。
- [`apps/client`](apps/client)：玩家端二进制 `verdantor`，承载标题页、设置、输入、交互、UI、`F3`/`F4`/`F9`/`F10` 诊断与单机世界装配。
- [`benchmarks`](benchmarks)：独立基准二进制 `verdantor-bench`，承载单进程多阶段真实 GPU 基准、严格有效性校验与 TOML/CSV 报告输出（零依赖 `apps/client`）。
- [`packs/core`](packs/core)：官方核心内容包（`pack.toml` / `materials.toml` / `recipes.toml`）。

---

## 工程文档与许可

- **性能与架构账本**：[LEDGER.md](LEDGER.md)
- **领域术语表**：[GLOSSARY.md](GLOSSARY.md)
- **架构决策记录（ADR）**：[docs/adr/](docs/adr/)
- **可复现架构实验报告**：[docs/experiments/](docs/experiments/)
- **工程铁律与风格规范**：[AGENTS.md](AGENTS.md) · [STYLE.md](STYLE.md)

代码采用 **Apache-2.0** 协议，详见 [LICENSE](LICENSE)；官方 1K PBR 素材采用 **CC0 1.0**，详见 [packs/core/textures/CREDITS.md](packs/core/textures/CREDITS.md)；重置前的旧版 `v0` 归档于只读标签 `archive/v0-20261206`。
