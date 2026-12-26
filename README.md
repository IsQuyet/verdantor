# Verdantor

**Verdantor** 是一款用 **Rust + Bevy 0.20** 构建的高性能体素沙盒引擎，聚焦在同一 **`0.5m` 实时可编辑世界**中统一融合**平滑自然地形、人工硬方块与（演进中的）体素流体**。

| 有效视距 | 原生 2K 稳态 (`Borderless`) | 实时编辑端到端 (`P50`) | 主 / 阴影批次 | 体素驻留内存 | 工作区体量 |
| --- | --- | --- | --- | --- | --- |
| **`2,048 m`** (`L0–L4`) | **`178.4 FPS`** *(P50 `5.61 ms` · P99 `7.13 ms`)* | **`13.23` / `13.29 ms`** *(`< 16 ms`)* | **`1` / `4`** 批 | **`27.83 MiB`** *(稀疏 L0 池)* | **4 Crates · 0 `unsafe`** |

> 以上为 **M8 封版（`4a79af5`）** 在 RTX 4060 Laptop / Vulkan / `2560×1440 Borderless` / `2048m` 水密 Transvoxel + VDB 稀疏目录 + 统一多尺度滤波金字塔下的 8 阶段硬件实测；从旧版 `v0`（`32 Crates` / `128m` / `28.8 FPS` / `417` 批 / `125.6 ms` 编辑）演进至 M8 的完整版本化记录见 [LEDGER.md](LEDGER.md)。

---

## 核心特性

- **克制 6-Crate 架构，纯 Rust 引擎核**：`voxel`、`mesher`、`world` 零 Bevy 依赖、全仓零 `unsafe` 业务代码；`renderer`（独立渲染与流式网格同步）、`client`（交互玩家端）与 `bench`（独立基准二进制 `verdantor-bench`）按真实边界物理隔离；单机唯一权威世界，线程间直接共享不可变 `Arc<ChunkData>` 与 `Arc<SurfaceGeometry>`。
- **水密多尺度构网与共享碰撞**：唯一表面重建主线 **Marching Cubes + Transvoxel**（自然曲面与 1:2 水密过渡，见 [ADR-0004](docs/adr/0004-mc-transvoxel-primary-mesher.md)）+ **BlockMesh**（人工硬边）+ **ContactSurface**（交界裁剪）；渲染与物理碰撞严格复用同一份几何提取结果，绝不重复构网。
- **VDB 宽分支稀疏目录与单层原子换挡**：`32³` 写页宽分支稀疏目录与 O(1) 区间剪枝（见 [ADR-0005](docs/adr/0005-vdb32-simple-summary-and-o1-pruning.md)），配合统一多尺度滤波金字塔与 `MeshSwapBatch` 单层原子换挡（见 [ADR-0006](docs/adr/0006-unified-filter-pyramid-and-single-layer-swap.md)），支持 `2,048m (L0–L4)` 360° 旋转无关流式加载、`redb` 单文件 ACID 持久化（见 [ADR-0001](docs/adr/0001-redb-domain-agnostic-persistence.md)）与跨重启可见的稀疏脏块远景叠加。
- **单批次 GPU 渲染管线与光照彻底解耦**：
  - `24 B/vertex` 紧凑 GPU 打包（`Unorm16x4` 位置 + 八面体法线 + 材质权重）与 `u16` 索引；
  - 独立 **GPU 3D 环形光照体**（`256×192×256` = `60 MiB`）与硬件三线性防漏采样，修改光源/地形光照零重构网；
  - 动态全局渲染参数经 Bevy 0.20 原生持久 **`ShaderBuffer`** 原地更新，零材质脏标、零 BindGroup 重建，搭配 `DepthPrepass + SMAA High / TAA+CAS + HDR Bloom` 与 12 分钟连续昼夜循环。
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

## 实测性能基准（M8 封版 @ `4a79af5`）

测试环境：`NVIDIA GeForce RTX 4060 Laptop GPU`（Vulkan，Driver `621.47`）/ `Intel Core i7-12650H` / Windows 11 / `--release` / `2560×1440 Borderless` / `2,048m (L0–L4)` / `lod-quality=med` + `100%` 渲染比例 + `SMAA` + `DepthPrepass` + `HDR Bloom` + 15 套 1K PBR（`54/54` 贴图，VSync/帧率上限全关）。

| 基准阶段（`scripts/bench_runner.ps1 -Suite full`） | P50 / P99 | 主 / 阴影批 | 备注 |
| --- | --- | --- | --- |
| `steady`（10s 稳态，1,759 帧） | **`5.61 ms` (`178.4 FPS`)** / **`7.13 ms`** | `1 / 4` | 0 严重掉帧；体素 `27.83 MiB`，几何显存 `317.69 MiB` |
| `straight`（128m @ `48 m/s`） | `6.18 ms` / `15.68 ms` | `1 / 4` | 0 严重掉帧；`gpu_peak = 335.58 MiB` |
| `turnaround`（768m 往返 @ `48 m/s`） | `7.42 ms` / `22.39 ms` | `1 / 4` | 0 严重掉帧；`cov_recovery = 259 ms` |
| `root_jitter`（16 次跨界） | `5.61 ms` / `7.18 ms` | `1 / 4` | `cov_recovery = 0 ms`，零滞回抖动 |
| `ex_moving`（1,500m 探索 @ `48 m/s`） | `7.55 ms` / `20.85 ms` | `1 / 4` | 0 严重掉帧；`p99_slope = -0.835 ms/km` |
| `edit`（12 硬砖 + 6 雕刻） | 硬砖 **`13.23 ms`** / 雕刻 **`13.29 ms`** | `1 / 4` | CPU `0.79 / 2.64 ms`，`integrity_passed = true` |
| `persist`（落盘 + 热重开 + 384m 淘汰） | `flush 109.6 ms` · `reopen 3.46 ms` | `1 / 4` | `redb = 86 KiB`，`l1 = true`，`integrity_passed = true` |

> 完整纵向演进（`v0 → M8.3 → M8 封版`）见 [LEDGER.md](LEDGER.md)。注：本次 8 阶段 `full` 实测 `correctness_passed = true` 且稳态/常规移动/编辑/持久化均 0 严重掉帧，但 `ex_catch_up` 阶段出现 5 帧 `>= 50ms` 尖峰，按基准门禁口径该轮记为 `is_valid = false / acceptance_eligible = false`（仅作封版性能观测，不以正确性通过代替整轮通过）。

```sh
# 静态检查与全仓测试（419 tests）
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

# 前台真机多阶段基准（构建独立 verdantor-bench，2K Borderless 全显式参数，PowerShell）
cargo build --release -p bench
# 如需采集 GPU Pass 时间戳：cargo build --release -p bench --features bench/gpu-timing
# scripts/bench_runner.ps1 默认自动补传 --pack <repo>/packs/core（显式 --pack 优先）
./scripts/bench_runner.ps1 -Suite full -WarmupSecs 3.0 -SteadySecs 10.0 -ExpectedRes "2560x1440" -LodMax 4 -ExtraArgs @("--lod-quality","med","--render-scale","100","--aa","smaa","--vsync","off","--max-fps","off")
```

---

## Workspace 架构

```mermaid
flowchart LR
    voxel["crates/voxel\n32³ Chunk / 8³ Brick 三列压缩 · VDB 稀疏目录"]
    mesher["crates/mesher\nMarching Cubes + Transvoxel + BlockMesh + ContactSurface"]
    world["crates/world\n世界生成 · 多尺度 LOD · 光照 · 碰撞 · 编辑 · redb 持久化"]
    renderer["crates/renderer\n相机 · 昼夜 · 统一 PBR 着色器 · 3D 光照体 · 流式网格同步"]
    client["crates/client\n玩家端 verdantor · 交互 · UI · 诊断与自动冻结"]
    bench["crates/bench\n独立基准 verdantor-bench · 多阶段报告与校验"]

    voxel --> mesher
    voxel --> world
    mesher --> world
    voxel --> renderer
    mesher --> renderer
    world --> renderer
    renderer --> client
    world --> client
    mesher --> client
    voxel --> client
    renderer --> bench
    world --> bench
    mesher --> bench
    voxel --> bench
```

- [`crates/voxel`](crates/voxel)：`32³` Chunk / `8³` Brick 三列压缩体素内核与宽分支 VDB 稀疏目录（纯 Rust）。
- [`crates/mesher`](crates/mesher)：Marching Cubes + Transvoxel（1:2 水密过渡）、BlockMesh 与 ContactSurface 统一表面重建（纯 Rust）。
- [`crates/world`](crates/world)：世界生成、统一滤波金字塔与多尺度 LOD、稀疏脏块叠加、体素光照、共享碰撞、编辑事务与 `redb` ACID 持久化（纯 Rust）。
- [`crates/renderer`](crates/renderer)：Bevy 0.20 单材质合批渲染管线、GPU 3D 环形光照体、持久 `ShaderBuffer` 全局参数、昼夜循环、相机缩放、只读核心包定位与底层帧/GPU 计时原语。
- [`crates/client`](crates/client)：玩家端二进制 `verdantor`，承载标题页、设置、背包、编辑、持久化生命周期、`F3`/`F4`/`F9`/`F10` 诊断与自动冻结（不含任何基准分支）。
- [`crates/bench`](crates/bench)：独立基准二进制 `verdantor-bench`，承载单进程多阶段真实 GPU 基准、严格有效性校验与 TOML/CSV 报告输出（零依赖 `crates/client`）。
- [`packs/core`](packs/core)：官方核心内容包（`pack.toml` / `materials.toml` / `recipes.toml`）。

---

## 工程文档与许可

- **性能与架构账本**：[LEDGER.md](LEDGER.md)
- **领域术语表**：[GLOSSARY.md](GLOSSARY.md)
- **架构决策记录（ADR）**：[docs/adr/](docs/adr/)
- **可复现架构实验报告**：[docs/experiments/](docs/experiments/)
- **工程铁律与风格规范**：[AGENTS.md](AGENTS.md) · [STYLE.md](STYLE.md)

代码采用 **Apache-2.0** 协议，详见 [LICENSE](LICENSE)；官方 1K PBR 素材采用 **CC0 1.0**，详见 [packs/core/textures/CREDITS.md](packs/core/textures/CREDITS.md)；重置前的旧版 `v0` 归档于只读标签 `archive/v0-20261206`。
