# Verdantor

**Verdantor** 是一款用 **Rust + Bevy 0.20** 构建的高性能体素沙盒引擎与游戏，聚焦在同一 **`0.5m` 实时可编辑世界**中统一融合**平滑自然地形、人工硬方块与（演进中的）体素流体**。

| 有效视距 | 原生 2K 稳态 / 移动 (`48 m/s`) | 实时编辑端到端 | 主 / 阴影批次 | 体素驻留内存 | 工作区体量 |
| --- | --- | --- | --- | --- | --- |
| **`2,048 m`** (`L0–L4`) | **`212.3`** / **`219.3 FPS`** *(SMAA High)* | **`9.68` / `9.96 ms`** *(`< 16 ms`)* | **`1` / `4`** 批 | **`0.268 B/voxel`** *(`27.9 MiB`)* | **4 Crates · 0 `unsafe`** |

> 从旧版 `v0`（`32 Crates` / `128m` / `28.8 FPS` / `417` 批 / `125.6 ms` 编辑）推倒重写至当前 **M8.3** 基线，全部实测数据见 [LEDGER.md](LEDGER.md)。

---

## 核心特性

- **极简 4-Crate 架构，纯 Rust 引擎核**：`voxel`、`mesher`、`world` 零 Bevy 依赖、全仓零 `unsafe` 业务代码；单机唯一权威世界，线程间直接共享不可变 `Arc<ChunkData>` 与 `Arc<SurfaceGeometry>`。
- **自然 + 硬边统一构网与共享碰撞**：唯一主线 `SurfaceNets`（自然曲面）+ `BlockMesh`（人工硬边）+ `ContactSurface`（交界裁剪）；渲染与物理碰撞严格复用同一份几何提取结果，绝不重复构网。
- **单批次 GPU 渲染管线与光照彻底解耦**：
  - `24 B/vertex` 紧凑 GPU 打包（`Unorm16x4` 位置 + 八面体法线 + 材质权重）与 `u16` 索引，2,048m 几何显存恒定 **`216 MiB`**；
  - 独立 **GPU 3D 环形光照体**（`256×192×256` = `60 MiB`）与硬件三线性防漏采样，修改光源/地形光照零重构网；
  - 动态全局渲染参数经 Bevy 0.20 原生持久 **`ShaderBuffer`** 原地更新，零材质脏标、零 BindGroup 重建，搭配 `DepthPrepass + SMAA High / TAA+CAS + HDR Bloom` 与 12 分钟连续昼夜循环。
- **2,048m 规范八叉树 LOD 与跨硬件流式**：360° 旋转无关无滞回规范 Render Cut + 定容 CPU/GPU LRU（漫游零显存膨胀），统一跨硬件线程池与低优先级后台调度，稀疏脏块远景叠加支持修改建筑跨重启可见。
- **数据驱动内容包与运行时观测层**：`packs/core/` 零 Rust 改动扩展 15 种双形态 PBR 物质、配方与 10×8 空间背包 / Dock 轮盘；内置两态 `F3` 性能卡片、`F4` 地表 LOD/光照覆盖层、`F9` 连续帧 CSV 录制与 `F10`/Panic 诊断快照（含 `--repro-pose` 一键复现）。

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

## 实测性能基准（M8.3）

测试环境：`NVIDIA GeForce RTX 4060 Laptop GPU`（Vulkan）/ `Intel Core i7-12650H` / Windows 11 / `--release --locked` / `2,048m (L0–L4)` / `100%` 渲染比例 + `SMAA High` + `DepthPrepass` + `HDR Bloom` + 15 套 1K PBR。

| 基准项 | 窗口模式 | 核心实测结果 | 主 / 阴影批 | 内存与显存 |
| --- | --- | --- | --- | --- |
| 稳态场景 (`--bench-scene`) | `2560×1440 Borderless` | **`212.3 FPS`**（P50 `4.71 ms` · P99 `6.49 ms` · max `7.02 ms`） | `1 / 4` | 几何 `216 MiB` + PBR `256 MiB` + 光照体 `60 MiB` |
| `48 m/s` 移动 (`--bench-scene`) | `2560×1440 Borderless` | **`219.3 FPS`**（P50 `4.56 ms` · P99 `6.65 ms` · max `10.38 ms`） | `1 / 4` | 体素驻留 `27.9 MiB`（`0.268 B/voxel`）· 几何峰 `220.4 MiB` |
| 实时编辑 (`--bench-edit`) | `2560×1440 Borderless` | 硬砖 **`9.68 ms`**（CPU `0.79 ms`）· 雕刻 **`9.96 ms`**（CPU `2.17 ms`） | `1 / 4` | 端到端严守 `< 16 ms` |

完整纵向演进（`v0 → M8.3`）与活跃架构盯梢项详见 [LEDGER.md](LEDGER.md)。

```sh
# 静态检查与全仓测试（162 tests）
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

# 前台真机基准（默认 2K Borderless + SMAA High）
cargo run --release --locked -p client -- --bench-scene
cargo run --release --locked -p client -- --bench-edit
```

---

## Workspace 架构

```mermaid
flowchart LR
    voxel["crates/voxel\n32³ Chunk / 8³ Brick 三列压缩"]
    mesher["crates/mesher\nSurfaceNets + BlockMesh + ContactSurface"]
    world["crates/world\n世界生成 · 八叉树 LOD · 光照 · 碰撞 · 编辑 · 持久化"]
    client["crates/client\nBevy 0.20 渲染 · 3D 光照体 · 昼夜 · UI · 观测"]

    voxel --> mesher
    voxel --> world
    mesher --> world
    world --> client
    mesher --> client
    voxel --> client
```

- [`crates/voxel`](crates/voxel)：`32³` Chunk / `8³` Brick 三列压缩体素内核（纯 Rust）。
- [`crates/mesher`](crates/mesher)：自然曲面、人工硬边与交界裁剪统一表面重建（纯 Rust）。
- [`crates/world`](crates/world)：世界生成、八叉树 SSE LOD、稀疏脏块叠加、体素光照、共享碰撞、编辑事务与持久化（纯 Rust）。
- [`crates/client`](crates/client)：Bevy 0.20 单材质合批渲染管线、GPU 3D 环形光照体、持久 `ShaderBuffer` 全局参数、昼夜循环、交互编辑与诊断观测层。
- [`packs/core`](packs/core)：官方核心内容包（`pack.toml` / `materials.toml` / `recipes.toml`）。

---

## 演进路线（Roadmap）

- **已完成（M1–M8.3）**：4-Crate 高性能引擎底座、2km 八叉树 LOD、三态编辑框架与空间背包、1K PBR 与单批次渲染、`F3/F4/F9/F10` 可观测层、GPU 3D 环形光照体解耦与持久 `ShaderBuffer`。
- **进行中（M9-Pre 清债 & 撤温室架构实验）**：
  - `redb` 单文件 ACID 持久化与会话数据安全；
  - 零特权诚实基准校准 + Tier 1 环形回溯三段耗时 + Tier 2 Tracy / 硬件 GPU 时间戳剖析桥；
  - 独立架构实验分支对照：**无裂缝水密主构网器（`Transvoxel` vs 无裙边 `SurfaceNets`）**与 **VDB 式宽分支稀疏空间目录 + 统一多尺度滤波金字塔**。
- **后续里程碑（M9 → M11）**：
  - **M9.1**：GPU Compute `0.5m` 两级 3D Clipmap 光照引擎（彻底解决 `0.5m` 薄墙漏光与深洞穴主线程尖刺）；
  - **M9.2**：统一三态体素流体（活跃区 3D 细胞自动机模拟 + 连续平滑水岸等值面与深度融合渲染 + 游泳物理）；
  - **M9.3**：GPU Hi-Z 深度金字塔遮挡剔除、物理大气天空、体素 AO、手持灯阴影与构网精修；
  - **M10 / M11**：统一开发者调试面板与模块化收口 → 多群系史诗地形与手工建筑差分地标。

---

## 工程文档与许可

- **性能与架构账本**：[LEDGER.md](LEDGER.md)
- **领域术语表**：[GLOSSARY.md](GLOSSARY.md)
- **架构决策记录（ADR）**：[docs/adr/](docs/adr/)
- **M9+ 重整规格书与并行工单**：[docs/specs/m9-architecture-reorg-spec.md](docs/specs/m9-architecture-reorg-spec.md) · [docs/work-orders/README.md](docs/work-orders/README.md)
- **工程铁律与风格规范**：[AGENTS.md](AGENTS.md) · [STYLE.md](STYLE.md) · 长期愿景：[verdantor-book/](verdantor-book/)

代码采用 **Apache-2.0** 协议，详见 [LICENSE](LICENSE)；官方 1K PBR 素材采用 **CC0 1.0**，详见 [packs/core/textures/CREDITS.md](packs/core/textures/CREDITS.md)；重置前的旧版 `v0` 归档于只读标签 `archive/v0-20261206`。
