# Verdantor

Verdantor 是一款用 **Rust + Bevy 0.20** 构建的高性能体素沙盒引擎与游戏。当前阶段聚焦打造精干、高速、数据驱动的体素引擎核心：**2,048m 八叉树 SSE 大视距**、**自然曲面（SurfaceNets）+ 人工硬边（BlockMesh）+ 交界裁剪（ContactSurface）混合构网**、**渲染与物理共享几何**、**立体素天光 / RGB 光照 + 连续昼夜 + HDR Bloom** 与 **1 帧实时编辑**。

## 核心特性

- **极简 4-Crate 架构**：`voxel` / `mesher` / `world` / `client`，零 `unsafe` 业务代码，体素底层 100% 纯 Rust（零 Bevy 依赖）。
- **紧凑内存与显存布局**：
  - `32³` Chunk / `8³` Brick 三列压缩，体素驻留仅 **`0.268 B/voxel`**（`27.9 MiB`）；
  - `24 B/vertex` 紧凑 GPU 打包（`Unorm16x4` 位置 + 4×4-bit 顶点光照 + 八面体法线 + 材质权重）与 `u16` 索引，2,048m 全向视距几何显存恒定 **`216 MiB`**；
  - 统一 `TerrainMaterial` + GPU 视锥剔除 + Multi-Draw Indirect，主渲染通道恒定 **`1` 个绘制批次**（阴影 `4` 批）。
- **2,048m（L0–L4）多尺度 LOD**：360° 旋转无关八叉树 SSE 节点选择、滞回防抖、增量流式协调与稀疏脏块远景叠加（修改过的建筑飞远仍可见并跨重启持久化）。
- **体素光照与昼夜**：1.0m 粗粒度天光柱穿透 + 15m 有界 RGB 方块光传播、手持动态点光源、洞穴真暗、12 分钟连续昼夜循环、纹理调制自发光与原生 `DepthPrepass + HDR Bloom`。
- **数据驱动内容包（`packs/core/`）**：15 种统一物质（自然曲面 + 硬方块双形态，含 `Lantern Stone`、`Glow Crystal`、`Magma` 等自发光材质与基础建筑/地形材质）、14 条合成配方、10×8 空间背包与 8 槽 Dock / `Tab` 轮盘。

## 快速开始

安装 [Rustup](https://rustup.rs/) 后，仓库通过 `rust-toolchain.toml` 自动选用指定工具链，无需任何额外脚本或系统依赖：

```sh
git clone https://github.com/IsQuyet/verdantor.git
cd verdantor
cargo run --release -p client
```

### 安装官方 1K PBR 纹理包（可选）

为保持 Git 仓库纯净（零大体积二进制贴图），基础版开箱自带纯色回退渲染，可直接运行。如需完整 15 套 1K CC0 PBR 贴图（反照率 / 法线 / 粗糙度 / AO）：

1. 前往本仓库 **GitHub Releases** 页面下载 `verdantor-core-textures-1k.zip`；
2. 将压缩包直接解压到仓库根目录，确保贴图位于 `packs/core/textures/*.jpg`；
3. 重新执行 `cargo run --release -p client`，客户端将在启动时自动烘焙 `1024×1024 × 16` 层 `Texture2DArray` 与 11 级 Mipmap。

所有贴图均来自 [ambientCG](https://ambientcg.com/)（CC0 1.0 公共领域），完整资产清单见 [packs/core/textures/CREDITS.md](packs/core/textures/CREDITS.md)。

## 操作说明

| 按键 | 功能 |
| --- | --- |
| `WASD` / `Space` / `Shift` | 移动 / 跳跃（飞行态上下升降） |
| `F` | 切换行走 / 飞行模式 |
| `鼠标左键` / `右键` | 按硬度挖掘 / 增量放置或塑形（支持长按连续操作） |
| `1–8` / `滚轮` / `Tab` | 切换 8 槽快捷栏（Dock） / 呼出快速轮盘 |
| `E` / `C` / `R` | 打开 10×8 空间背包与合成 / 切换形态与形状上下文 / 旋转物品 |
| `F3` / `F11` / `Esc` | 切换性能 HUD / 无边框全屏与窗口切换 / 暂停菜单与设置 |

## 实测性能基准

测试环境：`NVIDIA GeForce RTX 4060 Laptop GPU`（Vulkan）/ `Intel Core i7-12650H` / Windows 11 / `--release --locked`。

### 当前版本（M7.3，2,048m L0–L4，默认 `100%` 渲染比例 + `MSAA 4x` + `DepthPrepass` + `HDR Bloom` + 15 套 1K PBR）

| 必跑门禁配置 | 窗口模式 | 冷加载 | 稳态 FPS (`P50 / P99`) | 48 m/s 移动 FPS (`P50 / P99`) | 主/阴影批 | 显存 / 体素内存 |
| --- | --- | ---: | --- | --- | --- | --- |
| 默认无边框全屏 (`--bench-scene`) | `2560×1440 Borderless` | `1,727 ms` | **`142.7`** (`7.01 / 10.54 ms`) | **`161.6`** (`6.19 / 9.20 ms`) | `1 / 4` | 几何 `216 MiB` + 纹理 `256 MiB` / `27.9 MiB` (`0.268 B/v`) |
| `1080p` 标尺 (`--resolution 1920x1080`) | `1920×1080 Windowed` | `1,623 ms` | **`175.9`** (`5.69 / 10.09 ms`) | **`165.1`** (`6.06 / 9.52 ms`) | `1 / 4` | 同上 |
| 1 帧编辑延迟 (`--bench-edit`) | `2560×1440 Borderless` | — | 硬砖 **`13.25 ms`** (`cpu 0.80 ms`) | 雕刻 **`13.35 ms`** (`cpu 2.49 ms`) | `1 / 4` | 端到端严守 `< 16 ms` |

### 历史演进对照（同机 `1280×720` 纵向历史标尺，详见 [LEDGER.md](LEDGER.md)）

| 里程碑 | Crates | 有效视距 | 稳态 FPS | 移动态 FPS (48 m/s) | 主/阴影批 | 几何显存 / 体素内存 |
| --- | ---: | --- | ---: | ---: | --- | --- |
| `v0` 归档 (`archive/v0-20261206`) | 32 | 128m (L0) | `28.8` | `27.6` | `417 / 986` | `~1.5 GiB` / `61.4 MiB` (`0.29 B/v`) |
| M1 极速渲染底座 | 4 | 128m (L0) | `307.0` | `204.0` | `1–2 / 4–5` | — / `33.3 MiB` (`0.217 B/v`) |
| M2 多尺度 LOD | 4 | 1,024m (L0–L3) | `188.0` | `196.0` | `1 / 4` | `523 MiB` / `37.3 MiB` (`0.205 B/v`) |
| M4 持久化 + HUD | 4 | 1,024m (L0–L3) | `200.5` | `206.0` | `1 / 4` | `523 MiB` / `37.3 MiB` (`0.205 B/v`) |
| M5.3 统一内容包 + 1K PBR | 4 | 1,024m (L0–L3) | `214.1` | `198.6` | `1 / 4` | `523+128 MiB` / `37.3 MiB` (`0.205 B/v`) |
| M7.1 GPU 顶点与索引压缩 | 4 | 1,024m (L0–L3) | `225.9` | `184.3` | `1 / 4` | `261+128 MiB` / `37.3 MiB` (`0.205 B/v`) |
| M7.2 2km 八叉树 SSE | 4 | 2,048m (L0–L4) | `221–239` | `213.6` | `1 / 4` | `216+128 MiB` / `27.9 MiB` (`0.268 B/v`) |
| **M7.3 体素光照 + Prepass + Bloom** | **4** | **2,048m (L0–L4)** | **`182.3`** *(2K `142.7` / 1080p `175.9`)* | **`175.8`** *(2K `161.6` / 1080p `165.1`)* | **`1 / 4`** | **`216+256 MiB` / `27.9 MiB` (`0.268 B/v`)** |

### 复现验证与基准命令

```sh
# 静态检查与全仓测试
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace -- --test-threads=4

# 常规必跑基准（均使用默认 100% 渲染比例与 MSAA 4x）
cargo run --release --locked -p client -- --bench-scene
cargo run --release --locked -p client -- --bench-scene --resolution 1920x1080
cargo run --release --locked -p client -- --bench-edit
cargo run --release --locked -p client -- --bench-persist
```

## Workspace 结构

- [`crates/voxel`](crates/voxel)：`32³` Chunk / `8³` Brick 三列压缩体素内核（纯 Rust）。
- [`crates/mesher`](crates/mesher)：SurfaceNets、BlockMesh、ContactSurface 与 1.0m 光照平滑采样（纯 Rust）。
- [`crates/world`](crates/world)：世界生成、八叉树 SSE LOD、稀疏脏块叠加、光照传播、共享碰撞、编辑事务与持久化（纯 Rust）。
- [`crates/client`](crates/client)：Bevy 0.20 渲染管线、统一 PBR/光照着色器、昼夜循环、交互编辑与 UI。
- [`packs/core`](packs/core)：官方核心内容包（`pack.toml` / `materials.toml` / `recipes.toml`）。

## 项目文档

- 演进账本与性能基线：[LEDGER.md](LEDGER.md)
- 代码风格与基准门禁规范：[STYLE.md](STYLE.md)
- 工程协作与架构铁律：[AGENTS.md](AGENTS.md)
- 长期产品愿景与设计大纲：[verdantor-book/](verdantor-book/)

## 开源许可与历史归档

- 代码采用 **Apache-2.0** 协议，详见 [LICENSE](LICENSE)。
- 官方 1K PBR 纹理包素材源自 ambientCG，采用 **CC0 1.0** 公共领域协议，详见 [packs/core/textures/CREDITS.md](packs/core/textures/CREDITS.md)。
- 重置重启前的旧版 `v0` 归档于只读 Git 标签 `archive/v0-20261206`（不并入当前主干）。
