# Verdantor Rust 风格指南

本指南只保留高信噪比的工程品味，不以机械形态门禁替代架构判断。

## 1. 机械门禁（仅 Rust 原生工具）

每次提交与 CI 只执行三项原生检查，**不引入 `ast-grep`、`cargo-sort`、`manifest-check` 等外部静态检查工具**：

1. `cargo fmt --all --check`（配置见 `rustfmt.toml`，统一 LF 换行）
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace`

Workspace lint 推荐基线（在 `Cargo.toml` 中统一声明，各成员通过 `[lints] workspace = true` 继承）：

```toml
[workspace.lints.rust]
unsafe_code = "forbid"

[workspace.lints.clippy]
all = { level = "warn", priority = -1 }
allow_attributes_without_reason = "warn"
dbg_macro = "warn"
items_after_test_module = "warn"
mod_module_files = "warn"
```

- **不启用整组 `clippy::pedantic`**，避免图形/体素数值转换与 Bevy 系统签名产生大量 `#[expect]` 噪音。
- **0.x 引擎探索期不启用 `missing_docs` / `missing_*_doc` 阻断**；公共边界稳定后再按需补充契约注释。
- 确需局部抑制警告时，优先使用 `#[expect(..., reason = "...")]`，不留无理由 `#[allow]`。

## 2. Crate 与模块组织

- **默认不拆 Crate**：留在现有 crate 内部用模块划分。只有在出现**第二个真实消费者**、**独立可执行边界**或**明确的编译与隔离收益**时才拆新 crate，不以机械数字上限替代真实边界判断。
- **模块布局**：采用 Rust 2018+ 现代布局——单文件模块直接 `foo.rs`，演进为多文件模块时保持入口 `foo.rs` 并新建同名目录 `foo/*.rs`（由 workspace lint `mod_module_files = "warn"` 统一强制，不使用 `foo/mod.rs`）。`lib.rs` / 入口 `foo.rs` 保持简洁清晰，允许放置少量 `const`、`type`、`macro_rules!` 或短小入口函数——绝不为了迎合行数上限或入口洁癖机械拆分碎文件。
- **当前 Workspace 成员（6 个 Crate）**：`voxel`、`mesher`、`world`（纯 Rust 核心）、`renderer`（独立渲染与流式网格同步库）、`client`（玩家端 `verdantor`）、`bench`（独立基准端 `verdantor-bench`，零依赖 `client`）。
- **二进制 Crate 形态**：包含核心应用逻辑的二进制 crate（如 `client`、`bench`）采用标准 `src/lib.rs` + 薄 `src/main.rs` 结构，使全部 crate 共享一致的库边界与集成测试入口。
- **可见性收敛**：对外只公开当前真实需要的最小接口，跨模块协作默认 `pub(crate)`。
- **无强制样板文件**：不要求每个 crate 标配 `error.rs`、`limits.rs`、`identity.rs`。

## 3. 导入与命名

- **显式导入**：业务代码避免通配符导入与自建 `prelude`（单元测试末尾 `use super::*;` 与 Bevy 应用/渲染模块的 `use bevy::prelude::*;` 除外）。
- **扁平 `use`**：按标准库 → 外部依赖 → workspace crate → `crate::`/`super::` 分组，由 `rustfmt` 维护排序。
- **模块前缀调用自由函数**：调用外部模块自由函数时优先保留模块前缀（如 `fs::read`、`mem::replace`），类型与 Trait 直接导入。
- **命名**：函数、方法与测试使用 ASCII `snake_case`；命名贴合领域语义，避免 `Manager`、`Helper`、`Util`、`Context` 等泛词。

## 4. 所有权、并发与错误

- **唯一所有权优先**：默认使用唯一所有权与短期借用；只读参数优先 `&[T]`、`&str`、`Option<&T>`。
- **有节制地使用 `Arc`**：`Arc` 用于跨线程零拷贝共享不可变事实（如 `ChunkData`、`SurfaceGeometry`）；避免为绕过借用检查随手包裹 `Rc<RefCell<T>>` 或 `Arc<Mutex<T>>`。
- **禁止业务 `unsafe`**：内存安全审计收敛在成熟底层依赖边界（若未来极端热路径确需局部 SIMD/底层优化，须经评审单独豁免）。
- **精简错误类型**：只有调用方确实需要按错误变体做不同恢复分支时，才定义结构化 `Error` 枚举；禁止层层包装几十个错误变体却在顶层统一 `.to_string()` 或 `warn!` 吞掉。
- **生产代码禁裸 `.unwrap()`**：可恢复失败用 `?` 或显式分支；不可违背的不变量用 `.expect("说明前置条件为何必然成立")`。`std::panic::catch_unwind` 仅限工作线程最外层兜底，绝不用于常规控制流。

## 5. 测试纪律

- **按契约与访问边界分层放置**：
  - **白盒单元测试**：测单个算法、数据结构或内部状态机不变量，紧贴被测 `.rs` 文件末尾的 `#[cfg(test)] mod tests` 中，保持简短聚焦。
  - **黑盒契约与端到端场景测试**：测跨模块协作、持久化、流式换挡或对外公开 API 契约的回归，统一放在各 crate 根目录 `tests/` 下，由编译器隔离私有实现细节。为避免每文件单独编译链接拖慢验证，每个 crate 仅保留极少数顶层 `tests/*.rs` 入口（挂接子模块与共享夹具）。
  - **例外边界**：若确有大型白盒回归必须访问模块内部私有状态且严重干扰生产文件阅读，可暂放同目录 `foo/tests.rs`，并持续审视能否收敛为公开契约测试。
- **测什么、不测什么**：以当前仍有效的行为契约为锚点组织测试，优先保留有独立价值的反例与核心保障（体素压缩、几何/边界连续性、核心算法数学、真实回归缺陷）；通过共享场景夹具消除重复样板，**禁止**为内部胶水、细碎错误枚举或假想场景堆砌海量契约测试，也**禁止**为了压数字机械删除有效断言。测试:非测试代码比作为架构审视信号，而非盲删依据。
- **并发与事实源**：并发测试必须设置超时上限并在被测宿主之后声明 RAII 释放守卫防止挂死；共享常量与着色器布局从单一权威来源引用，不手写副本。

## 6. 高价值架构注释（Bevy 风格）

对核心引擎组件、性能开关与渲染管线节点编写文档注释时，**禁止复述显而易见的代码行为**，必须讲清以下四项（视适用性精炼成段）：

1. **Why / Purpose**：为何存在、解决什么具体问题或架构约束。
2. **Requires / Pitfalls**：前置依赖组件、顺序约束与误用陷阱（如缺少某组件会导致静默降级或帧画面异常）。
3. **Performance Overhead / Tradeoffs**：显存、带宽、DrawCall 或 Pass 开销及其画质/帧率权衡。
4. **High-level Mechanism**：核心机制与数据流向的几句话概括。

## 7. 基准门禁与分层验证

涉及渲染、流式、光照、构网或编辑热路径的改动，先构建独立基准二进制 `verdantor-bench`（`cargo build --release -p bench`；需要 GPU Pass 时间戳时加 `--features bench/gpu-timing`），再按统一单进程多阶段运行器（`scripts/bench_runner.ps1`，默认自动补传 `--pack <repo>/packs/core`，显式 `--pack` 优先）执行硬件基准；**常规门禁一律使用显式默认画质配置（`100%` 渲染比例、`SMAA`、`2048m L0–L4 Medium`、`vsync off`、`max-fps off`），严禁通过降档画质替代常规门禁**：

1. **常规必跑门禁**：通过 `scripts/bench_runner.ps1` 执行目标套件（如 `-Suite render` / `-Suite full`），显式传入 `-ExpectedRes`、`-LodMax` 与画质参数（无边框全屏校验真实开箱体验，必要时对照 `1920x1080` 通用标尺）；编辑热路径需覆盖 `edit` 阶段以校验端到端 `< 16 ms`。
2. **里程碑封版补跑**：执行全 8 阶段 `-Suite full`（含 `warmup` / `steady` / `straight` / `turnaround` / `root_jitter` / `explore` / `edit` / `persist`），按 `AGENTS.md` 铁律 5 核对有效性与完整账本，严禁以正确性通过代替整轮验收通过。
3. **按需专项排查（非门禁）**：`--features bench/gpu-timing`、`--aa`、`--render-scale` 或 `cargo run --release -p world --example bench_world`，仅在触及对应模块或定向归因瓶颈时作为控制变量使用。
4. **防抖动纪律**：`--release` 编译完成后先冷却 `5s` 再启动基准，且前台基准期间冻结全部后台编译/并发任务；若命中分辨率失配、窗口失焦或严重掉帧失效标记，直接判 `valid = false`（仅可作观测归因，不可作验收通过）。
