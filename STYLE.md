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
self_named_module_files = "warn"
```

- **不启用整组 `clippy::pedantic`**，避免图形/体素数值转换与 Bevy 系统签名产生大量 `#[expect]` 噪音。
- **0.x 引擎探索期不启用 `missing_docs` / `missing_*_doc` 阻断**；公共边界稳定后再按需补充契约注释。
- 确需局部抑制警告时，优先使用 `#[expect(..., reason = "...")]`，不留无理由 `#[allow]`。

## 2. Crate 与模块组织

- **默认不拆 Crate**：留在现有 crate 内部用模块划分。只有在出现**第二个真实消费者**、**独立可执行边界**或**显著编译耗时收益**时才拆新 crate。引擎核心阶段总 crate 数保持精简（目标 4–6 个）。
- **模块布局**：多文件模块使用 `foo/mod.rs`，单文件模块直接 `foo.rs`。`lib.rs` / `mod.rs` 保持简洁清晰，但允许放置少量 `const`、`type`、`macro_rules!` 或短小入口函数——绝不为了迎合行数上限或入口洁癖机械拆分碎文件。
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

- **放置位置**：单元测试写在被测文件末尾的 `#[cfg(test)] mod tests` 中；集成测试放在 crate 根目录 `tests/`，只测真实对外行为。
- **测什么、不测什么**：重点覆盖体素压缩正确性、几何/边界连续性、核心算法数学与真实回归缺陷；**禁止为内部胶水、细碎错误枚举或假想场景堆砌海量契约测试**。
- **并发与事实源**：并发测试必须设置超时上限并在被测宿主之后声明 RAII 释放守卫防止挂死；共享常量与着色器布局从单一权威来源引用，不手写副本。

## 6. 高价值架构注释（Bevy 风格）

对核心引擎组件、性能开关与渲染管线节点编写文档注释时，**禁止复述显而易见的代码行为**，必须讲清以下四项（视适用性精炼成段）：

1. **Why / Purpose**：为何存在、解决什么具体问题或架构约束。
2. **Requires / Pitfalls**：前置依赖组件、顺序约束与误用陷阱（如缺少某组件会导致静默降级或帧画面异常）。
3. **Performance Overhead / Tradeoffs**：显存、带宽、DrawCall 或 Pass 开销及其画质/帧率权衡。
4. **High-level Mechanism**：核心机制与数据流向的几句话概括。

## 7. 基准门禁与分层验证

涉及渲染、流式、光照、构网或编辑热路径的改动，按两级基准执行；**常规门禁一律使用默认画质配置（`100%` 渲染比例、`MSAA 4x`、`2048m L0-L4 Medium`），严禁通过降档画质替代常规门禁**：

1. **常规必跑门禁（固定 3 项）**：
   - `verdantor --bench-scene`（默认无边框全屏 `BorderlessFullscreen`，校验真实开箱体验）
   - `verdantor --bench-scene --resolution 1920x1080`（`1080p` 通用甜品标尺，与显示器无关）
   - `verdantor --bench-edit`（校验硬砖/雕刻端到端 `< 16 ms`）
2. **里程碑封版补跑**：`--bench-persist` 与 `--bench-scene --resolution 1280x720`（仅用于对齐 `AGENTS.md` 旧版 `v0` 720p 历史账本与更新 `LEDGER.md`）。
3. **按需专项排查（非门禁）**：`--aa`、`--render-scale` 或 `cargo run --release -p world --example bench_world`，仅在触及对应模块或定向分析瓶颈时作为控制变量使用。
4. **防抖动纪律**：`--release` 编译完成后先冷却 `5s` 再启动首项，相邻 GPU 基准间固定冷却 `5s`；若命中 Windows 后台失焦小核调度指纹（移动态 `installed` 异常暴跌），直接判无效并冷却重跑。
