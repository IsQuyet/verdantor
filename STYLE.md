# Verdantor Rust 风格指南

本指南用于统一 Verdantor 仓库内所有 Rust 代码的组织方式、写作习惯与评审口径。它面向人类开发者与协作 Agent，重点回答“在编译器和格式化工具都放行的范围内，为什么默认这样写、什么时候可以例外”。

## 1. 总原则与约束梯度

当遇到本指南未穷举的情况时，按以下五条原则裁决：

1. **可读性与长期重构成本优先于书写简短。** 代码写一次、读几十次。导入来源明确、函数归属清晰、所有权一眼可见，比少敲几个字符更重要。
2. **显式优于隐式。** 避免通配符导入、隐式类型转换、静默吞错或看不清归属的全局状态。
3. **工具能查的交给门禁，指南聚焦取舍与品味。** 缩进、换行、依赖排序和部分 AST 规则由 `cargo xtask static-check` 自动执行，本指南不再复述格式细则，而是解释设计意图和边界。
4. **库与应用区分对待。** `crates/*`、`server/*`、`client/*` 是领域和子系统库，必须严守公共边界、契约文档与可见性；`apps/*` 是最终装配程序，优先简单直接，不为假想复用过度包装。
5. **与架构原则保持一致。** 权威状态只有一个逻辑所有者；缓存和表现从权威事实派生；跨领域通过窄接口协作。

### 三层约束梯度

文中各条准则按执行方式分为三类：

- **门禁**：已纳入 `cargo xtask static-check`、`cargo xtask verify-package` 或 CI，违反即失败。
- **推荐**：默认写法，偏离时需在代码注释或评审中给出充分工程理由。
- **例外**：已明确登记的合法破例边界，遵循边界时无需额外争论。

---

## 2. Crate 与模块布局

### 2.1 优先扁平小 crate（推荐）

**做法**：优先将新 crate 保持为单层扁平文件（`src/*.rs`），避免无意义的深层嵌套目录。当一个子模块长出清晰独立的领域边界、可独立编译测试，或明显减轻装配层膨胀时，直接拆成独立 crate，不以“存在第二个外部消费者”为前提。

**为什么**：深层目录树会增加理解路径和内部隐性耦合；小而扁平的 crate 天生用 Cargo 依赖图锁定单向依赖，并缩短增量编译时间。

```text
// 推荐：扁平且边界清晰
server/storage/src/
  lib.rs
  error.rs
  identity.rs
  limits.rs
  world.rs
  codec/      // 仅在确有一组紧密协作文件时建一层子目录
  db/
  save/

// 避免：单一 crate 内部层层套娃
server/mega/src/a/b/c/d/impl_helper.rs
```

**例外**：子领域内部若已有明确的多文件状态机（如 `residency/`、`session/`），允许保留一层到两层内聚目录，但不应为了缩短文件而把同一状态机生硬切碎。

### 2.2 多文件模块统一使用 `mod.rs`（门禁）

**做法**：多文件模块统一使用目录加 `mod.rs`，不新建 `foo.rs` 与 `foo/` 并存的布局（Clippy `self_named_module_files`）。小而完整的单文件模块直接使用 `foo.rs`，不强制提前建目录。

**为什么**：将目录入口与子文件收拢在同一个目录中，读者和文件树只需看一处就能确认模块的全部组成，避免同名 `.rs` 与目录在排序列表中分离、反复跳转。

### 2.3 入口文件只维护边界（门禁）

**做法**：`lib.rs` 与 `mod.rs` 只负责模块声明、条件编译、必要属性与精确重导出，不承载业务实现，也不写内联 `mod foo { ... }`；每个 `mod.rs` 顶部必须有 `//!` 说明模块职责（均由 `ast-grep` 门禁检查）。

**为什么**：让任何读者打开 `lib.rs` 或 `mod.rs` 就能在几秒内看清该层的对外边界与内部构成，不必在业务实现或内联子模块里翻找导出项。

```rust
// 推荐：mod.rs 只做入口组织
//! 持久化写入队列、容量预留与后台刷盘线程。

mod handoff;
mod package;
mod worker;

pub use handoff::{SaveHandle, SaveStatus, SaveTicket};
pub use package::CommitPackage;
pub(crate) use handoff::Shared;
pub(crate) use worker::{Writer, spawn};
```

```rust
// 避免：在 mod.rs 中直接塞入业务函数和重型状态机，或建立无信息量的透传包装
```

### 2.4 公开可见性按实际用途收窄（推荐）

**做法**：只公开当前或明确后续消费者确实需要的最小接口；跨模块协作默认使用 `pub(crate)`，不为假想复用或测试方便扩大可见性。发现接口被无意公开时，先收窄可见性，再决定是否补写公共文档。

**为什么**：每一个 `pub` 项都是对外的事实契约，公开面越宽，后续内部重构的改动半径越大，也越容易让下游误依赖内部实现细节。

### 2.5 专项文件的固定归属（推荐）

**做法**：单一职责的 crate 将错误类型、限额常量与身份类型分别集中在根目录的 `error.rs`、`limits.rs`、`identity.rs`。按独立子领域组织的大 crate，允许各子领域在自身目录维护各自的同名文件，并由 crate 入口统一重导出对外类型。统计类型跟随其所有者。

**为什么**：跨 crate 查阅错误枚举、资源上限和身份定义时，位置完全可预测，不需要逐个文件搜索。

### 2.6 文件规模以职责内聚为准（门禁）

**做法**：按职责组织文件，不单纯为了压低行数而制造万能 `helpers.rs` 或机械透传层。`cargo xtask source-loc` 对非测试代码与测试代码分别计物理行：300 行及以下无提示，301–500 行为审查提醒，超过 500 行须优先审视是否职责过载；确属高内聚单一职责而需保留时，在 `rust-source-loc.toml` 添加带理由的精确白名单。

**为什么**：无上限膨胀的巨型文件会隐藏职责边界、拉高评审和并发修改冲突成本；而把超限机制设计成“提醒 + 白名单理由”而非一刀切硬截断，是为了防止为了凑数字把单一状态机拆成碎片。

### 2.7 Cargo 清单与无默认特性构建（门禁）

**做法**：清单节顺序采用固定版本 `cargo-sort` 默认输出，缺省节不补空节；依赖项及 `workspace.members` / `workspace.exclude` 按字母序排列；版本约束写完整三段（如 `1.8.7`）；有独立 bench 的库显式设置 `[lib] bench = false`；所有 package 继承 `[workspace.lints]`，并保持 `--no-default-features` 下 `--all-targets` 可通过检查。

**为什么**：固定排序让清单差异可预测、减少合并冲突；显式关闭 lib 默认 bench 避免与独立 `[[bench]]` 目标冲突；验证 `--no-default-features` 可及早暴露被默认特性掩盖的条件编译与隐式依赖漏洞。

---

## 3. 导入、路径与命名

### 3.1 禁止通配符导入与自建 `prelude`（推荐）

**做法**：业务代码中禁止编写 `use some_crate::*;` 或在仓库内部新建 `prelude` 模块做批量重导出。

**为什么**：通配符会隐藏符号来源，导致新增一个同名项就破坏远端编译，也会干扰阅读、全局搜索与自动化重构。

```rust
// 推荐
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkIndex};

// 避免
use space::prelude::*;
use voxel::*;
```

**例外**：
1. 单元测试模块末尾的 `#[cfg(test)] mod tests` 中允许 `use super::*;`。
2. 面向 Bevy ECS/窗口/渲染装配的模块（主要在 `apps/client`、`client/render`、`client/devtools`）允许使用 Bevy 生态惯例 `use bevy::prelude::*;`，但在纯领域与服务端核心 crate 中保持显式导入。
3. 在枚举自身的 `impl` 块内进行密集匹配时，允许函数体局部的 `use MyEnum::*;`。

### 3.2 `use` 按模块扁平书写（推荐）

**做法**：同一模块下的多个条目可以合并在大括号内，但尽量不在 `{...}` 中继续嵌套 `::` 路径；导入按“标准库 → 外部依赖 → 当前 workspace 其他 crate → 本 crate（`crate::` / `super::`）”分组，由 `rustfmt` 维护组内排序。

**为什么**：单层模块导入最便于扫视每个文件依赖了哪些模块，也减少了多人或并发修改同一条多层嵌套 `use` 时的合并冲突。

```rust
// 推荐
use std::collections::HashMap;
use std::sync::Arc;

use space::{ChunkKey, SpaceId};
use world_state::{ChunkSnapshot, CommitPoint};

use crate::codec::{COLUMNS, Delta};
use crate::db::Numbers;

// 避免：深层嵌套路径
use crate::{codec::{COLUMNS, Delta}, db::{Numbers, region::load}};
```

### 3.3 类型直接导入，跨模块自由函数带模块前缀（推荐）

**做法**：类型、枚举和 Trait 通常直接导入后不带前缀使用（如 `ChunkKey`、`Generator`）；调用来自其他模块的自由函数时，优先导入其父模块并带模块前缀调用（如 `db::load(...)`、`codec::unseal(...)`、`mem::replace(...)`、`fs::read(...)`）。

**为什么**：阅读调用点时一眼就能区分“这是构造类型还是调用外部函数”，避免不同模块的 `load`、`open`、`parse`、`validate` 互相遮蔽。

```rust
// 推荐：一眼看出 load 来自 db，unseal 来自 codec，replace 来自 std::mem
use std::mem;

use crate::codec;
use crate::db;

let raw = codec::unseal(bytes)?;
let snapshot = db::load(&tx, key, baseline)?;
let old = mem::replace(&mut self.state, next);

// 避免：裸调自由函数，来源模糊且易撞名
use std::mem::replace;

use crate::codec::unseal;
use crate::db::load;

let raw = unseal(bytes)?;
let snapshot = load(&tx, key, baseline)?;
let old = replace(&mut self.state, next);
```

**例外**：函数名本身已具备极高辨识度且在文件内高频出现时（如 `evaluate_command`、`spawn_persistent_server`），允许直接导入。

### 3.4 局部 Trait 导入（推荐）

**做法**：仅在单个函数或方法内部使用的 Trait（尤其是扩展方法 Trait，如 `std::fmt::Write`、`std::io::Read`），优先在函数体内部以 `use ... as _;` 导入。

**为什么**：把方法解析的作用域严格限制在需要它的函数内，避免污染整个文件命名空间或与同名固有方法产生歧义，同时用 `as _` 明确告知读者“只引入 Trait 方法，不引入类型名”。

```rust
// 推荐
fn format_summary(out: &mut String, count: usize) {
    use std::fmt::Write as _;

    let _ = write!(out, "chunks={count}");
}
```

### 3.5 函数与测试名使用 ASCII `snake_case`（门禁）

**做法**：所有 Rust 函数、方法和测试函数（含存量与新增）必须使用 ASCII `snake_case`（rustc `non_snake_case` + `ast-grep` 检查）；宏 DSL 中生成的函数声明同样遵守该约定。

**为什么**：保证测试过滤命令（`cargo test <name>`）、堆栈回溯、性能火焰图以及跨平台终端和工具链中的符号检索稳定一致，不因非 ASCII 标识符出现编码或过滤问题。

### 3.6 命名体现领域语义，避免重复前缀与泛词（推荐）

**做法**：避免与模块名重复的类型前缀（由 Clippy `module_name_repetitions` 门禁检查），同时避免无信息量的 `Manager`、`Helper`、`Util`、`Context` 等泛词命名。

**为什么**：模块路径本身已经提供上下文，重复前缀徒增噪声；而 `Manager` / `Context` 这类泛词往往掩盖了职责不清或过度耦合，起一个贴合领域动作或状态所有者的名字能倒逼边界清晰。

---

## 4. 所有权、借用与共享

### 4.1 唯一所有权优先，慎用 `Rc` 与 `Arc`（推荐）

**做法**：状态默认采用唯一所有权加短期借用（`&T` / `&mut T`）。不要因为借用检查器报错就随手包装 `Rc<RefCell<T>>` 或 `Arc<Mutex<T>>`。

**为什么**：引用计数会模糊资源的释放时机，容易引入引用环泄漏；共享可变状态会把编译期可拦截的借用与并发问题拖延到运行期，变成死锁或运行时 panic。

```rust
// 推荐：跨线程只读共享不可变快照或冻结内容（零拷贝、无锁、无环）
pub struct ChunkSnapshot {
    data: Arc<ContentChunk>,
    // ...
}

// 避免：仅为绕过借用检查而把普通内部状态包进 Rc<RefCell<...>>
```

**例外**：
1. **不可变共享事实**：如 `CompiledContent`、`ChunkSnapshot`、`Brick`、不可变几何载荷等，使用 `Arc` 跨线程零拷贝共享并用于不可变身份复核，是本项目的核心设计。
2. **明确受外部框架签名约束的边界**：如 Bevy `App::run()` 内外必须共享同一关闭所有权时，允许局部使用 `Rc<RefCell<...>>` 或线程间共享原子/轻量互斥体，但必须将其封装在极窄的私有模块边界内并写明原因，不向外泄露。

### 4.2 只读参数优先使用最宽泛的借用类型（推荐）

**做法**：只读参数优先接收切片、字符串切片或内部借用（`&[T]`、`&str`、`Option<&T>`），而不是拥有型容器的引用（`&Vec<T>`、`&String`、`&Option<Arc<T>>`）。

**为什么**：容器引用会引入多余的间接解引用，并强制调用方必须先拥有特定堆容器；接收切片或内部借用让数组、子切片、字面量和已有集合都能零分配直接传入。

```rust
// 推荐
fn check_spaces(spaces: &[SavedSpace], name: &str, probe: Option<&dyn SaveProbe>)

// 避免
fn check_spaces(spaces: &Vec<SavedSpace>, name: &String, probe: &Option<Arc<dyn SaveProbe>>)
```

**例外**：函数体确实需要克隆 `Arc` 增加引用计数，或固定受 Bevy 系统参数约束（如 `Option<NonSend<T>>`）时按实际需要接收，并用 `#[expect(..., reason = "...")]` 说明 SDK 固定签名约束。

### 4.3 禁止 `unsafe`（门禁）

**做法**：仓库级开启 `unsafe_code = "forbid"`，业务、领域、服务端与客户端代码一律不编写 `unsafe` 块或 `unsafe fn`。

**为什么**：体素引擎存在大量跨线程快照、索引计算与高频迭代重构；彻底禁止业务代码 `unsafe` 能把内存安全审计严格收敛到经过成熟验证的底层依赖边界，避免日常改动引入未定义行为。

---

## 5. 错误、故障与恐慌

### 5.1 区分 `Error`、`Fault` 与背压退还（推荐）

**做法**：
- `XxxError` 表示可预期的领域、格式或 I/O 失败，必须实现 `std::error::Error`（通常用 `thiserror` 定义）。
- `Fault` 表示某个任务域或运行时的终止性故障（如 `ServerFault`、`GenerationFault`、`SaveFault`）。
- 背压、队列满或容量拒绝退还的原载荷属于正常流控，**不以 `Error` 命名**（例如 `SubmitRejected` 返回原任务）。

**为什么**：调用方看到类型名就能立即分辨“这是需要重试流控的正常退还、可以局部拒绝的业务错误，还是必须停机上报的终止故障”，避免把三种处理路径混在同一枚举里误处理。

### 5.2 内部返回具体错误类型，`Box<dyn Error>` 仅用于 `main`（推荐）

**做法**：库与应用内部函数一律返回具体错误类型，`Box<dyn std::error::Error>` 只用于可执行程序 `main` 的最终错误出口。

**为什么**：具体错误类型保留了结构化匹配和上下文传播能力，避免下游靠字符串匹配或向下转型判断失败原因；而在进程最外层 `main` 只需要统一格式化输出并返回非零退出码，类型擦除不会丢失必要语义。

### 5.3 生产代码禁用裸 `.unwrap()`（推荐）

**做法**：生产路径中可恢复的失败一律通过 `?` 或显式分支处理；确实属于“若失败则必然是程序不变量被破坏”的断言点，使用 `.expect("明确说明为何该前提必然成立")`，不写裸 `.unwrap()`。

**为什么**：裸 `.unwrap()` 无法区分“作者偷懒没处理错误”和“此处确实存在前置不变量”；强迫写 `.expect(...)` 能把隐含假设变成可审查的契约，一旦触发也能立刻给出可定位的崩溃信息。

```rust
// 推荐
let chunk = slots
    .get(&key)
    .expect("预检已确认目标区块处于驻留态");

// 避免
let chunk = slots.get(&key).unwrap();
```

**例外**：测试代码与基准测试中允许对夹具构造和明确前提使用 `.unwrap()`，以保持测试紧凑。

### 5.4 严格限制 `catch_unwind`（推荐）

**做法**：默认禁止使用 `std::panic::catch_unwind`。绝对不允许用 `catch_unwind` 把 panic 当成常规错误处理，或在拦截 panic 后继续使用可能处于半修改状态的对象。

**为什么**：Rust 的错误通道是 `Result`；退栈中途被打断的状态可能已破坏不变量（`AssertUnwindSafe` 无法替你证明安全），且在 `panic = "abort"` 构建配置下 `catch_unwind` 根本不会生效。

**例外**：仅在独立工作线程或共享任务池（如 `rayon` 任务域、模拟线程、存储写线程、主窗口最外层）的**唯一最外层边界**，允许单层捕获 panic 并立刻将其转化为终止性 `Fault` 向上报告、收尾释放外部资源（如文件锁），不得层层嵌套，也不得拦截后继续正常业务逻辑。

### 5.5 按原意处理 Lint，局部抑制优先 `#[expect]`（门禁）

**做法**：CI 以 `-D warnings` 运行严格 Clippy（含 `clippy::pedantic`）。发现警告时按其原意修复结构问题，不通过新增 `#[allow]` 规避。确因外部 SDK 固定签名（如 Bevy 观察者 `On<...>`、系统参数 `Option<NonSend<...>>`）或测试数值边界需要局部抑制时，优先使用 `#[expect(..., reason = "...")]` 并写清原因（Clippy `allow_attributes_without_reason`）。

**为什么**：`#[allow]` 在底层问题消失后会默默滞留在代码里变成死属性，而 `#[expect]` 会在对应警告不再触发时主动报错提醒清理；必填 `reason` 则能防止抑制属性沦为无依据的消警手段。

---

## 6. 注释、文档与排版

### 6.1 公开项文档写契约，不复述代码（门禁）

**做法**：所有公开项必须提供中文 Rustdoc（存在性由 `missing_docs`、`missing_errors_doc`、`missing_panics_doc` 门禁检查）。文档正文应写清前置条件、单位、所有权/并发边界和失败语义，而不是把函数名翻译成中文复述一遍（内容质量由人工审查把关）。

**为什么**：调用方直接看签名就能知道参数类型和函数名；文档真正不可替代的价值是记录类型系统表达不了的契约（例如坐标系单位、阻塞与重试语义、哪些错误可恢复），从而减少误用。

```rust
// 推荐：说明并发与状态契约
/// 关闭前发起非破坏性排空：暂停接纳新编辑并唤醒后台写线程刷盘，
/// 同时保持世界与存储所有者在位，以便遇故障时仍可原批重试。
pub fn begin_drain(&self)

// 避免：复述函数名
/// 开始排空。
pub fn begin_drain(&self)
```

### 6.2 禁止记录过程噪音（推荐）

**做法**：源码、注释、文档与程序输出中不得携带里程碑编号（如“M6A 临时方案”“阶段 2 修改”）或会话协作过程记录。待演进的领域边界用客观的架构与功能条件描述（例如“当前仅支持单空间，多空间扩展时需……”）。

**为什么**：代码的生命周期远长于单个里程碑或会话；脱离历史上下文后，过程标签既无法帮助理解现状，还会迅速过时误导后续读者。

### 6.3 代码留白保持清晰视觉层次（推荐）

**做法**：顶层独立项之间保留一个空行，成组的 `use` 和 `mod` 声明保持紧凑，文档注释和属性紧贴所属定义。

**为什么**：稳定的留白节奏让读者在快速扫屏时能凭借区块间距识别项边界与归属，不必逐行解析括号和语法。

### 6.4 中文说明自然成句（推荐）

**做法**：注释与文档中的中文说明按因果、并列等逻辑关系自然成句，避免用分号堆叠检查点或滥用无意义加粗。

**为什么**：自然成句的中文比关键词堆砌更容易读出条件与后果，降低评审和后续维护的理解负担。

---

## 7. 测试组织与写法

### 7.1 单元测试放在被测文件末尾（门禁）

**做法**：单元测试统一放在被测 `.rs` 文件末尾的 `#[cfg(test)] mod tests` 中，不新建旁挂 `foo_tests.rs`、单文件 `tests.rs` 或 `#[path]` 测试（Clippy `items_after_test_module` + `ast-grep` 检查）。

**为什么**：单元测试紧邻实现且收尾放置，既方便同步维护，又不会打断阅读生产代码，同时避免测试文件散落各处、命名不一。

### 7.2 单包黑盒测试默认收敛为单一目标（推荐）

**做法**：crate 黑盒测试放在 package 根目录 `tests/`，只使用公共 API。每个 package 默认收敛为一个按主题分模块的多文件目标（`tests/<target>/mod.rs` 并在 `Cargo.toml` 显式登记 `[[test]]`）；单文件目标使用 `tests/<target>.rs`。

**为什么**：Cargo 会为每个独立集成测试目标单独链接二进制文件，收敛为单一目标能显著减少编译与链接耗时；同时黑盒位置天然检验公共 API 是否自足。

**例外**：需要真实 GPU 设备、独立功能纵切或独立验收节奏的黑盒目标可另设单独 `[[test]]`。

### 7.3 跨文件与跨包测试的分层边界（推荐）

**做法**：
- **跨文件模块测试**：验证同一模块内多个文件协作的状态机或生命周期时，放在模块下的 `tests/` 目录，由 `tests/mod.rs` 仅负责装配。
- **Workspace 集成测试**：`tests/runtime-tests` 只承载真正跨 package 或系统级的端到端证据。

**为什么**：按依赖半径分层放置测试，能让局部修改只需运行最窄范围内的包测试即可快速反馈，同时避免 `runtime-tests` 膨胀成无所不包的慢测试大杂烩。

### 7.4 每个测试写明被验证的不变量（门禁）

**做法**：每个 `#[test]` 上方必须有一句中文注释说明被验证的不变量（`ast-grep` 检查存在性，人工审查核对准确性）。

**为什么**：测试名受限于 ASCII 标识符长度，往往只能概括场景；上方一句中文能直白陈述“这个测试到底在守护哪条契约”，测试失败时一眼就能判断是回归缺陷还是契约变更。

```rust
// 推荐：测试名 ASCII snake_case，上方一句中文写清不变量
// 同一线程仍持有容量票时先析构 WorldStore 不会死锁，且立即释放目录锁。
#[test]
fn dropping_store_while_holding_tickets_exits_without_deadlock() {
    // ...
}
```

### 7.5 夹具只提供搭建，不隐藏关键动作与断言（推荐）

**做法**：共享夹具（含跨 package 的测试支持 crate）只承载环境构造、驱动循环与状态采样等样板支持，不把各测试的核心输入动作和关键断言藏进通用夹具函数中。

**为什么**：读者打开任意测试函数正文，应当直接看清“输入 → 动作 → 预期结果”的完整因果链；如果关键断言被藏进多层夹具，既难以核对测试是否真正测到了目标不变量，也容易在复用时产生隐性耦合。

### 7.6 属性测试宏内不写复杂断言（推荐）

**做法**：属性测试宏（如 `proptest!`）内部只保留输入策略声明与普通检查函数调用，将实际检查和断言主体放在普通 Rust 函数中。

**为什么**：`rustfmt` 无法格式化宏体内部的自定义语法；将断言抽成普通函数既能恢复自动格式化，也能享受更清晰的编译报错定位和 IDE 类型提示。

### 7.7 并发测试必须有界等待并防止异常挂死（推荐）

**做法**：涉及跨线程等待的探针、通道接收与门闩必须设置明确的超时上限；若测试使用阻塞探针或暂停门闩控制后台线程，须在被测宿主/应用对象**之后**声明释放守卫（RAII Guard）。

**为什么**：没有超时的等待会把一次普通逻辑失败变成拖死整条 CI 流水线的无限挂起；而在被测对象之后声明释放守卫，利用 Rust 局部变量逆序析构规则，即使中途断言 panic 展开，也会先放行后台线程、再析构宿主对象，避免 `Drop::join` 死锁。

```rust
// 推荐：先建宿主，后建释放守卫；panic 展开时先释放探针再析构 host
let host = spawn_test_server(probe.clone());
let _release = ReleaseOnDrop::new(probe);

assert!(wait_until_blocked(&probe, Duration::from_secs(15)));
```

### 7.8 共享事实引用权威常量，不手写副本（推荐）

**做法**：空间派生常量统一从 `space` 获取；格式版本、算法规格版本从对应权威常量取得（如 `TerrainGenerator::SPEC_VERSION`、`FORMAT_VERSION`），不在下游或测试中独立手写复制。Rust 与着色器共享的结构布局、绑定号和顶点位置通过自动化测试（如 Naga 布局测试）核对一致。

**为什么**：手写副本会在版本升级或结构调整时悄然漂移，导致测试通过却测错对象，或者 CPU 与 GPU 对同一缓冲区的内存偏移理解错位。

---

## 附录：机械检查与人工审查映射

全仓库静态门禁统一由 `cargo xtask static-check` 执行（可用 `-p <package>` 限定单包），定向包验证统一由 `cargo xtask verify-package -p <package> --path <path>...` 执行。

| 主题 | 机械门禁工具 | 人工审查重点 |
| --- | --- | --- |
| 排版与换行 | `rustfmt`（`rustfmt.toml`）、`.gitattributes`（LF） | 顶层空行、属性测试宏正文是否抽出为普通函数 |
| 命名与测试注释 | rustc `non_snake_case`、`ast-grep`（ASCII 函数名、`#[test]` 前中文说明） | 命名是否贴合领域语义，中文不变量是否与断言一致 |
| Cargo 清单与构建 | `cargo-sort`、`manifest-check`、`cargo check --no-default-features --all-targets` | 版本范围意图、局部 lint 覆盖理由、feature 矩阵 |
| 模块入口与文件规模 | Clippy `self_named_module_files`、`ast-grep`、`cargo xtask source-loc` | 扁平布局合理性、职责拆分是否高内聚、白名单理由 |
| 导入、所有权与恐慌 | Clippy `pedantic` / `dbg_macro` / `unsafe_code = "forbid"` / `allow_attributes_without_reason` | 反通配符、自由函数模块前缀、`Arc`/`Rc` 合理性、`.expect` 与 `catch_unwind` 边界 |
| 测试组织与公共文档 | Clippy `items_after_test_module`、`ast-grep`、Rustdoc lints | 是否泄露内部可见性、共享夹具是否隐藏断言、并发探针防挂死、文档是否写清契约 |
| 共享常量与着色器布局 | 对应 Rust 合同测试与 Naga 布局测试 | 新增常量或共享结构是否引用权威来源并纳入对照 |
