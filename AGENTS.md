# Verdantor 项目约定

## 项目与研究

Verdantor 是一款通过 Rust 实现的体素沙盒游戏，围绕探索、改造世界、建设与多人协作展开。

仓库设计、C++ 历史实验和外部研究材料各自保留其版本背景。后续研究使用 Rust，承接已有问题、模型与取舍。研究结论保持候选性质，产品目标、长期阶段与架构选择由用户裁决。

开发按玩家或创作者能实际使用的完整结果推进。隔离原型和测试工具服务于研究与验证，不成为正式产品入口。不为尚无实际内容的未来能力预建空 crate 或无用途的公共接口；当一组职责已成型，拆出独立 crate 能带来清晰的领域边界、独立编译与测试收益、减轻装配层膨胀，或显著改善架构可理解性时，即使当前只有一个内部调用方，也应当拆出，不以“存在第二个外部消费者”为前提。

`1.0.0` 前默认不承诺兼容，允许有工程收益的破坏性收敛，不为假想消费者保留旧接口、双格式或兼容转发。实际兼容、迁移或数据保留需求由用户提出，按该需求处理，不自行假设外部测试者或历史用户。公开承诺兼容后，按实际发布范围确定兼容政策。

## 架构选择

- 权威状态只有一个逻辑所有者和一个有效运行时写入方。缓存、确认副本与表现投影从权威事实派生。
- 领域定义规则与事实，运行层负责装配和调度，I/O 层持有外部资源，表现层消费事实。Bevy ECS 可以承载状态，但 ECS、Plugin 与 Schedule 本身不决定领域归属。
- 跨领域通过窄能力接口协作，不用万能 `Context`、全局事件总线、动态字符串注册或多层无信息量的透传隐藏真实依赖；当单层薄门面能清晰划出子系统对外边界、降低理解架构的成本，且职责明确、说明充分、不层层套娃时，允许保留。

不为假想的切换、兼容或扩展需求长期维护等价的生产实现。研究可以比较多个候选，生产实现按已确定的实际需求选择。有实际用途的平台后端或场景算法可以并存，不以实现数量判断是否合理。

持久数据和外部协议使用自身定义的身份与格式，不以 Bevy 运行时实体或资源句柄充当持久身份。内部接口可以直接使用 Bevy 类型，例如渲染与资源模块之间传递 `Entity`、`Handle<Mesh>`。能独立表达的规则与算法直接接收所需数据，需要 ECS 状态的运行逻辑直接使用 ECS，不为隐藏 Bevy 预建包装、镜像模型或通用后端。

## Rust 组织与风格

仓库内所有 Rust 代码的布局、命名、导入、所有权、错误处理、文档与测试约定统一由根目录的 `STYLE.md` 定义（含门禁、推荐与例外梯度）。编写或审查 Rust 代码前应以 `STYLE.md` 为准。

- 公开能力须有明确、实际的用途，只暴露完成该用途所需的能力；消费者可在后续任务接入，不要求同次改动打通整条调用链，不为假想需求或测试方便扩大可见性。补 Rustdoc 时优先修正无意公开的可见性，不在每次补文档时顺带重新审查接口存废。
- 仓库静态约定（清单排序、清单规则、Rust AST 规则回归与扫描、Rust 文件行数、格式与差异检查）统一通过 `cargo xtask static-check`（或 `-p <package>`）执行并纳入 CI；各单项可单独运行（如 `cargo xtask source-loc [-p <package>]`、`cargo xtask ast-grep [-p <package>]`），文件行数超限白名单由 `rust-source-loc.toml` 管理。

## 修改与审查

产品说明、正式设计、长期阶段和项目约定的变更由用户裁决。日常实现同步相应接口、测试和 Rustdoc，不把 README 或现状说明维护成开发进度台账。项目书、设计和使用说明在阶段性整理时集中核对更新，不为迎合当前实现自行改写长期合同；但当既有设计或项目约定在迭代中证明已成为明显阻力时，Agent 应基于实际工程成本主动指出并提出修订方案交用户裁决，不以旧条文为现状或低效结构辩护。开发中的上下文由会话记忆承接，具体事实仍以代码和测试核实。任务涉及公共接口、格式或跨领域边界的新选择时，只暂停依赖该裁决的部分。

普通修改由主代理就地自检。用户明确要求正式审查，或任务约定进入正式交付审查时，由独立子代理和主代理分别审查当前主工作区的完整相关差异与未跟踪文件，再交叉核验结论。正式审查默认只读，不按文件数量或改动大小机械判定是否正式。

独立视角用于减轻实施上下文和既有假设对审查的影响。不给审查子代理预设正确结论，主代理也不只汇总子代理报告，双方按证据处理分歧。用户禁止委派或环境不可用时，由主代理核验并说明限制。

在 Verdantor 委派开发时，优先以 crate、package 或稳定模块作为责任单元。规划时识别跨单元接口变更与依赖顺序；仅对接口稳定、修改范围独立且验证互不干扰的任务并行。涉及接口变动的调用链按依赖顺序推进，上游完成编译和自身验证后再接入下游；紧密耦合的跨 package 改动可由同一负责人贯穿。

### 性能归因与改动

性能问题先查原因，再修改生产实现。从实际受影响的场景和同口径基线出发，沿相关资源或任务对齐分配与发起、持有方、最后一个消费者、退役与归还，以及同一事实或工作并存和重复的次数。将这些证据与占用、耗时或等待对齐，验证因果并核对成本是否转移。根因未查清时继续用诊断、可撤回的隔离试验和对照取证；生产修复以已证实的机制为依据，验收时回到原始场景核对问题是否消除。

引擎设计尚未定型时，性能主线优先消除不必要的分配、持有、复制与计算。只改变同一份数据的字段布局、编码位宽或类似表示的微调，登记为定型后的候选，记录已测收益、证据范围和代价，暂不实施。引擎定型后由用户决定是否启动。

### 原子单元与提交

提交颗粒度默认与实现责任单元一致：每个 crate/package 内一个完整、可单独描述和定向验证的行为或修复，构成一个原子变更。同一 crate 内存在多个可独立验收的行为时分别提交。一个原子变更包含完成该行为所需的实现、测试及接口/Rustdoc同步，不夹带同一任务中的其他行为、其他责任单元或其他会话的差异。

总体差异较大的功能应审视是否含有可独立描述、实现和验收的子变更；存在清晰边界时按依赖顺序拆为多个原子提交。拆分后的每个提交都应保持可构建，并通过对应责任单元的定向验证。差异行数可作为审视可读性和复核负担的信号，不设固定行数上限；不为降低数字拆出缺少独立语义或无法单独验收的提交。

每个原子单元只聚焦一件具体的事。在已有本地提交授权的范围内，完成本单元所需验证、审查和验收后立即单独提交，不积压已验收的改动。存在依赖链时，按上游到下游推进；上游单元完成自身验证后先提交，下游在接口稳定后接入并独立提交。并行开发、同属一个里程碑或等待跨端集成均不构成合并多个原子变更的理由。确有无法按责任单元拆分的跨 package 原子行为时，委派时说明其不可分割的契约依赖及最小文件范围；跨单元集成测试和系统级修复单独作为集成单元处理。

主代理在委派时明确实现者、原子单元范围和本地提交授权。实现者完成该单元的自验及适用的审查闭环后，直接检查暂存范围并提交自己的单元，随后向主代理报告提交哈希、范围和验证证据；无需等待其他单元完成、主代理再次批准提交或由主代理代提交。主代理负责跨单元协调与集成验收，只提交自己负责的集成单元。

## Issues 协作

Agent 围绕已接受任务的目标和完成条件推进。发现事项时先判断其与当前任务的关系：

- 属于当前任务的正常实现范围，由当前负责人完成实现与验证。
- 独立、可延期且不阻塞或不显著影响当前任务的问题、改进建议与待验证事项，先登记，主线完成时集中交代，由用户决定是否处理、顺序与负责人。启用本地 Backlog 工作流时，新工作树用 `cargo issue backlog init` 接入共享目录，Agent 用 `backlog search` 查重、用 `backlog task create` 登记。未启用或工具暂不可用时，先写入项目记忆并标明待补登记。
- 解决事项需要扩大当前范围或作出重要取舍时，主代理说明依据并交用户裁决，仅暂停依赖该决定的工作。
- 存在明显数据损坏、安全风险等紧急情况时，及时报告并保护受影响的操作，其余独立工作继续。

问题登记、问题确认和修复安排分别进行，登记使用已有信息和证据并标明实际验证程度，不为登记额外展开专项调查。源码或测试事项公开登记前，须确认事项在登记时冻结的完整目标提交上成立，且目标远端可取得该提交。公开事项可直接填写 GitHub 表单，也可用 `cargo issue prepare --input <Markdown 路径>` 校验并预览文稿。公开内容应能脱离忽略目录和私有会话独立复核。发现者和恢复线索留在本地记录（使用 Backlog 时放在评论中），用于责任归属和验收。发布工具只提取明确的公开正文字段。在本仓库已授权工作中，满足公开登记条件后，允许 Agent 创建上述可延期事项的 Issue（默认 Open，使用 GitHub 原生 Type；能根据已知影响判断优先级时填写原生 Priority，不确定时留空）并向相关已有 Issue 补充新证据；调整已有 Issue 的优先级、批量迁移、附件上传和主动接手处理须分别取得授权。

GitHub Issues 是成功登记后的长期事实来源；启用 Backlog 时，本地事项在共享 Backlog 中浏览并留档。修复或实现完成后，在 Issue、本地解决结论或关联 PR 保留原场景、实现版本、验证命令与结果，由原发现者与主代理分别依据证据明确确认后才按 Completed 关闭（原发现者确实无法恢复联系时由用户与主代理共同替代并记录依据）；提交和 PR 使用普通关联，避免自动关闭语法提前关单。重复、失效或不再安排处理的事项由用户裁决关闭，放弃安排时使用 Not planned。

共享目录、公开正文、查重与发布恢复的操作规范见 `tools/issue-tool/README.md`，操作 `cargo issue` 前按需阅读。

## 验证与交付

验证范围按本次改动及其实际依赖影响确定。执行前说明所选 package 与选择依据，测试、Clippy、格式和差异检查均限定在该范围。普通 commit 和 push 准备阶段执行本地定向验证，共用 Workspace 或锁文件也不单独构成扩大范围的理由。完整常规门禁由推送后的 CI 和 PR 检查承担；合并与发布以目标提交所需检查通过为前提。用户明确要求、云端暂不可用或需要本地复现时，按实际目标安排本地完整检查。无关范围的诊断不作为本批阻塞，不据此要求其他会话修改。保留标准 `cargo test` 的测试与文档测试职责。

本地定向验证统一使用项目入口，每个 package 分别执行，差异检查填写本批负责的 workspace 相对路径。多个路径重复指定 `--path`：

```sh
cargo xtask verify-package -p <package> --path <workspace-relative-path>...
```

该入口依次执行所选 package 的标准 `cargo test`（含文档测试）、无默认 feature 的 `cargo check --all-targets`、严格 Clippy、格式检查及指定路径的差异检查。无默认 feature 检查执行：

```sh
cargo check --locked -p <package> --all-targets --no-default-features
```

提交准备阶段使用 `git diff --cached --check` 检查本批暂存差异。推送后由当前负责人检查目标提交的 CI 结果，失败项由相应负责人修复并重新验证；主代理在合并或发布前确认所有必要检查通过。

完整常规门禁包括固定工具版本的清单排序、清单规则、Rust AST 规则回归与仓库扫描、Rust 文件行数、格式和差异检查（统一入口为 `cargo xtask static-check`），以及 Windows/Linux 上工作区范围的无默认 feature 构建、严格 Clippy、标准测试与文档测试、基准冒烟。静态约定、构建与测试、基准冒烟分别报告；本地明确安排完整检查时沿用相应范围与职责。

实际基准测量由独立的 Performance 工作流手动触发，按所选 Windows/Linux 平台留存提交、工具链、测量和资源记录。共享 runner 的测量结果用于调查与对照，常规门禁保持基准冒烟，不设置共享 runner 耗时阈值。CI 资源报告记录命令耗时、CPU 数、缓存命中及整机物理内存和工作区所在卷的磁盘采样，以采样峰值和低水位评估容量；CI 专用的调试信息与增量配置仅控制云端产物。需要真实设备、画面或专用采集器的专项验证，继续使用相应环境独立验收。

项目书构建与中文检索从仓库根目录执行：

```sh
mdbook build verdantor-book && pagefind --site target/mdbook/verdantor-book
```

完成并验证的原子单元按已授权范围本地提交；提交前确认暂存区仅包含该单元，并执行 `git diff --cached --check`。实现者提交自己负责的单元，主代理提交自己负责的跨单元集成单元。提交授权不包含 push、PR 或发布；三者分别授权和执行，不串成一条命令。提交采用 Conventional Commits，description 使用中文。

程序与项目书分别管理版本。只在用户进入提交准备阶段时，按完整提交差异整理版本与变更日志。`0.x` 阶段设计变更提升次版本，文字与链接修正提升修订号。项目书日志只保留当前确定版本的变更，历次变化由 Git 保存。

## 可选开发工具

- **Backlog.md** 用于管理本地事项。已安装时，新会话先运行 `backlog instructions overview`；创建、执行或收尾任务前，按操作类型阅读对应指南，并用 `backlog` 命令维护任务及其元数据。新工作树通过 `cargo issue backlog init` 接入共享目录；未启用本地工作流时，沿用本仓库的 Issues 协作规则。
- **Groma** 用于浏览和维护架构地图。已安装时，在扫描、查看或整理地图，以及为 Backlog 任务修改文件前，运行 `groma agent-instructions` 并阅读对应指南。首次扫描后由用户决定是否整理地图；涉及组件职责、关系和流程时，按实际源码核对，并用 Groma 命令维护地图。

下面两段是工具生成的原生说明，保留原文与标记；仓库补充说明写在区块之外。

<!-- BACKLOG.MD GUIDELINES START -->
<!-- backlog.md-instructions-version: 1.57.4 -->
<CRITICAL_INSTRUCTION>

## Backlog.md Workflow

This project uses Backlog.md for task and project management.

**At the beginning of each conversation in this project, run `backlog instructions overview` before answering or taking action. Re-read it only if you have not read it yet in the current conversation.**

Use the overview to decide whether to search, read, create, or update Backlog tasks.

Before task lifecycle actions, read the matching detailed guide:
- `backlog instructions task-creation` before creating or splitting tasks
- `backlog instructions task-execution` before planning, changing status or assignee, adding a plan or implementation notes, or implementing task work
- `backlog instructions task-finalization` before checking acceptance criteria, writing final summaries, or moving tasks to terminal statuses

Use `backlog <command> --help` before running unfamiliar commands. Help shows options, fields, and examples.

Do not edit Backlog task, draft, document, decision, or milestone markdown files directly. Use the `backlog` CLI so metadata, relationships, and history stay consistent.

</CRITICAL_INSTRUCTION>
<!-- BACKLOG.MD GUIDELINES END -->

<!-- groma:start -->
## Groma

This project uses Groma. Before you scan, inspect, or curate architecture, or change files for a Backlog task, run `groma agent-instructions` and read the guide it names for that job. When it reports a first scan, ask the user whether they want you to curate the architecture. Do not edit Groma-owned architecture files directly.
<!-- groma:end -->
