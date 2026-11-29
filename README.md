# Verdantor

Verdantor 是一款通过 Rust 实现的体素沙盒游戏，围绕探索、改造世界、建设与多人协作展开。

## 开发命令

从仓库根目录运行。每组按用途列出入口和操作顺序，完整参数用对应命令的 `--help` 查询。

| 用途 | 命令与顺序 |
| --- | --- |
| 启动客户端 | `cargo run --locked -p client -- --help` 查看启动参数；`cargo run --locked -p client -- <参数>` 启动。 |
| 验收改动 | `cargo xtask verify-package -p <包> --path <仓库相对路径>` 依次运行测试、无默认特性构建检查、Clippy、格式与差异检查。涉及静态约定时另跑 `cargo xtask static-check [-p <包>]`。 |
| 单查静态规则 | `cargo xtask ast-grep [-p <包>]` 运行规则回归与扫描，`cargo xtask source-loc [-p <包>]` 检查 Rust 文件行数，`cargo run --locked -p manifest-check -- [-p <包>]` 检查 Cargo 清单规则。 |
| 编译内容包 | `cargo run --locked -p content-build -- build <内容目录> <产物路径>` 编译；`cargo run --locked -p content-build -- schema <输出目录>` 独立导出 Schema。 |
| 性能剖析 | `cargo profile doctor` 核验环境；`cargo profile run --output <目录>` 启动并采集；`cargo profile capture --output <目录> ...` 对已有程序采集，后两种按场景选择。 |
| 公开 Issue | 可直接填 GitHub 表单。使用本地文稿时，`cargo issue template` 生成新稿，`cargo issue prepare --input <文件>` 预览，`cargo issue search --input <文件>` 查重，确认后 `cargo issue create --input <文件>` 发布；`cargo issue status` 查询事务，`cargo issue link` 关联或恢复。 |
| 本地事项 | 首次 `cargo issue backlog init`，用 `backlog search` 查重、`backlog task create` 登记，`backlog browser` 或 `backlog board` 浏览；移除工作树前执行 `cargo issue backlog detach`。 |
| 架构地图 | 首次 `groma plugin install`；日常 `groma web`；维护顺序为扫描、定组件、分组、写说明和关系、写流程、复扫验收。 |
| 查包依赖和模块 | `cargo tree --locked -p <包> -e normal` 看包依赖；`cargo doc --locked -p <包> --no-deps --document-private-items --open` 在浏览器看该包的模块和 API。 |
| 项目书 | `mdbook build verdantor-book` 构建成功后，运行 `pagefind --site target/mdbook/verdantor-book` 生成中文检索索引。 |

- 仓库约定与协作规范见 [AGENTS.md](AGENTS.md)。

## 可选工具：新工作区接入

架构地图和本地看板都是可选的开发工具。只用看板时安装 Backlog.md；使用本仓库的 Groma 地图时安装两款 CLI，因为地图配置启用了 Backlog 工作源。仅浏览地图时可以跳过看板的工作树接入。有 Node.js 和 npm 的协作者可在任意目录执行所需的全局安装命令；这些命令不会在仓库中创建 npm 项目。

```sh
npm install --global groma.md@0.8.0
npm install --global backlog.md@1.57.4
```

用 `groma --version` 或 `backlog --version` 验证对应命令。终端找不到命令时，用 `npm config get prefix` 查看安装前缀：Windows 的命令位于前缀目录，macOS 和 Linux 位于前缀下的 `bin` 目录。确保对应目录在 `PATH` 中，再开一个终端验证。使用便携版时，可直接执行解压后的程序，或将其所在的目录加到 `PATH`。

### 打开 Groma 地图

确认 `groma --version` 和 `backlog --version` 都可运行后，在仓库根目录首次执行 `groma plugin install`，恢复地图配置所列的插件。Groma 0.8.0 在发现配置所需的 CLI 或插件缺失时会先打开安装引导页。插件就绪后运行：

```sh
groma web
```

`groma web` 会扫描当前工作树，再打开本机地图；也可手动打开终端显示的地址。`groma web --port <端口>` 可指定端口，`Ctrl+C` 停止服务。仓库已提交初始地图，clone 后沿用即可。打开「确认副本变更进入渲染」流程，可按步骤查看应用、副本和渲染之间的交接；点组件可查看源码。

### 打开 Backlog.md 看板

在每个需要使用看板的工作树根目录执行：

```sh
cargo issue backlog init
backlog task list --plain
backlog browser
```

新 clone 从空看板开始。同一 clone 的多个工作树通过 `init` 连接同一份本地任务，独立 clone 各自管理任务，公开协作走 GitHub Issues。

要在地图里看任务，先接入当前工作树，再运行 `groma web`；如果地图已开，接入后重启一次。用 `backlog task edit <任务ID> --add-ref apps/client/src/runtime/pipeline.rs` 给任务加一个仓库相对源码引用。该文件已被地图收录，任务可以定位到「确认批次调度」。

## Groma 命令与维护

| 操作 | 命令 |
| --- | --- |
| 初始化空项目 | `groma init [项目名] [--directory groma]`。已有地图的工作区直接使用已提交配置。 |
| 管理插件 | `groma plugin list` 查看，`install` 恢复，`add` 添加，`update` 更新，`remove` 移出配置，`clone` 复制主题供自定义。 |
| 管理扫描器 | `groma scanner discover` 查找项目，`check` 检查环境，`setup` 选择扫描器，`settings` 打开插件设置。 |
| 浏览 | `groma web` 打开网页；`groma view` 打开终端地图；`groma view --plain` 看总览，`groma view client --plain` 展开客户端，`groma view <ID或准确源码路径>` 查记录或归属。 |
| 更新和检查 | `groma scan` 更新记录，`groma scan --watch` 持续扫描，`groma lint` 查看可能重复的实现线索。 |
| 整理和说明 | `groma edit <ID>`。`--parent` 移动，`--combine` 合并，`--detach` 拆出文件，`--id` 改标识，`--group` 与 `--ungroup` 管成员；可编辑标题、摘要、详述、技术、标签、颜色与图标。 |
| 新增记录 | `groma add actor`、`external`、`component`、`group`、`relation`、`flow`、`draft`。`component` 用于无源码的虚拟职责；真实源码先扫描。 |
| 规划并接受 | `groma draft system`、`container`、`component`、`relation`；`groma accept <ID>` 接受已匹配的草稿，`groma accept relation <源> <目标>` 接受草稿关系。 |
| 删除 | `groma remove <ID>` 或 `groma remove relation <源> <目标>`。删除组会保留成员；关系受端点类型与流程引用约束。 |
| 导出与比较 | `groma export <目录>` 导出工作树；加 `--revision <提交>` 选指定版本，再加 `--from <旧提交>` 比较两版。`--include-filter`、`--exclude-filter` 按标签过滤，`--url` 设置社交预览地址。 |
| 查帮助 | `groma instructions [overview\|authoring]`；`groma agent-instructions [inspect\|structure\|describe\|relationships\|backlog]`；`groma <命令> --help`。 |

静态导出包含地图和可浏览的源码，不携带 Backlog 任务。准备对外发布时，选择已公开且包含地图的提交，并检查实际导出内容。

### 扩展一段地图

1. **纳入源码。** 在 `groma/config.json` 的 Rust 扫描器 `include` 中纳入要讲解的文件和所需的 Cargo 清单、库或二进制入口。执行 `groma scan`，用 `groma view <源码路径>` 查归属。当前地图只覆盖客户端副本到显示的交接。
2. **先定组件，再分组。** 同一职责的多个文件可用 `groma edit <保留ID> --combine <其他ID>...` 合成一个框，组件仍列出各源码文件。需要保留小框时，用 `groma add group <组名> <组件ID>...` 给同容器组件加一层分区。现有「运行时编排」组就是 `groma add group '运行时编排' pipeline demand` 建立的。用 `groma edit <组件ID> --group <组ID>` 加入已有组，或用 `--ungroup` 移出。组只有一层；已有正文、分组或关系可能限制合并，所以先定结构。
3. **写组件说明。** 先 `groma view pipeline` 看现有记录，再用 `groma edit pipeline --title '确认批次调度' --description '在客户端运行时调度副本安装。' --overview '连接在线且运行未故障时，应用准备候选批次和配套交互状态。采用成功后提交交互确认状态，随后收集表现变化。'`。摘要说职责，详述交代输入、判断和交接。改标题时组件 ID 保持不变。
4. **添加真实关系。** 新建用 `groma add relation <源> <目标> --description <用途> --technology <机制>`；两端是源码组件时填写准确的仓库相对路径。首图已有副本采用关系，可用 `groma edit relation apps/client/src/runtime/pipeline.rs client/replica/src/connection/adopt.rs --description '采用已准备批次' --technology 'ClientSession::adopt'` 更新。
5. **把已有关系排成流程。** `--steps` 接收 `From | To | Action` 表格，每行对应一条已有有向关系，链接相对流程文档解析。下面用现有关系创建一条演示流程；更新已有流程用 `groma edit <流程ID> --steps <表格>`。

   ```powershell
   $steps = @'
   | From | To | Action |
   | --- | --- | --- |
   | [确认批次调度](../systems/verdantor/containers/client/components/pipeline.md) | [副本组采用](../systems/verdantor/containers/client/components/connection-adopt.md) | 准备并采用候选批次 |
   | [确认批次调度](../systems/verdantor/containers/client/components/pipeline.md) | [表现需求应用](../systems/verdantor/containers/client/components/demand.md) | 收集最新的表现视图变化 |
   '@
   groma add flow 'Replica adoption handoff' --overview '客户端采用候选批次并收集表现变化。' --steps $steps
   groma view replica-adoption-handoff
   ```

6. **复扫验收。** 连续运行两次 `groma scan`，核对文件归属、分组和流程，再在网页打开流程和源码。提交时一并检查 `groma/` 的差异。

## Backlog.md 命令

命令按用途列出。`backlog task edit --help` 会给出状态、引用、评论和验收条件的具体写法。

| 操作 | 命令 |
| --- | --- |
| 初始化和诊断 | `backlog init` 初始化独立项目；本仓库使用 `cargo issue backlog init`。`backlog config list/get/set` 管理配置；`backlog doctor` 检查重复身份和依赖问题。 |
| 查找和浏览 | `backlog search` 查任务、文档和决策，`overview` 看统计，`board` 看终端看板，`browser` 开本机网页，`browser export` 导出只读站点。 |
| 任务 `task`（`tasks`） | `list`、`view`、`create`、`edit`、`archive`、`restore`、`delete`、`demote`。先查再建，执行时编辑，完成后按需归档；永久删除先归档。 |
| 草稿 `draft` | `list`、`view`、`create`、`edit`、`promote`、`archive`。决定开始跟踪时用 `promote`。 |
| 里程碑 `milestone`（`milestones`） | `list`、`add`、`rename`、`remove`、`archive`。 |
| 文档 `doc` | `list`、`search`、`view`、`create`、`update`、`archive`、`restore`、`delete`。 |
| 决策 `decision` | `list`、`view`、`create`、`edit`、`archive`、`restore`、`delete`。 |
| 清理和集成 | `backlog cleanup` 批量归档终态任务；`backlog agents --update-instructions` 更新工具生成的 Agent 提示；`backlog completion install` 安装补全（`__complete` 是内部入口）；`backlog mcp start` 启动 MCP。 |
| 查帮助 | `backlog help [命令]`、`backlog <命令> --help`；`backlog instructions --list` 列出 `overview`、`task-creation`、`task-execution`、`task-finalization`、`init-required`。 |
