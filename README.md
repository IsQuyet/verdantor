# Verdantor

Verdantor 是一款用 Rust 实现的体素沙盒游戏，围绕探索、改造世界、建设与多人协作展开。

## 运行与验证

安装 Git 和 Rustup 后，从仓库根目录运行客户端。Rustup 会使用仓库指定的 Rust 工具链。

```sh
cargo run --locked -p client
```

要查看启动参数，用 `cargo run --locked -p client -- --help`。验证改动时，按受影响的包依次执行 `cargo xtask verify-package -p <package> --path <workspace-relative-path>`；涉及静态约定时，再执行 `cargo xtask static-check [-p <package>]`。

仓库约定与协作规范见 [AGENTS.md](AGENTS.md)。公开事项可直接填写 GitHub Issue 表单，也可用 `cargo issue` 预览、查重和发布 Markdown 文稿。

## 可选开发工具

下面的命令用 npm 全局安装 CLI。需要 Node.js 和 npm，安装后仓库仍由 Cargo 管理。只运行游戏、验证代码或使用 GitHub Issue 表单时，可以跳过本节。

### 使用本地看板

安装 Backlog.md，确认 `backlog --version` 正常返回，再在需要使用看板的工作树根目录接入任务数据：

```sh
npm install --global backlog.md@1.57.4
backlog --version
cargo issue backlog init
backlog browser
```

新 clone 的看板从空开始。同一 clone 的多个工作树分别运行 `init` 后共享任务，独立 clone 各自管理。要在终端看板浏览，使用 `backlog board`。

### 打开架构地图

当前仓库的地图可以显示 Backlog 任务，因此 Groma 0.8.0 启动时会检查 `backlog` 命令。已有 Backlog.md 时，只需补装 Groma。两个命令都能运行后，从仓库根目录恢复插件并打开地图：

```sh
npm install --global groma.md@0.8.0 backlog.md@1.57.4
groma --version
backlog --version
groma plugin install
groma web
```

以后直接运行 `groma web`。从终端输出可以找到本机地址，按 `Ctrl+C` 可停止服务。首张图覆盖客户端副本到显示的交接：打开「确认副本变更进入渲染」流程看步骤，点组件看源码。

只看图时，到这里就可以了。想在图里看到自己的任务，先在当前工作树运行 `cargo issue backlog init`，再打开或重启地图。Groma 会从本地看板读取任务，并用任务引用的源码路径定位组件。

### 找不到命令

用 `npm config get prefix` 查询全局安装前缀。Windows 的命令在该目录，macOS 和 Linux 在该目录下的 `bin`。将对应目录加入 `PATH` 后，新开终端验证。用便携版时，可直接运行解压出的程序，或把它所在的目录加到 `PATH`。
