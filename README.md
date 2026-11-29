# Verdantor

Verdantor 是一款通过 Rust 实现的体素沙盒游戏，围绕探索、改造世界、建设与多人协作展开。

## 常用开发入口

从仓库根目录执行：

```sh
cargo xtask --help
cargo xtask static-check
cargo xtask verify-package -p <package> --path <workspace-relative-path>
```

- 仓库约定与协作规范见 [AGENTS.md](AGENTS.md)。
- 公开事项可直接使用 GitHub Issue 表单。运行 `cargo issue --help` 查看 Markdown 校验与发布命令；需要本地看板时可选用 Backlog.md。

## 浏览架构地图（可选）

安装 Groma 0.8.0，首次使用时从仓库根目录执行：

```sh
groma plugin install
groma web
```

日常运行 `groma web`，打开终端显示的本机地址。在流程面板选「确认副本变更进入渲染」，可以按步骤查看副本采用、应用交接和显示更新。当前地图只覆盖这条客户端链路；扩展地图时，先在扫描配置中纳入对应源码，再用 Groma 命令补上核对过的职责和关系。

已配置 Backlog 的工作树可以在本机地图中查看任务。Backlog 任务引用仓库相对源码路径时，会定位到地图中的对应组件。只浏览架构时可跳过 Backlog 的安装和本地目录接入。

静态导出使用 `groma export <输出目录> --revision <提交>`。导出会包含架构及可浏览的源码，准备公开网页时选已公开且含有地图的提交。Backlog 任务只在本机工作台中显示。

## 项目书构建

从仓库根目录执行：

```sh
mdbook build verdantor-book && pagefind --site target/mdbook/verdantor-book
```
