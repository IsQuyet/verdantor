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
- 本地与远端 Issue 工作流、命令及格式说明见 [issues/README.md](issues/README.md)（也可执行 `cargo xtask issue --help`）。

## 项目书构建

从仓库根目录执行：

```sh
mdbook build verdantor-book && pagefind --site target/mdbook/verdantor-book
```
