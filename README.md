# Verdantor

Verdantor 是一款用 Rust 与 Bevy 构建的高性能体素沙盒引擎及游戏。当前阶段聚焦于打造纯粹、高速、可扩展的体素沙盒引擎核心（大视距渲染、自然曲面与人工硬边混合构网、LOD、共享几何碰撞与低延迟编辑）。

## 项目文档

- 产品长期愿景与设计大纲：[verdantor-book/](verdantor-book/)
- 精简代码风格指南：[STYLE.md](STYLE.md)
- 工程铁律、旧基线与盲审规范：[AGENTS.md](AGENTS.md)

## 验证命令

安装 Rustup 后，仓库会通过 `rust-toolchain.toml` 自动选用指定工具链，只依赖原生 Cargo 工具：

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## 历史归档

重置重启前的完整 v0 历史已永久封存于 Git 标签 `archive/v0-20261206`（只读参考，不并入当前主干）。
