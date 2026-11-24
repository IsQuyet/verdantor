# 本地 Issue 草稿

这里保存当前 Git worktree 的 Issue 草稿。已有草稿时，打开 `index.md`，按完整标题找到对应的阅读稿。每份草稿使用稳定短 ID 命名，修改标题后文件名保持不变。

## 新建与修改

在仓库根目录执行以下命令，将准备好的公开 JSON 保存为本地草稿：

```sh
cargo xtask issue export --input <public.json> --version-mode head
```

日常记录源码事项用 `head`，输入中的 `version` 留空。已有对应的私有暂记时，加 `--note <UUID>` 沿用原身份；省略时，首次导出会建立新的本地事项。

阅读 `<短ID>.md`，修改同名 JSON 的 `input` 字段。改完后运行 `cargo xtask issue index`，从 JSON 重建阅读稿和索引。后续操作直接使用目录里的草稿 JSON；再次导出同一事项时，也使用这份 JSON 或指定原来的 `--note`。

## 检查与发布

- `cargo xtask issue prepare --input issues/<短ID>.json` 离线校验并返回拟发布内容，输出为 JSON。
- `cargo xtask issue create --input issues/<短ID>.json` 会实际创建 GitHub Issue；在核对发布条件和候选事项后使用。工具从草稿读取版本模式和原暂记身份。

本目录只跟踪此 README，草稿、生成的索引和 `.lock` 都留在本地。`.lock` 用于协调 `export` 和 `index` 的并发写入，命令结束后锁会释放，文件留在原地。私有暂记与发布恢复状态存放在 Git common-dir，同一仓库的各 worktree 共用。
