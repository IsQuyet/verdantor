# Verdantor Book

本目录保存 Verdantor Book。本文件说明项目书的工具准备、构建、中文检索与本机预览方法。

## 工具准备

固定使用 mdBook 0.5.4、mdbook-mermaid 0.17.1 与 Pagefind 1.5.2。Pagefind 使用支持中文的扩展版。已准备 Rust 工具链时，通过 Cargo 安装：

```sh
cargo install mdbook --version 0.5.4 --locked
cargo install mdbook-mermaid --version 0.17.1 --locked
cargo install pagefind --version 1.5.2 --features extended --locked
```

构建时三项命令均须可从 PATH 找到。日常构建、索引和预览不需要 Node.js、Python、npm 或 CDN。

## 静态资源

图示和搜索的 JS、CSS 直接在本目录维护，由 mdBook 发布到生成站点，无需额外的资源准备命令。

| 文件 | 来源与职责 |
| --- | --- |
| `searcher.js` | 项目维护的搜索适配，保留 mdBook 0.5.4 原生界面，以 Pagefind 提供检索与正文高亮。 |
| `mermaid-auto-theme.js` | 项目维护的补充脚本，处理 Auto 主题随系统明暗变化的同步。 |
| `mermaid-init.js` | mdbook-mermaid 0.17.1 提供的官方初始化脚本，保持原件。 |
| `mermaid.min.js` | 同一版本提供的 Mermaid 11.6.0 运行库，保持原件。 |
| `mermaid.css` | 项目维护的局部规则，只让较宽的 Mermaid 图在自身容器内横向滚动。 |

两份官方文件来自 [mdbook-mermaid 0.17.1](https://crates.io/crates/mdbook-mermaid/0.17.1) 的 `install` 资源。`mermaid-init.js` 保留 MPL-2.0 声明，`mermaid.min.js` 保留包内组件的许可证与版权声明，项目自身许可不替代第三方许可。升级时核对原始发布包、版本和许可，不为格式检查改写官方原件。

空间与几何示意的 SVG 源文件在 `src/figures/` 中维护。

## 构建与检索

以下命令从仓库根目录执行，先生成网页，再建立中文搜索索引：

```sh
mdbook build verdantor-book && pagefind --site target/mdbook/verdantor-book
```

生成内容位于 `target/mdbook/verdantor-book/`，搜索资源位于其中的 `pagefind/`。发布时保留完整输出目录。仓库根目录的 `pagefind.toml` 只收录文章正文，排除打印版、重复首页、辅助页面和 Mermaid 图源码，正文与图注仍可检索。

搜索沿用 mdBook 原生搜索栏，由 Pagefind 提供检索。点击工具栏搜索按钮，或按 `/`、`s` 打开，按 `Esc` 关闭。缺失章节会直接报错，不自动生成占位文件。

## 本机预览

预览只监听本机：

```sh
mdbook serve verdantor-book --hostname 127.0.0.1 --port 3000
```

等待首次构建完成后，在另一个终端从仓库根目录运行：

```sh
pagefind --site target/mdbook/verdantor-book
```

访问 <http://127.0.0.1:3000>。mdBook 每次重建都会清理输出目录，因此保存文章触发重建后，需要再次执行 Pagefind 命令并刷新浏览器。原生 `mdbook serve` 不会自动生成搜索索引。
