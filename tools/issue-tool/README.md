# Issue 文稿校验与 GitHub 发布

协作者可以直接在 GitHub 填写 Issue 表单。需要先在本地整理、预览或分步发布时，使用 `cargo issue`。它按显式路径读取 Markdown；手写文稿和 Backlog.md 任务文件遵守同一格式。

## 编写和发布文稿

1. 从仓库运行 `cargo issue template > issue.md` 生成独立文稿。已有 Backlog 任务时，直接使用任务的 `.md` 文件，保留原文件头和公开区域标记，在 **Description** 中填写同样的表单章节。
2. 执行 `cargo issue prepare --input issue.md` 离线预览。工具按当前 GitHub 表单核对必填项和下拉选项，输出实际发布的标题、类型和正文，并单独列出待发布的优先级。省略或留空的可选章节保留标题，正文显示 `_No response_`，与 GitHub 网页表单一致。相对路径从运行命令的目录解析，也可传入仓库外的绝对路径；表单始终取自当前工作树。
3. 执行 `cargo issue search --input issue.md` 查重。确定新建时运行 `cargo issue create --input issue.md`。工具会再次查重；有候选且核对后仍要新建时加 `--new`。已有远端事项可用 `cargo issue link --input issue.md --url <Issue URL>` 关联。
4. `created_and_verified` 表示创建和回读核验均已成功。用 `cargo issue status --input issue.md` 查看本地事务状态和已知的 GitHub URL；关联后的事项状态在 GitHub 管理。

文件使用 UTF-8。YAML 文件头中的 `title` 和 `type` 分别提供发布标题和类型，类型可选 `bug`、`feature`、`task`。预览和查重只读取公开字段，不要求 `id` 或 `created_date`，输出也不包含稿件标识。创建、按文稿查询发布状态或关联 Issue 时需要发布身份：独立稿保留模板生成的 `DRAFT-…` 标识，Backlog 任务保留原 `id` 和 `created_date`。改名或移动文件时保留这些值。创建另一份独立稿时重新生成模板。

文件头的 `priority` 可省略或留空。填写时（例如 Backlog 的 `priority: high`），发布工具按目标仓库启用的原生 `Priority` 单选项匹配，英文大小写不限，并在创建后回读核验。已有 Issue 的优先级由 GitHub 管理。

工具只提取 `## Description` 标题下 `<!-- SECTION:DESCRIPTION:BEGIN -->` 和 `<!-- SECTION:DESCRIPTION:END -->` 之间的公开表单章节。独立稿在结束标记之后预留「本地记录」，可写发现者、恢复线索等，也可以留空。评论、实施笔记、引用与最终总结同样留在公开区域之外。协作者需要的材料应写入公开章节，以便脱离本地记录独立理解和复核。

源码或测试事项在「相关版本」填写 `commit: <完整提交哈希>`；程序或构建版本填写 `actual: <版本>`；无版本关联时留空。查重、发布和关联需要已登录且具备相应权限的 GitHub CLI，并以当前仓库的 `origin` 为目标。发布前还会核验目标仓库能取得关联提交。

### 发布中断后恢复

发布事务保存在 Git common-dir，由各工作树共享。发送前先持久化 `Publishing`；取得远端编号和 URL 后先保存身份，再回读正文，核验成功后转为 `Linked`。结果不确定时，工具保留事务并阻止再次发送。

- 已有可靠 URL 时，先核对远端，再用 `cargo issue link --input issue.md --url <Issue URL>` 恢复关联。`link` 在远端只读核验身份，并在本地保存关联。
- 文稿已经移走时，可用 `cargo issue status --id <标识>` 查看已有事务，或用 `cargo issue link --id <标识> --url <Issue URL>` 恢复。首次关联须提供文稿。
- 没有可靠 URL 时先查明远端结果。确认未创建后，才用 `cargo issue create --input issue.md --confirmed-not-created` 重试。查重未找到候选本身不足以证明未创建。

## 可选：用 Backlog.md 管理本地事项

安装已验证的 Backlog.md 版本，并确保 `backlog` 在 `PATH` 中，例如 `npm install -g backlog.md@1.57.4`。在每个需要使用 Backlog 的工作树运行 `cargo issue backlog init`。它将工作树根目录的 `.backlog/` 连到 Git common-dir 的 `xtask/issues/backlog/`；同一个 clone 的工作树共享这份数据。任务在共享目录的 `tasks/` 中，归档在 `archive/tasks/` 中。Git 忽略工作树入口，仓库配置关闭 Backlog 的远端操作和自动提交。

初始化可重复执行；如果入口已是独立目录或指向其他目录，工具会保留现场并报错。移除工作树前，在该工作树运行 `cargo issue backlog detach`，只解除这一处链接，共享数据仍保留。

- **浏览和编辑**：运行 `backlog browser`，打开它显示的本机地址；也可运行 `backlog board` 查看终端看板。使用 Web 表单或 CLI 修改可保留元数据并启用并发检查。
- **登记**：先用 `backlog search <关键词>` 查已有事项，再用 `backlog task create <标题> --type bug --description <Markdown>` 新建；登记时可留空尚未查明的信息。
- **收录手写稿**：将标题、公开正文章节及适用的类型和优先级传给 `backlog task create`。Backlog 会生成任务 ID、创建时间和原生 Markdown 文件；独立稿的 `DRAFT-…` 只用于发布追踪。「本地记录」有内容时，用 `backlog task edit <任务 ID> --comment <本地记录>` 转存，由 Backlog 记录评论的实际写入时间；原发现时间如需保留，写在评论正文里。若原稿已发布，用 `cargo issue link --input <Backlog 任务文件> --url <已有 Issue URL>` 保存新任务与已有 Issue 的关联。
- **留档**：使用 Backlog 的评论功能记录发现者与会话恢复线索，验收结论放在最终总结或评论。评论区可由 Backlog 在写入评论时生成，生成独立稿时无须预建。已解决事项可标为 `Done` 或归档，原任务身份继续用于查询发布事务。
