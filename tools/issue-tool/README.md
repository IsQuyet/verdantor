# 本地 Issue 与 GitHub 发布

## 在 Backlog.md 登记和浏览

安装 Backlog.md 1.57.4，并确保 `backlog` 在 `PATH` 中。首次使用时，从每个工作树运行 `cargo issue init`。它将仓库根目录的 `.backlog/` 连到 Git common-dir 下的 `xtask/issues/backlog/`，同一仓库的工作树共用一份数据。任务保存在共享目录的 `tasks/` 中，归档任务位于 `archive/tasks/`。工作树入口由 Git 忽略，Backlog 的远端操作和自动提交均关闭。

初始化可重复执行；如果入口已经是独立目录或指向其他目录，工具会保留现场并报错。移除工作树前，在该工作树运行 `cargo issue detach`，只解除这一处链接，共享数据仍保留。

- **浏览和编辑**：运行 `backlog browser`，在浏览器打开它显示的本机地址，或直接阅读 Markdown。修改使用 Web 表单或 CLI，以便保留元数据并启用并发检查。
- **登记**：先用 `backlog search <关键词>` 查已有事项，再用 `backlog task create <标题> --type bug --description <Markdown> --ref <源码相对路径>` 新建。用 `backlog task view <ID> --json` 读取记录，用 `backlog task edit <ID>` 补证据或追加评论。登记时可留空未查明的信息。
- **留档**：发现者和会话恢复线索放在本地评论中，验收结论放在最终总结或评论中。已解决的事项可以标为 `Done` 或归档；发布事务按任务身份保存，请用归档和恢复保留原任务。

## 选择性发布到 GitHub

1. 用 `cargo issue template` 生成公开正文的 Markdown 章节。在 Backlog 的 **Description** 中使用生成的 `##` 章节名。源码或测试事项登记时记录完整提交哈希，在「相关版本」写 `commit: <完整哈希>`；程序或构建版本写 `actual: <版本>`；无版本关联时留空。公开事项的 Backlog Type 选 `bug`、`feature` 或 `task`。
2. 执行 `cargo issue prepare TASK-1` 离线核对发布预览。工具按当前 GitHub 表单检查必填项和下拉值，只提取标题、类型和 Description 中的表单章节。评论、实施笔记和引用保留在本地，需要公开的证据请明确写进正文章节。
3. 执行 `cargo issue search TASK-1` 查重。确定新建后用 `cargo issue create TASK-1`；有候选且核对后仍需新建时加 `--new`。已有远端事项可用 `cargo issue link TASK-1 --url <Issue URL>` 关联。
4. `created_and_verified` 表示创建并回读核验成功。用 `cargo issue status TASK-1` 查看发布状态和已知 GitHub URL，归档后仍可查询。关联后的远端状态由 GitHub 管理。

联网操作以当前仓库的 `origin` 确定 GitHub 目标，需要已登录且具备相应权限的 GitHub CLI。发布前还会核验目标仓库可取得关联提交。公开正文应让协作者能凭公开证据理解和复核事项。

### 中断后恢复

发布事务保存在 Git common-dir，由各工作树共享。发送前先持久化 `Publishing`；取得远端编号和 URL 后先保存身份，再回读正文，核验成功后转为 `Linked`。当创建结果不确定时，工具保留事务并阻止再次发送。

- 已有可靠 URL 时，先核对远端，再用 `cargo issue link TASK-1 --url <Issue URL>` 恢复关联。`link` 只读核验远端身份。
- 没有可靠 URL 时，先查明远端结果。只有确认未创建后，才用 `cargo issue create TASK-1 --confirmed-not-created` 重试。查重未找到候选本身不足以证明未创建。
