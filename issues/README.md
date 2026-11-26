# 本地 Issue 草稿与操作规范

这里保存当前 Git worktree 的本地 Issue 草稿。Git 只跟踪本 README，草稿 JSON、派生 MD、索引与 `.lock` 文件均留在本地；防重发发布事务与远端关联状态存放在 Git common-dir，同一仓库的标准 worktree 共用。

## 快速上手

先按场景选择命令（也可随时运行 `cargo xtask issue --help` 查看全部参数）：

- **记录或更新一条本地草稿（自动进入 `issues/index.md`）**：
  ```sh
  cargo xtask issue export --input <public.json> --version-mode commit|actual|none [--discoverer <发现者>] [--recovery <恢复线索>]
  ```
- **本地已解决、无需发往 GitHub，只做归档**：
  ```sh
  cargo xtask issue close --input issues/<短ID>.json --resolution "<提交号与结论>"
  ```
  需要重新打开时执行 `cargo xtask issue reopen --input issues/<短ID>.json`。
- **修改草稿 JSON 后刷新所有阅读稿和索引**：
  ```sh
  cargo xtask issue index
  ```
- **发布到 GitHub 与远程协作者同步**：先 `prepare` 核对正文 → `search` 轻量查重 → `create --input issues/<短ID>.json` 创建并自动回读（复用已有远端 Issue 时用 `link --input issues/<短ID>.json --url <issue-url>`）。

已有草稿时，打开 `index.md` 按时间顺序查看“未解决”与“已关闭留档”两张表。日常修改 `<短ID>.json` 的 `input` 或 `local` 字段后运行 `cargo xtask issue index` 即可重建阅读稿和索引。

## 本地草稿与公开隔离

每项草稿以 `issues/<短ID>.json` 为唯一可编辑来源，`<短ID>.md` 和 `index.md` 从 JSON 派生；完整标题、发现者与时间用于本地阅读和索引展示，文件名使用稳定短 ID。

- **管理元数据**：包含 `format_version`（当前为 `3`）、完整 `id`（UUID）、首次分配的 `file_stem`、`version_mode`、`created_at`、`updated_at`（均为 UTC RFC3339 秒级时间戳）、`status`（`open` 或带 `closed_at` 与 `resolution` 的 `closed`）、`local`（`discoverer` 与 `recovery`，缺省记为“未知”）以及 `input`（原始公开字段）。
- **物理隔离原则**：`local.discoverer`、`local.recovery`（例如具体发现问题的 Agent 标识或本地会话恢复线索）以及 `status`、时间戳等元数据**仅保存在本地草稿和阅读稿中**，用于明确本地责任归属与验证人。`prepare`、`search`、`create` 生成发往 GitHub 的公开载荷时**只读取 `input`**，代码层面自动忽略 `local` 与全部本地元数据，绝不污染远端 Issue。
- **短 ID 分配**：默认取 UUID 去连字符后的前 8 位，发生路径碰撞时按每次 4 位延长新条目，已分配名称保持稳定，修改标题不改文件名。
- **时间排序与本地留档**：`index.md` 分为“未解决”（按 `created_at` 倒序）与“已关闭留档”（按 `closed_at` 倒序）两张表，同时间按短 ID 稳定兜底。已在本地解决、无需发往 GitHub 的草稿可通过 `close` 附带提交号和结论归档，并默认阻止直接 `create`（须先 `reopen`）。已关联到 GitHub（`Linked`）或处于 `Publishing` 的事项不允许在本地更改关闭状态，远端状态仍由 GitHub 唯一管理。
- **重导出与锁**：重导出既有受管理 JSON 时保留原 `created_at`、`status` 与 `local`（仅当显式传入 `--discoverer` / `--recovery` 时更新对应字段）并刷新 `updated_at`。目录按操作加 `.lock` 协调并发写入；同身份 JSON 及可确认归属的派生文件采用完整生成后替换，无关文件保留。权威 JSON 保存后若派生失败，通过 `issue index` 恢复；损坏草稿明确报告，不跳过生成缺项索引。

## 公开正文与版本模式

公开正文写明具体事项、背景、影响或目标，使协作者能够独立理解和接手。条件与步骤按实际情况填写，已有命令、输入、结果及必要证据直接提供或引用协作者可取得的材料。已确认事实与推断分别表达，未知信息保留未知；平台有关时填写稳定平台字段，具体运行配置放入条件与步骤，仓库已固定的依赖和工具版本按必要性说明。公开内容不依赖忽略目录或私有会话才能理解和复核。

联网操作需已登录且有目标仓库权限的 GitHub CLI，以当前 Git 仓库的 `origin` 确认 github.com 目标。原始公开 JSON 为扁平对象，值均为字符串：`title`、`type` 为标题和原生类型，其余字段 ID、必填和选项以实际 `.github/ISSUE_TEMPLATE/record.yml` 为准。受管理草稿通过包裹层保存本地元数据，`input` 共用同一公开字段合同与严格校验。

`prepare`/`export`/`search` 对原始公开输入显式指定 `--version-mode`；受管理草稿从元数据读取，显式参数须与之相同：

| 模式 | 输入与含义 | 工具核验 |
| --- | --- | --- |
| `commit` | 输入 `version` 写 `head`（或留空）时，自动解析当前 `HEAD`；写完整 40/64 位哈希时，固定指向该提交（适合本地分支未推送、但问题存在于远端既有提交的场景）。保存为受管理草稿时**立即冻结为完整提交哈希**，不再随本地后续提交漂移，展示为 `提交标题（完整哈希）` | 离线校验提交存在于本地 Git；发布前核验目标远端仓库可取得该提交 |
| `actual` | 输入 `version` 必填，保留实际程序版本或构建标识 | 校验输入，按原值使用 |
| `none` | 输入 `version` 留空，用于无版本关联的事项 | 不读取 Git 提交 |

工具核验提交身份与可取得性，不采集 branch/dirty，也不自动上传 diff、日志、附件或全部环境。

## 发布到 GitHub 的顺序与中断恢复

1. **离线草稿与正文核对**：先通过 `cargo xtask issue export --input <public.json> --version-mode <mode>` 保存为 `issues/<短ID>.json`，或执行 `prepare --input issues/<短ID>.json` 人工核对完整公开正文、目标仓库、版本与敏感信息。显式 `export --output <body.md>` 只写最终正文，已有目标保留、父目录须存在，相对路径按调用目录解析，不接受 `--discoverer`/`--recovery`。
2. **轻量查重**：执行 `cargo xtask issue search --input issues/<短ID>.json` 核对候选。高度相关时复用已有 Issue，向原记录追加新证据后用 `cargo xtask issue link --input issues/<短ID>.json --url <issue-url>` 保存关联；事实关联由调用者判断。
3. **创建与回读**：确定新建后执行 `cargo xtask issue create --input issues/<短ID>.json`。遇候选会返回 `candidates_require_decision` 且未创建，核对后仍决定新建时追加 `--new`。查重失败时先解决读取问题。
4. **确认结果**：仅在结果为 `created_and_verified` 时报告创建及完整回读成功，保留编号和 URL。复用已有 Issue 时，`link` 只读核验目标仓库、编号、URL 及确为 Issue。

发布事务状态由工具自动保存在 Git common-dir（`.git/xtask/issues/v2/`），同一仓库的标准 worktree 共用，并按条目非阻塞加锁防重发：`Pending` 表示尚未发布；启动创建进程前先持久化 `Publishing`，保存失败则不发送；取得编号和 URL 后先保存可靠身份，再完整回读；成功后原子转换为 `Linked`（移除冻结载荷，仅留远端身份；本地草稿的 `local.discoverer` 等继续保留在 `issues/` 目录）。

创建中断或失败后不自动重发，先查明上次请求结果再恢复：

- **明确未启动请求**：自动恢复 `Pending`；恢复保存失败会明确报告未发送及本地失败，保留 `Publishing` 现场。
- **创建结果不确定**：保持 `Publishing` 并阻止默认重发。查证远端确未创建且事务中无可靠远端身份后，才可在创建命令追加 `--confirmed-not-created` 显式重试（搜索无候选本身不足以触发重发）。
- **已取得编号和 URL、回读待核验**：按该身份查证远端并补齐必要核验，再用 `link --input issues/<短ID>.json --url <issue-url>` 恢复关联；已有可靠身份时阻止再次创建。
- **远端创建并回读成功、本地关联保存失败**：工具明确返回远端成功、本地失败及编号和 URL；修复本地保存条件后用 `link` 恢复，保留阻止重发的现场。

`link` 可用于已有事项的关联或发布恢复，只读取远端并保存本地关联；补充证据、整理与远端关闭通过 GitHub 网页或 CLI 执行。
