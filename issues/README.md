# 本地 Issue 草稿与操作规范

这里保存当前 Git worktree 的 Issue 公开草稿。Git 只跟踪本 README，草稿 JSON、派生 MD、索引与 `.lock` 文件均留在本地。私有暂记与发布恢复状态存放在 Git common-dir，同一仓库的标准 worktree 共用。

## 快速上手

先按场景判断该走哪条路（也可以随时执行 `cargo xtask issue --help` 查看全部命令）：

- **只在本机先记一笔（离线、不要求表单完整）**：`cargo xtask issue note --input <local.json>`
- **整理成规范本地草稿并进入索引**：`cargo xtask issue export --input <public.json> --version-mode <head|commit|actual|none> [--note <uuid>]`
- **本地已解决、无需上 GitHub，只做留档**：`cargo xtask issue close --input issues/<短ID>.json --resolution "<提交号与结论>"`（反悔可用 `reopen`）
- **要发到 GitHub 与远程协作者同步**：先 `prepare` 核对正文 → `search` 轻量查重 → `create` 创建并自动回读（或复用已有远端 Issue 时用 `link`）。

已有草稿时，打开 `index.md` 按时间顺序查看“未解决”与“已关闭留档”两张表。日常修改同名 `<短ID>.json` 的 `input` 字段，再运行 `cargo xtask issue index` 从 JSON 重建阅读稿和索引；后续 `prepare`/`search`/`create`/`close`/`reopen` 可直接使用目录里的受管理 JSON。

## 本地暂记与公开内容

发现可延期事项后，通过 `cargo xtask issue note --input <local.json>` 本地暂记。暂记可以尚不完整，不要求表单、Type、origin 或 HEAD，也不访问网络。

本地输入包含 `title`、`note` 和嵌套的 `private.discoverer`、`private.recovery`：

- `note` 保存尚未发布的观察和已有证据；
- 私有字段记录实际原发现者及可联系或恢复上下文的线索，缺省时记为“未知”。Git 作者和 Issue 发布账号各自保留其含义。
- 暂记输出 UUID 和存储路径，在当前计划或项目记忆保留 UUID 作为恢复入口。

工具通过 Git common-dir 定位私有存储，每条暂记使用独立 UUID 和版本化 JSON。公开 JSON 单独准备，工具不从私有暂记生成正文；私有会话、发现者恢复信息及仅本机可用的产物路径留在本地。

公开正文写明具体事项、背景、影响或目标，使协作者能够独立理解和接手。条件与步骤按实际情况填写，已有命令、输入、结果及必要证据直接提供或引用协作者可取得的材料。已确认事实与推断分别表达，未知信息保留未知；平台有关时填写稳定平台字段，具体运行配置放入条件与步骤，仓库已固定的依赖和工具版本按必要性说明。公开内容不依赖忽略目录或私有会话才能理解和复核。

成功关联远端 Issue 后，私有暂记仅保留远端仓库、编号、URL 和私有恢复信息，移除暂记内容及冻结正文；公开草稿输入文件继续保留。Open/Closed、Priority 和公开结论由 GitHub 管理，本地草稿不镜像远端状态。

## 本地公开草稿

每项草稿以 JSON 为唯一可编辑来源，`<短ID>.md` 和 `index.md` 从 JSON 派生；完整标题与时间用于索引展示，文件名使用稳定短 ID。

- **管理元数据**：包含 `format_version`（当前为 `2`）、完整 `id`（沿用私有暂记 UUID）、首次分配的 `file_stem`、`version_mode`、`created_at`、`updated_at`（均为 UTC RFC3339 秒级时间戳）及 `status`（`open` 或带 `closed_at` 与 `resolution` 的 `closed`）；`input` 保存原始公开字段。管理元数据只参与本地操作与留档，发布仅取公开字段生成载荷。
- **短 ID 分配**：默认取 UUID 去连字符后的前 8 位，发生路径碰撞时按每次 4 位延长新条目，已分配名称保持稳定，修改标题不改文件名。
- **时间排序与本地留档**：`index.md` 分为“未解决”（按 `created_at` 倒序）与“已关闭留档”（按 `closed_at` 倒序）两张表，同时间按短 ID 稳定兜底。已在本地解决、无需发往 GitHub 的草稿可通过 `cargo xtask issue close --input issues/<短ID>.json --resolution "<提交号与结论>"` 标记为本地关闭留档，必要时用 `cargo xtask issue reopen --input issues/<短ID>.json` 重新打开。本地已关闭草稿默认阻止直接 `create`（需先 `reopen`）；已关联到 GitHub（`Linked`）或处于 `Publishing` 的事项不允许在本地更改关闭状态，远端状态仍由 GitHub 管理。
- **导出与复用**：默认 `export` 保存 `<短ID>.json`、生成含标题、Type、状态与时间的 `<短ID>.md` 并刷新索引；重导出已有草稿时保留原 `created_at` 与 `status` 并更新 `updated_at`。导出原始公开输入时可用 `--note` 复用既有事项；缺省则创建私有信息为未知的新暂记。已有事项通过受管理 JSON 或显式 `--note` 继续导出。
- **重建与锁**：执行 `cargo xtask issue index` 会验证全部草稿并重建 MD 和索引，工具导出或变更本地状态后自动刷新。目录按操作加 `.lock` 协调并发写入（命令结束后释放，文件留在原地）；同身份 JSON 及可确认归属的派生文件采用完整生成后替换，无关文件保留。权威 JSON 保存后若派生失败，沿用已报告的身份与文件位置，通过 `index` 恢复；损坏草稿明确报告，不跳过生成缺项索引。

## 发布入口与版本模式

联网操作需已登录且有目标仓库权限的 GitHub CLI，以当前 Git 仓库的 `origin` 确认 github.com 目标。原始公开 JSON 为扁平对象，值均为字符串：`title`、`type` 为标题和原生类型，其余字段 ID、必填和选项以实际 `record.yml` 为准。受管理草稿通过包裹层保存本地元数据，`input` 共用同一公开字段合同与严格校验。

`prepare`/`export`/`search`/`create` 对原始公开输入显式指定 `--version-mode`；受管理草稿从元数据读取，显式参数须与之相同：

| 模式 | 输入与含义 | 工具核验 |
| --- | --- | --- |
| `head` | 输入 `version` 留空，自动填写提交标题与当前完整 `HEAD`，用于已在当前已推送快照核对的事项 | 创建前核验目标仓库可取得该提交，发送前再次检查 `HEAD` 未变 |
| `commit` | 输入 `version` 必填完整 40/64 位提交哈希，自动补全标题并固定指向该提交；适合本地分支未推送、但问题存在于远端已有提交（如 `origin/main`）并希望立刻发往 GitHub 同步协作者的场景 | 离线核验该提交存在于本地 Git；创建前核验目标仓库可取得该提交，不依赖当前 `HEAD` |
| `actual` | 输入 `version` 必填，保留实际程序版本或构建标识 | 校验输入，按原值使用 |
| `none` | 输入 `version` 留空，用于无版本关联的事项 | 不读取 Git 提交 |

当前分支已推送且事项在当前 `HEAD` 成立时采用 `head`；本地有未推送开发提交、但事项本身存在于远端已有提交时，改用 `commit` 并在 `version` 填入该远端提交的完整哈希，无需推送本地开发分支即可公开登记。若问题本身仅存在于尚未推送的本地改动中，则保留本地暂记或草稿。工具核验提交身份与可取得性，不采集 branch/dirty，也不自动上传 diff、日志、附件或全部环境。

公开登记按以下顺序进行：

1. **离线准备与导出**：核对本地暂记、公开登记条件及独立准备的公开 JSON，联网前由调用者人工核对完整正文、目标仓库、版本、敏感信息及公开证据。执行 `cargo xtask issue prepare --input <public.json> --version-mode <mode>` 检查完整正文和目标仓库；需要本地草稿时执行 `cargo xtask issue export --input <public.json> --version-mode <mode> [--note <uuid>]`，受管理草稿可直接 `prepare`/`export --input issues/<短ID>.json`。显式 `export --output <body.md>` 只写最终正文，已有目标保留、父目录须存在，相对路径按调用目录解析，不接受 `--note`。准备与导出均离线运行，Type 可用性、权限、仓库状态及 `head` 提交的远端可取得性尚未核验。
2. **轻量查重**：执行 `cargo xtask issue search --input <public.json> --version-mode <mode>` 核对候选。高度相关时复用已有 Issue，向原记录追加新证据后用 `cargo xtask issue link --note <uuid> --url <issue-url>` 保存本地关联；事实关联由调用者判断。
3. **创建与回读**：确定新建后执行 `cargo xtask issue create --input <public.json> --note <uuid> --version-mode <mode>`，受管理草稿可直接 `cargo xtask issue create --input issues/<短ID>.json`（自动读取原暂记身份和版本模式，显式参数须一致）。创建必须打开既有私有暂记；遇候选会返回 `candidates_require_decision` 且未创建，核对后仍决定新建时追加 `--new`。查重失败时先解决读取问题。
4. **确认结果**：仅在结果为 `created_and_verified` 时报告创建及完整回读成功，保留编号和 URL。复用已有 Issue 时，`link` 只读核验目标仓库、编号、URL 及确为 Issue，成功后报告关联完成。

## 发布中断与恢复

本地状态只承接暂记和未完成发布：`Pending` 表示待发布暂记；启动创建进程前先持久化 `Publishing`，保存失败则不发送；取得编号和 URL 后先保存可靠身份，再完整回读；成功后原子转换为 `Linked`。按条目非阻塞加锁覆盖读取、发布和关联，同一暂记正在操作时明确报占用；文件更新失败保留原记录，遗留临时文件不参与读取。

外部输入文件在成功和失败路径均保留。创建中断或失败后不自动重发，先查明上次请求结果再恢复：

- **明确未启动请求**：恢复 `Pending`；恢复保存失败会明确报告未发送及本地失败，保留 `Publishing` 现场。
- **创建结果不确定**：保持 `Publishing` 并阻止默认重发。查证远端确未创建且暂记中无可靠远端身份后，才可在创建命令追加 `--confirmed-not-created` 显式重试（搜索无候选本身不足以触发重发）。
- **已取得编号和 URL、回读待核验**：按该身份查证远端并补齐必要核验，再用 `link` 恢复关联；已有可靠身份的暂记阻止再次创建。
- **远端创建并回读成功、本地关联保存失败**：工具明确返回远端成功、本地失败及编号和 URL；修复本地保存条件后用 `link` 恢复，保留阻止重发的现场。

`link` 可用于已有事项的关联或发布恢复，只读取远端并保存本地身份；补充证据、整理与关闭通过 GitHub 网页或 CLI 执行。
