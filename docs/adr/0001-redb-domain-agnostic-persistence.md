# 采用 redb 作为领域无关的单文件 ACID 持久化引擎

Verdantor 的运行期空间查询由内存体素结构承担，宏观动态实体与关系查询未来由 Bevy ECS 承担，数据库不需要也不应该理解游戏领域的业务语义。因此我们选用纯 Rust 嵌入式 CoW B-Tree KV 存储 `redb` 承担全部权威数据的原子持久化，并保留独立的极轻 `world.meta` 供标题页无锁秒级选档。

## Considered Options

- **SQLite（`rusqlite` bundled）**：工业金标准，Vintage Story 与 Godot Voxel Tools 的成熟方案。放弃它的核心原因在于我们搭配 Bevy ECS 后运行期几乎不使用 SQL 关系查询，若把游戏组件映射进 SQL Schema 会引入双 Schema 同步维护成本，且会引入 C 编译链与 FFI 边界。
- **继续加固自研裸二进制 WAL / Region 文件**：虽然零外部存储依赖，但需要自行维护断电恢复、坏块隔离、碎片压缩与多类数据跨文件原子提交；审计已暴露出静默截断后缀、读错覆盖等高危隐患，不值得在游戏引擎内长期自研数据库内核。

## Consequences

- **消除原型期五类存档隐患**：`redb` 原生 CoW B-Tree 事务天然杜绝半写尾导致的静默截断，多表（权威元数据与调色板、按空间键聚簇的净差异块、未来派生粗 LOD 缓存、未来区域实体快照）可在单笔 `WriteTransaction` 中原子提交。
- **无锁快速选档与坏档可见**：标题页仅读取极轻 `world.meta`，选档阶段不打开 `world.redb`（避免触发 `redb` 的 OS 独占文件锁与全盘扫描），损坏存档在列表保持可见并标注故障。
- **工程约定**：采用单后台写者线程按批合并提交事务（配合 MVCC 无阻塞零拷贝读）；退回标题或闲置维护时按需调用 `Database::compact()` 回收 CoW 空闲页；在 `world` 层提供轻量只读检查接口弥补 `redb` 缺少通用 GUI 浏览器的缺口。
