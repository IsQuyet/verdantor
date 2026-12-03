use std::{io, sync::Arc};

use space::ChunkKey;
use thiserror::Error;
use voxel::ColumnKind;

/// 存档边界的 I/O、格式、内容或生命周期错误。
#[derive(Debug, Error)]
pub enum StorageError {
    /// 文件系统或线程启动失败。
    #[error("{0}")]
    Io(#[from] io::Error),
    /// `SQLite` 请求失败。
    #[error("{0}")]
    Sqlite(#[from] rusqlite::Error),
    /// 已有另一有效存储所有者。
    #[error("世界存档已被打开")]
    InUse,
    /// 缺少新世界的初始化信息。
    #[error("新世界缺少初始化信息")]
    MissingCreation,
    /// 已有存档的世界标识与预期不符。
    #[error("已有存档的 WorldId 与预期不符")]
    WorldMismatch,
    /// 当前实现不读取该存档版本。
    #[error("不支持存档格式版本 {found}")]
    UnsupportedVersion {
        /// 已读出的实际版本。
        found: i64,
    },
    /// 差异列的物理编码版本尚未支持。
    #[error("不支持差异列编码版本 {found}")]
    UnsupportedColumnVersion {
        /// 已读出的编码版本。
        found: u8,
    },
    /// 差异列载荷损坏或不能用当前持久编号解释。
    #[error("Chunk 列载荷：{0}")]
    InvalidColumn(String),
    /// `SQLite` 头部的应用标识与存档类型不符。
    #[error("该文件不是 Verdantor 世界存档")]
    FormatIdentity,
    /// 外部数据违反存档约束。
    #[error("存档格式错误：{0}")]
    Invalid(&'static str),
    /// 当前内容缺少已有持久编号对应的稳定状态。
    #[error("当前内容缺少 {column:?} 持久编号 {number} 对应的 {name}")]
    MissingPersistentState {
        /// 归属逻辑列。
        column: ColumnKind,
        /// 持久编号。
        number: u32,
        /// 稳定名称。
        name: String,
    },
    /// 空间尚未在世界中登记。
    #[error("空间未登记：{0:?}")]
    UnknownSpace(space::SpaceId),
    /// 生成规格无法被注入的生成实现绑定或计算。
    #[error("生成基线：{0}")]
    Baseline(String),
    /// Chunk 的来源与本次运行、已存基线或绑定内容不匹配。
    #[error("Chunk 的来源或生成基线不匹配：{0:?}")]
    SourceMismatch(ChunkKey),
    /// 解码后的体素违反内容规则。
    #[error("Chunk {key:?} 的格 {index:?}：{source}")]
    Content {
        /// 差异所属区域。
        key: ChunkKey,
        /// 不合法采样的局部位置。
        index: voxel::ChunkIndex,
        /// 具体内容规则错误。
        source: content::ContentRuleError,
    },
    /// 世界计数、历史或提交位置不合法。
    #[error("{0}")]
    State(#[from] world_state::StateError),
    /// 运行关闭后不可继续发起该操作。
    #[error("存储已关闭")]
    Closed,
    /// `SQLite` 读取切点已经可见，后台尚未确认该切点的耐久结果。
    #[error("读取切点尚未确认耐久")]
    UnconfirmedRead,
    /// 尚有可发布或取消的票，调用方需先处理这些票。
    #[error("仍有 {0} 张未移交的容量票")]
    OutstandingTickets(usize),
    /// 操作在保存故障期间暂停。
    #[error("{0}")]
    SaveFault(Arc<SaveFault>),
    /// 其他读取者仍持有 WAL 快照，当前无法截断。
    #[error("仍有读取者占用 WAL 快照")]
    CheckpointBusy,
}

impl From<storage_codec::CodecError> for StorageError {
    fn from(error: storage_codec::CodecError) -> Self {
        match error {
            storage_codec::CodecError::Compression(error) => Self::Io(error),
            storage_codec::CodecError::Version { found } => {
                Self::UnsupportedColumnVersion { found }
            }
            other => Self::InvalidColumn(other.to_string()),
        }
    }
}

/// 后台任务当前无法确认耐久，保留原始提交包以供重试。
#[derive(Debug, Error)]
#[error("保存故障（{through:?}）：{source}")]
pub struct SaveFault {
    /// 故障批次试图确认到的位置。
    pub through: world_state::CommitPoint,
    /// 造成停写的具体错误。
    pub source: StorageError,
}

/// 发布前预留失败；未接纳的变化尚未发布。
#[derive(Debug, Error)]
pub enum ReserveError {
    /// 本次请求超出当前空闲容量。
    #[error("保存队列容量不足")]
    Backpressure,
    /// 已发生保存故障，暂时停止接纳。
    #[error("{0}")]
    SaveFault(Arc<SaveFault>),
    /// 已进入关闭阶段。
    #[error("存储正在关闭")]
    Closed,
}
