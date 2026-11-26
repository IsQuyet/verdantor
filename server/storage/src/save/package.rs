use world_state::{ChunkSnapshot, CommitPoint};

use crate::StorageError;

/// 一次已生效权限发布的完整不可变提交包。交接时按模拟线程的发布顺序调用。
#[derive(Debug)]
pub struct CommitPackage {
    pub(super) point: CommitPoint,
    pub(super) chunks: Box<[ChunkSnapshot]>,
}

impl CommitPackage {
    /// 接收一次发布的切点和该次提交发生净变化的所有 Chunk。
    #[must_use]
    pub const fn new(point: CommitPoint, chunks: Box<[ChunkSnapshot]>) -> Self {
        Self { point, chunks }
    }

    /// 计算 Chunk 体素载荷，附加快照和队列开销由 `try_reserve` 按数量另计。
    #[must_use]
    pub fn voxel_bytes(chunks: &[ChunkSnapshot]) -> usize {
        chunks
            .iter()
            .map(|chunk| chunk.data().data().memory_usage().total_bytes())
            .fold(0, usize::saturating_add)
    }
}

/// 指定事务边界，供持久化验证和诊断注入失败。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveProbePoint {
    /// `SQLite` 事务已写入各表，但尚未发起提交。
    BeforeCommit,
    /// `SQLite` 已发起并返回提交，模拟调用方未获知该次刷新结果；此时水位尚未对外确认。
    BeforeConfirmation,
}

/// 在后台线程观察固定边界，返回错误可确定性注入保存故障。
/// 使用普通打开接口时没有探针。探针不得重入存储生命周期接口。
pub trait SaveProbe: Send + Sync + 'static {
    /// 观察指定边界和该批的目标水位。
    ///
    /// # Errors
    ///
    /// 返回错误后，存储保留该批全部原始包并停止接纳新发布。
    fn at(&self, event: SaveProbePoint, through: CommitPoint) -> Result<(), StorageError>;
}
