use content::ContentChunk;
use space::ChunkKey;
use voxel::ColumnKind;

use crate::{ColumnVersion, CommitPoint, GenerationId, StateError, WorldRun};

/// 一个基础区域的不可变事实与来源，不把整次世界快照切点混入列内容版本。
///
/// 最近持久变化包含使区域回到生成基线的变化。快照组的观察切点由交接批次携带，
/// 本对象不会因另一区域提交而改写未变化的列标记。
#[derive(Debug, Clone)]
pub struct ChunkSnapshot {
    key: ChunkKey,
    generation: GenerationId,
    data: ContentChunk,
    columns: [ColumnVersion; 3],
    changed: CommitPoint,
}

impl ChunkSnapshot {
    /// 构造尚未发生持久变化的生成基线。
    #[must_use]
    pub fn baseline(
        run: WorldRun,
        key: ChunkKey,
        generation: GenerationId,
        data: ContentChunk,
    ) -> Self {
        Self {
            key,
            generation,
            data,
            columns: [ColumnVersion::BASELINE; 3],
            changed: CommitPoint::baseline(run),
        }
    }

    /// 从发布或恢复元数据构造区域事实。
    ///
    /// # Errors
    ///
    /// 任一列的内容来源晚于区域最近持久变化时拒绝，不截断版本号。
    pub fn new(
        key: ChunkKey,
        generation: GenerationId,
        data: ContentChunk,
        columns: [ColumnVersion; 3],
        changed: CommitPoint,
    ) -> Result<Self, StateError> {
        if columns
            .iter()
            .any(|version| version.value() > changed.seq().value())
        {
            return Err(StateError::ColumnFromFuture);
        }
        Ok(Self {
            key,
            generation,
            data,
            columns,
            changed,
        })
    }

    /// 区域的精确空间身份。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 该区域的完整生成基线输入身份，不要求消费方拥有生成算法。
    #[must_use]
    pub const fn generation(&self) -> GenerationId {
        self.generation
    }

    /// 三列载荷及其不可变内容解释上下文。
    #[must_use]
    pub const fn data(&self) -> &ContentChunk {
        &self.data
    }

    /// 自然、方块、液体三列各自的内容来源。
    #[must_use]
    pub const fn column_versions(&self) -> [ColumnVersion; 3] {
        self.columns
    }

    /// 最近持久状态变化，用于耐久性和卸载判定，不从现存列版本求最大值。
    #[must_use]
    pub const fn changed_at(&self) -> CommitPoint {
        self.changed
    }

    /// 核对同次运行、区域、生成及内容上下文中的某列来源是否仍相同。
    ///
    /// 整体内容变化先保守失效，后续细粒度依赖可以从实际读取清单进一步区分。
    #[must_use]
    pub fn same_column(&self, other: &Self, column: ColumnKind) -> bool {
        self.key == other.key
            && self.changed.run() == other.changed.run()
            && self.generation == other.generation
            && self.data.content().id() == other.data.content().id()
            && self.columns[column.index()] == other.columns[column.index()]
    }
}
