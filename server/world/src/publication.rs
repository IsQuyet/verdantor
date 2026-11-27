use content::ContentChunk;
use space::ChunkKey;
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint};

use crate::{ResidencyError, geometry::GeometryBatch};

/// 单次权威发布产生的不可变提交包，供复制与存储消费同一份已生效事实。
#[derive(Debug, Clone)]
pub struct PublishedCommit {
    point: CommitPoint,
    chunks: Box<[ChunkSnapshot]>,
    geometry: GeometryBatch,
}

impl PublishedCommit {
    pub(crate) fn new(
        point: CommitPoint,
        chunks: Vec<ChunkSnapshot>,
        geometry: GeometryBatch,
    ) -> Self {
        Self {
            point,
            chunks: chunks.into_boxed_slice(),
            geometry,
        }
    }

    /// 本次与体素配套安装的按需交互几何，含依赖变化导致更新的相邻归属区块。
    #[must_use]
    pub fn interaction(&self) -> &[(ChunkKey, std::sync::Arc<mesh::InteractionGeometry>)] {
        self.geometry.entries()
    }

    /// 本次发布推进到的世界提交切点。
    #[must_use]
    pub const fn point(&self) -> CommitPoint {
        self.point
    }

    /// 本次提交发生净变化的全部区域快照。
    #[must_use]
    pub fn chunks(&self) -> &[ChunkSnapshot] {
        &self.chunks
    }

    /// 拆出提交切点与不可变快照列表，便于直接移交存储队列。
    #[must_use]
    pub fn into_parts(self) -> (CommitPoint, Box<[ChunkSnapshot]>) {
        (self.point, self.chunks)
    }

    /// 本次提交包内全部快照载荷的可达字节合计，用于存储队列容量估算。
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.chunks.iter().fold(0_usize, |acc, snapshot| {
            acc.saturating_add(snapshot.data().data().memory_usage().total_bytes())
        })
    }
}

/// 对一个已驻留区域的条件替换，不携带自行分配的目标提交号。
///
/// `base` 是读取该区域时的最近变化位置，不是整个世界的观察切点。
/// 本对象只声明写目标的前置条件，不声明跨区域读取依赖。
#[derive(Debug)]
pub struct ChunkReplacement {
    /// 被替换区域的身份。
    pub key: ChunkKey,
    /// 预期仍然有效的区域状态。
    pub base: CommitPoint,
    /// 已经通过内容规则校验的最终载荷。
    pub data: ContentChunk,
}

pub(crate) struct PreparedChange {
    previous: ChunkSnapshot,
    data: ContentChunk,
    differences: [u64; 3],
}

pub(crate) fn prepare(
    previous: &ChunkSnapshot,
    update: ChunkReplacement,
) -> Result<Option<PreparedChange>, ResidencyError> {
    let key = update.key;
    if previous.key() != key || previous.changed_at() != update.base {
        return Err(ResidencyError::PublicationConflict { key });
    }
    if previous.data().content().id() != update.data.content().id() {
        return Err(ResidencyError::SourceMismatch { key });
    }
    let differences = previous.data().data().differing_bricks(update.data.data());
    if differences == [0; 3] {
        return Ok(None);
    }
    Ok(Some(PreparedChange {
        previous: previous.clone(),
        data: update.data,
        differences,
    }))
}

impl PreparedChange {
    pub(crate) fn finish(self, at: CommitPoint) -> Result<ChunkSnapshot, ResidencyError> {
        let mut columns = self.previous.column_versions();
        for (column, mask) in columns.iter_mut().zip(self.differences) {
            if mask != 0 {
                // 没有生成基线的等值证据时，不能从空气或内容外观推断来源归零。
                *column = ColumnVersion::from_commit(at.seq());
            }
        }
        Ok(ChunkSnapshot::new(
            self.previous.key(),
            self.previous.generation(),
            self.data,
            columns,
            at,
            self.previous
                .brick_changes()
                .advanced(at.seq(), self.differences)?,
        )?)
    }
}
