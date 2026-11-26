use content::ContentChunk;
use space::ChunkKey;
use world_state::{ChunkSnapshot, ColumnVersion, CommitPoint};

use crate::ResidencyError;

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
