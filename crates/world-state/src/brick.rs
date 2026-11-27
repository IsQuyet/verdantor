use std::sync::Arc;

use voxel::{BRICKS_PER_CHUNK, BrickPosition, ColumnKind, MemoryUsage};

use crate::{CommitSeq, StateError};

/// 三列空间 Brick 的最后逻辑变化提交号，不随内容恢复为生成基线而归零。
///
/// 均匀记录直接内联，只有部分 Brick 具有不同变化号时才分配共享数组。
/// 运行身份由所属区域快照提供，不以这些裸序号跨运行比较。
#[derive(Debug, Clone)]
pub struct BrickChanges(Storage);

impl PartialEq for BrickChanges {
    fn eq(&self, other: &Self) -> bool {
        if self.0 == other.0 {
            return true;
        }
        [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
            .into_iter()
            .all(|column| {
                BrickPosition::all()
                    .all(|position| self.at(column, position) == other.at(column, position))
            })
    }
}

impl Eq for BrickChanges {}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Storage {
    Uniform(CommitSeq),
    Detailed(Arc<[[CommitSeq; BRICKS_PER_CHUNK]; 3]>),
}

impl BrickChanges {
    /// 生成基线的全部 Brick 均尚未变化，不分配堆内存。
    pub const BASELINE: Self = Self(Storage::Uniform(CommitSeq::BASELINE));

    /// 从全部空间 Brick 相同的最后变化号构造记录。
    #[must_use]
    pub const fn uniform(sequence: CommitSeq) -> Self {
        Self(Storage::Uniform(sequence))
    }

    /// 从三列的完整空间槽位变化号恢复记录，相同值采用均匀表示。
    ///
    /// 记录属于其所属的区域快照，由快照构造负责核对变化序号的上界。
    #[must_use]
    pub fn from_sequences(values: [[CommitSeq; BRICKS_PER_CHUNK]; 3]) -> Self {
        let first = values[0][0];
        if values.iter().flatten().all(|&sequence| sequence == first) {
            Self::uniform(first)
        } else {
            Self(Storage::Detailed(Arc::new(values)))
        }
    }

    /// 取得指定列及空间槽位的最后变化号。
    #[must_use]
    pub fn at(&self, column: ColumnKind, position: BrickPosition) -> CommitSeq {
        match &self.0 {
            Storage::Uniform(sequence) => *sequence,
            Storage::Detailed(values) => values[column.index()][position.linear()],
        }
    }

    /// 记录全部逻辑净变化的 Brick，未变化槽位保持原号。
    ///
    /// 调用方必须提供最终载荷相对先前载荷的净差异，不得传入编辑触碰集合。
    /// 此方法不分配世界提交号，也不发布权威状态。
    ///
    /// # Errors
    ///
    /// 新提交必须严格晚于本记录中的全部变化号，否则拒绝且不修改原记录。
    pub fn advanced(&self, sequence: CommitSeq, differences: [u64; 3]) -> Result<Self, StateError> {
        if self.latest().value() >= sequence.value() {
            return Err(StateError::BrickChangeRegression);
        }
        if differences == [0; 3] {
            return Ok(self.clone());
        }
        if differences == [u64::MAX; 3] {
            return Ok(Self::uniform(sequence));
        }
        let mut values = match &self.0 {
            Storage::Uniform(previous) => [[*previous; BRICKS_PER_CHUNK]; 3],
            Storage::Detailed(values) => **values,
        };
        for (column, mask) in differences.into_iter().enumerate() {
            for position in BrickPosition::all() {
                if mask & (1 << position.linear()) != 0 {
                    values[column][position.linear()] = sequence;
                }
            }
        }
        Ok(Self(Storage::Detailed(Arc::new(values))))
    }

    /// 取得严格晚于给定同运行基底的三列 Brick 集合。
    #[must_use]
    pub fn since(&self, base: CommitSeq) -> [u64; 3] {
        let mut masks = [0; 3];
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            for position in BrickPosition::all() {
                if self.at(column, position).value() > base.value() {
                    masks[column.index()] |= 1 << position.linear();
                }
            }
        }
        masks
    }

    /// 本记录的内联与可达堆内存，不跨记录扣除共享，不含分配器开销。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: match &self.0 {
                Storage::Uniform(_) => 0,
                Storage::Detailed(values) => size_of_val(values.as_ref()) + 2 * size_of::<usize>(),
            },
        }
    }

    /// 本记录包含的最大变化号，不是世界观察切点。
    #[must_use]
    pub fn latest(&self) -> CommitSeq {
        match &self.0 {
            Storage::Uniform(sequence) => *sequence,
            Storage::Detailed(values) => {
                values
                    .iter()
                    .flatten()
                    .copied()
                    .fold(CommitSeq::BASELINE, |latest, sequence| {
                        if sequence.value() > latest.value() {
                            sequence
                        } else {
                            latest
                        }
                    })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use voxel::BRICKS_PER_CHUNK;

    use super::{BrickChanges, Storage};
    use crate::CommitSeq;

    // 从持久层恢复精确三列历史，并在所有槽位同号时复用均匀表示。
    #[test]
    fn restored_sequences_preserve_exact_slots_and_collapse_uniform_history() {
        let point = CommitSeq::new(9);
        let mut values = [[point; BRICKS_PER_CHUNK]; 3];
        assert!(
            matches!(BrickChanges::from_sequences(values).0, Storage::Uniform(seq) if seq == point)
        );
        let brick = voxel::BrickPosition::all().last().unwrap();
        values[voxel::ColumnKind::Block.index()][brick.linear()] = CommitSeq::new(10);
        let restored = BrickChanges::from_sequences(values);
        assert_eq!(
            restored.at(voxel::ColumnKind::Block, brick),
            CommitSeq::new(10)
        );
        assert_eq!(restored.since(point), [0, 1 << brick.linear(), 0]);
    }

    // 记录相等取决于空间槽位的逻辑值，不取决于压缩存储形态。
    #[test]
    fn equality_ignores_storage_representation() {
        let sequence = CommitSeq::new(7);
        let uniform = BrickChanges::uniform(sequence);
        let detailed = BrickChanges(Storage::Detailed(Arc::new(
            [[sequence; BRICKS_PER_CHUNK]; 3],
        )));
        assert_eq!(uniform, detailed);
        assert_eq!(detailed, uniform);
        assert_ne!(detailed, BrickChanges::BASELINE);
        let key = space::ChunkKey::new(space::SpaceId(1), [-1, 2, -3]).unwrap();
        let generation = crate::GenerationId::from_hash(blake3::hash(b"generation"));
        let run = crate::WorldRun {
            world: crate::WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: crate::RunEpoch::FIRST,
        };
        let changed = crate::CommitPoint::new(run, sequence);
        let columns = [crate::ColumnVersion::from_commit(sequence); 3];
        let content_id = crate::ChunkContentId::from_hash(blake3::hash(b"logical content"));
        assert_eq!(
            crate::fingerprint::chunk_revision_id(
                key, generation, changed, columns, &uniform, content_id
            ),
            crate::fingerprint::chunk_revision_id(
                key, generation, changed, columns, &detailed, content_id
            ),
        );
    }
}
