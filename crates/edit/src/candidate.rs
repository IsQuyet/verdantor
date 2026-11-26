use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk, ContentId};
use space::ChunkKey;
use voxel::{BrickPosition, BrickView, ChunkData, ChunkPatch, ColumnKind};

use crate::{ChunkSource, OpId, RevalidateError};

/// 候选计算的输出结果。
#[derive(Debug)]
pub enum EditPreparation {
    /// 命令合法但未产生任何逻辑净变化，无需分配提交号。
    NoChange,
    /// 产生了受读写集保护的待发布候选。
    Candidate(EditCandidate),
}

/// 复核通过并将写集贴回当前区域后的可发布结果。
#[derive(Debug, Clone)]
pub struct MergedChunk {
    /// 目标区域身份。
    pub key: ChunkKey,
    /// 仅替换候选写集 Brick、保留同块其余并发修改并通过内容校验的最终载荷。
    pub data: ContentChunk,
}

/// 一条编辑命令产生的私有候选，持有强引用输入快照、精确读集掩码与显式写集补丁。
///
/// 强持有输入 `ContentChunk` 确保复核期间被读共享 Brick 不会被释放，
/// 因此可以直接以安全的指针相等或均匀值相等判断同一 Brick 是否发生并发变化。
#[derive(Debug, Clone)]
pub struct EditCandidate {
    op_id: OpId,
    content_id: ContentId,
    inputs: HashMap<ChunkKey, ContentChunk>,
    read_bricks: HashMap<ChunkKey, [u64; 3]>,
    writes: HashMap<ChunkKey, ChunkPatch>,
}

impl EditCandidate {
    pub(crate) fn new(
        op_id: OpId,
        content_id: ContentId,
        inputs: HashMap<ChunkKey, ContentChunk>,
        read_bricks: HashMap<ChunkKey, [u64; 3]>,
        writes: HashMap<ChunkKey, ChunkPatch>,
    ) -> Self {
        Self {
            op_id,
            content_id,
            inputs,
            read_bricks,
            writes,
        }
    }

    /// 对应的编辑操作号。
    #[must_use]
    pub const fn op_id(&self) -> OpId {
        self.op_id
    }

    /// 候选计算时绑定的内容身份。
    #[must_use]
    pub const fn content_id(&self) -> ContentId {
        self.content_id
    }

    /// 本次候选读取或写入过的全部区域键。
    pub fn dependency_chunks(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.inputs.keys().copied()
    }

    /// 本次候选实际修改的区域键。
    pub fn write_chunks(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.writes.keys().copied()
    }

    /// 查询某区域在候选计算时自动记录的三列读集掩码（自然、方块、液体）。
    #[must_use]
    pub fn read_masks(&self, key: ChunkKey) -> [u64; 3] {
        self.read_bricks.get(&key).copied().unwrap_or([0; 3])
    }

    /// 查询某区域的显式写集补丁；仅读取未修改的区域返回 `None`。
    #[must_use]
    pub fn write_patch(&self, key: ChunkKey) -> Option<&ChunkPatch> {
        self.writes.get(&key)
    }

    /// 针对当前世界快照复核全部读集与写集的并集，并仅把写集 Brick 贴回当前区域。
    ///
    /// 若同一区域内无关 Brick 在等待期间被其他事务修改，只要本候选读写集合内的
    /// Brick 未变，复核仍可通过且不会覆盖其他事务对无关 Brick 的修改。
    ///
    /// # Errors
    ///
    /// 内容身份改变、任一依赖区域不再驻留、任一读写 Brick 发生并发变化，
    /// 或写集合并后的区域未通过内容校验时返回 [`RevalidateError`]。
    pub fn verify_and_merge(
        &self,
        current_content: &Arc<CompiledContent>,
        source: &impl ChunkSource,
    ) -> Result<Vec<MergedChunk>, RevalidateError> {
        if current_content.id() != self.content_id {
            return Err(RevalidateError::ContentChanged {
                expected: self.content_id,
                actual: current_content.id(),
            });
        }

        let mut live_chunks = HashMap::with_capacity(self.writes.len());
        for (&key, input) in &self.inputs {
            let voxel::Lookup::Known(current) = source.chunk(key) else {
                return Err(RevalidateError::NotResident(key));
            };
            if current.content().id() != self.content_id {
                return Err(RevalidateError::ContentChanged {
                    expected: self.content_id,
                    actual: current.content().id(),
                });
            }
            let read = self.read_masks(key);
            let write = self.writes.get(&key).map_or([0; 3], ChunkPatch::masks);
            let check = [read[0] | write[0], read[1] | write[1], read[2] | write[2]];
            verify_chunk_bricks(key, input.data(), current.data(), check)?;
            if self.writes.contains_key(&key) {
                live_chunks.insert(key, current);
            }
        }

        let mut merged = Vec::with_capacity(self.writes.len());
        for (&key, patch) in &self.writes {
            let current = live_chunks
                .get(&key)
                .ok_or(RevalidateError::NotResident(key))?;
            let data = patch.apply(current.data());
            let validated = ContentChunk::new(Arc::clone(current_content), data).map_err(
                |(index, reason)| RevalidateError::InvalidMergedChunk { key, index, reason },
            )?;
            merged.push(MergedChunk {
                key,
                data: validated,
            });
        }
        Ok(merged)
    }
}

fn verify_chunk_bricks(
    key: ChunkKey,
    input: &ChunkData,
    current: &ChunkData,
    masks: [u64; 3],
) -> Result<(), RevalidateError> {
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        let mask = masks[column.index()];
        if mask == 0 || input.shares_column(current, column) {
            continue;
        }
        for position in BrickPosition::all() {
            if mask & (1_u64 << position.linear()) == 0 {
                continue;
            }
            let same = match column {
                ColumnKind::Natural => same_brick_identity(
                    input.natural_brick(position),
                    current.natural_brick(position),
                ),
                ColumnKind::Block => {
                    same_brick_identity(input.block_brick(position), current.block_brick(position))
                }
                ColumnKind::Liquid => same_brick_identity(
                    input.liquid_brick(position),
                    current.liquid_brick(position),
                ),
            };
            if !same {
                return Err(RevalidateError::BrickConflict {
                    key,
                    column,
                    brick: position,
                });
            }
        }
    }
    Ok(())
}

/// 严格按 §8.2 规则复核单个 Brick：共享槽位比较指针身份，均匀槽位比较完整值。
fn same_brick_identity<V: Eq, B>(left: BrickView<'_, V, B>, right: BrickView<'_, V, B>) -> bool {
    match (left, right) {
        (BrickView::Uniform(a), BrickView::Uniform(b)) => a == b,
        (BrickView::Mixed(a), BrickView::Mixed(b)) => std::ptr::eq(a, b),
        (BrickView::Uniform(_), BrickView::Mixed(_))
        | (BrickView::Mixed(_), BrickView::Uniform(_)) => false,
    }
}
