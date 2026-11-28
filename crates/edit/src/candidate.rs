use std::{collections::HashMap, sync::Arc};

use content::{CompiledContent, ContentChunk, ContentId};
use space::ChunkKey;
use voxel::{ChunkData, ChunkPatch, ColumnKind};

use crate::{ChunkSource, EditError, OpId, RevalidateError};

/// 候选计算的输出结果。
#[derive(Debug)]
pub enum EditPreparation {
    /// 命令合法但未产生任何逻辑净变化，无需分配提交号。
    NoChange,
    /// 产生了受读写集保护的待发布候选。
    Candidate(EditCandidate),
}

/// 保留状态性拒绝证据的求值结果，供后台结果在发布前复核。
#[derive(Debug)]
pub enum CheckedEdit {
    /// 命令通过求值，可能没有净变化。
    Candidate(EditCandidate),
    /// 冻结状态下拒绝；`reads` 只包含支持拒绝的读取，不含任何写入。
    Rejected {
        /// 求值时观察到的状态性拒绝。
        reason: EditError,
        /// 用当前区域复核该拒绝的读取证据。
        reads: EditCandidate,
    },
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
        let verified = self.verify(current_content, source)?;
        self.write_chunks()
            .map(|key| verified.merge(key).map(|data| MergedChunk { key, data }))
            .collect()
    }

    /// 只复核读写集并冻结当前写目标；不会贴回补丁或重新执行内容校验。
    ///
    /// # Errors
    ///
    /// 内容身份、驻留或任一读写 Brick 来源不一致时返回错误。
    pub fn verify<'a>(
        &'a self,
        current_content: &Arc<CompiledContent>,
        source: &impl ChunkSource,
    ) -> Result<VerifiedEdit<'a>, RevalidateError> {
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

        Ok(VerifiedEdit {
            candidate: self,
            content: Arc::clone(current_content),
            live_chunks,
        })
    }
}

/// 已复核的读写集以及本次复核用到的写目标载荷。
pub struct VerifiedEdit<'a> {
    candidate: &'a EditCandidate,
    content: Arc<CompiledContent>,
    live_chunks: HashMap<ChunkKey, ContentChunk>,
}

impl VerifiedEdit<'_> {
    /// 返回复核时冻结的目标，以及其三列是否仍共享原输入的存储。
    #[must_use]
    pub fn target(&self, key: ChunkKey) -> Option<(&ContentChunk, bool)> {
        let live = self.live_chunks.get(&key)?;
        let base = self.candidate.inputs.get(&key)?;
        let unchanged = [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
            .into_iter()
            .all(|column| base.data().shares_column(live.data(), column));
        Some((live, unchanged))
    }

    /// 将该目标的写集贴回已复核载荷并校验合并结果。
    ///
    /// # Errors
    ///
    /// 键不属于写集或合并载荷不符合内容规则时返回错误。
    pub fn merge(&self, key: ChunkKey) -> Result<ContentChunk, RevalidateError> {
        let patch = self
            .candidate
            .write_patch(key)
            .ok_or(RevalidateError::NotResident(key))?;
        let current = self
            .live_chunks
            .get(&key)
            .ok_or(RevalidateError::NotResident(key))?;
        ContentChunk::new(Arc::clone(&self.content), patch.apply(current.data()))
            .map_err(|(index, reason)| RevalidateError::InvalidMergedChunk { key, index, reason })
    }
}

fn verify_chunk_bricks(
    key: ChunkKey,
    input: &ChunkData,
    current: &ChunkData,
    masks: [u64; 3],
) -> Result<(), RevalidateError> {
    if let Some((column, brick)) = input.first_unshared_brick(current, masks) {
        return Err(RevalidateError::BrickConflict { key, column, brick });
    }
    Ok(())
}
