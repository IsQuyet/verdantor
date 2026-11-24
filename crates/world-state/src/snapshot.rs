use content::ContentChunk;
use space::ChunkKey;
use voxel::{ChunkData, ColumnKind};

use crate::{
    BrickChanges, ChunkContentId, ChunkRevisionId, ColumnVersion, CommitPoint, GenerationId,
    StateError, WorldRun,
    fingerprint::{chunk_content_id, chunk_revision_id},
};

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
    bricks: BrickChanges,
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
            bricks: BrickChanges::BASELINE,
            changed: CommitPoint::baseline(run),
        }
    }

    /// 从发布或恢复元数据构造区域事实。
    ///
    /// # Errors
    ///
    /// 任一列的内容来源或 Brick 的最后变化晚于区域最近持久变化时拒绝，
    /// 不截断版本号。调用方负责保证载荷及历史变化记录来自同一次不可变发布。
    pub fn new(
        key: ChunkKey,
        generation: GenerationId,
        data: ContentChunk,
        columns: [ColumnVersion; 3],
        changed: CommitPoint,
        bricks: BrickChanges,
    ) -> Result<Self, StateError> {
        if columns
            .iter()
            .any(|version| version.value() > changed.seq().value())
        {
            return Err(StateError::ColumnFromFuture);
        }
        if bricks.latest().value() > changed.seq().value() {
            return Err(StateError::BrickFromFuture);
        }
        Ok(Self {
            key,
            generation,
            data,
            columns,
            bricks,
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

    pub(crate) fn into_data(self) -> ContentChunk {
        self.data
    }

    /// 计算绑定内容解释上下文的规范三列内容身份。
    ///
    /// BLAKE3 输入依次为域 `Verdantor.ChunkContentId\0`、算法版本 `u32 LE`、
    /// 完整编译内容身份的 32 字节，以及空间层级 `CHUNK_LEVEL`、`BRICK_LEVEL`
    /// 各一个 `u8`。随后按自然、方块、液体顺序写入列标记 `0`、`1`、`2` 各一个
    /// `u8` 及该列完整采样。每列按空间 Brick 的 X 最快、其次 Y、最后 Z 顺序，
    /// 每个 Brick 内也按 X、Y、Z 顺序遍历。自然采样为材料 `u16 LE` 后接密度
    /// `u8`，包括材料 0 的详细外部密度。方块与液体采样各为编号 `u16 LE`。
    ///
    /// 裸编号只在已绑定的编译内容身份下解释。区域键、世界、运行、生成输入与
    /// 全部历史元数据均不参与摘要，由上层缓存键另行核对空间与世界身份。
    /// 这是哈希输入规范，不是磁盘或传输格式。
    ///
    /// 每次调用均完整扫描三列并解码采样，不保存重复缓存身份，也不分配堆内存。
    #[must_use]
    pub fn content_id(&self) -> ChunkContentId {
        chunk_content_id(&self.data)
    }

    /// 计算绑定区域来源、逻辑内容及完整历史的规范版本身份。
    ///
    /// BLAKE3 输入依次为域 `Verdantor.ChunkRevisionId\0`、算法版本 `u32 LE`、
    /// 空间编号 `u32 LE`、X/Y/Z 区域坐标各 `i64 LE`、世界 UUID 的原始 16 字节、
    /// 启动世代 `u64 LE`、生成身份的 32 字节、最近变化序号 `u64 LE`，随后为
    /// 自然、方块、液体的列来源各 `u64 LE`，以及相同列顺序中每个空间 Brick
    /// 的最后变化序号各 `u64 LE`。Brick 按 X 最快、其次 Y、最后 Z 顺序。
    /// 最后写入 [`Self::content_id`] 的完整 32 字节。
    ///
    /// 观察切点属于快照组，不参与本区域身份。所有历史按逻辑值编码，不依赖
    /// 均匀或详细存储表示。这是版本化哈希规范，不是磁盘或传输格式。
    /// 每次调用扫描逻辑内容，不在快照中缓存重复身份。
    #[must_use]
    pub fn revision_id(&self) -> ChunkRevisionId {
        self.revision_with_content_id(self.content_id())
    }

    pub(crate) fn revision_with_content_id(&self, content_id: ChunkContentId) -> ChunkRevisionId {
        chunk_revision_id(
            self.key,
            self.generation,
            self.changed,
            self.columns,
            &self.bricks,
            content_id,
        )
    }

    /// 本快照完整内联对象与可达载荷、历史堆内存，不跨快照扣除共享。
    ///
    /// 内联 `ContentChunk` 与 `ChunkData` 已包含在快照布局中，仅额外计入其可达堆；
    /// Brick 历史堆计费包含其 Arc owner。费用不含共享内容表与分配器开销。
    #[must_use]
    pub fn memory_usage(&self) -> voxel::MemoryUsage {
        let payload = self.payload_memory_usage();
        voxel::MemoryUsage {
            inline_bytes: std::mem::size_of::<Self>(),
            heap_bytes: payload.heap_bytes,
        }
    }

    fn payload_memory_usage(&self) -> voxel::MemoryUsage {
        voxel::MemoryUsage {
            inline_bytes: std::mem::size_of::<ChunkData>(),
            heap_bytes: self.data.data().memory_usage().heap_bytes
                + self.bricks.memory_usage().heap_bytes,
        }
    }

    /// 区域载荷及 Brick 历史的保守计费字节，不跨快照扣除共享。
    ///
    /// 包含 `ChunkData` 句柄与可达编码、历史堆数组及其 Arc 计数器。
    /// 不含快照其他内联元数据、共享内容表和分配器开销。
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.payload_memory_usage().total_bytes()
    }

    /// 自然、方块、液体三列各自的内容来源。
    #[must_use]
    pub const fn column_versions(&self) -> [ColumnVersion; 3] {
        self.columns
    }

    /// 各列空间 Brick 的最后逻辑变化，不由列来源版本推导。
    #[must_use]
    pub const fn brick_changes(&self) -> &BrickChanges {
        &self.bricks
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use content::{ContentChunk, compile};
    use voxel::{ChunkData, VoxelSample};

    use super::ChunkSnapshot;
    use crate::{CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun};

    // Snapshot 费用只计一次内联布局，保留 payload_bytes 的既有载荷口径。
    #[test]
    fn snapshot_memory_usage_counts_nested_inline_once_and_preserves_payload_bytes() {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let base = ChunkSnapshot::baseline(
            run,
            space::ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap(),
            GenerationId::from_hash(blake3::hash(b"generator")),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        );
        let sequence = CommitSeq::new(5);
        let data = ChunkData::from_fn(|index| {
            if index.split().0.linear() == 0 {
                VoxelSample {
                    natural: voxel::NaturalSample::new(
                        voxel::NaturalId(0),
                        if index.split().1.linear() % 2 == 0 {
                            144
                        } else {
                            255
                        },
                    )
                    .unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        let snapshot = ChunkSnapshot::new(
            base.key(),
            base.generation(),
            ContentChunk::new(Arc::clone(base.data().content()), data).unwrap(),
            [
                crate::ColumnVersion::from_commit(sequence),
                crate::ColumnVersion::BASELINE,
                crate::ColumnVersion::BASELINE,
            ],
            CommitPoint::new(base.changed_at().run(), sequence),
            crate::BrickChanges::BASELINE
                .advanced(sequence, [1, 0, 0])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            snapshot.memory_usage().inline_bytes,
            std::mem::size_of::<ChunkSnapshot>(),
        );
        assert_eq!(
            snapshot.memory_usage().heap_bytes,
            snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes,
        );
        assert_eq!(
            snapshot.payload_bytes(),
            snapshot.data().data().memory_usage().total_bytes()
                + snapshot.brick_changes().memory_usage().heap_bytes,
        );
    }
}
