use std::{mem::size_of, sync::Arc};

use crate::{
    BRICK_EDGE, BRICK_VOLUME, BlockId, BrickIndex, BrickView, BrickVoxel, CHUNK_EDGE_USIZE,
    CHUNK_VOLUME, ChunkIndex, LiquidId, NaturalBrick, NaturalSample, PaletteBrick, VoxelSample,
    column::Column,
};

/// 单个不可变 Chunk 快照的可达内存统计（字节）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryUsage {
    pub inline_bytes: usize,
    pub heap_bytes: usize,
}

impl MemoryUsage {
    #[must_use]
    pub const fn total_bytes(self) -> usize {
        self.inline_bytes + self.heap_bytes
    }
}

/// 三列标识：自然、方块、液体。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnKind {
    Natural,
    Block,
    Liquid,
}

/// 单列内容占用汇总。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnSummary {
    pub occupied_bricks: u64,
    pub occupied_voxels: u32,
}

/// Chunk 三列内容占用汇总（顺序：自然、方块、液体）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSummary(pub [ColumnSummary; 3]);

#[derive(Debug, Clone)]
pub(crate) struct Chunk {
    pub(crate) natural: Column<NaturalBrick>,
    pub(crate) block: Column<PaletteBrick<BlockId>>,
    pub(crate) liquid: Column<PaletteBrick<LiquidId>>,
}

impl Chunk {
    const fn uniform(value: VoxelSample) -> Self {
        Self {
            natural: Column::uniform(value.natural),
            block: Column::uniform(value.block),
            liquid: Column::uniform(value.liquid),
        }
    }

    const fn uniform_value(&self) -> Option<VoxelSample> {
        let Some(natural) = self.natural.uniform_value() else {
            return None;
        };
        let Some(block) = self.block.uniform_value() else {
            return None;
        };
        let Some(liquid) = self.liquid.uniform_value() else {
            return None;
        };
        Some(VoxelSample {
            natural,
            block,
            liquid,
        })
    }
}

#[derive(Debug)]
struct FrozenChunk {
    columns: Chunk,
    heap_bytes: usize,
}

impl FrozenChunk {
    fn new(columns: Chunk) -> Self {
        let heap_bytes = ChunkData::MIXED_OWNER_BYTES
            + columns.natural.heap_bytes()
            + columns.block.heap_bytes()
            + columns.liquid.heap_bytes();
        Self {
            columns,
            heap_bytes,
        }
    }
}

#[derive(Debug, Clone)]
enum Payload {
    Uniform(VoxelSample),
    Mixed(Arc<FrozenChunk>),
}

/// 不可变三列 32³ Chunk 载荷（内联 `Uniform` 或 `Arc` 共享 `Mixed`，固定 16 字节）。
#[derive(Debug, Clone)]
pub struct ChunkData {
    payload: Payload,
}

const _: () = assert!(size_of::<ChunkData>() <= 16);

impl ChunkData {
    const MIXED_OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<FrozenChunk>();

    #[must_use]
    pub const fn uniform(value: VoxelSample) -> Self {
        Self {
            payload: Payload::Uniform(value),
        }
    }

    #[must_use]
    pub fn from_fn(mut sample: impl FnMut(ChunkIndex) -> VoxelSample) -> Self {
        let mut chunk = Chunk::uniform(VoxelSample::AIR);
        for brick in BrickIndex::all() {
            let mut naturals = [NaturalSample::AIR; BRICK_VOLUME];
            let mut blocks = [BlockId(0); BRICK_VOLUME];
            let mut liquids = [LiquidId(0); BRICK_VOLUME];
            for voxel in BrickVoxel::all() {
                let s = sample(ChunkIndex::from_brick(brick, voxel));
                let i = voxel.linear();
                naturals[i] = s.natural;
                blocks[i] = s.block;
                liquids[i] = s.liquid;
            }
            chunk
                .natural
                .replace(brick, NaturalBrick::from_array(&naturals));
            chunk
                .block
                .replace(brick, PaletteBrick::from_array(&blocks));
            chunk
                .liquid
                .replace(brick, PaletteBrick::from_array(&liquids));
        }
        chunk.natural.compact();
        chunk.block.compact();
        chunk.liquid.compact();
        Self::from_chunk(chunk)
    }

    fn from_chunk(chunk: Chunk) -> Self {
        if let Some(value) = chunk.uniform_value() {
            Self::uniform(value)
        } else {
            Self {
                payload: Payload::Mixed(Arc::new(FrozenChunk::new(chunk))),
            }
        }
    }

    #[must_use]
    pub fn get(&self, index: ChunkIndex) -> VoxelSample {
        match &self.payload {
            Payload::Uniform(value) => *value,
            Payload::Mixed(chunk) => {
                let (brick, voxel) = index.split();
                VoxelSample {
                    natural: chunk.columns.natural.get(brick, voxel),
                    block: chunk.columns.block.get(brick, voxel),
                    liquid: chunk.columns.liquid.get(brick, voxel),
                }
            }
        }
    }

    #[must_use]
    pub fn natural_brick(&self, brick: BrickIndex) -> BrickView<'_, NaturalSample, NaturalBrick> {
        match &self.payload {
            Payload::Uniform(value) => BrickView::Uniform(value.natural),
            Payload::Mixed(chunk) => chunk.columns.natural.view(brick),
        }
    }

    #[must_use]
    pub fn block_brick(&self, brick: BrickIndex) -> BrickView<'_, BlockId, PaletteBrick<BlockId>> {
        match &self.payload {
            Payload::Uniform(value) => BrickView::Uniform(value.block),
            Payload::Mixed(chunk) => chunk.columns.block.view(brick),
        }
    }

    #[must_use]
    pub fn liquid_brick(
        &self,
        brick: BrickIndex,
    ) -> BrickView<'_, LiquidId, PaletteBrick<LiquidId>> {
        match &self.payload {
            Payload::Uniform(value) => BrickView::Uniform(value.liquid),
            Payload::Mixed(chunk) => chunk.columns.liquid.view(brick),
        }
    }

    /// 将整块自然列高速解包到 Chunk 线性序缓冲（`x + 32y + 1024z`），供 `SurfaceNets` 读取。
    pub fn decode_natural_into(&self, output: &mut [NaturalSample; CHUNK_VOLUME]) {
        if let Payload::Uniform(value) = &self.payload {
            output.fill(value.natural);
            return;
        }
        let mut brick_buf = [NaturalSample::AIR; BRICK_VOLUME];
        let edge = usize::from(BRICK_EDGE);
        for brick in BrickIndex::all() {
            let [bx, by, bz] = brick.coords().map(usize::from);
            let base_x = bx * edge;
            let base_y = by * edge;
            let base_z = bz * edge;
            match self.natural_brick(brick) {
                BrickView::Uniform(sample) => {
                    for lz in 0..edge {
                        for ly in 0..edge {
                            let dst = base_x
                                + CHUNK_EDGE_USIZE
                                    * ((base_y + ly) + CHUNK_EDGE_USIZE * (base_z + lz));
                            output[dst..dst + edge].fill(sample);
                        }
                    }
                }
                BrickView::Mixed(mixed) => {
                    mixed.decode_into(&mut brick_buf);
                    for lz in 0..edge {
                        for ly in 0..edge {
                            let src = edge * (ly + edge * lz);
                            let dst = base_x
                                + CHUNK_EDGE_USIZE
                                    * ((base_y + ly) + CHUNK_EDGE_USIZE * (base_z + lz));
                            output[dst..dst + edge].copy_from_slice(&brick_buf[src..src + edge]);
                        }
                    }
                }
            }
        }
    }

    #[must_use]
    pub fn compacted(&self) -> Self {
        let Payload::Mixed(chunk) = &self.payload else {
            return self.clone();
        };
        let mut output = chunk.columns.clone();
        output.natural.compact();
        output.block.compact();
        output.liquid.compact();
        Self::from_chunk(output)
    }

    #[must_use]
    pub const fn uniform_value(&self) -> Option<VoxelSample> {
        match self.payload {
            Payload::Uniform(value) => Some(value),
            Payload::Mixed(_) => None,
        }
    }

    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let heap_bytes = match &self.payload {
            Payload::Uniform(_) => 0,
            Payload::Mixed(chunk) => chunk.heap_bytes,
        };
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes,
        }
    }

    #[must_use]
    pub fn summary(&self) -> ChunkSummary {
        match &self.payload {
            Payload::Uniform(value) => {
                let nat = if value.natural.is_inside() {
                    ColumnSummary {
                        occupied_bricks: u64::MAX,
                        occupied_voxels: CHUNK_VOLUME as u32,
                    }
                } else {
                    ColumnSummary {
                        occupied_bricks: 0,
                        occupied_voxels: 0,
                    }
                };
                let blk = if value.block.0 != 0 {
                    ColumnSummary {
                        occupied_bricks: u64::MAX,
                        occupied_voxels: CHUNK_VOLUME as u32,
                    }
                } else {
                    ColumnSummary {
                        occupied_bricks: 0,
                        occupied_voxels: 0,
                    }
                };
                let liq = if value.liquid.0 != 0 {
                    ColumnSummary {
                        occupied_bricks: u64::MAX,
                        occupied_voxels: CHUNK_VOLUME as u32,
                    }
                } else {
                    ColumnSummary {
                        occupied_bricks: 0,
                        occupied_voxels: 0,
                    }
                };
                ChunkSummary([nat, blk, liq])
            }
            Payload::Mixed(chunk) => {
                let (nb, nv) = chunk.columns.natural.summary();
                let (bb, bv) = chunk.columns.block.summary();
                let (lb, lv) = chunk.columns.liquid.summary();
                ChunkSummary([
                    ColumnSummary {
                        occupied_bricks: nb,
                        occupied_voxels: nv,
                    },
                    ColumnSummary {
                        occupied_bricks: bb,
                        occupied_voxels: bv,
                    },
                    ColumnSummary {
                        occupied_bricks: lb,
                        occupied_voxels: lv,
                    },
                ])
            }
        }
    }

    #[must_use]
    pub fn shares_column(&self, other: &Self, column: ColumnKind) -> bool {
        match (&self.payload, &other.payload) {
            (Payload::Uniform(a), Payload::Uniform(b)) => match column {
                ColumnKind::Natural => a.natural == b.natural,
                ColumnKind::Block => a.block == b.block,
                ColumnKind::Liquid => a.liquid == b.liquid,
            },
            (Payload::Mixed(a), Payload::Mixed(b)) => match column {
                ColumnKind::Natural => a.columns.natural.same_storage(&b.columns.natural),
                ColumnKind::Block => a.columns.block.same_storage(&b.columns.block),
                ColumnKind::Liquid => a.columns.liquid.same_storage(&b.columns.liquid),
            },
            (Payload::Uniform(v), Payload::Mixed(c)) | (Payload::Mixed(c), Payload::Uniform(v)) => {
                match column {
                    ColumnKind::Natural => c.columns.natural.uniform_value() == Some(v.natural),
                    ColumnKind::Block => c.columns.block.uniform_value() == Some(v.block),
                    ColumnKind::Liquid => c.columns.liquid.uniform_value() == Some(v.liquid),
                }
            }
        }
    }

    #[must_use]
    pub fn edit(&self) -> ChunkEditor {
        ChunkEditor {
            data: self.clone(),
            working: None,
            changed: [0; 3],
        }
    }
}

/// 私有写时复制编辑缓冲，完成后冻结为新的不可变 [`ChunkData`]。
#[derive(Debug)]
pub struct ChunkEditor {
    data: ChunkData,
    working: Option<Chunk>,
    changed: [u64; 3],
}

impl ChunkEditor {
    fn make_mixed(&mut self) -> &mut Chunk {
        self.working
            .get_or_insert_with(|| match &self.data.payload {
                Payload::Uniform(value) => Chunk::uniform(*value),
                Payload::Mixed(chunk) => chunk.columns.clone(),
            })
    }

    #[must_use]
    pub fn get(&self, index: ChunkIndex) -> VoxelSample {
        if let Some(chunk) = &self.working {
            let (brick, voxel) = index.split();
            VoxelSample {
                natural: chunk.natural.get(brick, voxel),
                block: chunk.block.get(brick, voxel),
                liquid: chunk.liquid.get(brick, voxel),
            }
        } else {
            self.data.get(index)
        }
    }

    pub fn set_natural(&mut self, index: ChunkIndex, sample: NaturalSample) {
        if self.get(index).natural == sample {
            return;
        }
        let (brick, voxel) = index.split();
        self.make_mixed().natural.edit(brick, &[(voxel, sample)]);
        self.changed[0] |= 1_u64 << brick.linear();
    }

    pub fn set_block(&mut self, index: ChunkIndex, value: BlockId) {
        if self.get(index).block == value {
            return;
        }
        let (brick, voxel) = index.split();
        self.make_mixed().block.edit(brick, &[(voxel, value)]);
        self.changed[1] |= 1_u64 << brick.linear();
    }

    pub fn set_liquid(&mut self, index: ChunkIndex, value: LiquidId) {
        if self.get(index).liquid == value {
            return;
        }
        let (brick, voxel) = index.split();
        self.make_mixed().liquid.edit(brick, &[(voxel, value)]);
        self.changed[2] |= 1_u64 << brick.linear();
    }

    pub fn edit_natural_brick(&mut self, brick: BrickIndex, edits: &[(BrickVoxel, NaturalSample)]) {
        if edits.iter().all(|&(voxel, sample)| {
            self.get(ChunkIndex::from_brick(brick, voxel)).natural == sample
        }) {
            return;
        }
        self.make_mixed().natural.edit(brick, edits);
        self.changed[0] |= 1_u64 << brick.linear();
    }

    pub fn edit_block_brick(&mut self, brick: BrickIndex, edits: &[(BrickVoxel, BlockId)]) {
        if edits
            .iter()
            .all(|&(voxel, value)| self.get(ChunkIndex::from_brick(brick, voxel)).block == value)
        {
            return;
        }
        self.make_mixed().block.edit(brick, edits);
        self.changed[1] |= 1_u64 << brick.linear();
    }

    pub fn edit_liquid_brick(&mut self, brick: BrickIndex, edits: &[(BrickVoxel, LiquidId)]) {
        if edits
            .iter()
            .all(|&(voxel, value)| self.get(ChunkIndex::from_brick(brick, voxel)).liquid == value)
        {
            return;
        }
        self.make_mixed().liquid.edit(brick, edits);
        self.changed[2] |= 1_u64 << brick.linear();
    }

    #[must_use]
    pub const fn changed_bricks(&self) -> [u64; 3] {
        self.changed
    }

    #[must_use]
    pub fn finish(self) -> ChunkData {
        match self.working {
            Some(chunk) => ChunkData::from_chunk(chunk),
            None => self.data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NaturalId;

    #[test]
    fn uniform_chunk_size_and_zero_heap_bytes() {
        assert_eq!(size_of::<ChunkData>(), 16);
        let air = ChunkData::uniform(VoxelSample::AIR);
        assert_eq!(air.memory_usage().inline_bytes, 16);
        assert_eq!(air.memory_usage().heap_bytes, 0);
        assert_eq!(air.uniform_value(), Some(VoxelSample::AIR));
    }

    #[test]
    fn cow_edit_isolates_snapshots_and_shares_untouched_columns() {
        let original = ChunkData::from_fn(|index| VoxelSample {
            block: BlockId(u16::from(index.linear() % 7 == 0)),
            liquid: LiquidId(u16::from(index.linear() % 13 == 0)),
            ..VoxelSample::AIR
        });
        let target = ChunkIndex::new(0).unwrap();
        let mut edit = original.edit();
        edit.set_natural(target, NaturalSample::new(NaturalId(2), 96).unwrap());
        assert_eq!(edit.changed_bricks(), [1, 0, 0]);
        let updated = edit.finish();

        assert!(!updated.shares_column(&original, ColumnKind::Natural));
        assert!(updated.shares_column(&original, ColumnKind::Block));
        assert!(updated.shares_column(&original, ColumnKind::Liquid));
        assert_eq!(original.get(target).natural, NaturalSample::AIR);
        assert_eq!(updated.get(target).natural.material(), NaturalId(2));
    }

    #[test]
    fn decode_natural_into_and_compaction_round_trip() {
        let idx = ChunkIndex::new(32_767).unwrap();
        let mut edit = ChunkData::uniform(VoxelSample::AIR).edit();
        edit.set_natural(idx, NaturalSample::new(NaturalId(1), 64).unwrap());
        let mixed = edit.finish();

        let mut decoded = [NaturalSample::AIR; CHUNK_VOLUME];
        mixed.decode_natural_into(&mut decoded);
        for i in ChunkIndex::all() {
            assert_eq!(decoded[i.linear()], mixed.get(i).natural);
        }

        let mut revert = mixed.edit();
        revert.set_natural(idx, NaturalSample::AIR);
        let restored = revert.finish().compacted();
        assert_eq!(restored.uniform_value(), Some(VoxelSample::AIR));
        assert_eq!(restored.memory_usage().heap_bytes, 0);
    }
}
