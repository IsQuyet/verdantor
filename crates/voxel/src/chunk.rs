use std::{mem::size_of, sync::Arc};

use crate::{
    BRICK_VOLUME, BlockId, BrickIndex, BrickPosition, BrickView, ChunkIndex, LiquidId, MemoryUsage,
    NaturalBrick, NaturalSample, PaletteBrick, SampleRules, VoxelSample,
    column::{Brick, Column},
};

/// 三列的身份，用于选择内容版本依赖与编辑结果，不混用编号类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnKind {
    /// 自然材料与密度列。
    Natural,
    /// 方块列。
    Block,
    /// 液体列。
    Liquid,
}

impl ColumnKind {
    /// 按自然、方块、液体顺序排列的数组下标。
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Natural => 0,
            Self::Block => 1,
            Self::Liquid => 2,
        }
    }
}

/// 单列的内容汇总，不包含自然场的几何空域判断。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnSummary {
    /// 至少有一个非零编号的 Brick 位置位。
    pub occupied_bricks: u64,
    /// 非零编号的格子总数。
    pub occupied_voxels: u32,
}

/// Chunk 的三列内容汇总，顺序为自然、方块、液体。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSummary(pub [ColumnSummary; 3]);

#[derive(Debug, Clone)]
pub(crate) struct Chunk {
    pub(crate) natural: Column<NaturalBrick>,
    pub(crate) block: Column<PaletteBrick<BlockId>>,
    pub(crate) liquid: Column<PaletteBrick<LiquidId>>,
}

impl Chunk {
    fn uniform(value: VoxelSample) -> Self {
        Self {
            natural: Column::uniform(value.natural),
            block: Column::uniform(value.block),
            liquid: Column::uniform(value.liquid),
        }
    }
    fn uniform_value(&self) -> Option<VoxelSample> {
        Some(VoxelSample {
            natural: self.natural.uniform_value()?,
            block: self.block.uniform_value()?,
            liquid: self.liquid.uniform_value()?,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Payload {
    Uniform(VoxelSample),
    Mixed(Arc<Chunk>),
}

/// 不可变三列 Chunk 载荷，发布版本与内容解释身份由上层记录绑定。
///
/// 克隆仅共享载荷。编辑器以旧快照为基础按列与 Brick 写时复制，
/// 不变列保留相同存储身份，旧快照的读取结果不受影响。
#[derive(Debug, Clone)]
pub struct ChunkData {
    pub(crate) payload: Payload,
}

impl ChunkData {
    /// 构造三列都均匀的 Chunk，不分配堆内存。
    #[must_use]
    pub const fn uniform(value: VoxelSample) -> Self {
        Self {
            payload: Payload::Uniform(value),
        }
    }

    /// 由完整单格函数构建 Chunk，按 Brick 编码，最后折叠均匀列。
    #[must_use]
    pub fn from_fn(mut sample: impl FnMut(ChunkIndex) -> VoxelSample) -> Self {
        #[cfg(feature = "profiling")]
        let _span =
            tracing::info_span!(target: "verdantor::profiling", "voxel.chunk.build").entered();

        let mut chunk = Chunk::uniform(VoxelSample::AIR);
        for position in BrickPosition::all() {
            let mut samples = [VoxelSample::AIR; BRICK_VOLUME];
            #[cfg(feature = "profiling-detailed")]
            let sample_span =
                tracing::info_span!(target: "verdantor::profiling", "voxel.brick.sample", brick = position.linear()).entered();
            for (value, index) in samples.iter_mut().zip(BrickIndex::all()) {
                *value = sample(ChunkIndex::from_brick(position, index));
            }
            #[cfg(feature = "profiling-detailed")]
            drop(sample_span);

            #[cfg(feature = "profiling-detailed")]
            let _encode_span =
                tracing::info_span!(target: "verdantor::profiling", "voxel.brick.encode", brick = position.linear()).entered();
            chunk.natural.replace(
                position,
                NaturalBrick::from_array(&samples.map(|s| s.natural)),
            );
            chunk.block.replace(
                position,
                PaletteBrick::from_array(&samples.map(|s| s.block)),
            );
            chunk.liquid.replace(
                position,
                PaletteBrick::from_array(&samples.map(|s| s.liquid)),
            );
        }
        #[cfg(feature = "profiling")]
        let compact_span =
            tracing::info_span!(target: "verdantor::profiling", "voxel.chunk.compact").entered();
        chunk.natural.compact(u64::MAX);
        chunk.block.compact(u64::MAX);
        chunk.liquid.compact(u64::MAX);
        #[cfg(feature = "profiling")]
        drop(compact_span);
        Self::from_chunk(chunk)
    }

    pub(crate) const MIXED_OWNER_BYTES: usize = 2 * size_of::<usize>() + size_of::<Chunk>();

    pub(crate) fn from_chunk(chunk: Chunk) -> Self {
        if let Some(value) = chunk.uniform_value() {
            Self::uniform(value)
        } else {
            Self {
                payload: Payload::Mixed(Arc::new(chunk)),
            }
        }
    }

    /// 读取单格完整结果，不将缺失驻留数据伪装成空气。
    ///
    /// 本类型本身已是一份完整载荷。是否驻留由外层查询决定。
    #[must_use]
    pub fn get(&self, index: ChunkIndex) -> VoxelSample {
        match &self.payload {
            Payload::Uniform(value) => *value,
            Payload::Mixed(chunk) => {
                let (position, local) = index.split();
                VoxelSample {
                    natural: chunk.natural.get(position, local),
                    block: chunk.block.get(position, local),
                    liquid: chunk.liquid.get(position, local),
                }
            }
        }
    }

    /// 借用自然列 Brick 或均匀采样。
    #[must_use]
    pub fn natural_brick(
        &self,
        position: BrickPosition,
    ) -> BrickView<'_, NaturalSample, NaturalBrick> {
        match &self.payload {
            Payload::Uniform(value) => BrickView::Uniform(value.natural),
            Payload::Mixed(chunk) => chunk.natural.view(position),
        }
    }

    /// 借用方块列 Brick 或均匀编号。
    #[must_use]
    pub fn block_brick(
        &self,
        position: BrickPosition,
    ) -> BrickView<'_, BlockId, PaletteBrick<BlockId>> {
        match &self.payload {
            Payload::Uniform(value) => BrickView::Uniform(value.block),
            Payload::Mixed(chunk) => chunk.block.view(position),
        }
    }

    /// 借用液体列 Brick 或均匀编号。
    #[must_use]
    pub fn liquid_brick(
        &self,
        position: BrickPosition,
    ) -> BrickView<'_, LiquidId, PaletteBrick<LiquidId>> {
        match &self.payload {
            Payload::Uniform(value) => BrickView::Uniform(value.liquid),
            Payload::Mixed(chunk) => chunk.liquid.view(position),
        }
    }

    /// 开始私有编辑候选，不修改当前快照。
    #[must_use]
    pub fn edit(&self) -> ChunkEditor {
        ChunkEditor {
            data: self.clone(),
            working: None,
            changed: [0; 3],
        }
    }

    /// 对调用方选中的 Brick 执行延迟整理，不处理安静期或世界调度。
    #[must_use]
    pub fn compacted(&self, bricks: [u64; 3]) -> Self {
        let Payload::Mixed(chunk) = &self.payload else {
            return self.clone();
        };
        let mut output = (**chunk).clone();
        if bricks[0] != 0 {
            output.natural.compact(bricks[0]);
        }
        if bricks[1] != 0 {
            output.block.compact(bricks[1]);
        }
        if bricks[2] != 0 {
            output.liquid.compact(bricks[2]);
        }
        Self::from_chunk(output)
    }

    /// 判断该列存储来源是否相同，相同则该列的值必然未变。
    ///
    /// 不同不代表内容一定不同，整理可以仅改变表示。不能将此结果当作持久版本号。
    #[must_use]
    pub fn shares_column(&self, other: &Self, column: ColumnKind) -> bool {
        match (&self.payload, &other.payload) {
            (Payload::Uniform(left), Payload::Uniform(right)) => match column {
                ColumnKind::Natural => left.natural == right.natural,
                ColumnKind::Block => left.block == right.block,
                ColumnKind::Liquid => left.liquid == right.liquid,
            },
            (Payload::Mixed(left), Payload::Mixed(right)) => match column {
                ColumnKind::Natural => left.natural.same_storage(&right.natural),
                ColumnKind::Block => left.block.same_storage(&right.block),
                ColumnKind::Liquid => left.liquid.same_storage(&right.liquid),
            },
            (Payload::Uniform(value), Payload::Mixed(chunk))
            | (Payload::Mixed(chunk), Payload::Uniform(value)) => match column {
                ColumnKind::Natural => chunk.natural.uniform_value() == Some(value.natural),
                ColumnKind::Block => chunk.block.uniform_value() == Some(value.block),
                ColumnKind::Liquid => chunk.liquid.uniform_value() == Some(value.liquid),
            },
        }
    }

    /// 比较三列最终逻辑采样，返回各列内容不同的空间 Brick 位。
    ///
    /// 顺序为自然、方块、液体，与编辑器的触碰集合不同。共享存储仅用于证明
    /// 内容相同，存储不同仍逐样本核对，因此整理和改后改回不会产生净差异。
    #[must_use]
    pub fn differing_bricks(&self, other: &Self) -> [u64; 3] {
        let mut differences = [0; 3];
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            if self.shares_column(other, column) {
                continue;
            }
            for position in BrickPosition::all() {
                let equal = match column {
                    ColumnKind::Natural => {
                        equal_bricks(self.natural_brick(position), other.natural_brick(position))
                    }
                    ColumnKind::Block => {
                        equal_bricks(self.block_brick(position), other.block_brick(position))
                    }
                    ColumnKind::Liquid => {
                        equal_bricks(self.liquid_brick(position), other.liquid_brick(position))
                    }
                };
                if !equal {
                    differences[column.index()] |= 1 << position.linear();
                }
            }
        }
        differences
    }

    /// 重新计算三列内容汇总，不以材料位推断自然几何为空。
    #[must_use]
    pub fn summary(&self) -> ChunkSummary {
        let summaries = match &self.payload {
            Payload::Uniform(value) => [
                value.natural.is_inside(),
                value.block.0 != 0,
                value.liquid.0 != 0,
            ]
            .map(|occupied| ColumnSummary {
                occupied_bricks: if occupied { u64::MAX } else { 0 },
                occupied_voxels: if occupied {
                    1 << (3 * space::CHUNK_LEVEL)
                } else {
                    0
                },
            }),
            Payload::Mixed(chunk) => [
                chunk.natural.summary(),
                chunk.block.summary(),
                chunk.liquid.summary(),
            ]
            .map(|(occupied_bricks, occupied_voxels)| ColumnSummary {
                occupied_bricks,
                occupied_voxels,
            }),
        };
        ChunkSummary(summaries)
    }

    /// 按关联内容快照检查编号与共存，不执行玩家放置语义。
    ///
    /// # Errors
    ///
    /// 任一单格不满足关联内容规则时返回其位置与诊断。
    pub fn validate_content<R: SampleRules>(
        &self,
        rules: &R,
    ) -> Result<(), (ChunkIndex, R::Error)> {
        if let Some(value) = self.uniform_value() {
            return rules
                .validate(value)
                .map_err(|error| (ChunkIndex::FIRST, error));
        }
        for position in BrickPosition::all() {
            let natural = self.natural_brick(position);
            let block = self.block_brick(position);
            let liquid = self.liquid_brick(position);
            if let (
                BrickView::Uniform(natural),
                BrickView::Uniform(block),
                BrickView::Uniform(liquid),
            ) = (&natural, &block, &liquid)
            {
                let value = VoxelSample {
                    natural: *natural,
                    block: *block,
                    liquid: *liquid,
                };
                rules.validate(value).map_err(|error| {
                    (ChunkIndex::from_brick(position, BrickIndex::FIRST), error)
                })?;
                continue;
            }
            for local in BrickIndex::all() {
                let sample = VoxelSample {
                    natural: match &natural {
                        BrickView::Uniform(value) => *value,
                        BrickView::Mixed(brick) => brick.get(local),
                    },
                    block: match &block {
                        BrickView::Uniform(value) => *value,
                        BrickView::Mixed(brick) => brick.get(local),
                    },
                    liquid: match &liquid {
                        BrickView::Uniform(value) => *value,
                        BrickView::Mixed(brick) => brick.get(local),
                    },
                };
                rules
                    .validate(sample)
                    .map_err(|error| (ChunkIndex::from_brick(position, local), error))?;
            }
        }
        Ok(())
    }

    /// 当前编码已经证明三列均匀时返回单格值。
    #[must_use]
    pub const fn uniform_value(&self) -> Option<VoxelSample> {
        match self.payload {
            Payload::Uniform(value) => Some(value),
            Payload::Mixed(_) => None,
        }
    }

    /// 统计单个快照可达的 Rust 数据内存，不累加旧快照。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let heap_bytes = match &self.payload {
            Payload::Uniform(_) => 0,
            Payload::Mixed(chunk) => {
                Self::MIXED_OWNER_BYTES
                    + chunk.natural.heap_bytes()
                    + chunk.block.heap_bytes()
                    + chunk.liquid.heap_bytes()
            }
        };
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes,
        }
    }
}

fn equal_bricks<B: Brick>(
    left: BrickView<'_, B::Value, B>,
    right: BrickView<'_, B::Value, B>,
) -> bool {
    match (left, right) {
        (BrickView::Uniform(left), BrickView::Uniform(right)) => left == right,
        (BrickView::Mixed(left), BrickView::Mixed(right)) => {
            std::ptr::eq(left, right)
                || BrickIndex::all().all(|index| left.get(index) == right.get(index))
        }
        (BrickView::Uniform(value), BrickView::Mixed(brick))
        | (BrickView::Mixed(brick), BrickView::Uniform(value)) => {
            BrickIndex::all().all(|index| brick.get(index) == value)
        }
    }
}

/// 尚未发布的 Chunk 编辑候选，可随时丢弃，不包含世界事务版本。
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
                Payload::Mixed(chunk) => (**chunk).clone(),
            })
    }

    /// 读取候选的当前值。
    #[must_use]
    pub fn get(&self, index: ChunkIndex) -> VoxelSample {
        if let Some(chunk) = &self.working {
            let (position, local) = index.split();
            VoxelSample {
                natural: chunk.natural.get(position, local),
                block: chunk.block.get(position, local),
                liquid: chunk.liquid.get(position, local),
            }
        } else {
            self.data.get(index)
        }
    }

    /// 修改自然采样，材料与密度必须一起更新。
    pub fn set_natural(&mut self, index: ChunkIndex, sample: NaturalSample) {
        if self.get(index).natural == sample {
            return;
        }
        let (position, local) = index.split();
        self.make_mixed().natural.edit(position, &[(local, sample)]);
        self.changed[0] |= 1 << position.linear();
    }

    /// 修改方块列，保持自然列与液体列原样。
    pub fn set_block(&mut self, index: ChunkIndex, value: BlockId) {
        if self.get(index).block == value {
            return;
        }
        let (position, local) = index.split();
        self.make_mixed().block.edit(position, &[(local, value)]);
        self.changed[1] |= 1 << position.linear();
    }

    /// 修改液体列，保持自然列与方块列原样。
    pub fn set_liquid(&mut self, index: ChunkIndex, value: LiquidId) {
        if self.get(index).liquid == value {
            return;
        }
        let (position, local) = index.split();
        self.make_mixed().liquid.edit(position, &[(local, value)]);
        self.changed[2] |= 1 << position.linear();
    }

    /// 同一 Brick 的自然编辑只解码和重编码一次密度。
    pub fn edit_natural_brick(
        &mut self,
        position: BrickPosition,
        edits: &[(BrickIndex, NaturalSample)],
    ) {
        if edits.iter().all(|&(local, sample)| {
            self.get(ChunkIndex::from_brick(position, local)).natural == sample
        }) {
            return;
        }
        self.make_mixed().natural.edit(position, edits);
        self.changed[0] |= 1 << position.linear();
    }

    /// 用完整可信采样替换一个自然 Brick，供批量生成与编辑使用。
    pub fn replace_natural_brick(&mut self, position: BrickPosition, brick: NaturalBrick) {
        if BrickIndex::all().all(|local| {
            self.get(ChunkIndex::from_brick(position, local)).natural == brick.get(local)
        }) {
            return;
        }
        self.make_mixed().natural.replace(position, brick);
        self.changed[0] |= 1 << position.linear();
    }

    /// 同一 Brick 的方块编辑一次完成，重复位置以最后一次写入为准。
    pub fn edit_block_brick(&mut self, position: BrickPosition, edits: &[(BrickIndex, BlockId)]) {
        if edits
            .iter()
            .all(|&(local, value)| self.get(ChunkIndex::from_brick(position, local)).block == value)
        {
            return;
        }
        self.make_mixed().block.edit(position, edits);
        self.changed[1] |= 1 << position.linear();
    }

    /// 用完整方块 Brick 替换一个空间槽位，不修改其他列。
    pub fn replace_block_brick(&mut self, position: BrickPosition, brick: PaletteBrick<BlockId>) {
        if BrickIndex::all().all(|local| {
            self.get(ChunkIndex::from_brick(position, local)).block == brick.get(local)
        }) {
            return;
        }
        self.make_mixed().block.replace(position, brick);
        self.changed[1] |= 1 << position.linear();
    }

    /// 同一 Brick 的液体编辑一次完成，重复位置以最后一次写入为准。
    pub fn edit_liquid_brick(&mut self, position: BrickPosition, edits: &[(BrickIndex, LiquidId)]) {
        if edits.iter().all(|&(local, value)| {
            self.get(ChunkIndex::from_brick(position, local)).liquid == value
        }) {
            return;
        }
        self.make_mixed().liquid.edit(position, edits);
        self.changed[2] |= 1 << position.linear();
    }

    /// 用完整液体 Brick 替换一个空间槽位，不修改其他列。
    pub fn replace_liquid_brick(&mut self, position: BrickPosition, brick: PaletteBrick<LiquidId>) {
        if BrickIndex::all().all(|local| {
            self.get(ChunkIndex::from_brick(position, local)).liquid == brick.get(local)
        }) {
            return;
        }
        self.make_mixed().liquid.replace(position, brick);
        self.changed[2] |= 1 << position.linear();
    }

    /// 此候选实际写过的三列 Brick，不代表相对起始快照的净差异。
    ///
    /// 运行层可用它安排整理与精确差异复核，不能直接当作已发布变更。
    #[must_use]
    pub const fn changed_bricks(&self) -> [u64; 3] {
        self.changed
    }

    /// 完成私有候选。内容校验与世界发布屏障由运行层负责。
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

    // 单列写时复制保留其余列和所有旧快照。
    #[test]
    fn column_copy_on_write_preserves_other_columns_and_snapshots() {
        let original = ChunkData::from_fn(|index| VoxelSample {
            block: BlockId(u16::from(index.linear() % 7 == 0)),
            liquid: LiquidId(u16::from(index.linear() % 13 == 0)),
            ..VoxelSample::AIR
        });
        let index = ChunkIndex::new(0).unwrap();
        let mut edit = original.edit();
        edit.set_natural(index, NaturalSample::new(crate::NaturalId(2), 96).unwrap());
        assert_eq!(edit.changed_bricks(), [1, 0, 0]);
        let edited = edit.finish();
        assert!(!edited.shares_column(&original, ColumnKind::Natural));
        assert!(edited.shares_column(&original, ColumnKind::Block));
        assert!(edited.shares_column(&original, ColumnKind::Liquid));
        for pos in ChunkIndex::all() {
            assert_eq!(original.get(pos).natural, NaturalSample::AIR);
            assert_eq!(original.get(pos).block, edited.get(pos).block);
            assert_eq!(original.get(pos).liquid, edited.get(pos).liquid);
        }
        let (Payload::Mixed(before), Payload::Mixed(after)) = (&original.payload, &edited.payload)
        else {
            panic!("混合载荷");
        };
        assert!(before.block.same_storage(&after.block));
        assert!(before.liquid.same_storage(&after.liquid));
    }

    // 整理能恢复均匀空气但不能删除外部详细密度。
    #[test]
    fn compaction_restores_uniform_air_without_discarding_outside_density() {
        let air = ChunkData::uniform(VoxelSample::AIR);
        assert_eq!(air.memory_usage().heap_bytes, 0);
        let mut edit = air.edit();
        let index = ChunkIndex::new(32767).unwrap();
        edit.set_natural(index, NaturalSample::new(crate::NaturalId(0), 144).unwrap());
        let detailed = edit.finish().compacted([u64::MAX; 3]);
        assert_eq!(detailed.summary().0[0].occupied_voxels, 0);
        assert_eq!(detailed.get(index).natural.density(), 144);
        assert!(detailed.uniform_value().is_none());
        let mut edit = detailed.edit();
        edit.set_natural(index, NaturalSample::AIR);
        let restored = edit.finish().compacted([u64::MAX; 3]);
        assert_eq!(restored.uniform_value(), Some(VoxelSample::AIR));
        assert_eq!(restored.memory_usage().heap_bytes, 0);
    }

    // 内容校验复用均匀值的证明但仍定位非法混合格。
    #[test]
    fn content_validation_reuses_uniform_proofs_and_locates_invalid_mixed_voxels() {
        struct Rules(std::cell::Cell<usize>);
        impl SampleRules for Rules {
            type Error = ();
            fn validate(&self, sample: VoxelSample) -> Result<(), ()> {
                self.0.set(self.0.get() + 1);
                if sample.block.0 > 1 { Err(()) } else { Ok(()) }
            }
        }
        let rules = Rules(std::cell::Cell::new(0));
        ChunkData::uniform(VoxelSample::AIR)
            .validate_content(&rules)
            .unwrap();
        assert_eq!(rules.0.get(), 1);
        rules.0.set(0);
        let data = ChunkData::from_fn(|index| VoxelSample {
            block: BlockId(u16::from(index.split().0.linear() == 0)),
            ..VoxelSample::AIR
        });
        data.validate_content(&rules).unwrap();
        assert_eq!(rules.0.get(), 64);
        let index = ChunkIndex::new(32767).unwrap();
        let mut edit = data.edit();
        edit.set_block(index, BlockId(2));
        assert_eq!(edit.finish().validate_content(&rules), Err((index, ())));
    }

    // 无变化编辑不分配并保留列身份。
    #[test]
    fn unchanged_edits_preserve_column_identity_without_allocation() {
        let data = ChunkData::uniform(VoxelSample::AIR);
        let mut edit = data.edit();
        let index = ChunkIndex::new(5).unwrap();
        edit.set_block(index, BlockId(0));
        edit.set_liquid(index, LiquidId(0));
        edit.set_natural(index, NaturalSample::AIR);
        assert_eq!(edit.changed_bricks(), [0; 3]);
        let output = edit.finish();
        assert_eq!(output.memory_usage().heap_bytes, 0);
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            assert!(output.shares_column(&data, column));
        }
    }

    // Chunk 构建 span 保留均匀/混合路径，详细采样与编码 span 挂在构建 span 下。
    #[cfg(feature = "profiling")]
    #[test]
    fn chunk_build_spans_track_uniform_and_mixed_builds() {
        use std::sync::{Arc, Mutex};

        use tracing_subscriber::{layer::Context, prelude::*, registry::LookupSpan};

        type SpanParent = (&'static str, Option<&'static str>);

        #[derive(Clone)]
        struct SpanParents(Arc<Mutex<Vec<SpanParent>>>);

        impl<S> tracing_subscriber::Layer<S> for SpanParents
        where
            S: tracing::Subscriber + for<'span> LookupSpan<'span>,
        {
            fn on_new_span(
                &self,
                _attributes: &tracing::span::Attributes<'_>,
                id: &tracing::span::Id,
                context: Context<'_, S>,
            ) {
                let span = context.span(id).expect("新建的 span 存在");
                let parent = span.parent().map(|parent| parent.name());
                self.0.lock().unwrap().push((span.name(), parent));
            }
        }

        let parents = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(SpanParents(Arc::clone(&parents)));
        tracing::subscriber::with_default(subscriber, || {
            let _ = ChunkData::from_fn(|_| VoxelSample::AIR);
            let _ = ChunkData::from_fn(|index| VoxelSample {
                block: BlockId(u16::from(index.linear() % 2 == 0)),
                ..VoxelSample::AIR
            });
        });

        let parents = parents.lock().unwrap();
        assert!(parents.contains(&("voxel.chunk.build", None)));
        #[cfg(feature = "profiling-detailed")]
        {
            assert!(parents.contains(&("voxel.brick.sample", Some("voxel.chunk.build"))));
            assert!(parents.contains(&("voxel.brick.encode", Some("voxel.chunk.build"))));
        }
    }
}
