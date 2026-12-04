use std::{mem::size_of, ops::Deref, sync::Arc};

use crate::{
    BRICK_VOLUME, BlockId, BrickIndex, BrickPosition, BrickView, ChunkIndex, LiquidId, MemoryUsage,
    NaturalBrick, NaturalSample, PaletteBrick, VoxelSample, column::Column,
};

#[derive(Debug, Clone)]
pub(crate) struct Chunk {
    pub(crate) natural: Column<NaturalBrick>,
    pub(crate) block: Column<PaletteBrick<BlockId>>,
    pub(crate) liquid: Column<PaletteBrick<LiquidId>>,
}

impl Chunk {
    pub(super) fn uniform(value: VoxelSample) -> Self {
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

/// 只读列与其冻结时的实际堆费用在同一分配中共享。
#[derive(Debug)]
pub(crate) struct FrozenChunk {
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

    pub(super) fn edit_columns(&self) -> Chunk {
        self.columns.clone()
    }
}

impl Deref for FrozenChunk {
    type Target = Chunk;

    fn deref(&self) -> &Self::Target {
        &self.columns
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Payload {
    Uniform(VoxelSample),
    Mixed(Arc<FrozenChunk>),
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

    pub(crate) const MIXED_FREEZE_TEMP_BYTES: usize = size_of::<FrozenChunk>();
    pub(crate) const MIXED_OWNER_BYTES: usize =
        2 * size_of::<usize>() + Self::MIXED_FREEZE_TEMP_BYTES;

    pub(crate) fn from_chunk(chunk: Chunk) -> Self {
        if let Some(value) = chunk.uniform_value() {
            Self::uniform(value)
        } else {
            Self {
                payload: Payload::Mixed(Arc::new(FrozenChunk::new(chunk))),
            }
        }
    }

    /// 以另一份载荷的选定 Brick 覆盖本载荷，保留两侧未重新编码的不可变槽位。
    ///
    /// 掩码按自然、方块、液体排列。调用方须另行校验跨列内容规则。
    #[must_use]
    pub fn overlay_bricks(&self, source: &Self, masks: [u64; 3]) -> Self {
        if masks == [0; 3] {
            return self.clone();
        }
        let to_columns = |data: &Self| match &data.payload {
            Payload::Uniform(value) => Chunk::uniform(*value),
            Payload::Mixed(chunk) => chunk.edit_columns(),
        };
        let mut base = to_columns(self);
        let source = to_columns(source);
        base.natural.overlay(&source.natural, masks[0]);
        base.block.overlay(&source.block, masks[1]);
        base.liquid.overlay(&source.liquid, masks[2]);
        Self::from_chunk(base)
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

    /// 对调用方选中的 Brick 执行延迟整理，不处理安静期或世界调度。
    #[must_use]
    pub fn compacted(&self, bricks: [u64; 3]) -> Self {
        let Payload::Mixed(chunk) = &self.payload else {
            return self.clone();
        };
        let mut output = chunk.edit_columns();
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

    /// 当前编码已经证明三列均匀时返回单格值。
    #[must_use]
    pub const fn uniform_value(&self) -> Option<VoxelSample> {
        match self.payload {
            Payload::Uniform(value) => Some(value),
            Payload::Mixed(_) => None,
        }
    }

    /// 读取单个不可变快照的可达 Rust 数据内存，不重新遍历 Brick 或累加旧快照。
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
}

#[cfg(test)]
mod tests {
    use super::*;

    // 改变编码后用新 owner 的实际布局计费，旧快照与其共享句柄保留原费用。
    #[test]
    fn frozen_usage_tracks_each_published_layout() {
        let index = ChunkIndex::new(0).unwrap();
        let mut initial = ChunkData::uniform(VoxelSample::AIR).edit();
        initial.set_natural(index, NaturalSample::new(crate::NaturalId(1), 64).unwrap());
        let old = initial.finish();
        let old_bytes = old.memory_usage();
        let shared = old.clone();
        let mut editor = old.edit();
        editor.set_block(index, BlockId(1));
        editor.set_liquid(index, LiquidId(1));
        let new = editor.finish();

        let Payload::Mixed(chunk) = &new.payload else {
            panic!("非均匀候选必须冻结为共享载荷");
        };
        assert_eq!(old.memory_usage(), old_bytes);
        assert_eq!(shared.memory_usage(), old_bytes);
        assert!(new.memory_usage().heap_bytes > old_bytes.heap_bytes);
        assert_eq!(
            new.memory_usage().heap_bytes,
            2 * size_of::<usize>()
                + size_of_val(chunk.as_ref())
                + chunk.natural.heap_bytes()
                + chunk.block.heap_bytes()
                + chunk.liquid.heap_bytes()
        );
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
