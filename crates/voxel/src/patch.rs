use std::mem::size_of;

use crate::{
    BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, LiquidId, MemoryUsage, NaturalBrick,
    PaletteBrick, column::Brick,
};

/// 自有的三列选中 Brick 载荷，不持有源 Chunk 或列的存储。
///
/// 每列的空间掩码与按位置升序排列的完整 Brick 编码一一对应，
/// 包括被选中的默认值、空气与材料为零的详细自然密度。
/// 相等性比较选择范围和解码值，不依赖编码档位或编辑历史。
#[derive(Debug, Clone)]
pub struct ChunkPatch {
    natural: SelectedBricks<NaturalBrick>,
    block: SelectedBricks<PaletteBrick<BlockId>>,
    liquid: SelectedBricks<PaletteBrick<LiquidId>>,
}

impl ChunkPatch {
    /// 按自然、方块、液体顺序的空间掩码提取载荷，只克隆选中 Brick 的编码。
    ///
    /// `[0; 3]` 生成空补丁，`[u64::MAX; 3]` 提取完整 Chunk，包括默认槽位。
    /// 调用方没有可用基底时必须提取完整载荷，不能把版本零之后的变化当作基线。
    #[must_use]
    pub fn from_chunk(source: &ChunkData, masks: [u64; 3]) -> Self {
        Self {
            natural: SelectedBricks::from_fn(masks[0], |position| source.natural_brick(position)),
            block: SelectedBricks::from_fn(masks[1], |position| source.block_brick(position)),
            liquid: SelectedBricks::from_fn(masks[2], |position| source.liquid_brick(position)),
        }
    }

    /// 预测提取所需的内存，不构造补丁或分配选中列表。
    ///
    /// 均匀槽位按 Brick 类型的均匀编码计费，混合槽位按克隆后保留的编码计费；
    /// 每列列表按其精确元素数计费，与 [`Self::memory_usage`] 使用同一布局规则。
    /// 返回值表示最终补丁保留的内存，不含构造期间的临时峰值；峰值预算由调用层另行安排。
    #[must_use]
    pub fn from_chunk_memory_usage(source: &ChunkData, masks: [u64; 3]) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: selected_heap_bytes(masks[0], |position| source.natural_brick(position))
                + selected_heap_bytes(masks[1], |position| source.block_brick(position))
                + selected_heap_bytes(masks[2], |position| source.liquid_brick(position)),
        }
    }

    /// 自然、方块、液体三列的空间 Brick 掩码，不是内容占用或紧凑数组下标。
    #[must_use]
    pub const fn masks(&self) -> [u64; 3] {
        [self.natural.mask, self.block.mask, self.liquid.mask]
    }

    /// 仅替换选中列的 Brick，返回新快照，基底与补丁均不变。
    ///
    /// 未改变的列与 Brick 保留基底存储共享。空补丁直接保留整个基底载荷。
    /// 完整补丁的逻辑结果不依赖基底，其余补丁要求调用方提供正确基底。
    #[must_use]
    pub fn apply(&self, base: &ChunkData) -> ChunkData {
        let mut editor = base.edit();
        for (position, brick) in self.natural.iter() {
            editor.replace_natural_brick(position, brick.clone());
        }
        for (position, brick) in self.block.iter() {
            editor.replace_block_brick(position, brick.clone());
        }
        for (position, brick) in self.liquid.iter() {
            editor.replace_liquid_brick(position, brick.clone());
        }
        editor.finish()
    }

    /// 统计本补丁的实际内联对象、三列载荷列表及其编码堆内存。
    ///
    /// 列表元素已包含 Brick 的内联对象，不重复计算。补丁不共享源 Chunk，
    /// 也不因其他补丁或快照包含相同内容而抵扣本项的可达内存。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.natural.heap_bytes()
                + self.block.heap_bytes()
                + self.liquid.heap_bytes(),
        }
    }
}

impl PartialEq for ChunkPatch {
    fn eq(&self, other: &Self) -> bool {
        self.natural == other.natural && self.block == other.block && self.liquid == other.liquid
    }
}

impl Eq for ChunkPatch {}

/// 构造时按空间位置提取，私有字段保证每个置位恰有一个按序载荷。
#[derive(Debug, Clone)]
struct SelectedBricks<B: Brick> {
    mask: u64,
    bricks: Box<[B]>,
}

impl<B: Brick> SelectedBricks<B> {
    fn from_fn<'a>(
        mask: u64,
        mut view: impl FnMut(BrickPosition) -> BrickView<'a, B::Value, B>,
    ) -> Self
    where
        B: 'a,
    {
        let bricks = selected_positions(mask)
            .map(|position| match view(position) {
                BrickView::Uniform(value) => B::uniform(value),
                BrickView::Mixed(brick) => brick.clone(),
            })
            .collect();
        Self { mask, bricks }
    }

    fn iter(&self) -> impl Iterator<Item = (BrickPosition, &B)> {
        selected_positions(self.mask).zip(self.bricks.iter())
    }

    fn heap_bytes(&self) -> usize {
        selected_bricks_heap_bytes::<B>(
            self.bricks.len(),
            self.bricks.iter().map(Brick::heap_bytes),
        )
    }
}

impl<B: Brick> PartialEq for SelectedBricks<B> {
    fn eq(&self, other: &Self) -> bool {
        self.mask == other.mask
            && self
                .bricks
                .iter()
                .zip(other.bricks.iter())
                .all(
                    |(left, right)| match (left.uniform_value(), right.uniform_value()) {
                        (Some(left), Some(right)) => left == right,
                        _ => BrickIndex::all().all(|index| left.get(index) == right.get(index)),
                    },
                )
    }
}

fn selected_heap_bytes<'a, B: Brick + 'a>(
    mask: u64,
    mut view: impl FnMut(BrickPosition) -> BrickView<'a, B::Value, B>,
) -> usize {
    selected_bricks_heap_bytes::<B>(
        mask.count_ones() as usize,
        selected_positions(mask).map(|position| match view(position) {
            BrickView::Uniform(value) => B::uniform_heap_bytes(value),
            BrickView::Mixed(brick) => brick.clone_heap_bytes(),
        }),
    )
}

fn selected_bricks_heap_bytes<B: Brick>(
    len: usize,
    brick_heap_bytes: impl Iterator<Item = usize>,
) -> usize {
    len * size_of::<B>() + brick_heap_bytes.sum::<usize>()
}

fn selected_positions(mask: u64) -> impl Iterator<Item = BrickPosition> {
    BrickPosition::all().filter(move |position| mask & (1 << position.linear()) != 0)
}
