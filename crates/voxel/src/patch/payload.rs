use std::mem::size_of;

use crate::{
    BRICKS_PER_CHUNK, BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, LiquidId,
    MemoryUsage, NaturalBrick, PaletteBrick, column::Brick,
};

/// 自有的三列选中 Brick 载荷，不持有源 Chunk 或列的存储。
///
/// 每列的空间掩码与按位置升序排列的完整 Brick 编码一一对应，
/// 包括被选中的默认值、空气与材料为零的详细自然密度。
/// 相等性比较选择范围和解码值，不依赖编码档位或编辑历史。
#[derive(Debug, Clone)]
pub struct ChunkPatch {
    pub(super) natural: SelectedBricks<NaturalBrick>,
    pub(super) block: SelectedBricks<PaletteBrick<BlockId>>,
    pub(super) liquid: SelectedBricks<PaletteBrick<LiquidId>>,
}

impl ChunkPatch {
    /// 按自然、方块、液体顺序的空间掩码提取载荷，只克隆选中 Brick 的编码。
    ///
    /// `[0; 3]` 生成空补丁，`[u64::MAX; 3]` 提取完整 Chunk，包括默认槽位。
    /// 调用方没有可用基底时必须提取完整载荷，不能把版本零之后的变化当作基线。
    #[must_use]
    pub fn from_chunk(source: &ChunkData, masks: [u64; 3]) -> Self {
        // 顺序完成每列的轻布局和载荷，使各列的额外工作区互斥。
        let natural = SelectedBricks::from_fn(masks[0], |position| source.natural_brick(position));
        let block = SelectedBricks::from_fn(masks[1], |position| source.block_brick(position));
        let liquid = SelectedBricks::from_fn(masks[2], |position| source.liquid_brick(position));
        Self {
            natural,
            block,
            liquid,
        }
    }

    /// 预测提取所需的内存，不构造补丁或分配选中列表。
    ///
    /// 均匀槽位按 Brick 类型的均匀编码计费，混合槽位按克隆后保留的编码计费；
    /// 每列列表按其精确元素数计费，与 [`Self::memory_usage`] 使用同一布局规则。
    /// 返回值表示最终补丁保留的内存；构造峰值再追加
    /// [`Self::from_chunk_construction_extra_bytes`] 给出的额外上界。
    #[must_use]
    pub fn from_chunk_memory_usage(source: &ChunkData, masks: [u64; 3]) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: selected_heap_bytes(masks[0], |position| source.natural_brick(position))
                + selected_heap_bytes(masks[1], |position| source.block_brick(position))
                + selected_heap_bytes(masks[2], |position| source.liquid_brick(position)),
        }
    }

    /// 提取时在最终补丁费用之外所需的额外构造字节上界，不分配也不读取源。
    ///
    /// 设最终费用为 F，本返回值为 E，调用方在构造前核准 F+E，并另计源 owner。
    /// 三列按顺序构造，E 取活动列的最大额外工作区，再计列局部值与返回值组装。
    /// 非空列先用无堆载荷的 Uniform 初始化固定 N 槽，再紧缩到 n 个最终槽位，
    /// 最后克隆重编码；N 为 [`BRICKS_PER_CHUNK`]，n 为该列选中位数。
    ///
    /// 初始化最多同时保留栈 N 槽和 Box N 槽，扣除 F 已计的最终 n 槽后，
    /// 额外槽位为 `(2*N-n)*size_of::<B>()`，也覆盖紧缩时的额外 N 槽。
    /// 最终列表和编码堆内存各计入 F 一次。E 还覆盖 Box、Vec、借用视图、
    /// 合法占位值与填充时单 Brick 局部值等内联构造状态。
    ///
    /// 零掩码列使用空 Box，没有槽位临时分配；全零掩码仍计空列表返回值、
    /// 句柄转换和三列组装的固定内联工作区。费用沿用 Rust 逻辑对象口径，
    /// 不含分配器元数据与对齐取整。各项由固定 Chunk 布局约束，可由 `usize` 表示；
    /// 调用方组合其他 owner 的费用时自行使用受检算术。
    #[must_use]
    pub fn from_chunk_construction_extra_bytes(masks: [u64; 3]) -> usize {
        size_of::<Self>()
            + selected_construction_extra_bytes::<NaturalBrick>(masks[0])
                .max(selected_construction_extra_bytes::<PaletteBrick<BlockId>>(
                    masks[1],
                ))
                .max(selected_construction_extra_bytes::<PaletteBrick<LiquidId>>(
                    masks[2],
                ))
    }

    /// 自然、方块、液体三列的空间 Brick 掩码，不是内容占用或紧凑数组下标。
    #[must_use]
    pub const fn masks(&self) -> [u64; 3] {
        [self.natural.mask, self.block.mask, self.liquid.mask]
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
pub(super) struct SelectedBricks<B: Brick> {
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
        let Some(first) = selected_positions(mask).next() else {
            return Self {
                mask,
                bricks: Box::new([]),
            };
        };
        // 占位使用已选中采样的合法值，三种生产 Brick 的 Uniform 均无堆载荷。
        let placeholder = match view(first) {
            BrickView::Uniform(value) => value,
            BrickView::Mixed(brick) => brick.get(BrickIndex::FIRST),
        };
        let fixed: Box<[B; BRICKS_PER_CHUNK]> =
            Box::new(std::array::from_fn(|_| B::uniform(placeholder)));
        let slice: Box<[B]> = fixed;
        let mut slots = slice.into_vec();
        slots.truncate(mask.count_ones() as usize);
        let mut bricks = slots.into_boxed_slice();
        #[cfg(test)]
        tests::record_prepared_list(bricks.len());
        // 重 clone 只填充已紧缩的最终 Box，后续没有目录增长或载荷搬迁。
        for (position, slot) in selected_positions(mask).zip(bricks.iter_mut()) {
            *slot = match view(position) {
                BrickView::Uniform(value) => B::uniform(value),
                BrickView::Mixed(brick) => {
                    #[cfg(test)]
                    tests::record_heavy_clone();
                    brick.clone()
                }
            };
        }
        Self { mask, bricks }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (BrickPosition, &B)> {
        selected_positions(self.mask).zip(self.bricks.iter())
    }

    pub(super) fn get(&self, position: BrickPosition) -> &B {
        debug_assert_ne!(self.mask & (1 << position.linear()), 0);
        let rank = (self.mask & ((1_u64 << position.linear()) - 1)).count_ones() as usize;
        &self.bricks[rank]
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

fn selected_construction_extra_bytes<B: Brick>(mask: u64) -> usize {
    let returned_list = size_of::<SelectedBricks<B>>();
    if mask == 0 {
        return returned_list + size_of::<Box<[B; 0]>>() + size_of::<Box<[B]>>();
    }
    let len = mask.count_ones() as usize;
    // mask 只有 N 个位置；先验槽位扣除已在最终 owner 中计费的 len 个槽位。
    let slots = (2 * BRICKS_PER_CHUNK - len) * size_of::<B>();
    let inline = returned_list
        + size_of::<Box<[B; BRICKS_PER_CHUNK]>>()
        + 2 * size_of::<Box<[B]>>()
        + size_of::<Vec<B>>()
        + size_of::<B>()
        + size_of::<BrickView<'_, B::Value, B>>()
        + size_of::<B::Value>();
    slots + inline
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::{BRICK_VOLUME, DensityEncoding, IdEncoding, NaturalId, NaturalSample, VoxelSample};

    thread_local! {
        static PREPARED_LISTS: Cell<usize> = const { Cell::new(0) };
        static PREPARED_LEN: Cell<usize> = const { Cell::new(0) };
        static HEAVY_CLONES: Cell<usize> = const { Cell::new(0) };
        static LIST_STARTS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
    }

    pub(super) fn record_prepared_list(len: usize) {
        let index = PREPARED_LISTS.get();
        if index < 3 {
            let mut starts = LIST_STARTS.get();
            starts[index] = HEAVY_CLONES.get();
            LIST_STARTS.set(starts);
        }
        PREPARED_LISTS.set(index + 1);
        PREPARED_LEN.set(len);
    }

    pub(super) fn record_heavy_clone() {
        assert!(PREPARED_LEN.get() > 0, "重 clone 之前已有紧缩后的最终列表");
        HEAVY_CLONES.set(HEAVY_CLONES.get() + 1);
    }

    fn reset_observations() {
        PREPARED_LISTS.set(0);
        PREPARED_LEN.set(0);
        HEAVY_CLONES.set(0);
        LIST_STARTS.set([0; 3]);
    }

    // 任意选中数量和空间分布只读取选中 Brick；零掩码无读取、无列表分配。
    #[test]
    fn extraction_reads_only_selected_views_and_clones_after_final_list_is_ready() {
        let values: [NaturalSample; BRICK_VOLUME] = std::array::from_fn(|linear| {
            NaturalSample::new(NaturalId(0), if linear % 2 == 0 { 144 } else { 192 }).unwrap()
        });
        let brick = NaturalBrick::from_array(&values);
        assert_eq!(brick.density_encoding(), DensityEncoding::Dense);
        for len in 0..=BRICKS_PER_CHUNK {
            let mask = low_mask(len).rotate_left(17);
            let first = selected_positions(mask).next();
            reset_observations();
            let mut reads = [0_u8; BRICKS_PER_CHUNK];
            let selected = SelectedBricks::<NaturalBrick>::from_fn(mask, |position| {
                assert_ne!(mask & (1 << position.linear()), 0);
                let was_seed = reads.iter().all(|&count| count == 0);
                if was_seed {
                    assert_eq!(PREPARED_LISTS.get(), 0);
                } else {
                    assert_eq!(PREPARED_LISTS.get(), 1);
                    assert_eq!(PREPARED_LEN.get(), len);
                }
                reads[position.linear()] += 1;
                BrickView::Mixed(&brick)
            });
            assert_eq!(selected.bricks.len(), len);
            assert_eq!(PREPARED_LISTS.get(), usize::from(len != 0));
            assert_eq!(HEAVY_CLONES.get(), len);
            for position in BrickPosition::all() {
                let expected = u8::from(mask & (1 << position.linear()) != 0)
                    + u8::from(first == Some(position));
                assert_eq!(reads[position.linear()], expected);
            }
            for clone in &selected.bricks {
                assert_eq!(clone.heap_bytes(), brick.clone_heap_bytes());
                for index in BrickIndex::all() {
                    assert_eq!(clone.get(index), values[index.linear()]);
                }
            }
        }
    }

    // Uniform 视图提供合法的非默认占位采样，每列最终 n 个值保持空间顺序且没有重 clone。
    #[test]
    fn uniform_views_seed_legal_placeholders_without_heavy_clones() {
        for len in 0..=BRICKS_PER_CHUNK {
            let mask = low_mask(len).rotate_right(13);
            reset_observations();
            let selected = SelectedBricks::<NaturalBrick>::from_fn(mask, |position| {
                assert_ne!(mask & (1 << position.linear()), 0);
                let density = 128 + u8::try_from(position.linear()).unwrap();
                BrickView::Uniform(NaturalSample::new(NaturalId(0), density).unwrap())
            });
            assert_eq!(selected.bricks.len(), len);
            assert_eq!(HEAVY_CLONES.get(), 0);
            assert_eq!(PREPARED_LISTS.get(), usize::from(len != 0));
            for (position, brick) in selected.iter() {
                let density = 128 + u8::try_from(position.linear()).unwrap();
                let expected = NaturalSample::new(NaturalId(0), density).unwrap();
                assert_eq!(brick.uniform_value(), Some(expected));
                assert_eq!(brick.heap_bytes(), 0);
            }
        }
    }

    // n=0..N 的三列空间掩码保持原最终费用，额外报价覆盖独立枚举的每个活动阶段。
    #[test]
    fn extraction_extra_covers_each_phase_for_all_lengths_and_three_column_masks() {
        let source = mixed_source();
        let first = BrickPosition::new(0).unwrap();
        let BrickView::Mixed(natural) = source.natural_brick(first) else {
            panic!("详细自然密度");
        };
        assert_eq!(natural.density_encoding(), DensityEncoding::Dense);
        let BrickView::Mixed(block) = source.block_brick(first) else {
            panic!("直接编号");
        };
        assert_eq!(block.encoding(), IdEncoding::Direct);
        let BrickView::Mixed(liquid) = source.liquid_brick(first) else {
            panic!("四位调色板");
        };
        assert_eq!(
            liquid.encoding(),
            IdEncoding::Palette {
                bits: 4,
                entries: 5
            }
        );
        let brick_sizes = [
            size_of::<NaturalBrick>(),
            size_of::<PaletteBrick<BlockId>>(),
            size_of::<PaletteBrick<LiquidId>>(),
        ];
        let encoding_bytes = [
            BRICK_VOLUME,
            BRICK_VOLUME * size_of::<BlockId>(),
            5 * size_of::<LiquidId>() + BRICK_VOLUME / 2,
        ];
        for len in 0..=BRICKS_PER_CHUNK {
            for counts in [
                [len; 3],
                [
                    len,
                    BRICKS_PER_CHUNK - len,
                    len * 17 % (BRICKS_PER_CHUNK + 1),
                ],
            ] {
                let masks = [
                    low_mask(counts[0]).rotate_left(3),
                    low_mask(counts[1]).rotate_left(17),
                    low_mask(counts[2]).rotate_right(13),
                ];
                let expected_final = size_of::<ChunkPatch>()
                    + counts
                        .into_iter()
                        .zip(brick_sizes.into_iter().zip(encoding_bytes))
                        .map(|(n, (size, heap))| n * (size + heap))
                        .sum::<usize>();
                let before = ChunkPatch::from_chunk_memory_usage(&source, masks);
                assert_eq!(before.total_bytes(), expected_final);
                reset_observations();
                let patch = ChunkPatch::from_chunk(&source, masks);
                assert_eq!(patch.memory_usage(), before);
                assert_eq!(HEAVY_CLONES.get(), counts.into_iter().sum::<usize>());
                let mut starts = Vec::new();
                let mut clones = 0;
                for n in counts {
                    if n != 0 {
                        starts.push(clones);
                    }
                    clones += n;
                }
                assert_eq!(PREPARED_LISTS.get(), starts.len());
                assert_eq!(&LIST_STARTS.get()[..starts.len()], starts);
                let inline = [
                    independent_column_inline::<NaturalBrick>(counts[0]),
                    independent_column_inline::<PaletteBrick<BlockId>>(counts[1]),
                    independent_column_inline::<PaletteBrick<LiquidId>>(counts[2]),
                ];
                let expected_extra = size_of::<ChunkPatch>()
                    + (0..3)
                        .map(|column| {
                            let slots = if counts[column] == 0 {
                                0
                            } else {
                                (2 * BRICKS_PER_CHUNK - counts[column]) * brick_sizes[column]
                            };
                            slots + inline[column]
                        })
                        .max()
                        .unwrap();
                let extra = ChunkPatch::from_chunk_construction_extra_bytes(masks);
                assert_eq!(extra, expected_extra);
                let phase_peaks =
                    independent_phase_peaks(counts, brick_sizes, encoding_bytes, inline);
                for peak in phase_peaks {
                    assert!(
                        peak <= expected_final + extra,
                        "counts={counts:?}, peak={peak}"
                    );
                }
            }
        }
    }

    // 空列表不读源、没有槽位工作区，返回值和组装句柄仍有固定内联上界。
    #[test]
    fn empty_extraction_retains_only_documented_inline_construction_workspace() {
        let expected = size_of::<ChunkPatch>()
            + [
                independent_column_inline::<NaturalBrick>(0),
                independent_column_inline::<PaletteBrick<BlockId>>(0),
                independent_column_inline::<PaletteBrick<LiquidId>>(0),
            ]
            .into_iter()
            .max()
            .unwrap();
        assert_eq!(
            ChunkPatch::from_chunk_construction_extra_bytes([0; 3]),
            expected
        );
        let source = ChunkData::uniform(VoxelSample::AIR);
        reset_observations();
        let patch = ChunkPatch::from_chunk(&source, [0; 3]);
        assert_eq!(patch.memory_usage().heap_bytes, 0);
        assert_eq!(PREPARED_LISTS.get(), 0);
        assert_eq!(HEAVY_CLONES.get(), 0);
    }

    fn mixed_source() -> ChunkData {
        ChunkData::from_fn(|index| {
            let local = index.split().1.linear();
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), if local % 2 == 0 { 144 } else { 192 })
                    .unwrap(),
                block: BlockId(u16::try_from(local).unwrap()),
                liquid: LiquidId(u16::try_from(local % 5).unwrap()),
            }
        })
    }

    fn independent_column_inline<B: Brick>(len: usize) -> usize {
        if len == 0 {
            size_of::<SelectedBricks<B>>() + size_of::<Box<[B; 0]>>() + size_of::<Box<[B]>>()
        } else {
            size_of::<SelectedBricks<B>>()
                + size_of::<Box<[B; BRICKS_PER_CHUNK]>>()
                + 2 * size_of::<Box<[B]>>()
                + size_of::<Vec<B>>()
                + size_of::<B>()
                + size_of::<BrickView<'_, B::Value, B>>()
                + size_of::<B::Value>()
        }
    }

    fn independent_phase_peaks(
        counts: [usize; 3],
        brick_sizes: [usize; 3],
        encoding_bytes: [usize; 3],
        inline: [usize; 3],
    ) -> [usize; 9] {
        let mut peaks = [0; 9];
        let mut preceding_output_heap = 0;
        for column in 0..3 {
            let n = counts[column];
            let size = brick_sizes[column];
            // 返回 Patch 的内联已在 F；源列局部值和活动列句柄在它之外。
            let common = 2 * size_of::<ChunkPatch>() + inline[column] + preceding_output_heap;
            let (initialization, tightening, filling) = if n == 0 {
                (0, 0, 0)
            } else {
                (
                    2 * BRICKS_PER_CHUNK * size,
                    (BRICKS_PER_CHUNK + n) * size,
                    n * (size + encoding_bytes[column]),
                )
            };
            peaks[3 * column] = common + initialization;
            peaks[3 * column + 1] = common + tightening;
            peaks[3 * column + 2] = common + filling;
            preceding_output_heap += n * (size + encoding_bytes[column]);
        }
        peaks
    }

    fn low_mask(len: usize) -> u64 {
        if len == 0 {
            0
        } else {
            u64::MAX >> (BRICKS_PER_CHUNK - len)
        }
    }
}
