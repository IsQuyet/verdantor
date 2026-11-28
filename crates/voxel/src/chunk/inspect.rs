use crate::{
    BrickIndex, BrickPosition, BrickView, ChunkIndex, SampleRules, VoxelSample, column::Brick,
};

use super::{ChunkData, Payload};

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

impl ChunkData {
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

    /// 返回选定槽位中首个无法证明共享不可变来源的 Brick。
    ///
    /// 均匀槽比较完整值，混合槽比较引用身份。表示不同的等值 Brick 也可能被报告；
    /// 不解码、不分配、不检查掩码之外的槽。
    #[must_use]
    pub fn first_unshared_brick(
        &self,
        other: &Self,
        masks: [u64; 3],
    ) -> Option<(ColumnKind, BrickPosition)> {
        for (column, mask) in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
            .into_iter()
            .zip(masks)
        {
            if mask == 0 || self.shares_column(other, column) {
                continue;
            }
            for position in BrickPosition::all().filter(|pos| mask & (1 << pos.linear()) != 0) {
                let same = match column {
                    ColumnKind::Natural => {
                        shared(self.natural_brick(position), other.natural_brick(position))
                    }
                    ColumnKind::Block => {
                        shared(self.block_brick(position), other.block_brick(position))
                    }
                    ColumnKind::Liquid => {
                        shared(self.liquid_brick(position), other.liquid_brick(position))
                    }
                };
                if !same {
                    return Some((column, position));
                }
            }
        }
        None
    }

    /// 比较三列最终逻辑采样，返回各列内容不同的空间 Brick 位。
    ///
    /// 顺序为自然、方块、液体，与编辑器的触碰集合不同。共享存储仅用于证明
    /// 内容相同，存储不同仍逐样本核对，因此整理和改后改回不会产生净差异。
    #[must_use]
    pub fn differing_bricks(&self, other: &Self) -> [u64; 3] {
        self.differing_bricks_in(other, [u64::MAX; 3])
    }

    /// 只比较选定 Brick 的逻辑采样；共享混合槽跳过解码。
    #[must_use]
    pub fn differing_bricks_in(&self, other: &Self, masks: [u64; 3]) -> [u64; 3] {
        let mut differences = [0; 3];
        for (column, mask) in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
            .into_iter()
            .zip(masks)
        {
            if mask == 0 || self.shares_column(other, column) {
                continue;
            }
            for position in BrickPosition::all().filter(|pos| mask & (1 << pos.linear()) != 0) {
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
}

fn shared<V: Eq, B>(left: BrickView<'_, V, B>, right: BrickView<'_, V, B>) -> bool {
    match (left, right) {
        (BrickView::Uniform(a), BrickView::Uniform(b)) => a == b,
        (BrickView::Mixed(a), BrickView::Mixed(b)) => std::ptr::eq(a, b),
        _ => false,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockId;

    // 掩码之外的变更不影响来源证明，独立重建等值混合 Brick 也不能冒充共享来源。
    #[test]
    fn brick_source_proofs_only_inspect_selected_slots() {
        let base = ChunkData::uniform(VoxelSample::AIR);
        let first = ChunkIndex::new(0).unwrap();
        let second =
            ChunkIndex::from_brick(BrickPosition::new(1).unwrap(), BrickIndex::new(0).unwrap());
        let mut patch = base.edit();
        patch.set_block(first, BlockId(1));
        let first_edit = patch.finish();
        let mut patch = first_edit.edit();
        patch.set_block(second, BlockId(2));
        let second_edit = patch.finish();
        assert_eq!(
            first_edit.first_unshared_brick(&second_edit, [0, 1, 0]),
            None
        );
        assert_eq!(
            first_edit.first_unshared_brick(&second_edit, [0, 2, 0]),
            Some((ColumnKind::Block, second.split().0))
        );
        assert_eq!(
            base.first_unshared_brick(&second_edit, [u64::MAX, 0, u64::MAX]),
            None
        );
        let rebuilt = ChunkData::from_fn(|index| first_edit.get(index));
        assert_eq!(first_edit.differing_bricks(&rebuilt), [0; 3]);
        assert_eq!(
            first_edit.first_unshared_brick(&rebuilt, [0, 1, 0]),
            Some((ColumnKind::Block, first.split().0))
        );
    }

    // 覆盖选定槽后，两侧不同列的混合槽保持共享，逻辑比较只检查选中的槽位。
    #[test]
    fn overlay_preserves_both_sources_and_masked_comparison_checks_only_selected_slots() {
        use crate::LiquidId;
        let air = ChunkData::uniform(VoxelSample::AIR);
        let first = ChunkIndex::FIRST;
        let second = ChunkIndex::from_brick(BrickPosition::new(2).unwrap(), BrickIndex::FIRST);
        let mut solids = air.edit();
        solids.set_block(first, BlockId(1));
        let solids = solids.finish();
        let mut fluids = air.edit();
        fluids.set_liquid(second, LiquidId(1));
        let fluids = fluids.finish();
        let merged = fluids.overlay_bricks(&solids, [0, 1, 0]);
        assert_eq!(merged.first_unshared_brick(&solids, [0, 1, 0]), None);
        assert_eq!(merged.first_unshared_brick(&fluids, [0, 0, u64::MAX]), None);
        assert_eq!(merged.get(first).block, BlockId(1));
        assert_eq!(merged.get(second).liquid, LiquidId(1));
        let rebuilt = ChunkData::from_fn(|index| merged.get(index));
        assert_eq!(rebuilt.differing_bricks_in(&solids, [0, 1, 0]), [0; 3]);
        assert_eq!(
            rebuilt.differing_bricks_in(&solids, [0, 0, 1 << 2]),
            [0, 0, 1 << 2]
        );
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
}
