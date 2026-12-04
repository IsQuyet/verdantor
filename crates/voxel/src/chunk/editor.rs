use crate::{
    BlockId, BrickIndex, BrickPosition, ChunkIndex, LiquidId, NaturalBrick, NaturalSample,
    PaletteBrick, VoxelSample,
};

use super::{Chunk, ChunkData, Payload};

impl ChunkData {
    /// 开始私有编辑候选，不修改当前快照。
    #[must_use]
    pub fn edit(&self) -> ChunkEditor {
        ChunkEditor {
            data: self.clone(),
            working: None,
            changed: [0; 3],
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
                Payload::Mixed(chunk) => chunk.edit_columns(),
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
    use crate::ColumnKind;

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
}
