//! 仅通过公共接口验证三列编辑、共享和内容校验边界。

use proptest::prelude::*;
use voxel::{
    BRICK_VOLUME, BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, ChunkIndex, ColumnKind,
    LiquidId, NaturalBrick, NaturalId, NaturalSample, SampleRules, VoxelSample,
};

#[test]
fn 修改一个混合_brick_不复制同列的其余_brick() {
    let original = ChunkData::from_fn(|index| VoxelSample {
        block: BlockId(u16::from(index.linear() % 2 == 0)),
        ..VoxelSample::AIR
    });
    let touched = BrickPosition::new(0).unwrap();
    let untouched = BrickPosition::new(63).unwrap();
    let mut edit = original.edit();
    edit.set_block(ChunkIndex::new(0).unwrap(), BlockId(7));
    let edited = edit.finish();
    let (BrickView::Mixed(before), BrickView::Mixed(after)) = (
        original.block_brick(untouched),
        edited.block_brick(untouched),
    ) else {
        panic!("未改动 Brick 保持混合编码");
    };
    assert!(std::ptr::eq(before, after));
    let (BrickView::Mixed(before), BrickView::Mixed(after)) =
        (original.block_brick(touched), edited.block_brick(touched))
    else {
        panic!("被修改 Brick 仍为混合编码");
    };
    assert!(!std::ptr::eq(before, after));
    assert!(original.shares_column(&edited, ColumnKind::Natural));
    assert!(original.shares_column(&edited, ColumnKind::Liquid));
}

#[test]
fn 整列均匀与自然批量替换都保留详细密度() {
    let outside = NaturalSample::new(NaturalId(0), 144).unwrap();
    let uniform = ChunkData::from_fn(|_| VoxelSample {
        natural: outside,
        ..VoxelSample::AIR
    });
    assert_eq!(uniform.uniform_value().unwrap().natural, outside);
    assert_eq!(uniform.memory_usage().heap_bytes, 0);
    let position = BrickPosition::new(63).unwrap();
    let mut samples = [NaturalSample::AIR; BRICK_VOLUME];
    for index in BrickIndex::all() {
        if index.linear() % 2 == 0 {
            samples[index.linear()] = outside;
        }
    }
    let mut editor = uniform.edit();
    editor.replace_natural_brick(position, NaturalBrick::from_array(&samples));
    let output = editor.finish().compacted([u64::MAX, 0, 0]);
    assert_eq!(output.summary().0[0].occupied_voxels, 0);
    for index in BrickIndex::all() {
        assert_eq!(
            output.get(ChunkIndex::from_brick(position, index)).natural,
            samples[index.linear()]
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleError {
    UnknownId,
    Conflict,
}

struct TestContent;
impl SampleRules for TestContent {
    type Error = RuleError;
    fn validate(&self, sample: VoxelSample) -> Result<(), RuleError> {
        if sample.natural.material().0 > 2 || sample.block.0 > 2 || sample.liquid.0 > 2 {
            return Err(RuleError::UnknownId);
        }
        if (sample.natural.is_inside() && sample.liquid.0 != 0)
            || (sample.block == BlockId(1) && (sample.natural.is_inside() || sample.liquid.0 != 0))
        {
            return Err(RuleError::Conflict);
        }
        Ok(())
    }
}

#[test]
fn 内容规则由明确的解释上下文检查且不会修正非法组合() {
    let air = ChunkData::uniform(VoxelSample::AIR);
    assert!(air.validate_content(&TestContent).is_ok());
    let index = ChunkIndex::new(32767).unwrap();
    let mut editor = air.edit();
    editor.set_block(index, BlockId(3));
    let unknown = editor.finish();
    assert_eq!(
        unknown.validate_content(&TestContent),
        Err((index, RuleError::UnknownId))
    );
    let mut editor = air.edit();
    editor.set_natural(index, NaturalSample::saturated(NaturalId(1)));
    editor.set_liquid(index, LiquidId(1));
    let conflict = editor.finish();
    assert_eq!(
        conflict.validate_content(&TestContent),
        Err((index, RuleError::Conflict))
    );
    assert_eq!(conflict.get(index).liquid, LiquidId(1));
}

proptest! {
    #[test]
    fn 随机三列轨迹与朴素数组逐格一致并保持旧快照(
        edits in prop::collection::vec((0_u16..32768, 0_u8..3, any::<u16>(), any::<u8>()), 0..384),
    ) {
        let mut expected = vec![VoxelSample::AIR; 32768];
        let mut data = ChunkData::uniform(VoxelSample::AIR);
        let mut retained = (data.clone(), expected.clone());
        for (step, &(linear, column, id, density)) in edits.iter().enumerate() {
            let index = ChunkIndex::new(linear).unwrap();
            let previous = data.clone();
            let mut editor = data.edit();
            let kind = match column {
                0 => {
                    let material = NaturalId(if density < 128 { id.max(1) } else { 0 });
                    let sample = NaturalSample::new(material, density).unwrap();
                    editor.set_natural(index, sample);
                    expected[index.linear()].natural = sample;
                    ColumnKind::Natural
                }
                1 => {
                    editor.set_block(index, BlockId(id));
                    expected[index.linear()].block = BlockId(id);
                    ColumnKind::Block
                }
                _ => {
                    editor.set_liquid(index, LiquidId(id));
                    expected[index.linear()].liquid = LiquidId(id);
                    ColumnKind::Liquid
                }
            };
            let changed = editor.changed_bricks();
            data = editor.finish();
            for unchanged in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
                if unchanged != kind { prop_assert!(data.shares_column(&previous, unchanged)); }
            }
            prop_assert_eq!(data.get(index), expected[index.linear()]);
            if step == edits.len() / 2 { retained = (data.clone(), expected.clone()); }
            if step % 29 == 0 { data = data.compacted(changed); }
        }
        let compact = data.compacted([u64::MAX; 3]);
        for index in ChunkIndex::all() {
            prop_assert_eq!(data.get(index), expected[index.linear()]);
            prop_assert_eq!(compact.get(index), expected[index.linear()]);
            prop_assert_eq!(retained.0.get(index), retained.1[index.linear()]);
        }
        let valid = expected.iter().all(|sample| TestContent.validate(*sample).is_ok());
        prop_assert_eq!(data.validate_content(&TestContent).is_ok(), valid);
        prop_assert_eq!(compact.validate_content(&TestContent).is_ok(), valid);
        let summary = compact.summary();
        for (column, expected_count) in [
            expected.iter().filter(|sample| sample.natural.is_inside()).count(),
            expected.iter().filter(|sample| sample.block.0 != 0).count(),
            expected.iter().filter(|sample| sample.liquid.0 != 0).count(),
        ].into_iter().enumerate() {
            prop_assert_eq!(summary.0[column].occupied_voxels as usize, expected_count);
        }
    }
}
