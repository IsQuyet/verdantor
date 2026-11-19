//! 随机三列编辑与朴素数组的等价性。

use proptest::prelude::*;
use voxel::{
    BlockId, ChunkData, ChunkIndex, ColumnKind, LiquidId, NaturalId, NaturalSample, SampleRules,
    VoxelSample,
};

use super::support::TestContent;

fn check_column_edit_trajectory(
    edits: &[(u16, u8, u16, u8)],
) -> proptest::test_runner::TestCaseResult {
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
            if unchanged != kind {
                prop_assert!(data.shares_column(&previous, unchanged));
            }
        }
        prop_assert_eq!(data.get(index), expected[index.linear()]);
        if step == edits.len() / 2 {
            retained = (data.clone(), expected.clone());
        }
        if step % 29 == 0 {
            data = data.compacted(changed);
        }
    }
    let compact = data.compacted([u64::MAX; 3]);
    for index in ChunkIndex::all() {
        prop_assert_eq!(data.get(index), expected[index.linear()]);
        prop_assert_eq!(compact.get(index), expected[index.linear()]);
        prop_assert_eq!(retained.0.get(index), retained.1[index.linear()]);
    }
    let valid = expected
        .iter()
        .all(|sample| TestContent.validate(*sample).is_ok());
    prop_assert_eq!(data.validate_content(&TestContent).is_ok(), valid);
    prop_assert_eq!(compact.validate_content(&TestContent).is_ok(), valid);
    let summary = compact.summary();
    for (column, expected_count) in [
        expected
            .iter()
            .filter(|sample| sample.natural.is_inside())
            .count(),
        expected.iter().filter(|sample| sample.block.0 != 0).count(),
        expected
            .iter()
            .filter(|sample| sample.liquid.0 != 0)
            .count(),
    ]
    .into_iter()
    .enumerate()
    {
        prop_assert_eq!(
            usize::try_from(summary.0[column].occupied_voxels).unwrap(),
            expected_count
        );
    }
    let mut differences = [0_u64; 3];
    for index in ChunkIndex::all() {
        let previous = retained.1[index.linear()];
        let current = expected[index.linear()];
        let bit = 1 << index.split().0.linear();
        for (column, differs) in [
            previous.natural != current.natural,
            previous.block != current.block,
            previous.liquid != current.liquid,
        ]
        .into_iter()
        .enumerate()
        {
            if differs {
                differences[column] |= bit;
            }
        }
    }
    prop_assert_eq!(data.differing_bricks(&retained.0), differences);
    prop_assert_eq!(retained.0.differing_bricks(&compact), differences);
    prop_assert_eq!(data.differing_bricks(&compact), [0; 3]);
    Ok(())
}

proptest! {
    // 随机三列轨迹与朴素数组逐格一致并保持旧快照。
    #[test]
    fn random_column_edits_match_a_plain_array_and_preserve_old_snapshots(
        edits in prop::collection::vec((0_u16..32768, 0_u8..3, any::<u16>(), any::<u8>()), 0..384),
    ) {
        check_column_edit_trajectory(&edits)?;
    }
}
