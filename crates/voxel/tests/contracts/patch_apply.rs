//! 受检补丁应用的公共阶段合同与独立逐格 oracle。

use proptest::prelude::*;
use voxel::{
    BRICK_VOLUME, BlockId, BrickPosition, BrickView, ChunkData, ChunkIndex, ChunkPatch,
    DensityEncoding, IdEncoding, LiquidId, NaturalBrick, NaturalId, NaturalSample, PaletteBrick,
    VoxelSample,
};

fn scalar_selection(
    base: VoxelSample,
    source: VoxelSample,
    masks: [u64; 3],
    bit: u64,
) -> VoxelSample {
    VoxelSample {
        natural: if masks[0] & bit == 0 {
            base.natural
        } else {
            source.natural
        },
        block: if masks[1] & bit == 0 {
            base.block
        } else {
            source.block
        },
        liquid: if masks[2] & bit == 0 {
            base.liquid
        } else {
            source.liquid
        },
    }
}

fn encoding_values(kinds: u16, encoding: DensityEncoding) -> [VoxelSample; BRICK_VOLUME] {
    std::array::from_fn(|linear| {
        let material = NaturalId(u16::try_from(linear).unwrap() % kinds + 1);
        let density = match encoding {
            DensityEncoding::Constant => 96,
            DensityEncoding::Bitmap if linear < 31 => 96,
            DensityEncoding::Default | DensityEncoding::Bitmap => 0,
            DensityEncoding::Dense => {
                if linear % 2 == 0 {
                    32
                } else {
                    96
                }
            }
        };
        VoxelSample {
            natural: NaturalSample::new(material, density).unwrap(),
            block: BlockId(material.0),
            liquid: LiquidId(material.0),
        }
    })
}

// 均匀、各调色板位宽、Direct 与四种密度编码的报价和逐格结果均独立核对。
#[test]
fn checked_apply_matches_scalar_arrays_for_every_id_and_density_encoding() {
    let base_value = VoxelSample {
        natural: NaturalSample::new(NaturalId(0), 144).unwrap(),
        block: BlockId(901),
        liquid: LiquidId(902),
    };
    let base = ChunkData::uniform(base_value);
    let position = BrickPosition::new(63).unwrap();
    let masks = [1 << 63; 3];
    for (kinds, expected_id) in [
        (1_u16, IdEncoding::Uniform),
        (
            2,
            IdEncoding::Palette {
                bits: 1,
                entries: 2,
            },
        ),
        (
            3,
            IdEncoding::Palette {
                bits: 2,
                entries: 3,
            },
        ),
        (
            5,
            IdEncoding::Palette {
                bits: 4,
                entries: 5,
            },
        ),
        (
            17,
            IdEncoding::Palette {
                bits: 8,
                entries: 17,
            },
        ),
        (
            255,
            IdEncoding::Palette {
                bits: 8,
                entries: 255,
            },
        ),
        (256, IdEncoding::Direct),
        (512, IdEncoding::Direct),
    ] {
        for expected_density in [
            DensityEncoding::Default,
            DensityEncoding::Constant,
            DensityEncoding::Bitmap,
            DensityEncoding::Dense,
        ] {
            let values = encoding_values(kinds, expected_density);
            let natural = NaturalBrick::from_array(&values.map(|value| value.natural));
            let block = PaletteBrick::from_array(&values.map(|value| value.block));
            let liquid = PaletteBrick::from_array(&values.map(|value| value.liquid));
            assert_eq!(natural.id_encoding(), expected_id);
            assert_eq!(natural.density_encoding(), expected_density);
            assert_eq!(block.encoding(), expected_id);
            assert_eq!(liquid.encoding(), expected_id);
            let mut editor = base.edit();
            editor.replace_natural_brick(position, natural);
            editor.replace_block_brick(position, block);
            editor.replace_liquid_brick(position, liquid);
            let source = editor.finish();
            let patch = ChunkPatch::from_chunk(&source, masks);
            let saved_patch = patch.clone();
            let plan = patch.plan_apply(&base).unwrap();
            let layout = plan.layout_peak_bytes();
            let prepared = plan.prepare(layout).unwrap();
            let quoted = prepared.memory_usage();
            let peak = prepared.peak_bytes();
            let result = prepared.finish(peak).unwrap();
            assert_eq!(quoted, result.memory_usage());
            assert_eq!(patch, saved_patch);
            for index in ChunkIndex::all() {
                let (at, local) = index.split();
                let expected = if at == position {
                    values[local.linear()]
                } else {
                    base_value
                };
                assert_eq!(
                    result.get(index),
                    expected,
                    "kinds={kinds}, density={expected_density:?}, index={index:?}"
                );
                assert_eq!(source.get(index), expected);
                assert_eq!(base.get(index), base_value);
            }
        }
    }
}

// 增删交错按最终空间 present 排列，空掩码、全掩码和默认值清除共用批量路径。
#[test]
fn interleaved_insertions_and_removals_match_a_scalar_oracle_for_all_masks() {
    let base_values: Vec<_> = ChunkIndex::all()
        .map(|index| {
            let (position, local) = index.split();
            if position.linear() % 2 == 0 {
                VoxelSample {
                    natural: NaturalSample::new(
                        NaturalId(0),
                        if local.linear() % 3 == 0 { 144 } else { 255 },
                    )
                    .unwrap(),
                    block: BlockId(7),
                    liquid: LiquidId(u16::try_from(local.linear() % 5).unwrap()),
                }
            } else {
                VoxelSample::AIR
            }
        })
        .collect();
    let source_values: Vec<_> = ChunkIndex::all()
        .map(|index| {
            if index.split().0.linear() % 2 == 0 {
                VoxelSample::AIR
            } else {
                VoxelSample {
                    natural: NaturalSample::saturated(NaturalId(3)),
                    block: BlockId(9),
                    liquid: LiquidId(11),
                }
            }
        })
        .collect();
    let base = ChunkData::from_fn(|index| base_values[index.linear()]);
    let source = ChunkData::from_fn(|index| source_values[index.linear()]);
    for masks in [
        [0; 3],
        [1, 1 << 31, 1 << 63],
        [0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555, u64::MAX],
        [u64::MAX; 3],
    ] {
        let patch = ChunkPatch::from_chunk(&source, masks);
        let plan = patch.plan_apply(&base).unwrap();
        let layout = plan.layout_peak_bytes();
        let prepared = plan.prepare(layout).unwrap();
        let quoted = prepared.memory_usage();
        let peak = prepared.peak_bytes();
        let result = prepared.finish(peak).unwrap();
        assert_eq!(quoted, result.memory_usage());
        for index in ChunkIndex::all() {
            let before = base_values[index.linear()];
            let replacement = source_values[index.linear()];
            let bit = 1 << index.split().0.linear();
            assert_eq!(
                result.get(index),
                scalar_selection(before, replacement, masks, bit)
            );
            assert_eq!(base.get(index), before);
            assert_eq!(source.get(index), replacement);
        }
    }
}

fn check_random_selection(
    base_seed: u16,
    source_seed: u16,
    masks: [u64; 3],
) -> proptest::test_runner::TestCaseResult {
    let make_values = |seed: u16| {
        ChunkIndex::all()
            .map(|index| {
                let (position, local) = index.split();
                let salt = usize::from(seed) + position.linear() * 17 + local.linear();
                if salt % 7 < 3 {
                    return VoxelSample::AIR;
                }
                let density = u8::try_from(salt % 256).unwrap();
                VoxelSample {
                    natural: NaturalSample::new(
                        NaturalId(if density < 128 {
                            u16::try_from(salt % 257 + 1).unwrap()
                        } else {
                            0
                        }),
                        density,
                    )
                    .unwrap(),
                    block: BlockId(u16::try_from(salt % 257).unwrap()),
                    liquid: LiquidId(u16::try_from(salt % 19).unwrap()),
                }
            })
            .collect::<Vec<_>>()
    };
    let base_values = make_values(base_seed);
    let source_values = make_values(source_seed);
    let base = ChunkData::from_fn(|index| base_values[index.linear()]);
    let source = ChunkData::from_fn(|index| source_values[index.linear()]);
    let patch = ChunkPatch::from_chunk(&source, masks);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    let quoted = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let result = prepared.finish(peak).unwrap();
    prop_assert_eq!(quoted, result.memory_usage());
    for index in ChunkIndex::all() {
        let before = base_values[index.linear()];
        let replacement = source_values[index.linear()];
        let bit = 1 << index.split().0.linear();
        prop_assert_eq!(
            result.get(index),
            scalar_selection(before, replacement, masks, bit)
        );
        prop_assert_eq!(base.get(index), before);
        prop_assert_eq!(source.get(index), replacement);
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // 随机选择与逐格数组 oracle 一致，旧输入和最终费用保持真实。
    #[test]
    fn random_checked_patches_match_independent_scalar_selection(
        base_seed in any::<u16>(),
        source_seed in any::<u16>(),
        masks in any::<[u64; 3]>(),
    ) {
        check_random_selection(base_seed, source_seed, masks)?;
    }
}

// 原 default 只由基底提供，非默认但同值的全目录沿用现有 Mixed 表示。
#[test]
fn full_uniform_patch_retains_mixed_representation_until_restoring_the_old_default() {
    let base = ChunkData::uniform(VoxelSample::AIR);
    let value = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(5)),
        block: BlockId(6),
        liquid: LiquidId(7),
    };
    let source = ChunkData::uniform(value);
    let patch = ChunkPatch::from_chunk(&source, [u64::MAX; 3]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    let quoted = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let mixed = prepared.finish(peak).unwrap();
    assert!(mixed.uniform_value().is_none());
    assert_eq!(mixed.memory_usage(), quoted);
    for position in BrickPosition::all() {
        assert!(matches!(
            mixed.block_brick(position),
            BrickView::Uniform(BlockId(6))
        ));
    }
    let air_patch = ChunkPatch::from_chunk(&base, [u64::MAX; 3]);
    let plan = air_patch.plan_apply(&mixed).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    let peak = prepared.peak_bytes();
    let restored = prepared.finish(peak).unwrap();
    assert_eq!(restored.uniform_value(), Some(VoxelSample::AIR));
    assert_eq!(restored.memory_usage().heap_bytes, 0);
}
