//! 基础生成器的点/块一致性、内容来源、区域界和确定性验证。

use std::sync::Arc;

use content::{CompiledContent, PackSource, compile};
use proptest::prelude::*;
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use voxel::{ChunkIndex, LiquidId, NaturalId, NaturalSample, SampleRules};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

fn content() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}
fn generator(parameters: TerrainParameters) -> TerrainGenerator {
    TerrainGenerator::new(content(), parameters, &TerrainBindings::default()).unwrap()
}

#[test]
fn 点查询与整块生成在原点洞穴和世界两端逐格一致() {
    let generator = generator(TerrainParameters::default());
    let mut scratch = Scratch::default();
    for coords in [
        [0; 3],
        [-1; 3],
        [0, -100, 0],
        [i64::MIN; 3],
        [i64::MAX; 3],
        [i64::MIN, 0, i64::MAX],
    ] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(2), coords));
        let chunk = generator.chunk(key, &mut scratch).unwrap();
        assert!(Arc::ptr_eq(chunk.content(), generator.content()));
        let origin = key.origin();
        for index in ChunkIndex::all() {
            let local = index.coords();
            let pos = WorldPos::new(
                origin.space,
                std::array::from_fn(|axis| origin.coords[axis] + i64::from(local[axis])),
            );
            let sample = chunk.data().get(index);
            assert_eq!(sample, generator.point(pos));
            assert!(generator.content().validate(sample).is_ok());
        }
    }
    assert!(scratch.heap_bytes() > 0);
}

#[test]
fn 无起伏平面在原点和竖直世界边界保持相同局部采样() {
    for base in [i64::MIN + 32, 0, i64::MAX - 32] {
        let generator = generator(TerrainParameters {
            relief: 0,
            caves: false,
            base_height: base,
            sea_level: base,
            ..TerrainParameters::default()
        });
        for (offset, expected) in [(-3, 0), (-2, 32), (-1, 96), (0, 160), (1, 224), (2, 255)] {
            let point = generator.point(WorldPos::new(
                SpaceId(0),
                [i64::MAX, base + offset, i64::MIN],
            ));
            assert_eq!(point.natural.density(), expected);
            assert_eq!(point.natural.material() == NaturalId(0), expected >= 128);
        }
    }
}

#[test]
fn 明确均匀的天空地下和水体不分配工作缓冲() {
    let generator = generator(TerrainParameters {
        base_height: -256,
        sea_level: 0,
        caves: false,
        relief: 0,
        ..TerrainParameters::default()
    });
    for (y, density, water) in [(1024, 255, false), (-1024, 0, false), (-128, 255, true)] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(0), [0, y, 0]));
        let mut scratch = Scratch::default();
        let chunk = generator.chunk(key, &mut scratch).unwrap();
        let sample = chunk.data().uniform_value().unwrap();
        assert_eq!(sample.natural.density(), density);
        assert_eq!(sample.liquid != LiquidId(0), water);
        assert_eq!(scratch.heap_bytes(), 0);
        assert_eq!(chunk.data().memory_usage().heap_bytes, 0);
    }
}

#[test]
fn 生成的海水源在同高和下方没有未填充的自然外部格() {
    let generator = generator(TerrainParameters {
        base_height: -16,
        ..TerrainParameters::default()
    });
    for z in -16..16 {
        for x in -16..16 {
            for y in -20..0 {
                let pos = WorldPos::new(SpaceId(0), [x, y, z]);
                let sample = generator.point(pos);
                if sample.liquid == LiquidId(0) {
                    continue;
                }
                assert!(!sample.natural.is_inside());
                for offset in [[-1, 0, 0], [1, 0, 0], [0, 0, -1], [0, 0, 1], [0, -1, 0]] {
                    let neighbor = generator.point(pos.checked_offset(offset).unwrap());
                    assert!(neighbor.natural.is_inside() || neighbor.liquid == sample.liquid);
                }
            }
        }
    }
}

#[test]
fn 输入身份区分参数种子空间内容绑定且固定调用顺序无状态() {
    let original = TerrainParameters::default();
    let first = generator(original);
    let baseline = first.input_id(SpaceId(0));
    for parameters in [
        TerrainParameters {
            seed: 1,
            ..original
        },
        TerrainParameters {
            base_height: 1,
            ..original
        },
        TerrainParameters {
            sea_level: 1,
            ..original
        },
        TerrainParameters {
            relief: 1,
            ..original
        },
        TerrainParameters {
            caves: false,
            ..original
        },
    ] {
        assert_ne!(generator(parameters).input_id(SpaceId(0)), baseline);
    }
    assert_ne!(first.input_id(SpaceId(1)), baseline);
    let mut bindings = TerrainBindings::default();
    std::mem::swap(&mut bindings.rock, &mut bindings.soil);
    assert_ne!(
        TerrainGenerator::new(content(), original, &bindings)
            .unwrap()
            .input_id(SpaceId(0)),
        baseline
    );
    let pos = WorldPos::new(SpaceId(0), [17, -7, 29]);
    let expected = first.point(pos);
    for x in -10..10 {
        let _ = first.point(WorldPos::new(SpaceId(7), [x, 10, -x]));
    }
    assert_eq!(first.point(pos), expected);
    assert_eq!(first.point(pos), generator(original).point(pos));
}

#[test]
fn 固定输入的黄金摘要覆盖自然材料密度和液体状态() {
    let generator = generator(TerrainParameters {
        seed: 20_261_114,
        ..TerrainParameters::default()
    });
    let mut hash = blake3::Hasher::new();
    hash.update(&generator.input_id(SpaceId(7)).bytes());
    for base in [
        [-17, -70, 31],
        [0; 3],
        [i64::MIN, -8, i64::MAX - 31],
        [i64::MAX - 31, -128, i64::MIN],
    ] {
        for delta in 0..32 {
            let pos = WorldPos::new(SpaceId(7), [base[0] + delta, base[1], base[2]]);
            let sample = generator.point(pos);
            hash.update(&sample.natural.material().0.to_le_bytes());
            hash.update(&[sample.natural.density()]);
            hash.update(&sample.block.0.to_le_bytes());
            hash.update(&sample.liquid.0.to_le_bytes());
        }
    }
    assert_eq!(
        hash.finalize().to_hex().as_str(),
        "121ebb306be8b457c298146f54375876060f78fdd8c89cd904a8e78fd8884de1"
    );
}

proptest! {
    #[test]
    fn 保守区间包含随机区域中的合法采样(
        coords in any::<[i64; 3]>(), level in 0_u8..64, seed in any::<u64>(),
        relief in any::<u16>(), caves in any::<bool>(), offsets in prop::collection::vec(any::<[u64; 3]>(), 1..24),
    ) {
        let generator = generator(TerrainParameters { seed, relief, caves, base_height: coords[1], ..TerrainParameters::default() });
        let region = RegionId::containing(WorldPos::new(SpaceId(1), coords), level).unwrap();
        let bounds = generator.bounds(region);
        prop_assert!(bounds.min <= bounds.max);
        let min = region.min();
        let suffix = (1_u64 << level) - 1;
        for offset in offsets {
            let coords = std::array::from_fn(|axis| {
                i64::try_from(i128::from(min.coords[axis]) + i128::from(offset[axis] & suffix)).unwrap()
            });
            let sample = generator.point(WorldPos::new(min.space, coords));
            prop_assert!(bounds.min <= sample.natural.density());
            prop_assert!(sample.natural.density() <= bounds.max);
            prop_assert_eq!(sample.natural.material() == NaturalId(0), sample.natural.density() >= NaturalSample::SURFACE);
        }
    }
}
