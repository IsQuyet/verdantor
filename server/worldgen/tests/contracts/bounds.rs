use proptest::prelude::*;
use space::{RegionId, SpaceId, WorldPos};
use voxel::{NaturalId, NaturalSample};
use worldgen::{Generator, TerrainParameters};

use super::fixtures::generator;

proptest! {
    // 保守密度区间包含随机区域的合法采样，材料身份与密度内外侧一致。
    #[test]
    fn conservative_bounds_contain_valid_region_samples(
        coords in any::<[i64; 3]>(),
        level in 0_u8..64,
        seed in any::<u64>(),
        relief in any::<u16>(),
        caves in any::<bool>(),
        offsets in prop::collection::vec(any::<[u64; 3]>(), 1..24),
    ) {
        check_conservative_bounds(coords, level, seed, relief, caves, offsets)?;
    }
}

fn check_conservative_bounds(
    coords: [i64; 3],
    level: u8,
    seed: u64,
    relief: u16,
    caves: bool,
    offsets: Vec<[u64; 3]>,
) -> Result<(), TestCaseError> {
    let generator = generator(TerrainParameters {
        seed,
        relief,
        caves,
        base_height: coords[1],
        ..TerrainParameters::default()
    });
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
        prop_assert_eq!(
            sample.natural.material() == NaturalId(0),
            sample.natural.density() >= NaturalSample::SURFACE
        );
    }
    Ok(())
}
