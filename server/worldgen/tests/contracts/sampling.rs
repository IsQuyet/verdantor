use std::sync::Arc;

use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{ChunkIndex, LiquidId, NaturalId, SampleRules};
use worldgen::{Generator, Scratch, TerrainParameters};

use super::fixtures::generator;

// 点查询与整块生成在原点、洞穴和世界两端逐格一致，且使用同一内容快照。
#[test]
fn point_and_chunk_samples_match_at_origin_caves_and_world_limits() {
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

// 无起伏平面在原点和竖直世界边界保持相同的局部密度与材料采样。
#[test]
fn flat_terrain_preserves_local_samples_at_vertical_world_limits() {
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

// 明确均匀的天空、地下与水体保持预期密度和液体状态，且不分配堆缓冲。
#[test]
fn uniform_sky_rock_and_water_do_not_allocate_heap_buffers() {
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

// 海水源不占据自然内部格，同高与下方的相邻自然外部格保持同种水源。
#[test]
fn sea_sources_fill_adjacent_external_cells_at_or_below_their_height() {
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
