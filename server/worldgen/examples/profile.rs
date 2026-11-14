//! 输出生成结果内存与固定空间样本的密度区间饱和比例，不代替实际驻留统计。

use std::sync::Arc;

use content::{PackSource, compile};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )?;
    let content = Arc::new(compile(&[source])?);
    let generator = TerrainGenerator::new(
        Arc::clone(&content),
        TerrainParameters::default(),
        &TerrainBindings::default(),
    )?;
    println!("generator_input={}", generator.input_id(SpaceId(1)));
    println!("fixture,chunk_bytes,scratch_bytes");
    for (name, y) in [
        ("surface", 0),
        ("caves", -96),
        ("sky", 1024),
        ("deep_rock", -1024),
    ] {
        let mut scratch = Scratch::default();
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [0, y, 0]));
        let chunk = generator
            .chunk(key, &mut scratch)
            .map_err(|(index, error)| format!("{index:?}: {error}"))?;
        println!(
            "{name},{},{}",
            chunk.data().memory_usage().total_bytes(),
            scratch.heap_bytes()
        );
    }
    let mut saturated = 0;
    let mut total = 0;
    for z in -8..8 {
        for y in -8..8 {
            for x in -8..8 {
                let region = RegionId::from(ChunkKey::new(SpaceId(1), [x, y, z])?);
                let bounds = generator.bounds(region);
                saturated += u32::from(bounds.min == bounds.max && matches!(bounds.min, 0 | 255));
                total += 1;
            }
        }
    }
    println!("density_bounds_saturated={saturated}/{total}");
    Ok(())
}
