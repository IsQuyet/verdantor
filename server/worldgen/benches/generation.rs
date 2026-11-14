//! 测量基础生成器的完整内容校验、Chunk 编码与可复用工作缓冲路径。

use std::sync::Arc;

use content::{PackSource, compile};
use divan::{Bencher, black_box};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

fn main() {
    divan::main();
}

fn generator() -> TerrainGenerator {
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    TerrainGenerator::new(
        Arc::new(compile(&[source]).unwrap()),
        TerrainParameters::default(),
        &TerrainBindings::default(),
    )
    .unwrap()
}

#[divan::bench(args = [-1024, -96, 0, 1024])]
fn chunk(bencher: Bencher, y: i64) {
    let generator = generator();
    let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [0, y, 0]));
    let mut scratch = Scratch::default();
    bencher.bench_local(|| generator.chunk(black_box(key), black_box(&mut scratch)));
}

#[divan::bench(args = [-1024, -96, 0, 1024])]
fn point(bencher: Bencher, y: i64) {
    let generator = generator();
    let pos = WorldPos::new(SpaceId(1), [17, y, 29]);
    bencher.bench_local(|| generator.point(black_box(pos)));
}

#[divan::bench]
fn bounds(bencher: Bencher) {
    let generator = generator();
    let region = RegionId::from(ChunkKey::containing(WorldPos::new(SpaceId(1), [0; 3])));
    bencher.bench_local(|| generator.bounds(black_box(region)));
}
