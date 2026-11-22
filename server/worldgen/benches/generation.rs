//! 测量基础生成器的完整内容校验、Chunk 编码与可复用工作缓冲路径。

use std::sync::Arc;

use content::{PackSource, compile};
use divan::{Bencher, black_box};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "tracy")]
    {
        use std::time::{Duration, Instant};

        use tracing_subscriber::layer::SubscriberExt;

        let subscriber = tracing_subscriber::registry()
            .with(tracing_tracy::TracyLayer::new(TracyConfig::default()));
        tracing::subscriber::set_global_default(subscriber)?;

        let started = Instant::now();
        while !tracing_tracy::client::Client::is_connected() {
            if started.elapsed() >= Duration::from_secs(30) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "等待 Tracy collector 连接超过 30 秒",
                )
                .into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    divan::main();
    Ok(())
}

#[cfg(feature = "tracy")]
#[derive(Default)]
struct TracyConfig {
    formatter: tracing_subscriber::fmt::format::DefaultFields,
}

#[cfg(feature = "tracy")]
impl tracing_tracy::Config for TracyConfig {
    type Formatter = tracing_subscriber::fmt::format::DefaultFields;

    fn formatter(&self) -> &Self::Formatter {
        &self.formatter
    }

    fn stack_depth(&self, _metadata: &tracing::Metadata<'_>) -> u16 {
        0
    }

    fn format_fields_in_zone_name(&self) -> bool {
        false
    }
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
    #[cfg(feature = "tracy")]
    let _span =
        tracing::info_span!(target: "verdantor::profiling", "worldgen.bench.chunk", y).entered();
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
