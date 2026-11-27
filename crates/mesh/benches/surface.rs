//! 固定解析载荷的提取耗时与可达内存，不代表真实驻留世界或生成器耗时。

use std::{num::NonZeroU16, sync::Arc};

use content::{ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use divan::{Bencher, black_box};
use mesh::{
    ChunkNeighborhood, MarchingScratch, NaturalMesh, RawNeighborhood, RawScratch, SurfaceScratch,
    marching_cubes, raw_natural_cubes, surface_nets,
};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

#[derive(Debug, Clone, Copy)]
enum Fixture {
    Air,
    Rock,
    Plane,
    Cavity,
}

mod support;

#[cfg(not(feature = "tracy"))]
fn main() {
    run();
}

#[cfg(feature = "tracy")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::install_tracy()?;
    run();
    Ok(())
}

fn run() {
    for fixture in [Fixture::Air, Fixture::Rock, Fixture::Plane, Fixture::Cavity] {
        let input = neighborhood(fixture);
        let mut scratch = SurfaceScratch::default();
        let mesh = surface_nets(&input, &mut scratch).unwrap();
        report(fixture, &input, scratch.memory_usage().total_bytes(), &mesh);
        let mut scratch = MarchingScratch::default();
        let mesh = marching_cubes(&input, &mut scratch).unwrap();
        report(fixture, &input, scratch.memory_usage().total_bytes(), &mesh);
        let input = raw_neighborhood(fixture);
        let mut scratch = RawScratch::default();
        let mesh = raw_natural_cubes(&input, &mut scratch).unwrap();
        println!(
            "fixture={fixture:?} mode=RawCubes input_payload={} scratch={} mesh={} vertices={} triangles={} sources={}",
            input.payload_bytes().unwrap(),
            scratch.memory_usage().total_bytes(),
            mesh.memory_usage().total_bytes(),
            mesh.geometry().vertices().len(),
            mesh.geometry().indices().len() / 3,
            mesh.sources().len()
        );
    }
    divan::main();
}

fn report(fixture: Fixture, input: &ChunkNeighborhood, scratch_bytes: usize, mesh: &NaturalMesh) {
    println!(
        "fixture={fixture:?} method={:?} input_payload={} scratch={scratch_bytes} mesh={} vertices={} triangles={} sources={}",
        mesh.method(),
        input.payload_bytes().unwrap(),
        mesh.memory_usage().total_bytes(),
        mesh.geometry().vertices().len(),
        mesh.geometry().indices().len() / 3,
        mesh.sources().len()
    );
}

fn neighborhood(fixture: Fixture) -> ChunkNeighborhood {
    let (root, lookup) = sources(fixture);
    ChunkNeighborhood::gather(root, lookup).unwrap()
}
fn raw_neighborhood(fixture: Fixture) -> RawNeighborhood {
    let (root, lookup) = sources(fixture);
    RawNeighborhood::gather(root, lookup).unwrap()
}
fn sources(fixture: Fixture) -> (ChunkKey, impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>) {
    let source = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"bench","dependencies":[]}}"#),
        r#"[{"operation":"define","id":"bench:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let content = Arc::new(compile(&[source]).unwrap());
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let label: &[u8] = match fixture {
        Fixture::Air => b"mesh-bench-air-v1",
        Fixture::Rock => b"mesh-bench-rock-v1",
        Fixture::Plane => b"mesh-bench-plane-v1",
        Fixture::Cavity => b"mesh-bench-cavity-v1",
    };
    let generation = GenerationId::from_hash(blake3::hash(label));
    (root, move |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run,
            key,
            generation,
            ContentChunk::new(Arc::clone(&content), data(fixture, key)).unwrap(),
        ))
    })
}
fn rock() -> ChunkData {
    ChunkData::uniform(VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    })
}
fn data(fixture: Fixture, key: ChunkKey) -> ChunkData {
    match fixture {
        Fixture::Air => ChunkData::uniform(VoxelSample::AIR),
        Fixture::Rock => rock(),
        Fixture::Plane if key.coords()[1] < 0 => rock(),
        Fixture::Plane if key.coords()[1] > 0 => ChunkData::uniform(VoxelSample::AIR),
        Fixture::Cavity if key.coords() != [0; 3] => rock(),
        Fixture::Plane | Fixture::Cavity => ChunkData::from_fn(|index| {
            let raw = match fixture {
                Fixture::Plane => 128 + 32 * (2 * i64::from(index.coords()[1]) + 1 - 32),
                Fixture::Cavity => {
                    let squared = index
                        .coords()
                        .map(|coord| {
                            let delta = 2 * i64::from(coord) + 1 - 32;
                            delta * delta
                        })
                        .into_iter()
                        .sum::<i64>();
                    128 + 4 * 8 * 8 - squared
                }
                Fixture::Air | Fixture::Rock => unreachable!("均匀输入已在外层处理"),
            };
            VoxelSample {
                natural: NaturalSample::from_density(
                    u8::try_from(raw.clamp(0, 255)).unwrap(),
                    NonZeroU16::MIN,
                ),
                ..VoxelSample::AIR
            }
        }),
    }
}
fn measure(bencher: Bencher, fixture: Fixture) {
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "bench.mesh.measure", fixture = ?fixture, method = "surface_nets").entered();
    let input = neighborhood(fixture);
    let mut scratch = SurfaceScratch::default();
    bencher.bench_local(|| surface_nets(black_box(&input), black_box(&mut scratch)).unwrap());
}

fn measure_mc(bencher: Bencher, fixture: Fixture) {
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "bench.mesh.measure", fixture = ?fixture, method = "marching_cubes").entered();
    let input = neighborhood(fixture);
    let mut scratch = MarchingScratch::default();
    bencher.bench_local(|| marching_cubes(black_box(&input), black_box(&mut scratch)).unwrap());
}

fn measure_raw(bencher: Bencher, fixture: Fixture) {
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "bench.mesh.measure", fixture = ?fixture, method = "raw_cubes").entered();
    let input = raw_neighborhood(fixture);
    let mut scratch = RawScratch::default();
    bencher.bench_local(|| raw_natural_cubes(black_box(&input), black_box(&mut scratch)).unwrap());
}

fn measure_decode(bencher: Bencher, fixture: Fixture) {
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "bench.mesh.measure", fixture = ?fixture, method = "decode_natural").entered();
    let input = neighborhood(fixture);
    let mut output = Vec::new();
    bencher.bench_local(|| {
        let mut sources = input.new_sources();
        input
            .decode_natural(black_box(&mut output), &mut sources)
            .unwrap()
    });
}

#[divan::bench(sample_count = 100)]
fn air_raw(bencher: Bencher) {
    measure_raw(bencher, Fixture::Air);
}
#[divan::bench(sample_count = 100)]
fn rock_uniform_raw(bencher: Bencher) {
    measure_raw(bencher, Fixture::Rock);
}
#[divan::bench(sample_count = 100)]
fn plane_raw(bencher: Bencher) {
    measure_raw(bencher, Fixture::Plane);
}
#[divan::bench(sample_count = 100)]
fn cavity_raw(bencher: Bencher) {
    measure_raw(bencher, Fixture::Cavity);
}

#[divan::bench(sample_count = 100)]
fn air_mc(bencher: Bencher) {
    measure_mc(bencher, Fixture::Air);
}
#[divan::bench(sample_count = 100)]
fn rock_uniform_mc(bencher: Bencher) {
    measure_mc(bencher, Fixture::Rock);
}
#[divan::bench(sample_count = 100)]
fn plane_mc(bencher: Bencher) {
    measure_mc(bencher, Fixture::Plane);
}
#[divan::bench(sample_count = 100)]
fn cavity_mc(bencher: Bencher) {
    measure_mc(bencher, Fixture::Cavity);
}

#[divan::bench(sample_count = 100)]
fn air(bencher: Bencher) {
    measure(bencher, Fixture::Air);
}
#[divan::bench(sample_count = 100)]
fn rock_uniform(bencher: Bencher) {
    measure(bencher, Fixture::Rock);
}
#[divan::bench(sample_count = 100)]
fn plane(bencher: Bencher) {
    measure(bencher, Fixture::Plane);
}
#[divan::bench(sample_count = 100)]
fn cavity(bencher: Bencher) {
    measure(bencher, Fixture::Cavity);
}

#[divan::bench(sample_count = 100)]
fn air_decode(bencher: Bencher) {
    measure_decode(bencher, Fixture::Air);
}
#[divan::bench(sample_count = 100)]
fn rock_uniform_decode(bencher: Bencher) {
    measure_decode(bencher, Fixture::Rock);
}
#[divan::bench(sample_count = 100)]
fn plane_decode(bencher: Bencher) {
    measure_decode(bencher, Fixture::Plane);
}
#[divan::bench(sample_count = 100)]
fn cavity_decode(bencher: Bencher) {
    measure_decode(bencher, Fixture::Cavity);
}
