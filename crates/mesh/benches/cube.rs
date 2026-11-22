//! 真实方块列的二进制贪心提取基准，不把快照装配或内容编译计入提取耗时。

use std::{
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    Coexistence, ContentChunk, DefinitionBody, DefinitionChange, Manifest, PackSource, QuarterTurn,
    SOURCE_FORMAT_VERSION, ShapeBox, SurfaceParameters, TexturePeriod, TextureSource, compile,
};
use divan::{Bencher, black_box};
use mesh::{
    BlockNeighborhood, BlockScratch, CubeNeighborhood, CubeScratch, block_mesh, greedy_cubes,
};
use space::{ChunkKey, SpaceId};
use voxel::{BlockId, ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

#[derive(Debug, Clone, Copy)]
enum Fixture {
    Air,
    Solid,
    Occluded,
    NeighborInterior,
    Template,
    Wall,
    Checker,
}

mod support;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "tracy")]
    support::install_tracy()?;
    for fixture in [
        Fixture::Air,
        Fixture::Solid,
        Fixture::Wall,
        Fixture::Checker,
    ] {
        let input = neighborhood(fixture);
        let mut scratch = CubeScratch::default();
        let result = greedy_cubes(&input, &mut scratch).unwrap();
        println!(
            "fixture={fixture:?} input_payload={} scratch={} output={} quads={} triangles={} sources={}",
            input.payload_bytes().unwrap(),
            scratch.memory_usage().total_bytes(),
            result.memory_usage().total_bytes(),
            result.quads().len(),
            result.quads().len() * 2,
            result.sources().len(),
        );
    }
    divan::main();
    Ok(())
}

fn content() -> Arc<content::CompiledContent> {
    let define = |id: &str, definition| DefinitionChange::Define {
        id: id.into(),
        definition,
    };
    let defaults = SurfaceParameters::default();
    let source = PackSource {
        manifest: Manifest {
            format_version: SOURCE_FORMAT_VERSION,
            id: "bench".into(),
            dependencies: vec![],
        },
        definitions: vec![
            define(
                "bench:albedo",
                DefinitionBody::Texture {
                    source: TextureSource::Solid {
                        size: [1, 1],
                        color: [128, 96, 64, 255],
                    },
                },
            ),
            define(
                "bench:surface",
                DefinitionBody::Surface {
                    albedo: "bench:albedo".into(),
                    tint: defaults.tint(),
                    roughness: defaults.roughness(),
                    metallic: defaults.metallic(),
                },
            ),
            define(
                "bench:cube",
                DefinitionBody::Cube {
                    faces: std::array::from_fn(|_| "bench:surface".into()),
                    period: TexturePeriod {
                        cells: NonZeroU32::new(2).unwrap(),
                        repeats: NonZeroU16::MIN,
                    },
                },
            ),
            define(
                "bench:shape",
                DefinitionBody::Shape {
                    boxes: vec![ShapeBox {
                        min: [0.375, 0.0, 0.0],
                        max: [0.625, 1.0, 1.0],
                    }],
                },
            ),
            define(
                "bench:template",
                DefinitionBody::Template {
                    shape: "bench:shape".into(),
                    faces: std::array::from_fn(|_| "bench:surface".into()),
                    period: TexturePeriod {
                        cells: NonZeroU32::MIN,
                        repeats: NonZeroU16::MIN,
                    },
                    rotations: vec![QuarterTurn::R0],
                    coexistence: Coexistence {
                        natural: true,
                        liquid: true,
                    },
                },
            ),
        ],
    };
    Arc::new(compile(&[source]).unwrap())
}

fn neighborhoods(fixture: Fixture) -> (CubeNeighborhood, BlockNeighborhood) {
    let content = content();
    let cube = content.block_id("bench:cube").unwrap();
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let data = ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords();
        let inside = match fixture {
            Fixture::Air | Fixture::NeighborInterior => false,
            Fixture::Template => [x, y, z] == [16; 3],
            Fixture::Solid | Fixture::Occluded => true,
            Fixture::Wall => (12..16).contains(&x) && (4..28).contains(&z) && y < 24,
            Fixture::Checker => (u16::from(x) + u16::from(y) + u16::from(z)).is_multiple_of(2),
        };
        VoxelSample {
            block: if !inside {
                BlockId(0)
            } else if matches!(fixture, Fixture::Template) {
                content.block_id("bench:template").unwrap()
            } else {
                cube
            },
            ..VoxelSample::AIR
        }
    });
    let lookup = |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run,
            key,
            GenerationId::from_hash(blake3::hash(b"cube-bench-v1")),
            ContentChunk::new(
                Arc::clone(&content),
                if key == root {
                    data.clone()
                } else if matches!(fixture, Fixture::Occluded) {
                    ChunkData::uniform(VoxelSample {
                        block: cube,
                        ..VoxelSample::AIR
                    })
                } else if matches!(fixture, Fixture::NeighborInterior) && key.coords() == [1, 0, 0]
                {
                    ChunkData::from_fn(|index| VoxelSample {
                        block: if index.coords() == [1; 3] {
                            cube
                        } else {
                            BlockId(0)
                        },
                        ..VoxelSample::AIR
                    })
                } else {
                    ChunkData::uniform(VoxelSample::AIR)
                },
            )
            .unwrap(),
        ))
    };
    (
        CubeNeighborhood::gather(root, lookup).unwrap(),
        BlockNeighborhood::gather_faces(root, lookup).unwrap(),
    )
}

fn neighborhood(fixture: Fixture) -> CubeNeighborhood {
    neighborhoods(fixture).0
}

fn measure(bencher: Bencher, fixture: Fixture) {
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "bench.mesh.measure", fixture = ?fixture, method = "greedy_cubes").entered();
    let input = neighborhood(fixture);
    let mut scratch = CubeScratch::default();
    bencher.bench_local(|| greedy_cubes(black_box(&input), black_box(&mut scratch)).unwrap());
}

fn measure_blocks(bencher: Bencher, fixture: Fixture) {
    let input = neighborhoods(fixture).1;
    let mut scratch = BlockScratch::default();
    bencher.bench_local(|| {
        block_mesh(
            black_box(&input),
            black_box(&mut scratch),
            usize::MAX,
            usize::MAX,
        )
        .unwrap()
    });
}

#[divan::bench(sample_count = 100)]
fn blocks_air(bencher: Bencher) {
    measure_blocks(bencher, Fixture::Air);
}

#[divan::bench(sample_count = 100)]
fn blocks_occluded(bencher: Bencher) {
    measure_blocks(bencher, Fixture::Occluded);
}

#[divan::bench(sample_count = 100)]
fn blocks_wall(bencher: Bencher) {
    measure_blocks(bencher, Fixture::Wall);
}

#[divan::bench(sample_count = 100)]
fn blocks_template(bencher: Bencher) {
    measure_blocks(bencher, Fixture::Template);
}

#[divan::bench(sample_count = 100)]
fn blocks_neighbor_interior(bencher: Bencher) {
    measure_blocks(bencher, Fixture::NeighborInterior);
}

#[divan::bench(sample_count = 100)]
fn blocks_checker(bencher: Bencher) {
    measure_blocks(bencher, Fixture::Checker);
}

#[divan::bench(sample_count = 100)]
fn air(bencher: Bencher) {
    measure(bencher, Fixture::Air);
}

#[divan::bench(sample_count = 100)]
fn solid(bencher: Bencher) {
    measure(bencher, Fixture::Solid);
}

#[divan::bench(sample_count = 100)]
fn wall(bencher: Bencher) {
    measure(bencher, Fixture::Wall);
}

#[divan::bench(sample_count = 100)]
fn checker(bencher: Bencher) {
    measure(bencher, Fixture::Checker);
}
