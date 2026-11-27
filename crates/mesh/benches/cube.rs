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
    BlockNeighborhood, BlockScratch, ChunkNeighborhood, ContactScratch, CubeNeighborhood,
    CubeScratch, NaturalMesh, SurfaceScratch, block_mesh, contact_surface, greedy_cubes,
    surface_nets,
};
use space::{ChunkKey, SpaceId};
use voxel::{BlockId, ChunkData, Lookup, NaturalSample, VoxelSample};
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

#[derive(Debug, Clone, Copy)]
enum ContactFixture {
    Air,
    Solid,
    Template,
    Disjoint,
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
            define("bench:rock", DefinitionBody::Natural { appearance: None }),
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

fn contact_input(fixture: ContactFixture) -> (ChunkNeighborhood, BlockNeighborhood, NaturalMesh) {
    let content = content();
    let rock = NonZeroU16::new(content.natural_id("bench:rock").unwrap().0).unwrap();
    let cube = content.block_id("bench:cube").unwrap();
    let template = content.block_id("bench:template").unwrap();
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let lookup = |key: ChunkKey| {
        Lookup::Known(ChunkSnapshot::baseline(
            run,
            key,
            GenerationId::from_hash(blake3::hash(b"contact-bench-v1")),
            ContentChunk::new(
                Arc::clone(&content),
                ChunkData::from_fn(|index| {
                    let local = std::array::from_fn::<_, 3, _>(|axis| {
                        space::CHUNK_EDGE * key.coords()[axis] + i64::from(index.coords()[axis])
                    });
                    let block = match fixture {
                        ContactFixture::Solid if key == root && local[1] >= 15 => cube,
                        ContactFixture::Template if local == [16, 15, 16] => template,
                        ContactFixture::Disjoint if local == [16, 24, 16] => cube,
                        _ => BlockId(0),
                    };
                    VoxelSample {
                        natural: NaturalSample::from_density(
                            u8::try_from((128 + 8 * (2 * local[1] + 1) - 248).clamp(0, 255))
                                .unwrap(),
                            rock,
                        ),
                        block,
                        ..VoxelSample::AIR
                    }
                }),
            )
            .unwrap(),
        ))
    };
    let natural = ChunkNeighborhood::gather(root, lookup).unwrap();
    let blocks = BlockNeighborhood::gather(root, lookup).unwrap();
    let mesh = surface_nets(&natural, &mut SurfaceScratch::default()).unwrap();
    (natural, blocks, mesh)
}

fn measure_contact(bencher: Bencher, fixture: ContactFixture) {
    let (natural, blocks, mesh) = contact_input(fixture);
    let mut scratch = ContactScratch::default();
    bencher.bench_local(|| {
        contact_surface(
            black_box(&natural),
            black_box(&blocks),
            black_box(&mesh),
            black_box(&mut scratch),
            usize::MAX,
        )
        .unwrap()
    });
}

#[divan::bench(sample_count = 100)]
fn contact_air(bencher: Bencher) {
    measure_contact(bencher, ContactFixture::Air);
}

#[divan::bench(sample_count = 100)]
fn contact_solid(bencher: Bencher) {
    measure_contact(bencher, ContactFixture::Solid);
}

#[divan::bench(sample_count = 100)]
fn contact_template(bencher: Bencher) {
    measure_contact(bencher, ContactFixture::Template);
}

#[divan::bench(sample_count = 100)]
fn contact_disjoint(bencher: Bencher) {
    measure_contact(bencher, ContactFixture::Disjoint);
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
