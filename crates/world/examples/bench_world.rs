use std::{collections::HashMap, hint::black_box, sync::Arc, time::Instant};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch, extract_surface_into};
use voxel::{ChunkCoord, ChunkData};
use world::{
    LOD_LEVEL_COUNT, LodCoord, StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent,
    WorldStreamer, WorldgenScratch,
};

const WARMUP: usize = 10;
const SAMPLES: usize = 101;
const LOD_SKIRT_DEPTH: f32 = 0.75;

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn bench_single_chunk(generator: &TerrainGenerator, name: &str, coord: ChunkCoord) {
    let mut scratch = WorldgenScratch::default();
    for _ in 0..WARMUP {
        black_box(generator.generate_chunk_with(black_box(coord), &mut scratch));
    }

    let mut times = Vec::with_capacity(SAMPLES);
    let mut bytes = 0;
    let mut uniform = false;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let chunk = generator.generate_chunk_with(black_box(coord), &mut scratch);
        times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        bytes = chunk.memory_usage().total_bytes();
        uniform = chunk.uniform_value().is_some();
        black_box(chunk);
    }

    let med_us = median_us(times);
    println!(
        "{name:<12} | median={med_ms:7.4} ms ({med_us:8.2} us) | chunk_bytes={bytes:6} | uniform={uniform}",
        med_ms = med_us / 1000.0,
    );
}

fn bench_single_lod_gen_mesh(generator: &TerrainGenerator) -> [f64; LOD_LEVEL_COUNT] {
    let mut medians = [0.0_f64; LOD_LEVEL_COUNT];
    let mut gen_scratch = WorldgenScratch::default();
    let mut surf_scratch = SurfaceScratch::default();
    let mut geom = SurfaceGeometry::default();

    // L0：用真实 26 个已存在邻块 + 单块生成与 SurfaceNets 构网耗时。
    let l0_center = ChunkCoord::new(1, 0, -1);
    let neighbor_chunks: Vec<ChunkData> = (0..27)
        .map(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            generator.generate_chunk(l0_center.offset(dx, dy, dz).unwrap())
        })
        .collect();
    for _ in 0..WARMUP {
        let center_data = generator.generate_chunk_with(black_box(l0_center), &mut gen_scratch);
        let mut refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&neighbor_chunks[i]));
        refs[ChunkNeighborhood::CENTER_SLOT] = Some(&center_data);
        let nb = ChunkNeighborhood::from_grid(refs).unwrap();
        extract_surface_into(&nb, &mut surf_scratch, &mut geom);
        black_box(&geom);
    }
    let mut l0_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let center_data = generator.generate_chunk_with(black_box(l0_center), &mut gen_scratch);
        let mut refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&neighbor_chunks[i]));
        refs[ChunkNeighborhood::CENTER_SLOT] = Some(&center_data);
        let nb = ChunkNeighborhood::from_grid(refs).unwrap();
        extract_surface_into(&nb, &mut surf_scratch, &mut geom);
        l0_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(&geom);
    }
    medians[0] = median_us(l0_times);

    // L1–L3：按步长直接填充 36³ 边带 + SurfaceNets（含边界裙边）。
    for (level, slot) in medians.iter_mut().enumerate().skip(1) {
        let coord = LodCoord::new(level as u8, ChunkCoord::new(0, 0, 0));
        for _ in 0..WARMUP {
            generator.generate_lod_mesh_into(
                black_box(coord),
                &mut gen_scratch,
                &mut surf_scratch,
                LOD_SKIRT_DEPTH,
                &mut geom,
            );
            black_box(&geom);
        }
        let mut times = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let start = Instant::now();
            generator.generate_lod_mesh_into(
                black_box(coord),
                &mut gen_scratch,
                &mut surf_scratch,
                LOD_SKIRT_DEPTH,
                &mut geom,
            );
            times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
            black_box(&geom);
        }
        *slot = median_us(times);
    }
    medians
}

fn main() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    println!("=== Single-Chunk Worldgen Benchmark (warmup={WARMUP}, samples={SAMPLES}) ===");
    bench_single_chunk(&generator, "sky", ChunkCoord::new(0, 4, 0));
    bench_single_chunk(&generator, "deep_rock", ChunkCoord::new(0, -6, 0));
    bench_single_chunk(&generator, "surface", ChunkCoord::new(1, 0, -1));
    bench_single_chunk(&generator, "caves", ChunkCoord::new(1, -2, -1));

    println!();
    println!("=== 128m L0 Streaming Benchmark (max_lod=0, radius=8, 17x17x17 = 4,913 chunks) ===");
    let start = Instant::now();
    let mut streamer_m1 = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod: 0,
            ..StreamerConfig::default()
        },
    );
    streamer_m1.update_focus(ChunkCoord::new(0, 0, 0), 8);

    let mut events_m1 = Vec::with_capacity(4913);
    streamer_m1.wait_until_idle(&mut events_m1);
    let elapsed_m1 = start.elapsed();

    let mut meshes_m1: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    for ev in events_m1 {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                meshes_m1.insert(coord, geometry);
            }
            WorldEvent::MeshUnloaded(coord) => {
                meshes_m1.remove(&coord);
            }
        }
    }

    let stats_m1 = streamer_m1.stats();
    let non_empty_m1 = meshes_m1.values().filter(|g| !g.is_empty()).count();
    let verts_m1: usize = meshes_m1.values().map(|g| g.vertex_count()).sum();
    let tris_m1: usize = meshes_m1.values().map(|g| g.triangle_count()).sum();
    let mib_m1 = stats_m1.total_chunk_bytes as f64 / (1024.0 * 1024.0);

    println!(
        "wall_time       : {:.2} ms",
        elapsed_m1.as_secs_f64() * 1000.0
    );
    println!("loaded_chunks   : {}", stats_m1.loaded_chunks);
    println!(
        "uniform/mixed   : {} / {}",
        stats_m1.uniform_chunks, stats_m1.mixed_chunks
    );
    println!("non_empty_meshes: {non_empty_m1}");
    println!("total_vertices  : {verts_m1}");
    println!("total_triangles : {tris_m1}");
    println!(
        "chunk_memory    : {mib_m1:.2} MiB ({} B)",
        stats_m1.total_chunk_bytes
    );
    println!("bytes_per_voxel : {:.4} B/voxel", stats_m1.bytes_per_voxel);

    println!();
    println!("=== 1024m L0-L3 Cascaded Streaming Benchmark (max_lod=3, radius=8) ===");
    let single_medians = bench_single_lod_gen_mesh(&generator);
    let start_lod = Instant::now();
    let mut streamer_lod = WorldStreamer::new(generator, StreamerConfig::default());
    streamer_lod.update_focus(ChunkCoord::new(0, 0, 0), 8);

    let mut events_lod = Vec::with_capacity(24_000);
    streamer_lod.wait_until_idle(&mut events_lod);
    let elapsed_lod = start_lod.elapsed();

    let mut meshes_lod: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    for ev in events_lod {
        match ev {
            WorldEvent::MeshReady { coord, geometry } => {
                meshes_lod.insert(coord, geometry);
            }
            WorldEvent::MeshUnloaded(coord) => {
                meshes_lod.remove(&coord);
            }
        }
    }

    let stats_lod = streamer_lod.stats();
    let mut non_empty_by_level = [0_usize; LOD_LEVEL_COUNT];
    let mut verts_by_level = [0_usize; LOD_LEVEL_COUNT];
    let mut tris_by_level = [0_usize; LOD_LEVEL_COUNT];
    for (lod, geom) in &meshes_lod {
        let lvl = lod.level as usize;
        if !geom.is_empty() {
            non_empty_by_level[lvl] += 1;
            verts_by_level[lvl] += geom.vertex_count();
            tris_by_level[lvl] += geom.triangle_count();
        }
    }

    println!(
        "level | step | single_med_ms (us)     | active_chunks | non_empty |   vertices |  triangles"
    );
    for lvl in 0..LOD_LEVEL_COUNT {
        let med_us = single_medians[lvl];
        println!(
            "  L{lvl}  | {:>4} | {:>6.4} ms ({:>7.2} us) | {:>13} | {:>9} | {:>10} | {:>10}",
            1_usize << lvl,
            med_us / 1000.0,
            med_us,
            stats_lod.lod_chunks[lvl],
            non_empty_by_level[lvl],
            verts_by_level[lvl],
            tris_by_level[lvl],
        );
    }

    let total_non_empty: usize = non_empty_by_level.iter().sum();
    let total_verts: usize = verts_by_level.iter().sum();
    let total_tris: usize = tris_by_level.iter().sum();
    let total_lod_chunks: usize = stats_lod.lod_chunks.iter().sum();
    let mib_lod = stats_lod.total_chunk_bytes as f64 / (1024.0 * 1024.0);

    println!("---");
    println!(
        "wall_time       : {:.2} ms",
        elapsed_lod.as_secs_f64() * 1000.0
    );
    println!(
        "total_chunks    : {total_lod_chunks} (L0 loaded={})",
        stats_lod.loaded_chunks
    );
    println!(
        "l0_uni / mixed  : {} / {}",
        stats_lod.uniform_chunks, stats_lod.mixed_chunks
    );
    println!("non_empty_meshes: {total_non_empty}");
    println!("total_vertices  : {total_verts}");
    println!("total_triangles : {total_tris}");
    println!(
        "l0_chunk_memory : {mib_lod:.2} MiB ({} B)",
        stats_lod.total_chunk_bytes
    );
    println!("bytes_per_voxel : {:.4} B/voxel", stats_lod.bytes_per_voxel);
}
