use std::{collections::HashMap, hint::black_box, sync::Arc, time::Instant};

use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{
    StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent, WorldStreamer, WorldgenScratch,
};

const WARMUP: usize = 10;
const SAMPLES: usize = 101;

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

fn main() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    println!("=== Single-Chunk Worldgen Benchmark (warmup={WARMUP}, samples={SAMPLES}) ===");
    bench_single_chunk(&generator, "sky", ChunkCoord::new(0, 4, 0));
    bench_single_chunk(&generator, "deep_rock", ChunkCoord::new(0, -6, 0));
    bench_single_chunk(&generator, "surface", ChunkCoord::new(1, 0, -1));
    bench_single_chunk(&generator, "caves", ChunkCoord::new(1, -2, -1));

    println!();
    println!("=== 128m Streaming Benchmark (radius=8, 17x17x17 = 4,913 chunks) ===");
    let start = Instant::now();
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 8);

    let mut events = Vec::with_capacity(4913);
    streamer.wait_until_idle(&mut events);
    let elapsed = start.elapsed();

    let mut meshes: HashMap<ChunkCoord, Arc<SurfaceGeometry>> = HashMap::new();
    for ev in events {
        if let WorldEvent::MeshReady { coord, geometry } = ev {
            meshes.insert(coord, geometry);
        }
    }

    let stats = streamer.stats();
    let non_empty_meshes = meshes.values().filter(|g| !g.is_empty()).count();
    let total_vertices: usize = meshes.values().map(|g| g.vertex_count()).sum();
    let total_triangles: usize = meshes.values().map(|g| g.triangle_count()).sum();
    let total_mib = stats.total_chunk_bytes as f64 / (1024.0 * 1024.0);

    println!("wall_time       : {:.2} ms", elapsed.as_secs_f64() * 1000.0);
    println!("loaded_chunks   : {}", stats.loaded_chunks);
    println!(
        "uniform/mixed   : {} / {}",
        stats.uniform_chunks, stats.mixed_chunks
    );
    println!("non_empty_meshes: {non_empty_meshes}");
    println!("total_vertices  : {total_vertices}");
    println!("total_triangles : {total_triangles}");
    println!(
        "chunk_memory    : {total_mib:.2} MiB ({} B)",
        stats.total_chunk_bytes
    );
    println!("bytes_per_voxel : {:.4} B/voxel", stats.bytes_per_voxel);
}
