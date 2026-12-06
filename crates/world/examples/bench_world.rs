use std::{collections::HashMap, hint::black_box, sync::Arc, time::Instant};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch, extract_surface_into};
use voxel::{ChunkCoord, ChunkData, NaturalId};
use world::{
    BLOCK_AIR, BLOCK_BRICK, CharacterInput, CharacterState, ChunkCollider, LOD_LEVEL_COUNT,
    LodCoord, MAT_ROCK, StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent, WorldStreamer,
    WorldgenScratch, step_character,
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

    println!();
    println!(
        "=== M3.2 Direct COW Edit & Shared Collision Benchmark (warmup={WARMUP}, samples={SAMPLES}) ==="
    );
    bench_m3_2(&generator);
}

fn bench_m3_2(generator: &TerrainGenerator) {
    let mut streamer = WorldStreamer::new(
        *generator,
        StreamerConfig {
            max_lod: 0,
            ..StreamerConfig::default()
        },
    );
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
    let mut init_events = Vec::with_capacity(125);
    streamer.wait_until_idle(&mut init_events);

    // 1. 单块 ChunkCollider BVH 构建基准（真实地表块，复用已有 Arc<SurfaceGeometry>）。
    let surface_coord = ChunkCoord::new(0, 0, 0);
    let surface_geom = Arc::clone(streamer.collider().get(surface_coord).unwrap().geometry());
    for _ in 0..WARMUP {
        black_box(ChunkCollider::new(Arc::clone(&surface_geom)));
    }
    let mut bvh_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let col = ChunkCollider::new(Arc::clone(&surface_geom));
        bvh_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(col);
    }
    let bvh_med = median_us(bvh_times);
    println!(
        "bvh_build (surface, {} tris) | median={:.4} ms ({bvh_med:.2} us)",
        surface_geom.triangle_count(),
        bvh_med / 1000.0
    );

    // 2. 单格内部硬方块编辑（COW + 重构网 + BVH 更新，仅 1 个脏块）。
    let center_hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .expect("中心地表命中");
    let interior_voxel = [16, center_hit.place_voxel[1].clamp(1, 28), 16];
    for i in 0..WARMUP {
        let b = if i % 2 == 0 { BLOCK_BRICK } else { BLOCK_AIR };
        black_box(streamer.edit_block(interior_voxel, b));
    }
    let mut interior_times = Vec::with_capacity(SAMPLES);
    let mut interior_dirty = 0;
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { BLOCK_BRICK } else { BLOCK_AIR };
        let start = Instant::now();
        let out = streamer.edit_block(black_box(interior_voxel), b);
        interior_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        interior_dirty = out.dirty_chunks.len();
        black_box(out);
    }
    let interior_med = median_us(interior_times);
    println!(
        "edit_block_interior ({interior_dirty} dirty) | median={:.4} ms ({interior_med:.2} us)",
        interior_med / 1000.0
    );

    // 3. 跨块边界硬方块编辑（2 块面边界 & 4 块棱边界并行重构 + BVH 更新）。
    let face_hit = streamer
        .collider()
        .raycast([15.75, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .expect("面边界地表命中");
    let face_voxel = [31, face_hit.place_voxel[1].clamp(1, 28), 16];
    for i in 0..WARMUP {
        let b = if i % 2 == 0 { BLOCK_BRICK } else { BLOCK_AIR };
        black_box(streamer.edit_block(face_voxel, b));
    }
    let mut face_times = Vec::with_capacity(SAMPLES);
    let mut face_dirty = 0;
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { BLOCK_BRICK } else { BLOCK_AIR };
        let start = Instant::now();
        let out = streamer.edit_block(black_box(face_voxel), b);
        face_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        face_dirty = out.dirty_chunks.len();
        black_box(out);
    }
    let face_med = median_us(face_times);
    println!(
        "edit_block_face     ({face_dirty} dirty) | median={:.4} ms ({face_med:.2} us)",
        face_med / 1000.0
    );

    let edge_hit = streamer
        .collider()
        .raycast([15.75, 24.0, 15.75], [0.0, -1.0, 0.0], 32.0)
        .expect("棱边界地表命中");
    let edge_voxel = [31, edge_hit.place_voxel[1].clamp(1, 28), 31];
    for i in 0..WARMUP {
        let b = if i % 2 == 0 { BLOCK_BRICK } else { BLOCK_AIR };
        black_box(streamer.edit_block(edge_voxel, b));
    }
    let mut edge_times = Vec::with_capacity(SAMPLES);
    let mut edge_dirty = 0;
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { BLOCK_BRICK } else { BLOCK_AIR };
        let start = Instant::now();
        let out = streamer.edit_block(black_box(edge_voxel), b);
        edge_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        edge_dirty = out.dirty_chunks.len();
        black_box(out);
    }
    let edge_med = median_us(edge_times);
    println!(
        "edit_block_edge     ({edge_dirty} dirty) | median={:.4} ms ({edge_med:.2} us)",
        edge_med / 1000.0
    );

    // 4. 平滑球形雕刻（r = 1.5 m & r = 2.0 m）。
    for radius in [1.5_f32, 2.0_f32] {
        let sphere_center = [
            center_hit.point_m[0],
            center_hit.point_m[1] - 0.25,
            center_hit.point_m[2],
        ];
        for _ in 0..WARMUP {
            black_box(streamer.edit_natural_sphere(sphere_center, radius, -255, MAT_ROCK));
            black_box(streamer.edit_natural_sphere(sphere_center, radius, 255, NaturalId(0)));
        }
        let mut sphere_times = Vec::with_capacity(SAMPLES);
        let mut sphere_dirty = 0;
        let mut sphere_voxels = 0;
        for _ in 0..SAMPLES {
            black_box(streamer.edit_natural_sphere(sphere_center, radius, -255, MAT_ROCK));
            let start = Instant::now();
            let out =
                streamer.edit_natural_sphere(black_box(sphere_center), radius, 255, NaturalId(0));
            sphere_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
            sphere_dirty = out.dirty_chunks.len();
            sphere_voxels = out.modified_voxels;
            black_box(out);
        }
        let sphere_med = median_us(sphere_times);
        println!(
            "edit_sphere (r={radius:.1}m, {sphere_dirty} dirty, {sphere_voxels} vox) | median={:.4} ms ({sphere_med:.2} us)",
            sphere_med / 1000.0
        );
    }

    // 5. raycast (32 m) 与 step_character 单步耗时。
    let collider = streamer.collider();
    let mut ray_times = Vec::with_capacity(SAMPLES);
    for i in 0..WARMUP + SAMPLES {
        let angle = (i as f32) * 0.13;
        let dir = [angle.cos() * 0.55, -0.75, angle.sin() * 0.55];
        let start = Instant::now();
        let hit = collider.raycast(black_box([8.0, 14.0, 8.0]), black_box(dir), 32.0);
        if i >= WARMUP {
            ray_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        }
        black_box(hit);
    }
    let ray_med = median_us(ray_times);
    println!(
        "raycast (32m)       | median={:.4} ms ({ray_med:.2} us)",
        ray_med / 1000.0
    );

    let spawn_hit = collider
        .raycast([4.0, 24.0, 4.0], [0.0, -1.0, 0.0], 32.0)
        .expect("角色出生点地表");
    let mut char_state = CharacterState::new([4.0, spawn_hit.point_m[1] + 0.05, 4.0]);
    for _ in 0..20 {
        step_character(
            &mut char_state,
            CharacterInput::default(),
            1.0 / 60.0,
            collider,
        );
    }
    let mut char_times = Vec::with_capacity(SAMPLES);
    for i in 0..WARMUP + SAMPLES {
        let angle = (i as f32) * 0.05;
        let input = CharacterInput {
            move_xz: [angle.cos(), angle.sin()],
            sprint: false,
            jump: false,
        };
        let start = Instant::now();
        step_character(&mut char_state, black_box(input), 1.0 / 60.0, collider);
        if i >= WARMUP {
            char_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        }
        black_box(&char_state);
    }
    let char_med = median_us(char_times);
    println!(
        "step_character      | median={:.4} ms ({char_med:.2} us)",
        char_med / 1000.0
    );
}
