use std::{collections::HashMap, fs, hint::black_box, path::PathBuf, sync::Arc, time::Instant};

use mesher::{
    ChunkNeighborhood, SurfaceGeometry, SurfaceScratch, TransitionSpec, extract_surface_into,
};
use voxel::{BlockId, CHUNK_VOLUME, ChunkCoord, ChunkData, ChunkIndex, NaturalId};
use world::{
    BLOCK_AIR, CharacterInput, CharacterState, ChunkCollider, ContentRegistry, LOD_LEVEL_COUNT,
    LodCoord, StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent, WorldMeta, WorldStorage,
    WorldStreamer, WorldgenScratch, step_character,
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

fn bench_single_lod_gen_mesh(generator: &TerrainGenerator) -> [f64; LOD_LEVEL_COUNT] {
    let mut medians = [0.0_f64; LOD_LEVEL_COUNT];
    let mut gen_scratch = WorldgenScratch::default();
    let mut surf_scratch = SurfaceScratch::default();
    let mut geom = SurfaceGeometry::default();

    // L0：用真实 26 个已存在邻块 + 单块生成与 MC 构网耗时。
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

    // L1–L4：按步长直接填充 36³ 边带 + MC+Transvoxel。
    for (level, slot) in medians.iter_mut().enumerate().skip(1) {
        let coord = LodCoord::new(level as u8, ChunkCoord::new(0, 0, 0));
        for _ in 0..WARMUP {
            generator.generate_lod_mesh_into(
                black_box(coord),
                &mut gen_scratch,
                &mut surf_scratch,
                TransitionSpec::NONE,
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
                TransitionSpec::NONE,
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
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in batch.install {
                    meshes_m1.insert(coord, geometry);
                }
                for coord in batch.unload {
                    meshes_m1.remove(&coord);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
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
    println!("=== 2048m L0-L4 Octree SSE Streaming Benchmark (max_lod=4, radius=8) ===");
    let single_medians = bench_single_lod_gen_mesh(&generator);
    let start_lod = Instant::now();
    let mut streamer_lod = WorldStreamer::new(generator, StreamerConfig::default());
    streamer_lod.update_view(world::LodViewParams {
        camera_pos: [8.0, 8.0, 8.0],
        camera_forward: [0.0, 0.0, 0.0],
        fov_y_rad: world::DEFAULT_FOV_Y_RAD,
        viewport_height_px: world::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        max_lod: world::MAX_LOD_LEVEL,
        quality: world::LodQuality::Medium,
        root_radius: 8,
        ..world::LodViewParams::default()
    });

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
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in batch.install {
                    meshes_lod.insert(coord, geometry);
                }
                for coord in batch.unload {
                    meshes_lod.remove(&coord);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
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

    println!();
    println!("=== M4.1 Dirty-Chunk Persistence Benchmark (warmup={WARMUP}, samples={SAMPLES}) ===");
    bench_m4_1(&generator);
}

fn bench_m3_2(generator: &TerrainGenerator) {
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick");
    let rock = generator.palette().rock;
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
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
        black_box(streamer.edit_block(interior_voxel, b));
    }
    let mut interior_times = Vec::with_capacity(SAMPLES);
    let mut interior_dirty = 0;
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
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
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
        black_box(streamer.edit_block(face_voxel, b));
    }
    let mut face_times = Vec::with_capacity(SAMPLES);
    let mut face_dirty = 0;
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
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
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
        black_box(streamer.edit_block(edge_voxel, b));
    }
    let mut edge_times = Vec::with_capacity(SAMPLES);
    let mut edge_dirty = 0;
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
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
            black_box(streamer.edit_natural_sphere(sphere_center, radius, -255, rock));
            black_box(streamer.edit_natural_sphere(sphere_center, radius, 255, NaturalId(0)));
        }
        let mut sphere_times = Vec::with_capacity(SAMPLES);
        let mut sphere_dirty = 0;
        let mut sphere_voxels = 0;
        for _ in 0..SAMPLES {
            black_box(streamer.edit_natural_sphere(sphere_center, radius, -255, rock));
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

struct BenchTempDir(PathBuf);

impl BenchTempDir {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("verdantor_bench_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create bench temp dir");
        Self(path)
    }
}

impl Drop for BenchTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bench_m4_1(generator: &TerrainGenerator) {
    let brick = ContentRegistry::builtin_core()
        .block_id_by_name("core:brick")
        .expect("core:brick");
    let rock = generator.palette().rock;
    // 1. 单块 ChunkData 紧凑二进制编解码（真实地表块）与 100 个脏块平均编码体积。
    let surface_chunk = generator.generate_chunk(ChunkCoord::new(1, 0, -1));
    let mut scratch_buf = Vec::with_capacity(8192);
    for _ in 0..WARMUP {
        scratch_buf.clear();
        surface_chunk.encode_bytes(&mut scratch_buf);
        black_box(ChunkData::decode_bytes(&scratch_buf).unwrap());
    }

    let mut enc_times = Vec::with_capacity(SAMPLES);
    let mut dec_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        scratch_buf.clear();
        let t0 = Instant::now();
        surface_chunk.encode_bytes(black_box(&mut scratch_buf));
        enc_times.push(t0.elapsed().as_secs_f64() * 1_000_000.0);

        let t1 = Instant::now();
        let decoded = ChunkData::decode_bytes(black_box(&scratch_buf)).unwrap();
        dec_times.push(t1.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(decoded);
    }
    let enc_med = median_us(enc_times);
    let dec_med = median_us(dec_times);
    let surf_encoded_bytes = scratch_buf.len();
    let surf_b_per_voxel = surf_encoded_bytes as f64 / CHUNK_VOLUME as f64;

    // 构造 100 个覆盖地表/洞穴且带方块修改的真实脏块。
    let mut dirty_chunks: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::with_capacity(100);
    let edit_idx = ChunkIndex::from_coords(16, 16, 16).unwrap();
    for i in 0..100_i64 {
        let cx = (i % 10) - 5;
        let cz = (i / 10) - 5;
        let cy = if i % 3 == 0 { -1 } else { 0 };
        let coord = ChunkCoord::new(cx, cy, cz);
        let mut edit = generator.generate_chunk(coord).edit();
        edit.set_block(edit_idx, BlockId((i % 3 + 1) as u16));
        dirty_chunks.push((coord, Arc::new(edit.finish())));
    }
    let mut total_encoded_bytes = 0_usize;
    for (_, chunk) in &dirty_chunks {
        scratch_buf.clear();
        chunk.encode_bytes(&mut scratch_buf);
        total_encoded_bytes += scratch_buf.len();
    }
    let avg_chunk_bytes = total_encoded_bytes as f64 / dirty_chunks.len() as f64;
    let avg_b_per_voxel = avg_chunk_bytes / CHUNK_VOLUME as f64;
    println!(
        "chunk_encode (surf) | median={:.4} ms ({enc_med:.2} us) | surf={surf_encoded_bytes} B ({surf_b_per_voxel:.4} B/v) | avg_100={avg_chunk_bytes:.1} B ({avg_b_per_voxel:.4} B/v)",
        enc_med / 1000.0
    );
    println!(
        "chunk_decode (surf) | median={:.4} ms ({dec_med:.2} us)",
        dec_med / 1000.0
    );

    // 2. 100 脏块异步 mark_dirty + 批量刷盘耗时，以及冷启动扫描索引耗时。
    let temp = BenchTempDir::new("m4_1");
    let trials = 7_usize;
    let mut mark_100_times = Vec::with_capacity(trials);
    let mut flush_100_times = Vec::with_capacity(trials);
    let mut scan_100_times = Vec::with_capacity(trials);
    let mut log_bytes = 0_u64;

    for t in 0..trials {
        let sub = temp.0.join(format!("trial_{t}"));
        let storage =
            WorldStorage::create_new(&sub, WorldMeta::with_seed(generator.config().seed)).unwrap();
        let t_mark = Instant::now();
        let batch: Vec<_> = dirty_chunks
            .iter()
            .map(|(coord, chunk)| (*coord, Arc::clone(chunk)))
            .collect();
        mark_100_times.push(t_mark.elapsed().as_secs_f64() * 1_000_000.0);

        let t_flush = Instant::now();
        storage
            .save_checkpoint_blocking(world::SaveCheckpoint {
                chunks: batch,
                meta: storage.meta(),
                player: None,
            })
            .unwrap();
        storage.flush_and_shutdown().unwrap();
        flush_100_times.push(t_flush.elapsed().as_secs_f64() * 1_000_000.0);
        drop(storage);

        let t_scan = Instant::now();
        let reopened = WorldStorage::open_existing(&sub).unwrap();
        scan_100_times.push(t_scan.elapsed().as_secs_f64() * 1_000_000.0);
        log_bytes = reopened.stats().log_bytes;
        reopened.flush_and_shutdown().unwrap();
    }

    let mark_100_med = median_us(mark_100_times);
    let flush_100_med = median_us(flush_100_times);
    let scan_100_med = median_us(scan_100_times);
    println!(
        "mark_dirty (100x)   | median={:.4} ms ({mark_100_med:.2} us, {:.2} us/chunk)",
        mark_100_med / 1000.0,
        mark_100_med / 100.0
    );
    println!(
        "batch_flush (100)   | median={:.4} ms ({flush_100_med:.2} us) | log_bytes={log_bytes} B",
        flush_100_med / 1000.0
    );
    println!(
        "cold_open_scan(100) | median={:.4} ms ({scan_100_med:.2} us)",
        scan_100_med / 1000.0
    );

    // 3. 单块磁盘读取 + CRC32 + 解码恢复耗时（与未修改块 O(1) miss 对比）。
    let read_dir = temp.0.join("trial_0");
    let read_storage = Arc::new(WorldStorage::open_existing(&read_dir).unwrap());
    for i in 0..WARMUP {
        let (c, _) = &dirty_chunks[i % dirty_chunks.len()];
        black_box(read_storage.load_chunk(*c).unwrap());
    }
    let mut disk_read_times = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let (c, _) = &dirty_chunks[i % dirty_chunks.len()];
        let t0 = Instant::now();
        let loaded = read_storage.load_chunk(black_box(*c)).unwrap();
        disk_read_times.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(loaded);
    }
    let disk_read_med = median_us(disk_read_times);
    println!(
        "disk_load_chunk     | median={:.4} ms ({disk_read_med:.2} us)",
        disk_read_med / 1000.0
    );

    // 4. 开启持久化后单格方块编辑与球形雕刻 CPU 中位耗时。
    let edit_dir = temp.0.join("live_edit");
    let live_storage = Arc::new(
        WorldStorage::create_new(&edit_dir, WorldMeta::with_seed(generator.config().seed)).unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(
        *generator,
        StreamerConfig {
            max_lod: 0,
            ..StreamerConfig::default()
        },
        live_storage,
    );
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
    let mut init_events = Vec::with_capacity(125);
    streamer.wait_until_idle(&mut init_events);

    let center_hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .expect("中心地表命中");
    let interior_voxel = [16, center_hit.place_voxel[1].clamp(1, 28), 16];
    for i in 0..WARMUP {
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
        black_box(streamer.edit_block(interior_voxel, b));
    }
    let mut persisted_block_times = Vec::with_capacity(SAMPLES);
    for i in 0..SAMPLES {
        let b = if i % 2 == 0 { brick } else { BLOCK_AIR };
        let t0 = Instant::now();
        let out = streamer.edit_block(black_box(interior_voxel), b);
        persisted_block_times.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(out);
    }
    let persisted_block_med = median_us(persisted_block_times);
    println!(
        "edit_block+persist  | median={:.4} ms ({persisted_block_med:.2} us)",
        persisted_block_med / 1000.0
    );

    let sphere_center = [
        center_hit.point_m[0],
        center_hit.point_m[1] - 0.25,
        center_hit.point_m[2],
    ];
    for _ in 0..WARMUP {
        black_box(streamer.edit_natural_sphere(sphere_center, 1.5, -255, rock));
        black_box(streamer.edit_natural_sphere(sphere_center, 1.5, 255, NaturalId(0)));
    }
    let mut persisted_sphere_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        black_box(streamer.edit_natural_sphere(sphere_center, 1.5, -255, rock));
        let t0 = Instant::now();
        let out = streamer.edit_natural_sphere(black_box(sphere_center), 1.5, 255, NaturalId(0));
        persisted_sphere_times.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(out);
    }
    let persisted_sphere_med = median_us(persisted_sphere_times);
    println!(
        "edit_sphere+persist | median={:.4} ms ({persisted_sphere_med:.2} us)",
        persisted_sphere_med / 1000.0
    );

    streamer.shutdown_storage().unwrap();
}
