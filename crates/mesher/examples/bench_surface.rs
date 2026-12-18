use std::{hint::black_box, num::NonZeroU16, time::Instant};

use mesher::{
    ChunkNeighborhood, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec,
    extract_mc_transvoxel_into, extract_surface, extract_surface_into,
};
use voxel::{BlockId, ChunkData, NaturalId, NaturalSample, VoxelSample};

const WARMUP: usize = 20;
const SAMPLES: usize = 201;

fn rock_chunk() -> ChunkData {
    ChunkData::uniform(VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        ..VoxelSample::AIR
    })
}

fn air_chunk() -> ChunkData {
    ChunkData::uniform(VoxelSample::AIR)
}

fn build_plane_grid() -> [ChunkData; 27] {
    let mat = NonZeroU16::new(1).unwrap();
    let slab = ChunkData::from_fn(|index| {
        let wy = i32::from(index.coords()[1]);
        let raw = (128 + 32 * (2 * wy + 1) - 1024).clamp(0, 255) as u8;
        VoxelSample {
            natural: NaturalSample::from_density(raw, mat),
            ..VoxelSample::AIR
        }
    });
    let rock = rock_chunk();
    let air = air_chunk();
    std::array::from_fn(|slot| {
        let dy = (slot / 3) % 3;
        match dy {
            0 => rock.clone(),
            1 => slab.clone(),
            _ => air.clone(),
        }
    })
}

fn build_cavity_grid() -> [ChunkData; 27] {
    let mat = NonZeroU16::new(1).unwrap();
    let cavity = ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords().map(i32::from);
        let d2 = (2 * x + 1 - 32).pow(2) + (2 * y + 1 - 32).pow(2) + (2 * z + 1 - 32).pow(2);
        let raw = (128 + 4 * 8 * 8 - d2).clamp(0, 255) as u8;
        VoxelSample {
            natural: NaturalSample::from_density(raw, mat),
            ..VoxelSample::AIR
        }
    });
    let rock = rock_chunk();
    std::array::from_fn(|slot| {
        if slot == ChunkNeighborhood::CENTER_SLOT {
            cavity.clone()
        } else {
            rock.clone()
        }
    })
}

fn build_hills_multi_mat_grid() -> [ChunkData; 27] {
    std::array::from_fn(|slot| {
        let cx = (slot % 3) as i32 - 1;
        let cy = ((slot / 3) % 3) as i32 - 1;
        let cz = (slot / 9) as i32 - 1;
        ChunkData::from_fn(|index| {
            let [lx, ly, lz] = index.coords().map(i32::from);
            let wx = cx * 32 + lx;
            let wy = cy * 32 + ly;
            let wz = cz * 32 + lz;
            let x = wx as f32 + 0.5;
            let y = wy as f32 + 0.5;
            let z = wz as f32 + 0.5;
            let height = 16.0 + 7.5 * (x * 0.11).sin() + 6.5 * (z * 0.13).cos();
            let dist = y - height;
            let density = NaturalSample::encode_distance(f64::from(dist));
            let depth = height - y;
            let mat_id = if depth < 2.2 {
                1
            } else if depth < 6.0 {
                2
            } else if ((wx >> 3) + (wz >> 3)) & 1 == 0 {
                3
            } else {
                4
            };
            VoxelSample {
                natural: NaturalSample::from_density(density, NonZeroU16::new(mat_id).unwrap()),
                ..VoxelSample::AIR
            }
        })
    })
}

fn build_block_wall_grid() -> [ChunkData; 27] {
    let wall = ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords();
        let block = if (2..30).contains(&x) && (2..22).contains(&y) && (14..18).contains(&z) {
            if y < 6 { BlockId(2) } else { BlockId(1) }
        } else {
            BlockId(0)
        };
        VoxelSample {
            block,
            ..VoxelSample::AIR
        }
    });
    let air = air_chunk();
    std::array::from_fn(|slot| {
        if slot == ChunkNeighborhood::CENTER_SLOT {
            wall.clone()
        } else {
            air.clone()
        }
    })
}

fn build_block_checker_grid() -> [ChunkData; 27] {
    let checker = ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords();
        let block = if ((x + y + z) & 1) == 0 {
            BlockId(1)
        } else {
            BlockId(0)
        };
        VoxelSample {
            block,
            ..VoxelSample::AIR
        }
    });
    let air = air_chunk();
    std::array::from_fn(|slot| {
        if slot == ChunkNeighborhood::CENTER_SLOT {
            checker.clone()
        } else {
            air.clone()
        }
    })
}

fn build_contact_solid_grid() -> [ChunkData; 27] {
    let mat = NonZeroU16::new(1).unwrap();
    let make_slope = |cx: i32, cy: i32, cz: i32| {
        ChunkData::from_fn(|index| {
            let [lx, ly, lz] = index.coords().map(i32::from);
            let wx = cx * 32 + lx;
            let wy = cy * 32 + ly;
            let wz = cz * 32 + lz;
            let raw = (128 + 4 * (2 * wx + 1) + 32 * (2 * wy + 1) + 4 * (2 * wz + 1) - 1280)
                .clamp(0, 255) as u8;
            let is_center = cx == 0 && cy == 0 && cz == 0;
            let block = if is_center && (10..22).contains(&wy) && (wz & 1) == 0 {
                BlockId(1)
            } else {
                BlockId(0)
            };
            VoxelSample {
                natural: NaturalSample::from_density(raw, mat),
                block,
                ..VoxelSample::AIR
            }
        })
    };
    std::array::from_fn(|slot| {
        let cx = (slot % 3) as i32 - 1;
        let cy = ((slot / 3) % 3) as i32 - 1;
        let cz = (slot / 9) as i32 - 1;
        make_slope(cx, cy, cz)
    })
}

fn build_mixed_house_grid() -> [ChunkData; 27] {
    let mut grid = build_hills_multi_mat_grid();
    let base = grid[ChunkNeighborhood::CENTER_SLOT].clone();
    grid[ChunkNeighborhood::CENTER_SLOT] = ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords();
        let sample = base.get(index);
        let in_footprint = (8..24).contains(&x) && (8..24).contains(&z);
        let on_wall = in_footprint && (x == 8 || x == 23 || z == 8 || z == 23);
        let door = z == 8 && (14..18).contains(&x) && (17..21).contains(&y);
        let window = (x == 8 || x == 23) && (13..19).contains(&z) && (19..21).contains(&y);
        let roof = (7..25).contains(&x) && (7..25).contains(&z) && y == 23;
        let block = if in_footprint && (10..17).contains(&y) {
            BlockId(3)
        } else if on_wall && (17..23).contains(&y) && !door && !window {
            BlockId(2)
        } else if roof {
            BlockId(4)
        } else {
            BlockId(0)
        };
        VoxelSample { block, ..sample }
    });
    grid
}

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn bench_fixture(name: &str, grid: &[ChunkData; 27], missing_default: NaturalSample) {
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
    let nb = ChunkNeighborhood::from_grid(refs)
        .unwrap()
        .with_missing_default(missing_default);
    let mut scratch = SurfaceScratch::default();

    for _ in 0..WARMUP {
        let mut g = SurfaceGeometry::default();
        extract_surface_into(black_box(&nb), black_box(&mut scratch), &mut g);
        black_box(g);
    }

    let mut e2e_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut geom = SurfaceGeometry::default();
        extract_surface_into(black_box(&nb), black_box(&mut scratch), &mut geom);
        e2e_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(geom);
    }

    let mut decode_times = Vec::with_capacity(SAMPLES);
    let mut may_cross = false;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        may_cross = scratch.decode_halo(black_box(&nb));
        decode_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(may_cross);
    }

    let mut extract_times = Vec::with_capacity(SAMPLES);
    let mut geom = SurfaceGeometry::default();
    if may_cross {
        for _ in 0..SAMPLES {
            let start = Instant::now();
            scratch.extract_decoded(black_box(&mut geom));
            extract_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        }
    } else {
        extract_times.resize(SAMPLES, 0.0);
    }

    let final_geom = extract_surface(&nb, &mut scratch);
    let active_influences: usize = final_geom
        .vertices
        .iter()
        .map(|v| v.materials.iter().filter(|m| m.0 != 0).count())
        .sum();
    let fixed_slots = final_geom.vertices.len() * 4;

    println!(
        "{name:<16} | e2e={e2e:8.2} us | decode={dec:7.2} us | extract={ext:7.2} us | verts={verts:5} | tris={tris:5} | active_inf={act:5} (slots={slots}) | scratch={} B",
        scratch.memory_bytes(),
        e2e = median_us(e2e_times),
        dec = median_us(decode_times),
        ext = median_us(extract_times),
        verts = final_geom.vertex_count(),
        tris = final_geom.triangle_count(),
        act = active_influences,
        slots = fixed_slots,
    );
}

fn bench_block_fixture(name: &str, grid: &[ChunkData; 27]) {
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
    let nb = ChunkNeighborhood::from_grid(refs).unwrap();
    let mut scratch = SurfaceScratch::default();

    for _ in 0..WARMUP {
        let mut g = SurfaceGeometry::default();
        extract_surface_into(black_box(&nb), black_box(&mut scratch), &mut g);
        black_box(g);
    }

    let mut e2e_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut geom = SurfaceGeometry::default();
        extract_surface_into(black_box(&nb), black_box(&mut scratch), &mut geom);
        e2e_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        black_box(geom);
    }

    let mut blk_dec_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        black_box(scratch.decode_block_halo(black_box(&nb)));
        blk_dec_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }

    let mut nat_base = SurfaceGeometry::default();
    if scratch.decode_halo(&nb) {
        scratch.extract_decoded(&mut nat_base);
    }
    let nat_tris = nat_base.triangle_count();

    let mut contact_times = Vec::with_capacity(SAMPLES);
    let mut clipped_tris = 0_usize;
    for _ in 0..SAMPLES {
        let mut geom = nat_base.clone();
        let start = Instant::now();
        scratch.clip_contact_decoded(black_box(&mut geom));
        contact_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        clipped_tris = geom.triangle_count();
        black_box(geom);
    }

    let mut block_times = Vec::with_capacity(SAMPLES);
    let mut block_geom = SurfaceGeometry::default();
    for _ in 0..SAMPLES {
        block_geom.vertices.clear();
        block_geom.indices.clear();
        let start = Instant::now();
        scratch.append_block_mesh_decoded(black_box(&mut block_geom));
        block_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    black_box(block_geom);

    let final_geom = extract_surface(&nb, &mut scratch);
    println!(
        "{name:<16} | e2e={e2e:8.2} us | blk_dec={bdec:7.2} us | contact={cnt:7.2} us | block={blk:7.2} us | verts={verts:6} | tris={tris:6} (nat {nat_tris}->{clipped_tris})",
        e2e = median_us(e2e_times),
        bdec = median_us(blk_dec_times),
        cnt = median_us(contact_times),
        blk = median_us(block_times),
        verts = final_geom.vertex_count(),
        tris = final_geom.triangle_count(),
    );
}

fn main() {
    let air_grid = std::array::from_fn(|_| air_chunk());
    let rock_grid = std::array::from_fn(|_| rock_chunk());
    let plane_grid = build_plane_grid();
    let cavity_grid = build_cavity_grid();
    let hills_grid = build_hills_multi_mat_grid();
    let wall_grid = build_block_wall_grid();
    let checker_grid = build_block_checker_grid();
    let contact_grid = build_contact_solid_grid();
    let house_grid = build_mixed_house_grid();

    println!(
        "MC + Transvoxel benchmark (warmup={WARMUP}, samples={SAMPLES}, median us, sizeof(SurfaceVertex)={}):",
        std::mem::size_of::<mesher::SurfaceVertex>()
    );
    bench_fixture("air", &air_grid, NaturalSample::AIR);
    bench_fixture(
        "uniform_rock",
        &rock_grid,
        NaturalSample::saturated(NaturalId(1)),
    );
    bench_fixture("plane", &plane_grid, NaturalSample::AIR);
    bench_fixture(
        "cavity",
        &cavity_grid,
        NaturalSample::saturated(NaturalId(1)),
    );
    bench_fixture("hills_multi_mat", &hills_grid, NaturalSample::AIR);
    println!("--- BlockMesh + ContactSurface fixtures ---");
    bench_block_fixture("block_wall", &wall_grid);
    bench_block_fixture("block_checker", &checker_grid);
    bench_block_fixture("contact_solid", &contact_grid);
    bench_block_fixture("mixed_house", &house_grid);

    // 1:2 Transvoxel sparse transition benchmark (PosX active)
    let mut trans_scratch = SurfaceScratch::default();
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&hills_grid[i]));
    let nb = ChunkNeighborhood::from_grid(refs).unwrap();
    let _ = trans_scratch.decode_halo(&nb);
    let mut trans_geom = SurfaceGeometry::default();
    for _ in 0..WARMUP {
        trans_scratch
            .fill_transition_slab_sparse(TransitionFace::PosX, |_, _, _| NaturalSample::AIR);
        extract_mc_transvoxel_into(
            black_box(&nb),
            black_box(&mut trans_scratch),
            1,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut trans_geom,
        );
    }
    let mut trans_times = Vec::with_capacity(SAMPLES);
    let mut sampled_pts = 0;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        sampled_pts =
            trans_scratch.fill_transition_slab_sparse(TransitionFace::PosX, |dx, dy, dz| {
                let x = dx as f32 + 0.5;
                let y = dy as f32 + 0.5;
                let z = dz as f32 + 0.5;
                let h = 16.0 + 7.5 * (x * 0.11).sin() + 6.5 * (z * 0.13).cos();
                NaturalSample::from_density(
                    NaturalSample::encode_distance(f64::from(y - h)),
                    NonZeroU16::new(1).unwrap(),
                )
            });
        trans_scratch.extract_mc_transvoxel_decoded(
            1,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut trans_geom,
        );
        trans_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    println!(
        "lod1_2_trans_posx| sparse_pts={sampled_pts:5} | slab+extract={:7.2} us | verts={:5} | tris={:5} | scratch={} B",
        median_us(trans_times),
        trans_geom.vertex_count(),
        trans_geom.triangle_count(),
        trans_scratch.memory_bytes(),
    );
}
