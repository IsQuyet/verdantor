use std::{hint::black_box, num::NonZeroU16, time::Instant};

use mesher::{
    ChunkNeighborhood, SurfaceGeometry, SurfaceScratch, extract_surface,
    extract_surface_with_skirt_into,
};
use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};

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

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn bench_fixture(
    name: &str,
    grid: &[ChunkData; 27],
    missing_default: NaturalSample,
    skirt_depth: f32,
) {
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
    let nb = ChunkNeighborhood::from_grid(refs)
        .unwrap()
        .with_missing_default(missing_default);
    let mut scratch = SurfaceScratch::default();

    for _ in 0..WARMUP {
        let mut g = SurfaceGeometry::default();
        extract_surface_with_skirt_into(
            black_box(&nb),
            black_box(&mut scratch),
            skirt_depth,
            &mut g,
        );
        black_box(g);
    }

    let mut e2e_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut geom = SurfaceGeometry::default();
        extract_surface_with_skirt_into(
            black_box(&nb),
            black_box(&mut scratch),
            skirt_depth,
            &mut geom,
        );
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
            scratch.extract_decoded_with_skirt(black_box(&mut geom), skirt_depth);
            extract_times.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        }
    } else {
        extract_times.resize(SAMPLES, 0.0);
    }

    let mut final_geom = SurfaceGeometry::default();
    if skirt_depth <= 0.0 {
        final_geom = extract_surface(&nb, &mut scratch);
    } else {
        extract_surface_with_skirt_into(&nb, &mut scratch, skirt_depth, &mut final_geom);
    }
    let active_influences: usize = final_geom
        .vertices
        .iter()
        .map(|v| v.materials.iter().filter(|m| m.0 != 0).count())
        .sum();
    let fixed_slots = final_geom.vertices.len() * 4;

    println!(
        "{name:<16} | e2e={e2e:8.2} us | decode={dec:7.2} us | extract={ext:7.2} us | verts={verts:5} | tris={tris:5} | active_inf={act:5} (slots={slots})",
        e2e = median_us(e2e_times),
        dec = median_us(decode_times),
        ext = median_us(extract_times),
        verts = final_geom.vertex_count(),
        tris = final_geom.triangle_count(),
        act = active_influences,
        slots = fixed_slots,
    );
}

fn main() {
    let air_grid = std::array::from_fn(|_| air_chunk());
    let rock_grid = std::array::from_fn(|_| rock_chunk());
    let plane_grid = build_plane_grid();
    let cavity_grid = build_cavity_grid();
    let hills_grid = build_hills_multi_mat_grid();

    println!(
        "SurfaceNets benchmark (warmup={WARMUP}, samples={SAMPLES}, median us, sizeof(SurfaceVertex)={}):",
        std::mem::size_of::<mesher::SurfaceVertex>()
    );
    bench_fixture("air", &air_grid, NaturalSample::AIR, 0.0);
    bench_fixture(
        "uniform_rock",
        &rock_grid,
        NaturalSample::saturated(NaturalId(1)),
        0.0,
    );
    bench_fixture("plane", &plane_grid, NaturalSample::AIR, 0.0);
    bench_fixture(
        "cavity",
        &cavity_grid,
        NaturalSample::saturated(NaturalId(1)),
        0.0,
    );
    bench_fixture("hills_multi_mat", &hills_grid, NaturalSample::AIR, 0.0);
    bench_fixture("hills_skirt", &hills_grid, NaturalSample::AIR, 0.75);
}
