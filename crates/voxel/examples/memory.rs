use std::mem::size_of;

use voxel::{BlockId, CHUNK_VOLUME, ChunkData, NaturalId, NaturalSample, VoxelSample};

fn main() {
    println!("size_of::<ChunkData>() = {} B", size_of::<ChunkData>());
    println!(
        "{:<14} {:>8} {:>10} {:>11} {:>10} {:>10} {:>10}",
        "fixture", "inline_B", "heap_B", "total_B", "B/voxel", "nat_vox", "blk_vox"
    );
    for name in ["uniform", "surface", "underground", "caves", "building"] {
        let data = fixture(name);
        let usage = data.memory_usage();
        let summary = data.summary();
        let b_per_voxel = usage.total_bytes() as f64 / CHUNK_VOLUME as f64;
        println!(
            "{:<14} {:>8} {:>10} {:>11} {:>10.4} {:>10} {:>10}",
            name,
            usage.inline_bytes,
            usage.heap_bytes,
            usage.total_bytes(),
            b_per_voxel,
            summary.0[0].occupied_voxels,
            summary.0[1].occupied_voxels,
        );
    }
}

fn fixture(name: &str) -> ChunkData {
    ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords().map(i32::from);
        let (density, material, block) = match name {
            "uniform" => (255, 0, 0),
            "surface" => (128 + (y - 16) * 64 + 32, 1, 0),
            "underground" => (0, 1 + u16::from((x + y + z) % 7 == 0), 0),
            "caves" => (
                128 + ((x - 16).abs() + (y - 16).abs() + (z - 16).abs() - 12) * -64,
                1,
                0,
            ),
            "building" => (255, 0, 1 + (index.linear() % 512) as u16),
            _ => unreachable!(),
        };
        let density = density.clamp(0, 255) as u8;
        VoxelSample {
            natural: NaturalSample::new(
                NaturalId(if density < 128 { material } else { 0 }),
                density,
            )
            .expect("fixture 采样满足材料与密度不变量"),
            block: BlockId(block),
            ..VoxelSample::AIR
        }
    })
}
