//! 输出 M2 固定数据集的单快照可达内存，不估计分配器元数据与跨快照总驻留。

use voxel::{BlockId, ChunkData, NaturalId, NaturalSample, VoxelSample};

fn main() {
    println!("fixture,inline_bytes,heap_bytes,total_bytes,natural_voxels,block_voxels");
    for name in [
        "air",
        "rock",
        "flat",
        "underground_materials",
        "caves",
        "building",
    ] {
        let data = fixture(name);
        let usage = data.memory_usage();
        let summary = data.summary();
        println!(
            "{name},{},{},{},{},{}",
            usage.inline_bytes,
            usage.heap_bytes,
            usage.total_bytes(),
            summary.0[0].occupied_voxels,
            summary.0[1].occupied_voxels
        );
    }
}

fn fixture(name: &str) -> ChunkData {
    ChunkData::from_fn(|index| {
        let [x, y, z] = index.coords().map(i32::from);
        let (density, material, block) = match name {
            "air" => (255, 0, 0),
            "rock" => (0, 1, 0),
            "flat" => (128 + (y - 16) * 64 + 32, 1, 0),
            "underground_materials" => (0, 1 + u16::from((x + y + z) % 7 == 0), 0),
            "caves" => (
                128 + ((x - 16).abs() + (y - 16).abs() + (z - 16).abs() - 12) * -64,
                1,
                0,
            ),
            "building" => (255, 0, 1 + u16::try_from(index.linear() % 512).unwrap()),
            _ => unreachable!("固定的诊断数据集"),
        };
        let density = u8::try_from(density.clamp(0, 255)).unwrap();
        VoxelSample {
            natural: NaturalSample::new(
                NaturalId(if density < 128 { material } else { 0 }),
                density,
            )
            .unwrap(),
            block: BlockId(block),
            ..VoxelSample::AIR
        }
    })
}
