//! Brick 编码、读取、编辑、整理与密度候选布局的定向基准。
//!
//! `palette_read` 的一次迭代为一个已编码值的读取，编辑项包含不可变候选复制，
//! 不与旧实验中原地可变对象的单次写入耗时混为同一测量。
//! `sparse_*` 仅为 Q17 的实验对照，不是第二套生产密度实现。
//!
//! Tracy 按需启用，默认构建不含它。使用 `--features tracy` 时，基准入口先装配
//! Tracy 订阅器并等待 collector 连接（最多 30 秒），再开始测量；生产函数的
//! Brick 采样/编码细分由 `profiling-detailed` 控制。

use divan::{Bencher, black_box};
use voxel::{
    BRICK_VOLUME, BlockId, BrickIndex, ChunkData, ChunkIndex, NaturalBrick, NaturalId,
    NaturalSample, PaletteBrick, VoxelSample,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "tracy")]
    {
        use std::time::{Duration, Instant};

        use tracing_subscriber::layer::SubscriberExt;

        let subscriber = tracing_subscriber::registry()
            .with(tracing_tracy::TracyLayer::new(TracyConfig::default()));
        tracing::subscriber::set_global_default(subscriber)?;

        let started = Instant::now();
        while !tracing_tracy::client::Client::is_connected() {
            if started.elapsed() >= Duration::from_secs(30) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "等待 Tracy collector 连接超过 30 秒",
                )
                .into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    divan::main();
    Ok(())
}

#[cfg(feature = "tracy")]
#[derive(Default)]
struct TracyConfig {
    formatter: tracing_subscriber::fmt::format::DefaultFields,
}

#[cfg(feature = "tracy")]
impl tracing_tracy::Config for TracyConfig {
    type Formatter = tracing_subscriber::fmt::format::DefaultFields;

    fn formatter(&self) -> &Self::Formatter {
        &self.formatter
    }

    fn stack_depth(&self, _metadata: &tracing::Metadata<'_>) -> u16 {
        0
    }

    fn format_fields_in_zone_name(&self) -> bool {
        false
    }
}

fn ids(kinds: u16) -> [BlockId; BRICK_VOLUME] {
    let mut values = [BlockId(0); BRICK_VOLUME];
    for (value, index) in values.iter_mut().zip(0_u16..) {
        *value = BlockId(index % kinds);
    }
    values
}

fn samples(details: usize) -> [NaturalSample; BRICK_VOLUME] {
    std::array::from_fn(|index| {
        NaturalSample::new(NaturalId(0), if index < details { 144 } else { 255 }).unwrap()
    })
}

#[divan::bench(args = [1, 2, 3, 5, 17, 128, 193, 255, 256, 512])]
fn palette_read(bencher: Bencher, kinds: u16) {
    let brick = PaletteBrick::from_array(&ids(kinds));
    let index = BrickIndex::new(273).unwrap();
    bencher.bench_local(|| black_box(&brick).get(black_box(index)));
}

#[divan::bench(args = [128, 129, 193, 255])]
fn direct_read_with_fewer_live_ids(bencher: Bencher, kinds: u16) {
    let original = PaletteBrick::from_array(&ids(256));
    let edits: Vec<_> = BrickIndex::all().zip(ids(kinds)).collect();
    // 不整理，使相同活编号集合保持 Direct，用同一生产读取路径比较阈值两侧。
    let brick = original.edited(&edits);
    let index = BrickIndex::new(273).unwrap();
    bencher.bench_local(|| black_box(&brick).get(black_box(index)));
}

#[divan::bench(args = [2, 5, 128, 193, 255, 256, 512])]
fn palette_encode(bencher: Bencher, kinds: u16) {
    #[cfg(feature = "tracy")]
    let _span =
        tracing::info_span!(target: "verdantor::profiling", "voxel.bench.palette_encode", kinds)
            .entered();
    let values = ids(kinds);
    bencher.bench_local(|| PaletteBrick::from_array(black_box(&values)));
}

#[divan::bench(args = [2, 128, 193, 255, 256, 512])]
fn palette_edit_copy(bencher: Bencher, kinds: u16) {
    let brick = PaletteBrick::from_array(&ids(kinds));
    let edits = [(BrickIndex::new(274).unwrap(), BlockId(1))];
    bencher.bench_local(|| black_box(&brick).edited(black_box(&edits)));
}

#[divan::bench(args = [128, 129, 193, 256])]
fn palette_compact(bencher: Bencher, live: u16) {
    let original = PaletteBrick::from_array(&ids(256));
    let edits: Vec<_> = BrickIndex::all().zip(ids(live)).collect();
    let brick = original.edited(&edits);
    bencher.bench_local(|| black_box(&brick).compacted());
}

#[divan::bench(args = [0, 1, 31, 256, 447, 448, 512])]
fn natural_decode(bencher: Bencher, details: usize) {
    let brick = NaturalBrick::from_array(&samples(details));
    let mut output = [NaturalSample::AIR; BRICK_VOLUME];
    bencher.bench_local(|| {
        black_box(&brick).decode_into(black_box(&mut output));
        black_box(&output);
    });
}

#[divan::bench(args = [1, 8, 31, 32, 128, 256, 448])]
fn natural_encode(bencher: Bencher, details: usize) {
    let values = samples(details);
    bencher.bench_local(|| NaturalBrick::from_array(black_box(&values)));
}

#[divan::bench(args = [1, 8, 31])]
fn bitmap_density_read(bencher: Bencher, details: usize) {
    let brick = NaturalBrick::from_array(&samples(details));
    let indices: Vec<_> = BrickIndex::all().collect();
    bencher.bench_local(|| {
        for index in &indices {
            black_box(brick.get(black_box(*index)));
        }
    });
}

#[divan::bench(args = [1, 8, 31])]
fn sparse_density_read(bencher: Bencher, details: u16) {
    // 两个独立数组保存 u16 位置和 u8 数值，实际载荷为 3N，不用有填充的元组。
    let positions: Vec<u16> = (0..details).collect();
    let values = vec![144_u8; usize::from(details)];
    bencher.bench_local(|| {
        for index in 0_u16..512 {
            let density = match black_box(&positions).binary_search(&black_box(index)) {
                Ok(rank) => values[rank],
                Err(_) => 255,
            };
            black_box(density);
        }
    });
}

#[divan::bench]
fn chunk_read(bencher: Bencher) {
    let chunk = terrain();
    let indices: Vec<_> = ChunkIndex::all().step_by(17).collect();
    bencher.bench_local(|| {
        for index in &indices {
            black_box(chunk.get(black_box(*index)));
        }
    });
}

#[divan::bench]
fn chunk_edit_copy(bencher: Bencher) {
    let chunk = terrain();
    let index = ChunkIndex::from_coords([16, 16, 16]).unwrap();
    bencher.bench_local(|| {
        let mut editor = black_box(&chunk).edit();
        editor.set_block(black_box(index), BlockId(1));
        editor.finish()
    });
}

#[divan::bench]
fn chunk_compact(bencher: Bencher) {
    let mut editor = terrain().edit();
    for index in ChunkIndex::all().step_by(97) {
        editor.set_block(index, BlockId(1));
    }
    let chunk = editor.finish();
    bencher.bench_local(|| black_box(&chunk).compacted([u64::MAX; 3]));
}

fn terrain() -> ChunkData {
    ChunkData::from_fn(|index| {
        let y = i32::from(index.coords()[1]);
        let density = u8::try_from((128 + (y - 16) * 64 + 32).clamp(0, 255)).unwrap();
        VoxelSample {
            natural: NaturalSample::new(NaturalId(u16::from(density < 128)), density).unwrap(),
            ..VoxelSample::AIR
        }
    })
}
