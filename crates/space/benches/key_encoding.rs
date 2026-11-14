//! 坐标与 Chunk 持久键编码的基准。
//!
//! 每次测量处理 4096 个坐标或 Chunk 键，输入构造不计入被测循环。
//!
//! Tracy 按需启用，默认构建不含它。
//! 启用 `tracy` 功能后，入口装配 Tracy 订阅器，每项基准的整个测量过程是一个 span。
//! span 从进程启动起记录并暂存在内存中，Tracy 连接后取走。
//!
//! 在 Git Bash 中运行 `TRACY_NO_EXIT=1 cargo bench --locked -p space --features tracy`，
//! 测量结束后进程会等待采集。另一终端使用匹配版本的 Tracy 工具运行
//! `tracy-capture -a 127.0.0.1 -o target/key_encoding.tracy -s 2`，采集完成后进程退出。

use divan::{Bencher, black_box};
use space::{
    ChunkKey, SpaceId, WorldPos,
    key_encoding::{decode_chunk_key, decode_coord, encode_chunk_key, encode_coord},
};

const COORDS: i64 = 4096;

fn main() {
    #[cfg(feature = "tracy")]
    install_tracy();
    divan::main();
}

#[cfg(feature = "tracy")]
fn install_tracy() {
    use tracing_subscriber::layer::SubscriberExt;

    let subscriber = tracing_subscriber::registry().with(tracing_tracy::TracyLayer::default());
    tracing::subscriber::set_global_default(subscriber).expect("基准入口只装配一次订阅器");
}

fn coords() -> Vec<i64> {
    // 固定的乘法步长让输入覆盖正负两侧，并且每次运行相同。
    (0..COORDS)
        .map(|index| index.wrapping_mul(0x9e37_79b9_7f4a_7c15_u64.cast_signed()))
        .collect()
}

fn chunk_keys() -> Vec<ChunkKey> {
    coords()
        .into_iter()
        .map(|value| {
            ChunkKey::containing(WorldPos::new(
                SpaceId(1),
                [value, value.rotate_left(21), value.rotate_left(42)],
            ))
        })
        .collect()
}

#[divan::bench]
fn encode_chunk(bencher: Bencher) {
    let _span = tracing::info_span!("encode_chunk").entered();
    bencher.with_inputs(chunk_keys).bench_local_refs(|keys| {
        for key in keys.iter() {
            black_box(encode_chunk_key(black_box(*key)));
        }
    });
}

#[divan::bench]
fn decode_chunk(bencher: Bencher) {
    let _span = tracing::info_span!("decode_chunk").entered();
    bencher
        .with_inputs(|| {
            chunk_keys()
                .into_iter()
                .map(encode_chunk_key)
                .collect::<Vec<_>>()
        })
        .bench_local_refs(|encoded| {
            for bytes in encoded.iter() {
                let _ = black_box(decode_chunk_key(black_box(*bytes)));
            }
        });
}

#[divan::bench]
fn encode(bencher: Bencher) {
    let _span = tracing::info_span!("encode").entered();
    bencher.with_inputs(coords).bench_local_refs(|coords| {
        for coord in coords.iter() {
            black_box(encode_coord(black_box(*coord)));
        }
    });
}

#[divan::bench]
fn decode(bencher: Bencher) {
    let _span = tracing::info_span!("decode").entered();
    bencher
        .with_inputs(|| coords().into_iter().map(encode_coord).collect::<Vec<_>>())
        .bench_local_refs(|encoded| {
            for bytes in encoded.iter() {
                black_box(decode_coord(black_box(*bytes)));
            }
        });
}
