//! 坐标与 Chunk 持久键编码的基准。
//!
//! 每次测量处理 4096 个坐标或 Chunk 键，输入构造不计入被测循环。
//!
//! Tracy 按需启用，默认构建不含它。
//! 启用 `tracy` 后，入口装配固定名称的 Tracy 订阅器；测量时有界等待本机采集器连接。
//! `--test` 冒烟模式直接执行基准，保持无采集器环境下的启动验证。
//! 每项基准的整个测量过程是一个 span；输入构造仍按 Divan 原测量边界处理。
//!
//! 在另一终端先启动匹配版本的 `tracy-capture -a 127.0.0.1 -o target/key_encoding.tracy`，
//! 再运行 `cargo bench --locked -p space --features tracy`。30秒内未连接时明确失败。
//! 剖析运行用于归因，有额外开销；基准数值比较使用关闭 `tracy` 的构建。

use divan::{Bencher, black_box};
use space::{
    ChunkKey, SpaceId, WorldPos,
    key_encoding::{decode_chunk_key, decode_coord, encode_chunk_key, encode_coord},
};

const COORDS: i64 = 4096;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "tracy")]
    {
        use tracing_subscriber::layer::SubscriberExt;
        let subscriber = tracing_subscriber::registry()
            .with(tracing_tracy::TracyLayer::new(BenchConfig::default()));
        tracing::subscriber::set_global_default(subscriber)?;
        if !std::env::args_os().any(|argument| argument == "--test") {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while !tracing_tracy::client::Client::is_connected() {
                if std::time::Instant::now() >= deadline {
                    return Err("等待本机 Tracy 采集器连接超时".into());
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }
    divan::main();
    Ok(())
}

#[cfg(feature = "tracy")]
#[derive(Default)]
struct BenchConfig(tracing_subscriber::fmt::format::DefaultFields);

#[cfg(feature = "tracy")]
impl tracing_tracy::Config for BenchConfig {
    type Formatter = tracing_subscriber::fmt::format::DefaultFields;

    fn formatter(&self) -> &Self::Formatter {
        &self.0
    }

    fn stack_depth(&self, _metadata: &tracing::Metadata<'_>) -> u16 {
        0
    }

    fn format_fields_in_zone_name(&self) -> bool {
        false
    }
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
    #[cfg(feature = "tracy")]
    let _span =
        tracing::info_span!(target: "verdantor::profiling", "space.bench.encode_chunk").entered();
    bencher.with_inputs(chunk_keys).bench_local_refs(|keys| {
        for key in keys.iter() {
            black_box(encode_chunk_key(black_box(*key)));
        }
    });
}

#[divan::bench]
fn decode_chunk(bencher: Bencher) {
    #[cfg(feature = "tracy")]
    let _span =
        tracing::info_span!(target: "verdantor::profiling", "space.bench.decode_chunk").entered();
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
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "space.bench.encode").entered();
    bencher.with_inputs(coords).bench_local_refs(|coords| {
        for coord in coords.iter() {
            black_box(encode_coord(black_box(*coord)));
        }
    });
}

#[divan::bench]
fn decode(bencher: Bencher) {
    #[cfg(feature = "tracy")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "space.bench.decode").entered();
    bencher
        .with_inputs(|| coords().into_iter().map(encode_coord).collect::<Vec<_>>())
        .bench_local_refs(|encoded| {
            for bytes in encoded.iter() {
                black_box(decode_coord(black_box(*bytes)));
            }
        });
}
