//! 确认目录的根克隆、步行范围更新、相同键查询与完整枚举成本。
//!
//! 半径 288、480 格的三轴目录由 Chunk 边长推导，当前分别为 19³、31³ 个键。
//! 条目使用真实快照、安装凭据与冻结观察切点，输入和 revision 均在计时外建立。
//! 两类容器共享同一 `RandomState` 种子，clone 与移动测量均包含候选目录析构。

mod cache;
mod inputs;

use divan::{Bencher, black_box};

use self::{
    cache::{
        cache_inputs, check_cache_roundtrip, check_replacement, persistent_cache_roundtrip,
        persistent_replace, replacement, std_cache_roundtrip, std_replace,
    },
    inputs::{HeldEntry, MOVES, Move, PRIMARY_RADIUS_VOXELS, SCALES, inputs},
};

#[cfg(not(feature = "tracy"))]
fn main() {
    report_sizes();
    divan::main();
}

#[cfg(feature = "tracy")]
fn main() -> Result<(), std::io::Error> {
    use std::time::{Duration, Instant};
    use tracing_subscriber::layer::SubscriberExt;

    report_sizes();
    let subscriber =
        tracing_subscriber::registry().with(tracing_tracy::TracyLayer::new(TracyConfig::default()));
    tracing::subscriber::set_global_default(subscriber)
        .map_err(|_| std::io::Error::other("副本基准的剖析订阅器已被安装"))?;
    let started = Instant::now();
    while !tracing_tracy::client::Client::is_connected() {
        if started.elapsed() >= Duration::from_secs(30) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "等待本机 Tracy 采集器连接超过 30 秒",
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let _benchmark_span =
        tracing::info_span!(target: "verdantor::profiling", "replica.bench.directory").entered();
    divan::main();
    Ok(())
}

fn report_sizes() {
    eprintln!(
        "目录条目大小：HeldEntry={} B，ChunkSnapshot={} B",
        size_of::<HeldEntry>(),
        size_of::<world_state::ChunkSnapshot>(),
    );
}

#[cfg(feature = "tracy")]
#[derive(Default)]
struct TracyConfig {
    fields: tracing_subscriber::fmt::format::DefaultFields,
}

#[cfg(feature = "tracy")]
impl tracing_tracy::Config for TracyConfig {
    type Formatter = tracing_subscriber::fmt::format::DefaultFields;

    fn formatter(&self) -> &Self::Formatter {
        &self.fields
    }

    fn format_fields_in_zone_name(&self) -> bool {
        false
    }

    fn stack_depth(&self, _metadata: &tracing::Metadata<'_>) -> u16 {
        0
    }
}

#[divan::bench(args = SCALES)]
fn std_clone(bencher: Bencher, radius_voxels: i64) {
    let inputs = inputs(radius_voxels, false);
    bencher.bench_local(|| {
        drop(black_box((
            inputs.std_held.clone(),
            inputs.std_maintained.clone(),
        )));
    });
}

#[divan::bench(args = SCALES)]
fn persistent_clone(bencher: Bencher, radius_voxels: i64) {
    let inputs = inputs(radius_voxels, false);
    bencher.bench_local(|| {
        drop(black_box((
            inputs.persistent_held.clone(),
            inputs.persistent_maintained.clone(),
        )));
    });
}

#[divan::bench(args = MOVES)]
fn std_clone_and_move(bencher: Bencher, scenario: Move) {
    let inputs = inputs(scenario.radius(), matches!(scenario, Move::PrimarySingle));
    bencher.bench_local(|| {
        let mut held = inputs.std_held.clone();
        let mut maintained = inputs.std_maintained.clone();
        for key in &inputs.exiting {
            held.remove(key);
            maintained.remove(key);
        }
        for (key, entry) in &inputs.entering {
            held.insert(*key, entry.clone());
            maintained.insert(*key);
        }
        drop(black_box((held, maintained)));
    });
}

#[divan::bench(args = MOVES)]
fn persistent_clone_and_move(bencher: Bencher, scenario: Move) {
    let inputs = inputs(scenario.radius(), matches!(scenario, Move::PrimarySingle));
    bencher.bench_local(|| {
        let mut held = inputs.persistent_held.clone();
        let mut maintained = inputs.persistent_maintained.clone();
        for key in &inputs.exiting {
            held.remove(key);
            maintained.remove(key);
        }
        for (key, entry) in &inputs.entering {
            held.insert(*key, entry.clone());
            maintained.insert(*key);
        }
        drop(black_box((held, maintained)));
    });
}

#[divan::bench(args = MOVES)]
fn std_cache_exit_and_reenter(bencher: Bencher, scenario: Move) {
    let inputs = cache_inputs(scenario);
    check_cache_roundtrip(&inputs);
    bencher.bench_local(|| {
        drop(black_box(std_cache_roundtrip(&inputs)));
    });
}

#[divan::bench(args = MOVES)]
fn persistent_cache_exit_and_reenter(bencher: Bencher, scenario: Move) {
    let inputs = cache_inputs(scenario);
    check_cache_roundtrip(&inputs);
    bencher.bench_local(|| {
        drop(black_box(persistent_cache_roundtrip(&inputs)));
    });
}

// 同载荷与 revision 的单个已有键重新安装，只推进安装时的观察凭据，M 保持。
#[divan::bench(args = SCALES)]
fn std_replace_existing(bencher: Bencher, radius_voxels: i64) {
    let inputs = inputs(radius_voxels, false);
    let (key, entry) = replacement(&inputs);
    check_replacement(&inputs, key, &entry);
    bencher.bench_local(|| {
        drop(black_box(std_replace(&inputs, key, &entry)));
    });
}

#[divan::bench(args = SCALES)]
fn persistent_replace_existing(bencher: Bencher, radius_voxels: i64) {
    let inputs = inputs(radius_voxels, false);
    let (key, entry) = replacement(&inputs);
    check_replacement(&inputs, key, &entry);
    bencher.bench_local(|| {
        drop(black_box(persistent_replace(&inputs, key, &entry)));
    });
}

#[divan::bench]
fn std_lookup(bencher: Bencher) {
    let inputs = inputs(PRIMARY_RADIUS_VOXELS, false);
    bencher.bench_local(|| {
        for key in &inputs.keys {
            black_box(inputs.std_maintained.contains(black_box(key)));
            black_box(inputs.std_held.get(black_box(key)));
        }
    });
}

#[divan::bench]
fn persistent_lookup(bencher: Bencher) {
    let inputs = inputs(PRIMARY_RADIUS_VOXELS, false);
    bencher.bench_local(|| {
        for key in &inputs.keys {
            black_box(inputs.persistent_maintained.contains(black_box(key)));
            black_box(inputs.persistent_held.get(black_box(key)));
        }
    });
}

#[divan::bench]
fn std_enumerate(bencher: Bencher) {
    let inputs = inputs(PRIMARY_RADIUS_VOXELS, false);
    bencher.bench_local(|| {
        for (key, held) in &inputs.std_held {
            if inputs.std_maintained.contains(key) {
                black_box((&held.snapshot, held.revision, held.frozen_observed));
            }
        }
    });
}

#[divan::bench]
fn persistent_enumerate(bencher: Bencher) {
    let inputs = inputs(PRIMARY_RADIUS_VOXELS, false);
    bencher.bench_local(|| {
        for (key, held) in &inputs.persistent_held {
            if inputs.persistent_maintained.contains(key) {
                black_box((&held.snapshot, held.revision, held.frozen_observed));
            }
        }
    });
}
