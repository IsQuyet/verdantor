//! 确认目录的根克隆、步行范围更新、相同键查询与完整枚举成本。
//!
//! 半径 288、480 格的三轴目录由 Chunk 边长推导，当前分别为 19³、31³ 个键。
//! 条目使用真实快照、安装凭据与冻结观察切点，输入和 revision 均在计时外建立。
//! 两类容器共享同一 `RandomState` 种子，clone 与移动测量均包含候选目录析构。

use std::{
    collections::{HashMap, HashSet, hash_map::RandomState},
    sync::{Arc, OnceLock},
};

use content::{ContentChunk, compile};
use divan::{Bencher, black_box};
use space::{CHUNK_EDGE, ChunkKey, SpaceId};
use voxel::{ChunkData, VoxelSample};
use world_state::{
    ChunkRevisionId, ChunkSnapshot, CommitPoint, GenerationId, RunEpoch, WorldId, WorldRun,
};

const PRIMARY_RADIUS_VOXELS: i64 = 288;
const LARGE_RADIUS_VOXELS: i64 = 480;
const SCALES: [i64; 2] = [PRIMARY_RADIUS_VOXELS, LARGE_RADIUS_VOXELS];
const MOVES: [Move; 3] = [Move::PrimarySingle, Move::PrimaryFace, Move::LargeFace];

#[derive(Debug, Clone, Copy)]
enum Move {
    PrimarySingle,
    PrimaryFace,
    LargeFace,
}

impl Move {
    fn radius(self) -> i64 {
        match self {
            Self::PrimarySingle | Self::PrimaryFace => PRIMARY_RADIUS_VOXELS,
            Self::LargeFace => LARGE_RADIUS_VOXELS,
        }
    }
}

#[derive(Clone)]
struct HeldEntry {
    snapshot: ChunkSnapshot,
    revision: ChunkRevisionId,
    frozen_observed: CommitPoint,
}

struct Inputs {
    std_held: HashMap<ChunkKey, HeldEntry>,
    std_maintained: HashSet<ChunkKey>,
    persistent_held: imbl::HashMap<ChunkKey, HeldEntry>,
    persistent_maintained: imbl::HashSet<ChunkKey>,
    keys: Vec<ChunkKey>,
    entering: Vec<(ChunkKey, HeldEntry)>,
    exiting: Vec<ChunkKey>,
}

fn main() -> Result<(), std::io::Error> {
    eprintln!(
        "目录条目大小：HeldEntry={} B，ChunkSnapshot={} B",
        size_of::<HeldEntry>(),
        size_of::<ChunkSnapshot>(),
    );
    #[cfg(feature = "tracy")]
    {
        use std::time::{Duration, Instant};
        use tracing_subscriber::layer::SubscriberExt;

        let subscriber = tracing_subscriber::registry()
            .with(tracing_tracy::TracyLayer::new(TracyConfig::default()));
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
    }
    #[cfg(feature = "tracy")]
    let _benchmark_span =
        tracing::info_span!(target: "verdantor::profiling", "replica.bench.directory").entered();
    divan::main();
    Ok(())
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

fn hasher() -> RandomState {
    static HASHER: OnceLock<RandomState> = OnceLock::new();
    HASHER.get_or_init(RandomState::new).clone()
}

fn key(x: i64, y: i64, z: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, y, z]).unwrap()
}

fn entry(key: ChunkKey, data: &ContentChunk) -> HeldEntry {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let snapshot = ChunkSnapshot::baseline(
        run,
        key,
        GenerationId::from_hash(blake3::hash(b"replica-directory-benchmark")),
        data.clone(),
    );
    HeldEntry {
        revision: snapshot.revision_id(),
        snapshot,
        frozen_observed: CommitPoint::baseline(run),
    }
}

fn inputs(radius_voxels: i64, single: bool) -> Inputs {
    let radius = (radius_voxels + CHUNK_EDGE - 1) / CHUNK_EDGE;
    let edge = radius * 2 + 1;
    let data = ContentChunk::new(
        Arc::new(compile(&[]).unwrap()),
        ChunkData::uniform(VoxelSample::AIR),
    )
    .unwrap();
    let mut keys = Vec::new();
    let mut entering = Vec::new();
    let mut exiting = Vec::new();
    for y in -radius..=radius {
        for z in -radius..=radius {
            if !single || (y == 0 && z == 0) {
                exiting.push(key(-radius, y, z));
                let entering_key = key(radius + 1, y, z);
                entering.push((entering_key, entry(entering_key, &data)));
            }
            for x in -radius..=radius {
                keys.push(key(x, y, z));
            }
        }
    }
    assert_eq!(i64::try_from(keys.len()).unwrap(), edge.pow(3));
    assert_eq!(
        i64::try_from(entering.len()).unwrap(),
        if single { 1 } else { edge.pow(2) }
    );
    assert_eq!(entering.len(), exiting.len());
    let mut std_held = HashMap::with_hasher(hasher());
    let mut std_maintained = HashSet::with_hasher(hasher());
    let mut persistent_held = imbl::HashMap::with_hasher(hasher());
    let mut persistent_maintained = imbl::HashSet::with_hasher(hasher());
    for &key in &keys {
        let entry = entry(key, &data);
        std_held.insert(key, entry.clone());
        persistent_held.insert(key, entry);
        std_maintained.insert(key);
        persistent_maintained.insert(key);
    }
    assert_eq!(std_held.len(), persistent_held.len());
    assert_eq!(std_maintained.len(), persistent_maintained.len());
    for &key in &keys {
        assert!(persistent_maintained.contains(&key));
        assert_eq!(std_held[&key].revision, persistent_held[&key].revision);
        assert_eq!(
            std_held[&key].snapshot.key(),
            persistent_held[&key].snapshot.key()
        );
    }
    Inputs {
        std_held,
        std_maintained,
        persistent_held,
        persistent_maintained,
        keys,
        entering,
        exiting,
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

struct CacheInputs {
    directory: Inputs,
    reentering: Vec<(ChunkKey, HeldEntry)>,
    exit_cut: CommitPoint,
}

type StdDirectory = (HashMap<ChunkKey, HeldEntry>, HashSet<ChunkKey>);
type PersistentDirectory = (imbl::HashMap<ChunkKey, HeldEntry>, imbl::HashSet<ChunkKey>);

fn cache_inputs(scenario: Move) -> CacheInputs {
    let directory = inputs(scenario.radius(), matches!(scenario, Move::PrimarySingle));
    let run = directory.std_held[&directory.keys[0]].frozen_observed.run();
    let exit_cut = CommitPoint::new(run, world_state::CommitSeq::new(4));
    let reentry_cut = CommitPoint::new(run, world_state::CommitSeq::new(9));
    let reentering = directory
        .exiting
        .iter()
        .map(|&key| {
            let mut entry = directory.std_held[&key].clone();
            entry.frozen_observed = reentry_cut;
            (key, entry)
        })
        .collect();
    CacheInputs {
        directory,
        reentering,
        exit_cut,
    }
}

fn std_cache_roundtrip(inputs: &CacheInputs) -> (StdDirectory, StdDirectory) {
    let mut exited = (
        inputs.directory.std_held.clone(),
        inputs.directory.std_maintained.clone(),
    );
    for key in &inputs.directory.exiting {
        exited.0.get_mut(key).unwrap().frozen_observed = inputs.exit_cut;
        exited.1.remove(key);
    }
    let mut reentered = exited.clone();
    for (key, entry) in &inputs.reentering {
        reentered.0.insert(*key, entry.clone());
        reentered.1.insert(*key);
    }
    (exited, reentered)
}

fn persistent_cache_roundtrip(inputs: &CacheInputs) -> (PersistentDirectory, PersistentDirectory) {
    let mut exited = (
        inputs.directory.persistent_held.clone(),
        inputs.directory.persistent_maintained.clone(),
    );
    for key in &inputs.directory.exiting {
        exited.0.get_mut(key).unwrap().frozen_observed = inputs.exit_cut;
        exited.1.remove(key);
    }
    let mut reentered = exited.clone();
    for (key, entry) in &inputs.reentering {
        reentered.0.insert(*key, entry.clone());
        reentered.1.insert(*key);
    }
    (exited, reentered)
}

fn check_cache_roundtrip(inputs: &CacheInputs) {
    let (std_exited, std_reentered) = std_cache_roundtrip(inputs);
    let (persistent_exited, persistent_reentered) = persistent_cache_roundtrip(inputs);
    let held_count = inputs.directory.keys.len();
    let exited_count = held_count - inputs.directory.exiting.len();
    assert_eq!(
        (std_exited.0.len(), std_exited.1.len()),
        (held_count, exited_count)
    );
    assert_eq!(
        (persistent_exited.0.len(), persistent_exited.1.len()),
        (held_count, exited_count)
    );
    assert_eq!(
        (std_reentered.0.len(), std_reentered.1.len()),
        (held_count, held_count)
    );
    assert_eq!(
        (persistent_reentered.0.len(), persistent_reentered.1.len()),
        (held_count, held_count)
    );
    for &key in &inputs.directory.keys {
        let expected = &inputs.directory.std_held[&key];
        assert_eq!(std_exited.0[&key].snapshot.key(), key);
        assert_eq!(persistent_exited.0[&key].snapshot.key(), key);
        assert_eq!(std_exited.0[&key].revision, expected.revision);
        assert_eq!(persistent_exited.0[&key].revision, expected.revision);
        if std_exited.1.contains(&key) {
            assert!(persistent_exited.1.contains(&key));
            assert_eq!(std_exited.0[&key].frozen_observed, expected.frozen_observed);
            assert_eq!(
                persistent_exited.0[&key].frozen_observed,
                expected.frozen_observed
            );
            assert_eq!(
                std_reentered.0[&key].frozen_observed,
                expected.frozen_observed
            );
            assert_eq!(
                persistent_reentered.0[&key].frozen_observed,
                expected.frozen_observed
            );
        }
    }
    for &key in &inputs.directory.exiting {
        assert!(!std_exited.1.contains(&key));
        assert!(!persistent_exited.1.contains(&key));
        assert_eq!(std_exited.0[&key].frozen_observed, inputs.exit_cut);
        assert_eq!(persistent_exited.0[&key].frozen_observed, inputs.exit_cut);
    }
    for (key, expected) in &inputs.reentering {
        assert!(std_reentered.1.contains(key));
        assert!(persistent_reentered.1.contains(key));
        assert_eq!(std_reentered.0[key].snapshot.key(), *key);
        assert_eq!(persistent_reentered.0[key].snapshot.key(), *key);
        assert_eq!(std_reentered.0[key].revision, expected.revision);
        assert_eq!(persistent_reentered.0[key].revision, expected.revision);
        assert_eq!(
            std_reentered.0[key].frozen_observed,
            expected.frozen_observed
        );
        assert_eq!(
            persistent_reentered.0[key].frozen_observed,
            expected.frozen_observed
        );
        assert!(inputs.directory.std_maintained.contains(key));
        assert!(inputs.directory.persistent_maintained.contains(key));
        assert_eq!(
            inputs.directory.std_held[key].frozen_observed.seq().value(),
            0
        );
        assert_eq!(
            inputs.directory.persistent_held[key]
                .frozen_observed
                .seq()
                .value(),
            0
        );
    }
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

fn replacement(inputs: &Inputs) -> (ChunkKey, HeldEntry) {
    let key = inputs.keys[inputs.keys.len() / 2];
    let mut entry = inputs.std_held[&key].clone();
    entry.frozen_observed =
        CommitPoint::new(entry.frozen_observed.run(), world_state::CommitSeq::new(9));
    (key, entry)
}

fn std_replace(inputs: &Inputs, key: ChunkKey, entry: &HeldEntry) -> StdDirectory {
    let mut directory = (inputs.std_held.clone(), inputs.std_maintained.clone());
    directory.0.insert(key, entry.clone());
    directory
}

fn persistent_replace(inputs: &Inputs, key: ChunkKey, entry: &HeldEntry) -> PersistentDirectory {
    let mut directory = (
        inputs.persistent_held.clone(),
        inputs.persistent_maintained.clone(),
    );
    directory.0.insert(key, entry.clone());
    directory
}

fn check_replacement(inputs: &Inputs, key: ChunkKey, entry: &HeldEntry) {
    let std = std_replace(inputs, key, entry);
    let persistent = persistent_replace(inputs, key, entry);
    assert_eq!(
        (std.0.len(), std.1.len()),
        (inputs.keys.len(), inputs.keys.len())
    );
    assert_eq!(
        (persistent.0.len(), persistent.1.len()),
        (inputs.keys.len(), inputs.keys.len())
    );
    assert!(persistent.1.ptr_eq(&inputs.persistent_maintained));
    for &candidate in &inputs.keys {
        let expected = if candidate == key {
            entry
        } else {
            &inputs.std_held[&candidate]
        };
        assert!(std.1.contains(&candidate));
        assert!(persistent.1.contains(&candidate));
        assert_eq!(std.0[&candidate].snapshot.key(), candidate);
        assert_eq!(persistent.0[&candidate].snapshot.key(), candidate);
        assert_eq!(std.0[&candidate].revision, expected.revision);
        assert_eq!(persistent.0[&candidate].revision, expected.revision);
        assert_eq!(std.0[&candidate].frozen_observed, expected.frozen_observed);
        assert_eq!(
            persistent.0[&candidate].frozen_observed,
            expected.frozen_observed
        );
    }
    assert_eq!(inputs.std_held[&key].frozen_observed.seq().value(), 0);
    assert_eq!(
        inputs.persistent_held[&key].frozen_observed.seq().value(),
        0
    );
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
