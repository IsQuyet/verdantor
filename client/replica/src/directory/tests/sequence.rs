use std::{
    collections::{HashMap as ModelMap, HashSet as ModelSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use content::{ContentChunk, compile};
use net::HoldingEntry;
use proptest::prelude::*;
use space::ChunkKey;
use voxel::{ChunkData, VoxelSample};
use world_state::{ChunkRevisionId, ChunkSnapshot, CommitPoint};

use super::super::confirmed::ConfirmedDirectory;
use super::fixtures::{at, key, snapshots};
use crate::{ExitPolicy, ReplicaError};

#[derive(Clone)]
struct ModelHeld {
    snapshot: ChunkSnapshot,
    revision: ChunkRevisionId,
    observed: CommitPoint,
}

// oracle 独立遍历事实，不调用生产计费函数，也不复用冻结切点的派生算法。
fn check_model(
    directory: &ConfirmedDirectory,
    held: &ModelMap<ChunkKey, ModelHeld>,
    maintained: &ModelSet<ChunkKey>,
    cut: CommitPoint,
) {
    let bytes = held
        .values()
        .map(|held| held.snapshot.payload_bytes() + size_of::<ChunkRevisionId>())
        .sum::<usize>();
    let visible = held.keys().filter(|key| maintained.contains(key)).count();
    assert_eq!(directory.held_bytes, bytes);
    assert_eq!(directory.len(), visible);
    assert_eq!(directory.held_len(), held.len());
    assert_eq!(directory.visible().count(), visible);
    assert_eq!(directory.maintained.len(), maintained.len());
    for x in 0..12 {
        let key = key(x);
        assert_eq!(directory.maintains(key), maintained.contains(&key));
        assert_eq!(
            directory.observed_at(key, cut),
            held.get(&key).map(|held| held.observed)
        );
        assert_eq!(
            directory.held(key).map(|held| held.revision),
            held.get(&key).map(|held| held.revision),
        );
        if let Some(expected) = held.get(&key) {
            let actual = &directory.held(key).unwrap().snapshot;
            assert_eq!(actual.key(), expected.snapshot.key());
            assert_eq!(actual.generation(), expected.snapshot.generation());
            assert_eq!(actual.changed_at(), expected.snapshot.changed_at());
            assert_eq!(
                actual.column_versions(),
                expected.snapshot.column_versions()
            );
            assert_eq!(actual.brick_changes(), expected.snapshot.brick_changes());
            assert_eq!(
                actual.data().content().id(),
                expected.snapshot.data().content().id()
            );
            for column in [
                voxel::ColumnKind::Natural,
                voxel::ColumnKind::Block,
                voxel::ColumnKind::Liquid,
            ] {
                assert!(
                    actual
                        .data()
                        .data()
                        .shares_column(expected.snapshot.data().data(), column)
                );
            }
        }
    }
}

fn check_sequences(operations: &[(u8, u8, bool)]) {
    // 每个键、每种载荷只在构造时计算一次身份，序列检查不重复验证域哈希。
    let sources = snapshots(2);
    let snapshots = (0..12)
        .map(|x| {
            std::array::from_fn::<_, 2, _>(|variant| {
                let source = &sources[variant];
                let snapshot = ChunkSnapshot::baseline(
                    at(0).run(),
                    key(x),
                    source.generation(),
                    source.data().clone(),
                );
                let revision = snapshot.revision_id();
                (snapshot, revision)
            })
        })
        .collect::<Vec<_>>();
    let mut directory = ConfirmedDirectory::default();
    let mut held = ModelMap::new();
    let mut maintained = ModelSet::new();
    let mut sequence = 0;
    for &(operation, x, mixed) in operations {
        let previous = directory.clone();
        let previous_held = held.clone();
        let previous_maintained = maintained.clone();
        let previous_cut = at(sequence);
        let key = key(i64::from(x));
        match operation {
            0 => {
                let (snapshot, revision) = &snapshots[usize::from(x)][usize::from(mixed)];
                directory
                    .install(snapshot.clone(), *revision, at(sequence))
                    .unwrap();
                held.insert(
                    key,
                    ModelHeld {
                        snapshot: snapshot.clone(),
                        revision: *revision,
                        observed: at(sequence),
                    },
                );
                maintained.insert(key);
            }
            1 | 2 => {
                let policy = if operation == 1 {
                    ExitPolicy::Cache
                } else {
                    ExitPolicy::Discard
                };
                let result = directory.exit(key, at(sequence), policy);
                if maintained.remove(&key) {
                    let discarded = operation == 2 && held.remove(&key).is_some();
                    assert_eq!(result, Ok(discarded));
                } else {
                    assert_eq!(result, Err(ReplicaError::BaseMismatch));
                    assert!(directory.shares_held_root(&previous));
                    assert!(directory.shares_maintained_root(&previous));
                }
            }
            3 => {
                let expected = held.remove(&key).is_some();
                assert_eq!(directory.discard(key), Ok(expected));
                assert!(directory.shares_maintained_root(&previous));
            }
            _ => {
                sequence += 1;
                for (key, held) in &mut held {
                    if maintained.contains(key) {
                        held.observed = at(sequence);
                    }
                }
                assert!(directory.shares_held_root(&previous));
                assert!(directory.shares_maintained_root(&previous));
            }
        }
        check_model(&directory, &held, &maintained, at(sequence));
        check_model(
            &previous,
            &previous_held,
            &previous_maintained,
            previous_cut,
        );
    }
}

proptest! {
    // 安装、替换、缓存退出、实际丢弃和组切点前进始终符合独立全重算模型。
    #[test]
    fn directory_sequences_match_full_recomputation(
        operations in prop::collection::vec((0_u8..5, 0_u8..12, any::<bool>()), 1..160),
    ) {
        check_sequences(&operations);
    }
}

// 大目录克隆不克隆 HeldChunk，小写入仅触发共享路径上的值克隆。
#[test]
fn large_shared_directory_clones_only_changed_paths() {
    let snapshots = snapshots(4096);
    let counter = Arc::new(AtomicUsize::new(0));
    let mut directory = ConfirmedDirectory::default();
    for snapshot in &snapshots {
        directory
            .install(snapshot.clone(), snapshot.revision_id(), at(0))
            .unwrap();
        directory
            .chunks
            .get_mut(&snapshot.key())
            .unwrap()
            .clone_count = Some(Arc::clone(&counter));
    }
    counter.store(0, Ordering::Relaxed);
    let mut updated = directory.clone();
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    assert!(updated.shares_held_root(&directory));
    assert!(updated.shares_maintained_root(&directory));
    updated
        .install(snapshots[0].clone(), snapshots[0].revision_id(), at(1))
        .unwrap();
    let cloned = counter.load(Ordering::Relaxed);
    assert!(
        cloned > 0 && cloned < snapshots.len() / 8,
        "克隆值数 {cloned}"
    );
    assert!(!updated.shares_held_root(&directory));
    assert!(updated.shares_maintained_root(&directory));
    assert_eq!(directory.observed_at(key(0), at(0)), Some(at(0)));
    counter.store(0, Ordering::Relaxed);
    let mut discarded = directory.clone();
    assert_eq!(discarded.discard(key(1)), Ok(true));
    let cloned = counter.load(Ordering::Relaxed);
    assert!(
        cloned > 0 && cloned < snapshots.len() / 8,
        "克隆值数 {cloned}"
    );
    assert!(!discarded.shares_held_root(&directory));
    assert!(discarded.shares_maintained_root(&directory));
    assert_eq!(discarded.held_len(), snapshots.len() - 1);
    assert_eq!(discarded.len(), snapshots.len() - 1);
    assert!(discarded.maintains(key(1)));
    assert!(directory.held(key(1)).is_some());
    assert_eq!(discarded.discard(key(1)), Ok(false));
    assert_eq!(discarded.len(), snapshots.len() - 1);
}

// 替换费用按减旧加新增量更新，checked 失败前目录事实与共享根均不变。
#[test]
fn checked_accounting_failure_preserves_directory_and_roots() {
    let snapshots = snapshots(2);
    let mut directory = ConfirmedDirectory::default();
    directory
        .install(snapshots[0].clone(), snapshots[0].revision_id(), at(0))
        .unwrap();
    directory.held_bytes = usize::MAX;
    let previous = directory.clone();
    assert_eq!(
        directory.install(snapshots[1].clone(), snapshots[1].revision_id(), at(1)),
        Err(ReplicaError::Capacity),
    );
    assert_eq!(directory.held_bytes, usize::MAX);
    assert_eq!(directory.len(), 1);
    assert!(directory.shares_held_root(&previous));
    assert!(directory.shares_maintained_root(&previous));
    directory.held_bytes = 0;
    let previous = directory.clone();
    assert_eq!(directory.discard(key(0)), Err(ReplicaError::Capacity));
    assert_eq!(
        directory.exit(key(0), at(1), ExitPolicy::Discard),
        Err(ReplicaError::Capacity)
    );
    assert!(directory.shares_held_root(&previous));
    assert!(directory.shares_maintained_root(&previous));
    assert_eq!(directory.len(), 1);
}

// 拥有迭代器创建只共享H/M根，预算逐项消费时才克隆叶，原确认目录继续持有M。
#[test]
fn owned_holding_iterator_shares_roots_before_incremental_projection() {
    let snapshots = snapshots(3);
    let mut directory = ConfirmedDirectory::default();
    for snapshot in snapshots {
        let revision = snapshot.revision_id();
        directory.install(snapshot, revision, at(0)).unwrap();
    }
    let counter = Arc::new(AtomicUsize::new(0));
    for (_, held) in directory.chunks.iter_mut() {
        held.clone_count = Some(Arc::clone(&counter));
    }
    let mut entries = directory.holding_entries(at(4));
    assert!(entries.maintained.ptr_eq(&directory.maintained));
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    assert_eq!(entries.len(), 3);
    assert_eq!(entries.next().unwrap().observed, at(4));
    assert!(counter.load(Ordering::Relaxed) > 0);
    assert_eq!(entries.len(), 2);
    assert_eq!(directory.held_len(), 3);
    drop(entries);
    assert_eq!(directory.len(), 3);
}

// 持有元数据沿用安装时凭据，载荷故障不会把重新计算的版本写回事实账。
#[test]
fn holding_metadata_uses_the_installed_revision_after_payload_corruption() {
    let original = snapshots(1).pop().unwrap();
    let revision = original.revision_id();
    let mut directory = ConfirmedDirectory::default();
    directory
        .install(original.clone(), revision, at(0))
        .unwrap();
    let corrupted = ChunkSnapshot::baseline(
        at(0).run(),
        key(0),
        original.generation(),
        ContentChunk::new(
            Arc::new(compile(&[]).unwrap()),
            ChunkData::uniform(VoxelSample::AIR),
        )
        .unwrap(),
    );
    assert_ne!(corrupted.revision_id(), revision);
    directory.corrupt_payload(corrupted);
    assert_eq!(
        directory.holdings(at(3)).collect::<Vec<_>>(),
        vec![HoldingEntry {
            key: key(0),
            revision,
            observed: at(3)
        }]
    );
    directory.exit(key(0), at(3), ExitPolicy::Cache).unwrap();
    assert_eq!(directory.holdings(at(9)).next().unwrap().observed, at(3));
}
