//! 确认视图变化交接的完整性、边界与采用责任。

use std::{
    collections::HashSet,
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

use content::ContentChunk;
use net::{BatchChange, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId};
use replica::{AdoptOutcome, Replica, ReplicaError, ReplicaLimits, ViewChangeScope};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{BrickChanges, ChunkSnapshot, ChunkUpdate, ColumnVersion, GenerationId};

use super::fixtures::{approval, at, batch, content, count, key, run};

fn subscription(serial: u64) -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::new(serial).unwrap(),
    )
}

fn replica(limit: usize) -> Replica {
    Replica::new(
        run(),
        content(),
        subscription(1),
        ReplicaLimits {
            pending_batches: count(8),
            chunks_per_batch: count(8),
            staged_chunks: count(64),
            staged_bytes: count(1_000_000),
            rebuild_bytes: count(1_000_000),
            confirmed_chunks: count(limit),
            confirmed_bytes: count(1_000_000),
            max_wait: Duration::from_secs(5),
        },
    )
}

fn stage(replica: &mut Replica, manifest: BatchManifest, now: Instant) {
    for &key in manifest.required() {
        let snapshot = ChunkSnapshot::new(
            key,
            GenerationId::from_hash(blake3::hash(b"changes-test")),
            ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            [ColumnVersion::BASELINE; 3],
            at(0),
            BrickChanges::BASELINE,
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: manifest.id(),
                    update: ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    replica
        .receive_control(ServerControl::Manifest(manifest), now)
        .unwrap();
}

fn establish(replica: &mut Replica, now: Instant) {
    stage(
        replica,
        BatchManifest::new(
            batch(subscription(1), 1),
            BatchChange::Snapshot { at: at(0) },
            approval(subscription(1)),
            vec![key(0)],
        )
        .unwrap(),
        now,
    );
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    let (view, scope) = replica.take_changes().unwrap().into_parts();
    assert!(Arc::ptr_eq(&view, replica.confirmed()));
    assert!(matches!(scope, ViewChangeScope::Reset));
}

// 首次交接覆盖尚无确认事实的视图，取走后不重复产生通知。
#[test]
fn first_handoff_resets_even_before_snapshot() {
    let mut replica = replica(8);
    let (view, scope) = replica.take_changes().unwrap().into_parts();
    assert!(matches!(scope, ViewChangeScope::Reset));
    assert!(Arc::ptr_eq(&view, replica.confirmed()));
    assert_eq!(view.at(), None);
    assert!(replica.take_changes().is_none());
}

// 迟读合并进入和退出，已退出键保留，交接绑定最终视图。
#[test]
fn delayed_handoff_keeps_exits_and_merges_reentry_against_latest_view() {
    let now = Instant::now();
    let mut replica = replica(8);
    establish(&mut replica, now);
    let old = Arc::clone(replica.confirmed());
    for (serial, entering, exiting) in [(2, 1, 0), (3, 0, 1)] {
        stage(
            &mut replica,
            BatchManifest::range(
                batch(subscription(1), serial),
                at(0),
                at(0),
                approval(subscription(1)),
                vec![key(entering)],
                vec![key(exiting)],
            )
            .unwrap(),
            now,
        );
        let candidate = replica.prepare(now).unwrap().unwrap();
        if serial == 2 {
            assert!(replica.take_changes().is_none());
        }
        replica.adopt(candidate, now).unwrap();
        if serial == 2 {
            // 下一次采用前保留本轮义务，用于验证迟读合并。
            assert!(!Arc::ptr_eq(&old, replica.confirmed()));
        }
    }
    let (view, scope) = replica.take_changes().unwrap().into_parts();
    let ViewChangeScope::Keys(keys) = scope else {
        panic!("应保留重查键");
    };
    assert_eq!(keys, HashSet::from([key(0), key(1)]));
    assert!(view.maintains(key(0)));
    assert!(!view.maintains(key(1)));
    assert!(matches!(view.snapshot(key(1)), Lookup::NotResident));
    assert!(Arc::ptr_eq(&view, replica.confirmed()));
    assert!(replica.take_changes().is_none());
}

// 纯切点前进交接空键集合，上一轮视图保持不变。
#[test]
fn empty_delta_hands_off_latest_cut_and_starts_a_fresh_accumulator() {
    let now = Instant::now();
    let mut replica = replica(8);
    establish(&mut replica, now);
    let old = Arc::clone(replica.confirmed());
    for serial in 2..=3 {
        stage(
            &mut replica,
            BatchManifest::new(
                batch(subscription(1), serial),
                BatchChange::Delta {
                    base: at(serial - 2),
                    target: at(serial - 1),
                },
                approval(subscription(1)),
                vec![],
            )
            .unwrap(),
            now,
        );
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        let (view, scope) = replica.take_changes().unwrap().into_parts();
        assert!(matches!(scope, ViewChangeScope::Keys(keys) if keys.is_empty()));
        assert_eq!(view.at(), Some(at(serial - 1)));
        assert_eq!(view.observed_at(key(0)), Some(at(serial - 1)));
        assert!(Arc::ptr_eq(&view, replica.confirmed()));
        assert!(replica.take_changes().is_none());
    }
    assert_eq!(old.at(), Some(at(0)));
}

// 重订阅准备期间保留旧视图，成功整体替换时要求完整重查以覆盖旧目录退出。
#[test]
fn replacement_snapshot_resets_including_old_directory_exits() {
    let now = Instant::now();
    let mut replica = replica(8);
    establish(&mut replica, now);
    replica.restart(subscription(2)).unwrap();
    assert!(replica.take_changes().is_none());
    stage(
        &mut replica,
        BatchManifest::new(
            batch(subscription(2), 1),
            BatchChange::Snapshot { at: at(1) },
            approval(subscription(2)),
            vec![key(7)],
        )
        .unwrap(),
        now,
    );
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert!(replica.take_changes().is_none());
    replica.adopt(candidate, now).unwrap();
    let (view, scope) = replica.take_changes().unwrap().into_parts();
    assert!(matches!(scope, ViewChangeScope::Reset));
    assert!(view.maintains(key(7)));
    assert!(!view.maintains(key(0)));
    assert_eq!(view.subscription(), subscription(2));
}

// 多次范围移动后的未读键超出持有区域上限，释放精确集合并保留完整重查。
#[test]
fn accumulated_changes_overflow_even_when_each_view_fits_capacity() {
    let now = Instant::now();
    let mut replica = replica(2);
    establish(&mut replica, now);
    for (serial, entering, exiting) in [(2, 1, 0), (3, 2, 1)] {
        stage(
            &mut replica,
            BatchManifest::range(
                batch(subscription(1), serial),
                at(0),
                at(0),
                approval(subscription(1)),
                vec![key(entering)],
                vec![key(exiting)],
            )
            .unwrap(),
            now,
        );
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
    }
    let (view, scope) = replica.take_changes().unwrap().into_parts();
    assert!(matches!(scope, ViewChangeScope::Reset));
    assert_eq!(view.len(), 1);
    assert!(view.maintains(key(2)));
}

// 丢弃候选、失效候选和超时采用均不产生已发布变化。
#[test]
fn abandoned_stale_and_timed_out_candidates_do_not_notify() {
    let now = Instant::now();
    let mut replica = replica(8);
    establish(&mut replica, now);
    stage(
        &mut replica,
        BatchManifest::new(
            batch(subscription(1), 2),
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            approval(subscription(1)),
            vec![],
        )
        .unwrap(),
        now,
    );
    drop(replica.prepare(now).unwrap().unwrap());
    assert!(replica.take_changes().is_none());
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.invalidate();
    assert_eq!(replica.adopt(candidate, now), Ok(AdoptOutcome::Stale));
    assert!(replica.take_changes().is_none());
    replica.restart(subscription(2)).unwrap();
    stage(
        &mut replica,
        BatchManifest::new(
            batch(subscription(2), 1),
            BatchChange::Snapshot { at: at(2) },
            approval(subscription(2)),
            vec![],
        )
        .unwrap(),
        now,
    );
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(
        replica.adopt(candidate, now + Duration::from_secs(5)),
        Err(ReplicaError::TimedOut)
    );
    assert!(replica.take_changes().is_none());
    assert_eq!(replica.confirmed().at(), Some(at(0)));
}
