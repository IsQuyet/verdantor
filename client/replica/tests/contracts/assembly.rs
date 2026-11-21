//! 通过公开接口核对事务完整性、乱序、生命周期、预算与采用屏障。

use std::{
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_ecs::world::World;
use content::{ContentChunk, PackSource, compile};
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientTransport, LocalLimits, QueueLimits,
    ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use proptest::{prelude::*, test_runner::TestCaseResult};
use replica::{
    AdoptOutcome, ConfirmedView, ReceiveOutcome, Replica, ReplicaError, ReplicaLimits, SyncState,
};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitSeq, GenerationId, WorldRun};

use super::fixtures::{approval, at, batch, content, count, key, run};

fn subscription(serial: u64) -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::new(serial).unwrap(),
    )
}

fn limits() -> ReplicaLimits {
    ReplicaLimits {
        pending_batches: count(16),
        chunks_per_batch: count(8),
        staged_chunks: count(64),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(8),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    }
}

fn replica() -> Replica {
    Replica::new(run(), content(), subscription(1), limits())
}

fn manifest(sub: SubscriptionId, serial: u64, change: BatchChange, keys: &[i64]) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(sub, serial),
            change,
            approval(sub),
            keys.iter().map(|&x| key(x)).collect(),
        )
        .unwrap(),
    )
}

fn snapshot(x: i64, seq: u64, density: u8) -> ChunkSnapshot {
    let data = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::new(NaturalId(0), density).unwrap(),
        ..VoxelSample::AIR
    });
    ChunkSnapshot::new(
        key(x),
        GenerationId::from_hash(blake3::hash(b"replica-test")),
        ContentChunk::new(content(), data).unwrap(),
        [
            if density == 255 {
                ColumnVersion::BASELINE
            } else {
                ColumnVersion::from_commit(CommitSeq::new(seq))
            },
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        at(seq),
        world_state::BrickChanges::uniform((at(seq)).seq()),
    )
    .unwrap()
}

fn packet(sub: SubscriptionId, serial: u64, x: i64, seq: u64, density: u8) -> ChunkResult {
    ChunkResult {
        batch: batch(sub, serial),
        update: world_state::ChunkUpdate::full(snapshot(x, seq, density)),
    }
}

fn density(view: &ConfirmedView, x: i64) -> Option<u8> {
    match view.snapshot(key(x)) {
        Lookup::Known(snapshot) => Some(
            snapshot
                .data()
                .data()
                .get(ChunkIndex::new(0).unwrap())
                .natural
                .density(),
        ),
        Lookup::NotResident => None,
    }
}

fn established(now: Instant) -> Replica {
    let mut replica = replica();
    replica
        .receive_control(
            manifest(
                subscription(1),
                1,
                BatchChange::Snapshot { at: at(0) },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    for x in [0, 1] {
        replica
            .receive_chunk(packet(subscription(1), 1, x, 0, 255), now)
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    replica
}

// 副本是真实 ECS Resource 且未知区域不是空气。
#[test]
fn replica_is_an_ecs_resource_and_unknown_regions_are_not_air() {
    let mut ecs = World::new();
    ecs.insert_resource(replica());
    let replica = ecs.resource::<Replica>();
    assert_eq!(replica.run_id(), run());
    assert_eq!(replica.state(), SyncState::AwaitingSnapshot);
    assert_eq!(replica.confirmed().at(), None);
    assert_eq!(density(replica.confirmed(), 0), None);
}

// 数据可先于清单到达但完整候选仍须经过采用屏障。
#[test]
fn chunks_may_precede_manifest_but_complete_candidates_require_adoption() {
    let now = Instant::now();
    let mut replica = replica();
    let old = Arc::clone(replica.confirmed());
    replica
        .receive_chunk(packet(subscription(1), 1, 1, 0, 255), now)
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    replica
        .receive_control(
            manifest(
                subscription(1),
                1,
                BatchChange::Snapshot { at: at(0) },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    replica
        .receive_chunk(packet(subscription(1), 1, 0, 0, 255), now)
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    assert_eq!(ready.view().at(), Some(at(0)));
    assert_eq!(ready.view().len(), 2);
    assert!(replica.confirmed().is_empty());
    assert!(replica.prepare(now).unwrap().is_none());
    assert_eq!(
        replica.adopt(ready, now),
        Ok(AdoptOutcome::Applied(batch(subscription(1), 1)))
    );
    assert_eq!(replica.confirmed().len(), 2);
    assert_eq!(replica.state(), SyncState::Following);
    assert!(old.is_empty());
    assert_eq!(old.at(), None);
}

// 重复结果核对逻辑内容而不是只比较标记或 Arc 地址。
#[test]
fn duplicate_results_compare_logical_content_not_markers_or_arc_addresses() {
    let now = Instant::now();
    let mut replica = replica();
    let control = manifest(
        subscription(1),
        1,
        BatchChange::Snapshot { at: at(0) },
        &[0],
    );
    replica.receive_control(control.clone(), now).unwrap();
    assert_eq!(
        replica.receive_control(control, now),
        Ok(ReceiveOutcome::Duplicate)
    );
    replica
        .receive_chunk(packet(subscription(1), 1, 0, 0, 255), now)
        .unwrap();
    assert_eq!(
        replica.receive_chunk(packet(subscription(1), 1, 0, 0, 255), now),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(
        replica.receive_chunk(packet(subscription(1), 1, 0, 0, 200), now),
        Err(ReplicaError::ConflictingResult { key: key(0) })
    );
    assert_eq!(replica.state(), SyncState::NeedsResync);
    assert_eq!(replica.stats().staged_chunks, 0);
    assert!(replica.confirmed().is_empty());
}

// 后一事务先到齐也不能越过前一事务或只发布其中一个区域。
#[test]
fn complete_later_transactions_cannot_skip_prior_transactions_or_publish_partial_regions() {
    let now = Instant::now();
    let mut replica = established(now);
    let old = Arc::clone(replica.confirmed());
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    replica
        .receive_control(
            manifest(
                subscription(1),
                3,
                BatchChange::Delta {
                    base: at(1),
                    target: at(2),
                },
                &[0],
            ),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(packet(subscription(1), 3, 0, 2, 180), now)
        .unwrap();
    replica
        .receive_chunk(packet(subscription(1), 2, 0, 1, 200), now)
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    assert_eq!(density(replica.confirmed(), 0), Some(255));
    replica
        .receive_chunk(packet(subscription(1), 2, 1, 1, 210), now)
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    assert_eq!(ready.id(), batch(subscription(1), 2));
    replica.adopt(ready, now).unwrap();
    assert_eq!(replica.confirmed().at(), Some(at(1)));
    assert_eq!(density(replica.confirmed(), 0), Some(200));
    assert_eq!(density(replica.confirmed(), 1), Some(210));
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    assert_eq!(replica.confirmed().at(), Some(at(2)));
    assert_eq!(density(replica.confirmed(), 0), Some(180));
    assert_eq!(density(replica.confirmed(), 1), Some(210));
    assert_eq!(density(&old, 0), Some(255));
    assert_eq!(
        replica.receive_chunk(packet(subscription(1), 2, 0, 1, 200), now),
        Ok(ReceiveOutcome::Stale)
    );
}

// 错误基底保留旧确认且必须建立新生命周期。
#[test]
fn base_mismatch_preserves_confirmation_and_requires_a_new_lifecycle() {
    let now = Instant::now();
    let mut replica = established(now);
    let old = Arc::clone(replica.confirmed());
    assert_eq!(
        replica.receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(7),
                    target: at(8)
                },
                &[0]
            ),
            now
        ),
        Err(ReplicaError::BaseMismatch)
    );
    assert_eq!(replica.state(), SyncState::NeedsResync);
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    assert!(replica.prepare(now).unwrap().is_none());
    assert_eq!(
        replica.receive_chunk(packet(subscription(1), 2, 0, 8, 200), now),
        Ok(ReceiveOutcome::Stale)
    );
    replica.restart(subscription(2)).unwrap();
    assert_eq!(replica.state(), SyncState::AwaitingSnapshot);
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
}

// 重新订阅使旧数据与旧候选失效但不提前删除旧确认。
#[test]
fn resubscription_invalidates_old_data_and_candidates_without_removing_confirmation() {
    let now = Instant::now();
    let mut replica = established(now);
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0],
            ),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(packet(subscription(1), 2, 0, 1, 200), now)
        .unwrap();
    let obsolete = replica.prepare(now).unwrap().unwrap();
    let old = Arc::clone(replica.confirmed());
    replica.restart(subscription(2)).unwrap();
    assert_eq!(replica.adopt(obsolete, now), Ok(AdoptOutcome::Stale));
    assert_eq!(
        replica.receive_chunk(packet(subscription(1), 2, 0, 1, 200), now),
        Ok(ReceiveOutcome::Stale)
    );
    replica
        .receive_control(
            manifest(
                subscription(2),
                1,
                BatchChange::Snapshot { at: at(3) },
                &[1, 2],
            ),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(packet(subscription(2), 1, 2, 3, 190), now)
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    replica
        .receive_chunk(packet(subscription(2), 1, 1, 3, 200), now)
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    assert_eq!(replica.confirmed().subscription(), subscription(2));
    assert_eq!(replica.confirmed().at(), Some(at(3)));
    assert_eq!(density(replica.confirmed(), 0), None);
    assert_eq!(density(replica.confirmed(), 1), Some(200));
    assert_eq!(density(replica.confirmed(), 2), Some(190));
    assert_eq!(
        replica.restart(subscription(1)),
        Err(ReplicaError::SubscriptionReuse)
    );
    assert_eq!(replica.subscription(), subscription(2));
}

// 取消必要批次作废整组而不是删掉缺失项。
#[test]
fn cancelling_a_required_batch_invalidates_the_group_instead_of_dropping_missing_items() {
    let now = Instant::now();
    let mut replica = established(now);
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(packet(subscription(1), 2, 0, 1, 200), now)
        .unwrap();
    replica
        .receive_control(ServerControl::Cancelled(batch(subscription(1), 2)), now)
        .unwrap();
    assert_eq!(replica.state(), SyncState::NeedsResync);
    assert_eq!(replica.stats().pending_batches, 0);
    assert_eq!(replica.confirmed().at(), Some(at(0)));
    assert_eq!(density(replica.confirmed(), 0), Some(255));
}

// 晚于待处理事务的单区快照不能跳过其他参与区域。
#[test]
fn later_single_region_snapshots_cannot_skip_other_pending_participants() {
    let now = Instant::now();
    let mut replica = established(now);
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    assert_eq!(
        replica.receive_control(
            manifest(
                subscription(1),
                3,
                BatchChange::Snapshot { at: at(9) },
                &[0]
            ),
            now
        ),
        Err(ReplicaError::InvalidManifest)
    );
    assert_eq!(replica.confirmed().at(), Some(at(0)));
    assert_eq!(replica.confirmed().len(), 2);
}

// 来源运行内容与未来结果均须适用于清单。
#[test]
fn run_content_and_future_results_must_match_the_manifest() {
    let now = Instant::now();
    let base = snapshot(0, 0, 255);
    let other_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let other_content = PackSource::parse(
        &format!(
            r#"{{"format_version":{},"id":"other","dependencies":[]}}"#,
            content::SOURCE_FORMAT_VERSION
        ),
        r#"[{"operation":"define","id":"other:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let mismatches = [
        ChunkSnapshot::baseline(other_run, key(0), base.generation(), base.data().clone()),
        ChunkSnapshot::baseline(
            run(),
            key(0),
            base.generation(),
            ContentChunk::new(
                Arc::new(compile(&[other_content]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        ),
        snapshot(0, 1, 200),
    ];
    for snapshot in mismatches {
        let mut replica = replica();
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    1,
                    BatchChange::Snapshot { at: at(0) },
                    &[0],
                ),
                now,
            )
            .unwrap();
        assert_eq!(
            replica.receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 1),
                    update: world_state::ChunkUpdate::full(snapshot)
                },
                now
            ),
            Err(ReplicaError::SourceMismatch)
        );
        assert_eq!(replica.state(), SyncState::NeedsResync);
        assert!(replica.confirmed().is_empty());
    }
}

// 清单前的结果也必须随后满足必要集合和目标切点。
#[test]
fn results_before_manifest_must_match_required_keys_and_target() {
    let now = Instant::now();
    for (result, expected) in [
        (
            packet(subscription(1), 1, 1, 0, 255),
            ReplicaError::UnexpectedChunk { key: key(1) },
        ),
        (
            packet(subscription(1), 1, 0, 1, 200),
            ReplicaError::SourceMismatch,
        ),
    ] {
        let mut replica = replica();
        replica.receive_chunk(result, now).unwrap();
        assert_eq!(
            replica.receive_control(
                manifest(
                    subscription(1),
                    1,
                    BatchChange::Snapshot { at: at(0) },
                    &[0]
                ),
                now
            ),
            Err(expected)
        );
        assert_eq!(replica.stats().staged_chunks, 0);
    }
}

// 装配批次区域与字节超限都清理暂存而不发布。
#[test]
fn assembly_batch_chunk_and_byte_limits_clear_staging_without_publication() {
    let now = Instant::now();
    let variants = [
        ReplicaLimits {
            pending_batches: count(1),
            ..limits()
        },
        ReplicaLimits {
            staged_chunks: count(1),
            ..limits()
        },
        ReplicaLimits {
            chunks_per_batch: count(1),
            ..limits()
        },
        ReplicaLimits {
            staged_bytes: count(1),
            rebuild_bytes: count(1_000_000),
            ..limits()
        },
    ];
    for (index, limits) in variants.into_iter().enumerate() {
        let mut replica = Replica::new(run(), content(), subscription(1), limits);
        let first = replica.receive_chunk(packet(subscription(1), 1, 0, 0, 255), now);
        let result = match index {
            0 => {
                first.unwrap();
                replica.receive_chunk(packet(subscription(1), 2, 0, 0, 255), now)
            }
            1 | 2 => {
                first.unwrap();
                replica.receive_chunk(packet(subscription(1), 1, 1, 0, 255), now)
            }
            _ => first,
        };
        assert_eq!(result, Err(ReplicaError::Capacity));
        assert_eq!(replica.state(), SyncState::NeedsResync);
        assert_eq!(replica.stats().staged_bytes, 0);
        assert!(replica.confirmed().is_empty());
    }
}

// 清单元数据和发布视图也计入各自预算。
#[test]
fn manifest_metadata_and_published_views_count_toward_their_budgets() {
    let now = Instant::now();
    let mut replica = Replica::new(
        run(),
        content(),
        subscription(1),
        ReplicaLimits {
            chunks_per_batch: count(1),
            ..limits()
        },
    );
    assert_eq!(
        replica.receive_control(
            manifest(
                subscription(1),
                1,
                BatchChange::Snapshot { at: at(0) },
                &[0, 1]
            ),
            now
        ),
        Err(ReplicaError::Capacity)
    );
    for limits in [
        ReplicaLimits {
            confirmed_chunks: count(1),
            ..limits()
        },
        ReplicaLimits {
            confirmed_bytes: count(1),
            ..limits()
        },
    ] {
        let mut replica = Replica::new(run(), content(), subscription(1), limits);
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    1,
                    BatchChange::Snapshot { at: at(0) },
                    &[0, 1],
                ),
                now,
            )
            .unwrap();
        for x in [0, 1] {
            replica
                .receive_chunk(packet(subscription(1), 1, x, 0, 255), now)
                .unwrap();
        }
        assert!(matches!(replica.prepare(now), Err(ReplicaError::Capacity)));
        assert_eq!(replica.state(), SyncState::NeedsResync);
        assert!(replica.confirmed().is_empty());
    }
}

// 重复消息不会延长预算且候选准备也受超时约束。
#[test]
fn duplicate_messages_do_not_extend_deadlines_and_candidates_can_expire() {
    let now = Instant::now();
    let late = now + limits().max_wait;
    let before_deadline = late.checked_sub(Duration::from_millis(1)).unwrap();
    let mut replica = established(now);
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0],
            ),
            now,
        )
        .unwrap();
    let result = packet(subscription(1), 2, 0, 1, 200);
    replica.receive_chunk(result.clone(), now).unwrap();
    assert_eq!(
        replica.receive_chunk(result, before_deadline),
        Ok(ReceiveOutcome::Duplicate)
    );
    let ready = replica.prepare(before_deadline).unwrap().unwrap();
    assert_eq!(replica.adopt(ready, late), Err(ReplicaError::TimedOut));
    assert_eq!(replica.confirmed().at(), Some(at(0)));
    assert_eq!(replica.stats().staged_bytes, 0);
    replica.restart(subscription(2)).unwrap();
    replica
        .receive_chunk(packet(subscription(2), 1, 0, 0, 255), now)
        .unwrap();
    assert!(replica.expire(late));
    assert!(!replica.expire(late));
}

// 丢弃候选可以重试且其他实例不能采用该凭证。
#[test]
fn dropped_candidates_can_be_retried_but_other_instances_cannot_adopt_them() {
    let now = Instant::now();
    let mut left = replica();
    let mut right = replica();
    for replica in [&mut left, &mut right] {
        replica
            .receive_control(
                manifest(subscription(1), 1, BatchChange::Snapshot { at: at(0) }, &[]),
                now,
            )
            .unwrap();
    }
    let ready = left.prepare(now).unwrap().unwrap();
    assert!(left.prepare(now).unwrap().is_none());
    drop(ready);
    let ready = left.prepare(now).unwrap().unwrap();
    assert_eq!(right.adopt(ready, now), Ok(AdoptOutcome::Stale));
    let ready = left.prepare(now).unwrap().unwrap();
    left.adopt(ready, now).unwrap();
    assert_eq!(left.confirmed().at(), Some(at(0)));
    assert_eq!(right.confirmed().at(), None);
    left.receive_control(
        manifest(
            subscription(1),
            2,
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            &[],
        ),
        now,
    )
    .unwrap();
    let ready = left.prepare(now).unwrap().unwrap();
    left.adopt(ready, now).unwrap();
    assert!(left.confirmed().is_empty());
    assert_eq!(left.confirmed().at(), Some(at(1)));
}

// 观察切点前进不允许区域回退或相同列来源对应不同载荷。
#[test]
fn advancing_observation_cannot_regress_regions_or_change_payload_for_the_same_column_source() {
    let now = Instant::now();
    let mut replica = established(now);
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0],
            ),
            now,
        )
        .unwrap();
    let previous = snapshot(0, 0, 255);
    let forged = ChunkSnapshot::new(
        key(0),
        previous.generation(),
        ContentChunk::new(
            content(),
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                ..VoxelSample::AIR
            }),
        )
        .unwrap(),
        [ColumnVersion::BASELINE; 3],
        at(1),
        world_state::BrickChanges::uniform((at(1)).seq()),
    )
    .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: world_state::ChunkUpdate::full(forged),
            },
            now,
        )
        .unwrap();
    assert!(matches!(
        replica.prepare(now),
        Err(ReplicaError::ConflictingResult { .. })
    ));
    assert_eq!(density(replica.confirmed(), 0), Some(255));
}

// 重复结果必须携带相同的 Brick 历史，不能只核对载荷与列来源。
#[test]
fn duplicate_results_reject_conflicting_brick_history() {
    let now = Instant::now();
    let mut replica = replica();
    let original = snapshot(0, 1, 200);
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 1),
                update: world_state::ChunkUpdate::full(original.clone()),
            },
            now,
        )
        .unwrap();
    let conflicting = ChunkSnapshot::new(
        original.key(),
        original.generation(),
        original.data().clone(),
        original.column_versions(),
        original.changed_at(),
        world_state::BrickChanges::BASELINE,
    )
    .unwrap();
    assert!(matches!(
        replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 1),
                update: world_state::ChunkUpdate::full(conflicting),
            },
            now,
        ),
        Err(ReplicaError::ConflictingResult { .. })
    ));
}

// 替换不能回退任一槽位历史，净载荷变化必须有晚于旧区域状态的记录。
#[test]
fn replacements_validate_brick_history_and_allow_equal_payload_with_newer_history() {
    let now = Instant::now();
    for (sequence, density, changes, accepted) in [
        (
            2,
            200,
            world_state::BrickChanges::uniform(CommitSeq::new(2)),
            true,
        ),
        (2, 200, world_state::BrickChanges::BASELINE, false),
        (
            2,
            180,
            world_state::BrickChanges::uniform(CommitSeq::new(1)),
            false,
        ),
        (
            2,
            180,
            world_state::BrickChanges::uniform(CommitSeq::new(2)),
            true,
        ),
        (
            2,
            200,
            world_state::BrickChanges::BASELINE
                .advanced(
                    CommitSeq::new(1),
                    [u64::MAX, u64::MAX, u64::MAX ^ (1 << 63)],
                )
                .unwrap(),
            false,
        ),
        (1, 200, world_state::BrickChanges::BASELINE, false),
    ] {
        let mut replica = replica();
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    1,
                    BatchChange::Snapshot { at: at(1) },
                    &[0],
                ),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(packet(subscription(1), 1, 0, 1, 200), now)
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    2,
                    BatchChange::Delta {
                        base: at(1),
                        target: at(2),
                    },
                    &[0],
                ),
                now,
            )
            .unwrap();
        let next = snapshot(0, sequence, density);
        let next = ChunkSnapshot::new(
            next.key(),
            next.generation(),
            next.data().clone(),
            next.column_versions(),
            next.changed_at(),
            changes,
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: world_state::ChunkUpdate::full(next),
                },
                now,
            )
            .unwrap();
        if accepted {
            let candidate = replica.prepare(now).unwrap().unwrap();
            replica.adopt(candidate, now).unwrap();
            assert_eq!(replica.confirmed().at(), Some(at(2)));
        } else {
            assert!(matches!(
                replica.prepare(now),
                Err(ReplicaError::ConflictingResult { .. })
            ));
            assert_eq!(replica.confirmed().at(), Some(at(1)));
        }
    }
}

// 槽位历史只能保持原值或晚于已确认观察切点，不能追改此前完整区间。
#[test]
fn replacement_history_respects_confirmed_observation_not_region_change() {
    let now = Instant::now();
    for (last, next_density, accepted) in [
        (9, 200, true),
        (9, 180, false),
        (15, 200, false),
        (15, 180, false),
        (20, 200, false),
        (21, 200, true),
        (21, 180, true),
    ] {
        let mut replica = replica();
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    1,
                    BatchChange::Snapshot { at: at(20) },
                    &[0],
                ),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(packet(subscription(1), 1, 0, 9, 200), now)
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    2,
                    BatchChange::Delta {
                        base: at(20),
                        target: at(21),
                    },
                    &[0],
                ),
                now,
            )
            .unwrap();
        let payload = snapshot(0, 21, next_density);
        let next = ChunkSnapshot::new(
            payload.key(),
            payload.generation(),
            payload.data().clone(),
            payload.column_versions(),
            payload.changed_at(),
            world_state::BrickChanges::uniform(CommitSeq::new(last)),
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: world_state::ChunkUpdate::full(next),
                },
                now,
            )
            .unwrap();
        if accepted {
            let candidate = replica.prepare(now).unwrap().unwrap();
            replica.adopt(candidate, now).unwrap();
            assert_eq!(replica.confirmed().at(), Some(at(21)));
        } else {
            assert!(matches!(
                replica.prepare(now),
                Err(ReplicaError::ConflictingResult { .. })
            ));
            assert_eq!(replica.confirmed().at(), Some(at(20)));
        }
    }
}

// 详细历史计入装配与确认预算，恰好不足时保持旧确认且不安装半份快照。
#[test]
fn detailed_brick_history_counts_toward_staged_and_confirmed_budgets() {
    let original = snapshot(0, 1, 200);
    let detailed = ChunkSnapshot::new(
        original.key(),
        original.generation(),
        original.data().clone(),
        original.column_versions(),
        original.changed_at(),
        world_state::BrickChanges::BASELINE
            .advanced(CommitSeq::new(1), [1, 0, 0])
            .unwrap(),
    )
    .unwrap();
    let now = Instant::now();
    let control = manifest(
        subscription(1),
        1,
        BatchChange::Snapshot { at: at(1) },
        &[0],
    );
    let mut probe = replica();
    probe.receive_control(control.clone(), now).unwrap();
    probe
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 1),
                update: world_state::ChunkUpdate::full(detailed.clone()),
            },
            now,
        )
        .unwrap();
    let staged = probe.stats().staged_bytes;
    let payload = detailed.data().data().memory_usage().total_bytes()
        + detailed.brick_changes().memory_usage().heap_bytes
        + size_of::<world_state::ChunkRevisionId>();
    for (staged_limit, confirmed_limit, accepted) in [
        (staged, payload, true),
        (staged - 1, payload, false),
        (staged, payload - 1, false),
    ] {
        let mut replica = Replica::new(
            run(),
            content(),
            subscription(1),
            ReplicaLimits {
                staged_bytes: count(staged_limit),
                rebuild_bytes: count(1_000_000),
                confirmed_bytes: count(confirmed_limit),
                ..limits()
            },
        );
        replica.receive_control(control.clone(), now).unwrap();
        let received = replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 1),
                update: world_state::ChunkUpdate::full(detailed.clone()),
            },
            now,
        );
        if accepted {
            received.unwrap();
            let candidate = replica.prepare(now).unwrap().unwrap();
            replica.adopt(candidate, now).unwrap();
            assert_eq!(replica.confirmed().at(), Some(at(1)));
        } else {
            if received.is_ok() {
                assert!(matches!(replica.prepare(now), Err(ReplicaError::Capacity)));
            } else {
                assert_eq!(received, Err(ReplicaError::Capacity));
            }
            assert!(replica.confirmed().is_empty());
            assert_eq!(replica.stats().staged_bytes, 0);
        }
    }
}

// 装配增费独立于自身统计推导，共享详细历史仍按每个区域结果完整收费。
#[test]
fn staging_charges_each_shared_history_array_relative_to_uniform_history() {
    let original = snapshot(0, 1, 200);
    let history = world_state::BrickChanges::BASELINE
        .advanced(CommitSeq::new(1), [1, 0, 0])
        .unwrap();
    let mut uniform = replica();
    let mut detailed = replica();
    let now = Instant::now();
    for x in [0, 1] {
        let source = snapshot(x, 1, 200);
        let shared = ChunkSnapshot::new(
            source.key(),
            source.generation(),
            source.data().clone(),
            source.column_versions(),
            source.changed_at(),
            history.clone(),
        )
        .unwrap();
        uniform
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 1),
                    update: world_state::ChunkUpdate::full(source),
                },
                now,
            )
            .unwrap();
        detailed
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 1),
                    update: world_state::ChunkUpdate::full(shared),
                },
                now,
            )
            .unwrap();
        assert_eq!(
            detailed.stats().staged_bytes - uniform.stats().staged_bytes,
            2 * usize::try_from(x + 1).unwrap() * history.memory_usage().heap_bytes
        );
    }
    assert_eq!(original.brick_changes().memory_usage().heap_bytes, 0);
}

// 同切点范围交接保留重叠事实、原子移除退出项，缺少进入项时不发布。
#[test]
fn equal_cut_range_handoff_preserves_overlap_and_publishes_membership_atomically() {
    let now = Instant::now();
    let mut replica = established(now);
    let old = Arc::clone(replica.confirmed());
    let change = BatchManifest::range(
        batch(subscription(1), 2),
        at(0),
        at(0),
        approval(subscription(1)),
        vec![key(2)],
        vec![key(0)],
    )
    .unwrap();
    replica
        .receive_control(ServerControl::Manifest(change), now)
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    replica
        .receive_chunk(packet(subscription(1), 2, 2, 0, 255), now)
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    assert_eq!(ready.view().at(), Some(at(0)));
    assert!(matches!(ready.view().snapshot(key(0)), Lookup::NotResident));
    assert_eq!(density(replica.confirmed(), 0), Some(255));
    replica.adopt(ready, now).unwrap();
    assert_eq!(replica.confirmed().subscription(), subscription(1));
    assert!(matches!(
        replica.confirmed().snapshot(key(0)),
        Lookup::NotResident
    ));
    assert_eq!(density(replica.confirmed(), 1), Some(255));
    assert_eq!(density(replica.confirmed(), 2), Some(255));
    assert_eq!(density(&old, 0), Some(255));
    replica
        .receive_control(
            manifest(
                subscription(1),
                3,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[1],
            ),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(packet(subscription(1), 3, 1, 1, 200), now)
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    assert_eq!(density(replica.confirmed(), 1), Some(200));
}

// 进程内传输与副本使用同一套跨流装配规则。
#[test]
fn local_transport_and_replica_share_cross_stream_assembly_rules() {
    let now = Instant::now();
    let queue = QueueLimits {
        messages: count(4),
        bytes: count(1_000_000),
    };
    let (mut client, mut server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let mut replica = replica();
    for x in [1, 0] {
        server
            .try_send_chunk(packet(subscription(1), 1, x, 0, 255))
            .unwrap();
    }
    for _ in 0..2 {
        replica
            .receive_chunk(
                client
                    .try_receive_chunk(super::fixtures::receive_limits())
                    .unwrap(),
                now,
            )
            .unwrap();
    }
    assert!(replica.prepare(now).unwrap().is_none());
    server
        .try_send_control(manifest(
            subscription(1),
            1,
            BatchChange::Snapshot { at: at(0) },
            &[0, 1],
        ))
        .unwrap();
    replica
        .receive_control(
            client
                .try_receive_control(super::fixtures::receive_limits())
                .unwrap(),
            now,
        )
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    assert_eq!(replica.confirmed().len(), 2);
}

// 恢复生成基线可以归零列版本但区域历史不能回退。
#[test]
fn restoring_generation_baseline_can_reset_columns_but_not_region_history() {
    let now = Instant::now();
    for restore in [true, false] {
        let mut replica = established(now);
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    2,
                    BatchChange::Delta {
                        base: at(0),
                        target: at(1),
                    },
                    &[0],
                ),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(packet(subscription(1), 2, 0, 1, 200), now)
            .unwrap();
        let ready = replica.prepare(now).unwrap().unwrap();
        replica.adopt(ready, now).unwrap();
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    3,
                    BatchChange::Delta {
                        base: at(1),
                        target: at(2),
                    },
                    &[0],
                ),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(
                packet(subscription(1), 3, 0, if restore { 2 } else { 0 }, 255),
                now,
            )
            .unwrap();
        if restore {
            let ready = replica.prepare(now).unwrap().unwrap();
            replica.adopt(ready, now).unwrap();
            let Lookup::Known(snapshot) = replica.confirmed().snapshot(key(0)) else {
                panic!("完整确认");
            };
            assert_eq!(snapshot.column_versions(), [ColumnVersion::BASELINE; 3]);
            assert_eq!(snapshot.changed_at(), at(2));
            assert_eq!(density(replica.confirmed(), 0), Some(255));
        } else {
            assert!(matches!(
                replica.prepare(now),
                Err(ReplicaError::ConflictingResult { .. })
            ));
            assert_eq!(replica.confirmed().at(), Some(at(1)));
            assert_eq!(density(replica.confirmed(), 0), Some(200));
        }
    }
}

// 取消和重订阅后不再持有未确认载荷。
#[test]
fn cancellation_and_resubscription_release_unconfirmed_payloads() {
    let now = Instant::now();
    let mut replica = replica();
    let result = packet(subscription(1), 1, 0, 0, 255);
    let held = Arc::downgrade(result.update.content());
    replica.receive_chunk(result, now).unwrap();
    assert_eq!(held.strong_count(), 2);
    replica
        .receive_control(ServerControl::Cancelled(batch(subscription(1), 1)), now)
        .unwrap();
    assert_eq!(held.strong_count(), 0);
    replica.restart(subscription(2)).unwrap();
    let result = packet(subscription(2), 1, 0, 0, 255);
    let held = Arc::downgrade(result.update.content());
    replica.receive_chunk(result, now).unwrap();
    replica.restart(subscription(3)).unwrap();
    assert_eq!(held.strong_count(), 0);
}

// 连接断开时使候选和后续结果失效但保留旧确认。
#[test]
fn disconnect_invalidates_candidates_and_later_results_but_preserves_confirmation() {
    let now = Instant::now();
    let mut replica = established(now);
    let old = Arc::clone(replica.confirmed());
    replica
        .receive_control(
            manifest(
                subscription(1),
                2,
                BatchChange::Delta {
                    base: at(0),
                    target: at(1),
                },
                &[0],
            ),
            now,
        )
        .unwrap();
    let result = packet(subscription(1), 2, 0, 1, 200);
    replica.receive_chunk(result.clone(), now).unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.invalidate();
    assert_eq!(replica.state(), SyncState::NeedsResync);
    assert_eq!(replica.adopt(candidate, now), Ok(AdoptOutcome::Stale));
    assert_eq!(
        replica.receive_chunk(result, now),
        Ok(ReceiveOutcome::Stale)
    );
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    assert_eq!(replica.stats().staged_bytes, 0);
}

proptest! {
    // 随机跨批乱序与重复只能沿完整事务清单前进。
    #[test]
    fn random_cross_batch_reordering_and_duplicates_advance_only_complete_manifests(
        transactions in 1_u8..=8,
        selectors in prop::collection::vec((any::<usize>(), any::<bool>()), 1..100),
    ) {
        check_random_cross_batch_reordering_and_duplicates(transactions, selectors)?;
    }
}

fn check_random_cross_batch_reordering_and_duplicates(
    transactions: u8,
    selectors: Vec<(usize, bool)>,
) -> TestCaseResult {
    let now = Instant::now();
    let mut replica = replica();
    replica
        .receive_control(
            manifest(
                subscription(1),
                1,
                BatchChange::Snapshot { at: at(0) },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    for seq in 1..=u64::from(transactions) {
        replica
            .receive_control(
                manifest(
                    subscription(1),
                    seq + 1,
                    BatchChange::Delta {
                        base: at(seq - 1),
                        target: at(seq),
                    },
                    &[0, 1],
                ),
                now,
            )
            .unwrap();
    }
    let mut results = Vec::new();
    for seq in 0..=u64::from(transactions) {
        for x in [0, 1] {
            results.push(packet(
                subscription(1),
                seq + 1,
                x,
                seq,
                if seq == 0 {
                    255
                } else {
                    200 + u8::try_from(seq).unwrap()
                },
            ));
        }
    }
    let mut received = vec![[false; 2]; usize::from(transactions) + 1];
    let mut expected: Option<usize> = None;
    let mut selectors = selectors.into_iter().cycle();
    while !results.is_empty() {
        let (selector, duplicate) = selectors.next().unwrap();
        let result = results.swap_remove(selector % results.len());
        let seq = usize::try_from(result.update.changed_at().seq().value()).unwrap();
        let x = usize::try_from(result.update.key().coords()[0]).unwrap();
        received[seq][x] = true;
        replica.receive_chunk(result.clone(), now).unwrap();
        if duplicate {
            replica.receive_chunk(result, now).unwrap();
        }
        while let Some(ready) = replica.prepare(now).unwrap() {
            let next = expected.map_or(0, |previous| previous + 1);
            prop_assert!(received[next].into_iter().all(|received| received));
            prop_assert_eq!(ready.view().at(), Some(at(u64::try_from(next).unwrap())));
            replica.adopt(ready, now).unwrap();
            expected = Some(next);
        }
        prop_assert_eq!(
            replica.confirmed().at().map(|point| point.seq().value()),
            expected.map(|seq| u64::try_from(seq).unwrap())
        );
        if let Some(seq) = expected {
            let expected_density = if seq == 0 {
                255
            } else {
                200 + u8::try_from(seq).unwrap()
            };
            prop_assert_eq!(density(replica.confirmed(), 0), Some(expected_density));
            prop_assert_eq!(density(replica.confirmed(), 1), Some(expected_density));
        }
        prop_assert!(replica.stats().staged_chunks <= 18);
    }
    prop_assert_eq!(expected, Some(usize::from(transactions)));
    prop_assert_eq!(replica.stats().pending_batches, 0);
    prop_assert_eq!(replica.stats().staged_bytes, 0);
    Ok(())
}
