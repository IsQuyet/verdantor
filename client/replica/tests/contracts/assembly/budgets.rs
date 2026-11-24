use std::time::{Duration, Instant};

use net::{BatchChange, ChunkResult};
use replica::{ReceiveOutcome, Replica, ReplicaError, ReplicaLimits, SyncState};
use world_state::{ChunkSnapshot, CommitSeq};

use super::super::fixtures::{at, batch, content, count, run};
use super::fixtures::{established, limits, manifest, packet, replica, snapshot, subscription};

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
