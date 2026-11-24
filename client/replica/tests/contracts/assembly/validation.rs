use std::{sync::Arc, time::Instant};

use content::{ContentChunk, PackSource, compile};
use net::{BatchChange, ChunkResult};
use replica::{ReplicaError, SyncState};
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitSeq, WorldRun};

use super::super::fixtures::{at, batch, content, key, run};
use super::fixtures::{density, established, manifest, packet, replica, snapshot, subscription};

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
