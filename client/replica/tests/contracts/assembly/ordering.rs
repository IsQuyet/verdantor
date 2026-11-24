use std::{sync::Arc, time::Instant};

use bevy_ecs::world::World;
use net::{
    BatchChange, BatchManifest, ClientTransport, LocalLimits, QueueLimits, ServerControl,
    ServerTransport, local_connection,
};
use replica::{AdoptOutcome, ReceiveOutcome, ReplicaError, SyncState};
use voxel::Lookup;

use super::super::fixtures::{approval, at, batch, count, key, receive_limits, run};
use super::fixtures::{density, established, manifest, packet, replica, subscription};

// 副本是真实 ECS Resource 且未知区域不是空气。
#[test]
fn replica_is_an_ecs_resource_and_unknown_regions_are_not_air() {
    let mut ecs = World::new();
    ecs.insert_resource(replica());
    let replica = ecs.resource::<replica::Replica>();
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
            .receive_chunk(client.try_receive_chunk(receive_limits()).unwrap(), now)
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
        .receive_control(client.try_receive_control(receive_limits()).unwrap(), now)
        .unwrap();
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    assert_eq!(replica.confirmed().len(), 2);
}
