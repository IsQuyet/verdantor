use std::{sync::Arc, time::Instant};

use net::{BatchChange, ServerControl};
use proptest::{prelude::*, test_runner::TestCaseResult};
use replica::{AdoptOutcome, ReceiveOutcome, ReplicaError, SyncState};

use super::super::fixtures::{at, batch};
use super::fixtures::{density, established, manifest, packet, replica, subscription};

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
