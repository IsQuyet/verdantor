use std::num::{NonZeroU64, NonZeroUsize};

#[cfg(feature = "profiling")]
use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use net::{ClientControl, ClientTransport, ReceiveError, ServerControl};
use space::{ChunkKey, SpaceId};
use voxel::Lookup;

#[cfg(feature = "profiling")]
use super::fixtures::ProfilingCapture;
use super::fixtures::{PendingPair, bounds, large_member, pending_pair, subscribe_member};
#[cfg(feature = "profiling")]
use crate::tests::publication::acknowledged_fixture;
use crate::tests::{publication::edited_update, support::RECEIVE_LIMITS};

// 两个小批交错回执时保护大队首，普通需求和费用变化保位，成功服务后让位。
#[test]
fn protected_large_head_accumulates_returned_capacity_across_interleaved_receipts() {
    let mut fixture = pending_pair();
    let (large, key, needed) = large_member(&mut fixture);
    let PendingPair {
        mut world,
        mut session,
        mut client,
        mut limits,
        now,
        batches,
        small_bytes,
    } = fixture;
    let limit = needed + small_bytes / 2;
    assert!(small_bytes * 2 <= limit);
    assert!(limit - small_bytes < needed);
    limits.pending_payload_bytes = NonZeroUsize::new(limit).unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    assert!(!session.subscriptions[&3].reconciliation.has_pending());
    assert!(session.subscriptions[&3].preparation.is_some());
    session.take_supply_work(large);
    for _ in 0..3 {
        session.supply(&mut world, limits, 0, now).unwrap();
    }
    assert_eq!(session.take_supply_work(large).0, 0);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batches[0],
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut world, &mut 3, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    assert!(!session.subscriptions[&1].reconciliation.has_pending());
    assert!(!session.subscriptions[&3].reconciliation.has_pending());
    assert!(session.subscriptions[&2].reconciliation.has_pending());
    let load = bounds(key);
    session.fixture_range(&mut world, large, load, load, 9);
    session
        .requests(&mut world, &mut 3, limits, 8, now)
        .unwrap();
    let Lookup::Known(current) = world.snapshot(key) else {
        panic!("大候选驻留");
    };
    world.publish(vec![edited_update(&current, 200)]).unwrap();
    session.supply(&mut world, limits, 0, now).unwrap();
    assert!(!session.subscriptions[&1].reconciliation.has_pending());
    assert!(!session.subscriptions[&3].reconciliation.has_pending());
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: batches[1],
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut world, &mut 3, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("先服务大队首");
    };
    assert_eq!(manifest.id().subscription(), large);
    assert_eq!(manifest.required(), &[key]);
    assert_eq!(
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap().batch,
        manifest.id()
    );
    assert!(session.pending_payload_bytes().unwrap() <= limit);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut world, &mut 3, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    assert!(session.subscriptions[&1].reconciliation.has_pending());
}

// 仅 W 不足仍保有顺位；旧批回执正常释放额度后直接服务该队首。
#[test]
fn workspace_shortage_keeps_qualification_until_existing_batches_release_capacity() {
    let mut fixture = pending_pair();
    fixture.limits.pending_payload_bytes = NonZeroUsize::new(2 * fixture.small_bytes).unwrap();
    subscribe_member(
        &mut fixture,
        3,
        ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap(),
    );
    let PendingPair {
        mut world,
        mut session,
        mut client,
        limits,
        now,
        batches,
        ..
    } = fixture;
    session.supply(&mut world, limits, 0, now).unwrap();
    let head = &session.subscriptions[&3];
    assert!(head.preparation.is_some());
    assert!(!head.reconciliation.has_pending());
    assert_eq!(
        session
            .subscriptions
            .get_mut(&3)
            .unwrap()
            .reconciliation
            .take_snapshot_checks(),
        0
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batches[0],
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut world, &mut 3, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    assert!(session.subscriptions[&3].reconciliation.has_pending());
    assert!(session.subscriptions[&2].reconciliation.has_pending());
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("W 等待后的合法批次");
    };
    assert_eq!(manifest.id().subscription().serial().get(), 3);
}

// 未驻留候选保持 missing，却释放准备资格，使后继真实可服务者取得空闲额度。
#[test]
fn not_ready_members_release_qualification_without_blocking_ready_followers() {
    let mut fixture = pending_pair();
    fixture.limits.pending_payload_bytes = NonZeroUsize::new(2 * fixture.small_bytes).unwrap();
    let waiting = subscribe_member(
        &mut fixture,
        3,
        ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap(),
    );
    subscribe_member(
        &mut fixture,
        4,
        ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap(),
    );
    let PendingPair {
        mut world,
        mut session,
        mut client,
        limits,
        now,
        batches,
        ..
    } = fixture;
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batches[0],
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut world, &mut 4, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    assert!(session.subscriptions[&3].preparation.is_none());
    assert!(!session.subscriptions[&3].reconciliation.has_pending());
    assert_eq!(session.take_supply_work(waiting).2[2], 1);
    assert!(session.subscriptions[&4].reconciliation.has_pending());
}

// 取消或 Resync 移除受保护 owner 后，后继资格立即接管，旧在途批次仍保持原状态。
#[test]
fn removing_a_protected_head_releases_the_next_admission_opportunity() {
    for resync in [false, true] {
        let mut fixture = pending_pair();
        let (large, _, needed) = large_member(&mut fixture);
        let PendingPair {
            mut world,
            mut session,
            mut client,
            mut limits,
            now,
            batches,
            small_bytes,
        } = fixture;
        limits.pending_payload_bytes = NonZeroUsize::new(needed + small_bytes / 2).unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::MIN,
                batch: batches[0],
                discarded: Box::new([]),
            })
            .unwrap();
        session
            .requests(&mut world, &mut 3, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
        assert!(!session.subscriptions[&1].reconciliation.has_pending());
        client
            .try_send(if resync {
                ClientControl::Resync(large)
            } else {
                ClientControl::Cancel(large)
            })
            .unwrap();
        session
            .requests(&mut world, &mut 3, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
        assert!(!session.subscriptions.contains_key(&3));
        assert!(session.subscriptions[&1].reconciliation.has_pending());
        assert!(session.subscriptions[&2].reconciliation.has_pending());
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS),
            Err(ReceiveError::Empty)
        );
    }
}

// prepare 的时钟错误保留 TimedOut，并且不提交待确认批次或改写准备顺位。
#[cfg(feature = "profiling")]
#[test]
fn scoped_subscriber_records_prepare_timeout_without_state_commit() {
    use tracing_subscriber::layer::SubscriberExt;

    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    let (mut world, mut session, _, limits, _, original) = acknowledged_fixture(1);
    world
        .publish(vec![edited_update(&original[0], 200)])
        .unwrap();
    let before = (
        session.pending_payload_bytes().unwrap(),
        session.last_fact.clone(),
        session.subscriptions[&1].reconciliation.has_pending(),
        session.subscriptions[&1].delivery.is_some(),
    );
    let now = Instant::now();
    tracing::subscriber::with_default(subscriber, || {
        let mut samples = 0;
        let result = session.prepare_round(
            &mut world,
            limits,
            &mut || {
                samples += 1;
                if samples == 1 {
                    now
                } else {
                    now + limits.batch_max_age
                }
            },
            0,
        );
        assert!(matches!(result, Err(crate::DisconnectReason::TimedOut)));
        assert_eq!(samples, 2);
    });
    assert_eq!(
        (
            session.pending_payload_bytes().unwrap(),
            session.last_fact.clone(),
            session.subscriptions[&1].reconciliation.has_pending(),
            session.subscriptions[&1].delivery.is_some(),
        ),
        before
    );
    assert!(session.subscriptions[&1].preparation.is_some());
    let records = records.lock().unwrap();
    let mut events = records
        .iter()
        .filter(|record| record.contains("replication.sync.prepare.result"));
    let event = events.next().expect("prepare 超时结果事件");
    assert!(event.contains("outcome=\"failed\""));
    assert!(event.contains("error=Some(TimedOut)"));
    assert!(events.next().is_none());
}
