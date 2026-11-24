use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Instant,
};

use net::{ClientControl, ServerControl, ServerTransport};
use space::ChunkKey;

use super::super::session::Link;
use super::fixtures::{established_client, receive_limits, test_approval};
use crate::{AdoptOutcome, ClientError, GroupId, ReplicaError};

// 已发生前缀由下一事实号唯一派生，初始、常规和耗尽边界均不另存水位。
#[test]
fn produced_fact_prefix_is_derived_from_the_next_number() {
    let (mut client, _server, _, _) = established_client();
    for (next, expected) in [
        (Some(NonZeroU64::MIN), None),
        (NonZeroU64::new(2), Some(NonZeroU64::MIN)),
        (Some(NonZeroU64::MAX), NonZeroU64::new(u64::MAX - 1)),
        (None, Some(NonZeroU64::MAX)),
    ] {
        client.next_fact = next;
        assert_eq!(client.fact_prefix(), expected);
    }
}

// 最后事实号可分配给已发生的丢弃，待发槽占用此号后不能再采用新事实。
#[test]
fn final_fact_sequence_is_reserved_before_mutating_held_state() {
    let (mut client, mut server, subscription, key) = established_client();
    client.next_fact = Some(NonZeroU64::MAX);
    assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
    assert!(client.next_fact.is_none());
    assert_eq!(client.fact_prefix(), Some(NonZeroU64::MAX));
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::Discarded {
            fact: NonZeroU64::MAX,
            ..
        }
    ));
    let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
    let run = client.run;
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                batch,
                net::BatchChange::Delta {
                    base: world_state::CommitPoint::baseline(run),
                    target: world_state::CommitPoint::new(run, world_state::CommitSeq::new(1)),
                },
                test_approval(&client, GroupId(0)),
                vec![],
            )
            .unwrap(),
        ))
        .unwrap();
    let now = Instant::now();
    client.receive(now);
    let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
    let ready = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(
        client.adopt(GroupId(0), ready, now),
        Err(ReplicaError::FactCapacity)
    );
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::MAX,
            subscription,
            keys: vec![key].into_boxed_slice()
        }
    );
    assert!(client.next_fact.is_none());
}

// 实际丢弃即固定事实号，多轮发送背压沿用同一号且不重复推进已发生前缀。
#[test]
fn backpressure_keeps_the_fact_number_assigned_at_discard() {
    let (mut client, mut server, subscription, key) = established_client();
    let blocker = ClientControl::Cancel(subscription);
    let Link::Online(transport) = &mut client.link else {
        panic!("测试连接应在线");
    };
    for _ in 0..client.limits.send_control.get() {
        transport.try_send(blocker.clone()).unwrap();
    }
    let serial = client.next_fact.unwrap();
    assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
    assert_eq!(client.next_fact, serial.checked_add(1));
    for _ in 0..3 {
        client.send();
        assert_eq!(client.next_fact, serial.checked_add(1));
        assert!(
            matches!(client.facts.front().unwrap().control(), ClientControl::Discarded { fact, .. } if fact == serial)
        );
    }
    for _ in 0..client.limits.send_control.get() {
        assert_eq!(server.try_receive(receive_limits()).unwrap(), blocker);
    }
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: serial,
            subscription,
            keys: vec![key].into_boxed_slice(),
        }
    );
    assert!(client.facts.front().is_none());
    assert_eq!(client.next_fact, serial.checked_add(1));
}

// 准备和失效采用保留事实前缀，成功采用在发送前即固定下一事实号。
#[test]
fn only_successful_adoption_advances_the_produced_fact_prefix() {
    let (mut client, mut server, subscription, _) = established_client();
    let expected = client.next_fact;
    let prefix = client.fact_prefix();
    let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
    let run = client.run;
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                batch,
                net::BatchChange::Delta {
                    base: world_state::CommitPoint::baseline(run),
                    target: world_state::CommitPoint::new(run, world_state::CommitSeq::new(1)),
                },
                test_approval(&client, GroupId(0)),
                vec![],
            )
            .unwrap(),
        ))
        .unwrap();
    let now = Instant::now();
    client.receive(now);
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(client.next_fact, expected);
    assert_eq!(
        client.adopt(GroupId(99), candidate, now),
        Ok(AdoptOutcome::Stale)
    );
    assert_eq!(client.next_fact, expected);
    assert_eq!(client.fact_prefix(), prefix);
    assert!(client.facts.front().is_none());
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert!(matches!(
        client.adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(_))
    ));
    assert_eq!(client.next_fact, expected.unwrap().checked_add(1));
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::Installed { fact, batch: installed, .. }
            if Some(fact) == expected && installed == batch
    ));
}

// 固定编号与载荷一起计费，少一字节时拒绝丢弃且保持事实前缀和确认图。
#[test]
fn numbered_fact_budget_is_checked_before_discard() {
    let (mut client, _server, _, key) = established_client();
    let bytes = size_of::<crate::facts::QueuedFact>() + size_of::<ChunkKey>();
    client.limits.pending_fact_bytes = NonZeroUsize::new(bytes - 1).unwrap();
    let expected = client.next_fact;
    let prefix = client.fact_prefix();
    let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
    assert_eq!(
        client.discard(GroupId(0), vec![key]),
        Err(ClientError::FactCapacity)
    );
    assert_eq!(client.next_fact, expected);
    assert_eq!(client.fact_prefix(), prefix);
    assert!(client.facts.front().is_none());
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    client.limits.pending_fact_bytes = NonZeroUsize::new(bytes).unwrap();
    assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
    assert_eq!(client.next_fact, expected.unwrap().checked_add(1));
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::Discarded { fact, .. } if Some(fact) == expected
    ));
}

// 耗尽事实号时拒绝丢弃并保持当前确认视图，不复用过去的事实身份。
#[test]
fn exhausted_fact_sequence_rejects_discard_without_changing_confirmation() {
    let (mut client, _server, _, key) = established_client();
    client.next_fact = None;
    let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
    assert_eq!(
        client.discard(GroupId(0), vec![key]),
        Err(ClientError::CounterExhausted)
    );
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    assert!(matches!(old.snapshot(key), voxel::Lookup::Known(_)));
}
