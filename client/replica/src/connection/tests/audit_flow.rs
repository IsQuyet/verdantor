use std::{
    num::{NonZeroU64, NonZeroUsize},
    time::Instant,
};

use net::{AuditId, AuditOutcome, ClientControl, ReceiveError, ServerControl, ServerTransport};

use super::super::session::Link;
use super::fixtures::{
    establish_other_empty_group, established_client, receive_limits, test_approval,
};
use crate::{AdoptOutcome, ClientError, GroupId};

// 单组冻结暂停采用与丢弃，其他组新事实可越过未完成的摘要构建继续发送。
#[test]
fn audit_freezes_one_group_without_blocking_other_facts() {
    let (mut client, mut server, subscription, key) = established_client();
    client.limits.groups = NonZeroUsize::new(2).unwrap();
    client.limits.audit.entries_per_tick = NonZeroUsize::MIN;
    let other = client.request(GroupId(1), key, 0, 0, 0, 0).unwrap();
    client.send();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == other)
    );
    let batch = net::BatchId::new(other, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                batch,
                net::BatchChange::Snapshot {
                    at: world_state::CommitPoint::baseline(client.run),
                },
                test_approval(&client, GroupId(1)),
                Vec::new(),
            )
            .unwrap(),
        ))
        .unwrap();
    client.receive(Instant::now());
    let other_candidate = client.prepare(GroupId(1), Instant::now()).unwrap().unwrap();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    assert!(
        client
            .prepare(GroupId(0), Instant::now())
            .unwrap()
            .is_none()
    );
    assert_eq!(
        client.discard(GroupId(0), vec![key]),
        Err(ClientError::AuditFrozen)
    );
    assert_eq!(
        client.adopt(GroupId(1), other_candidate, Instant::now()),
        Ok(AdoptOutcome::Applied(batch))
    );
    client.send();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Installed { fact, batch: actual, .. } if fact.get() == 2 && actual == batch)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    client.send();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::AuditFrozen { round: actual, through, .. } if actual == round && through.map(NonZeroU64::get) == Some(2))
    );
    assert_eq!(client.next_fact.map(NonZeroU64::get), Some(3));
}

// 冻结屏障在真实背压下保留原F，分页按credit复制并保持原事实前缀。
#[test]
fn audit_barrier_and_page_survive_transport_backpressure() {
    let (mut client, mut server, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    let blocker = ClientControl::Cancel(subscription);
    let Link::Online(transport) = &mut client.link else {
        panic!("在线连接");
    };
    for _ in 0..8 {
        transport.try_send(blocker.clone()).unwrap();
    }
    client.send();
    client.send();
    assert!(
        matches!(client.facts.front().unwrap().control(), ClientControl::AuditFrozen { through: Some(value), .. } if value == NonZeroU64::MIN)
    );
    for _ in 0..8 {
        assert_eq!(server.try_receive(receive_limits()).unwrap(), blocker);
    }
    client.send();
    let ClientControl::AuditFrozen {
        digest, through, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("摘要屏障");
    };
    assert_eq!(through, Some(NonZeroU64::MIN));
    assert_eq!(digest.count(), 1);
    server
        .try_send_control(ServerControl::AuditRead {
            round,
            offset: 0,
            credit: std::num::NonZeroU32::MIN,
        })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    let ClientControl::AuditPage {
        round: actual,
        offset,
        entries,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("持有页");
    };
    assert_eq!(actual, round);
    assert_eq!(offset, 0);
    assert_eq!(entries.len(), 1);
    let mut builder = net::HoldingDigestBuilder::new(client.content.id(), boundary);
    builder.push(entries[0]).unwrap();
    assert_eq!(builder.finish(), digest);
    server
        .try_send_control(ServerControl::AuditFinish {
            round,
            outcome: AuditOutcome::Reconciled,
        })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditEnded {
            round,
            end: net::AuditEnd::Finished
        }
    );
    server
        .try_send_control(ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Reconciled,
        })
        .unwrap();
    client.receive(Instant::now());
    assert!(client.audit.is_none());
    assert_eq!(client.next_fact.map(NonZeroU64::get), Some(2));
}

// 持续小事实只能使用轮到自己的服务机会，大页遇字节背压后仍须等到足够发送空间。
#[test]
fn audit_page_makes_progress_while_other_groups_produce_small_facts() {
    let (mut client, mut server, subscription, key) = established_client();
    let other = establish_other_empty_group(&mut client, &mut server, key);
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditFrozen { .. }
    ));
    let probe_manifest = net::BatchManifest::new(
        net::BatchId::new(other, NonZeroU64::new(2).unwrap()),
        net::BatchChange::Delta {
            base: world_state::CommitPoint::baseline(client.run),
            target: world_state::CommitPoint::new(client.run, world_state::CommitSeq::new(1)),
        },
        test_approval(&client, GroupId(1)),
        Vec::new(),
    )
    .unwrap();
    let bytes = (size_of::<ClientControl>() + size_of::<net::HoldingEntry>())
        .max(size_of::<ServerControl>() + probe_manifest.heap_bytes());
    let queue = net::QueueLimits {
        messages: NonZeroUsize::new(16).unwrap(),
        bytes: NonZeroUsize::new(bytes).unwrap(),
    };
    let (transport, next_server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    client.link = Link::Online(Box::new(transport));
    server = next_server;
    server
        .try_send_control(ServerControl::AuditRead {
            round,
            offset: 0,
            credit: std::num::NonZeroU32::MIN,
        })
        .unwrap();
    client.receive(Instant::now());
    let Link::Online(transport) = &mut client.link else {
        panic!("在线连接");
    };
    let queued = bytes / size_of::<ClientControl>();
    for _ in 0..queued {
        transport
            .try_send(ClientControl::Cancel(subscription))
            .unwrap();
    }
    client.send_class = 1;
    client.send();
    let mut delivered = false;
    for seq in 1..=16 {
        if matches!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::AuditPage { .. }
        ) {
            delivered = true;
            break;
        }
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    net::BatchId::new(other, NonZeroU64::new(seq + 1).unwrap()),
                    net::BatchChange::Delta {
                        base: world_state::CommitPoint::new(
                            client.run,
                            world_state::CommitSeq::new(seq - 1),
                        ),
                        target: world_state::CommitPoint::new(
                            client.run,
                            world_state::CommitSeq::new(seq),
                        ),
                    },
                    test_approval(&client, GroupId(1)),
                    Vec::new(),
                )
                .unwrap(),
            ))
            .unwrap();
        client.receive(Instant::now());
        if let Some(candidate) = client.prepare(GroupId(1), Instant::now()).unwrap() {
            client.adopt(GroupId(1), candidate, Instant::now()).unwrap();
        }
        client.send();
    }
    assert!(delivered, "持续小事实不应耗尽大页积累字节空间的机会");
}
