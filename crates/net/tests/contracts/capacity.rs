//! 进程内传输队列的容量与失败恢复合同。

use std::{mem::size_of, thread};

use net::{
    ClientControl, ClientTransport, SendRejected, ServerControl, ServerTransport, local_connection,
};

use super::fixtures::{batch, chunk, limits, manifest, subscription};

// 慢消费者只占满对应区域队列，其他控制队列仍可发送
#[test]
fn slow_consumer_fills_only_its_queue_without_blocking_other_queues() {
    let (mut client, mut server) = local_connection(limits(1, 1_000_000));
    let (release, held) = std::sync::mpsc::sync_channel(0);
    let consumer = thread::spawn(move || {
        held.recv().unwrap();
        client.try_receive_chunk().unwrap();
        client
    });
    server.try_send_chunk(chunk()).unwrap();
    let rejected = server.try_send_chunk(chunk()).unwrap_err();
    assert!(matches!(rejected, SendRejected::Full(_)));
    server.try_send_control(manifest(1)).unwrap();
    release.send(()).unwrap();
    let mut client = consumer.join().unwrap();
    server.try_send_chunk(rejected.into_message()).unwrap();
    assert_eq!(client.try_receive_control().unwrap(), manifest(1));
    client.try_receive_chunk().unwrap();
}

// 排队字节数独立于条目数限制，出队后归还字节预算
#[test]
fn byte_budget_limits_total_queued_size_and_dequeue_returns_capacity() {
    let (mut client, mut server) = local_connection(limits(4, size_of::<ClientControl>()));
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
    let rejected = client
        .try_send(ClientControl::Resync(subscription()))
        .unwrap_err();
    assert!(matches!(rejected, SendRejected::Full(_)));
    assert_eq!(
        server.try_receive().unwrap(),
        ClientControl::Cancel(subscription())
    );
    client.try_send(rejected.into_message()).unwrap();
    assert_eq!(
        server.try_receive().unwrap(),
        ClientControl::Resync(subscription())
    );
}

// 单条消息超限立即失败，失败消息不占用队列容量
#[test]
fn oversized_message_fails_immediately_without_consuming_capacity() {
    let (mut client, mut server) = local_connection(limits(4, size_of::<ServerControl>()));
    let rejected = server.try_send_control(manifest(1)).unwrap_err();
    assert!(matches!(rejected, SendRejected::TooLarge(_)));
    server
        .try_send_control(ServerControl::Cancelled(batch(1)))
        .unwrap();
    assert_eq!(
        client.try_receive_control().unwrap(),
        ServerControl::Cancelled(batch(1))
    );
}

// 详细历史的共享数组按每条消息计费，拒绝发送与出队都会保全字节预算。
#[test]
fn detailed_brick_history_counts_toward_queue_bytes_without_shared_deductions() {
    let original = chunk();
    let world_state::UpdateResolution::Ready(snapshot) = original.update.resolve(None).unwrap()
    else {
        panic!("完整载荷不依赖基底");
    };
    let history = world_state::BrickChanges::BASELINE
        .advanced(world_state::CommitSeq::new(1), [1, 0, 0])
        .unwrap();
    let detailed = net::ChunkResult {
        batch: original.batch,
        update: world_state::ChunkUpdate::full(
            world_state::ChunkSnapshot::new(
                snapshot.key(),
                snapshot.generation(),
                snapshot.data().clone(),
                snapshot.column_versions(),
                world_state::CommitPoint::new(
                    snapshot.changed_at().run(),
                    world_state::CommitSeq::new(1),
                ),
                history.clone(),
            )
            .unwrap(),
        ),
    };
    let old_charge = size_of::<net::ChunkResult>() + original.update.memory_usage().heap_bytes;
    let exact = old_charge + history.memory_usage().heap_bytes;
    assert!(exact > old_charge);
    let (_client, mut server) = local_connection(limits(4, old_charge));
    assert!(matches!(
        server.try_send_chunk(detailed.clone()),
        Err(SendRejected::TooLarge(_))
    ));
    for capacity in [2 * exact - 1, 2 * exact] {
        let (mut client, mut server) = local_connection(limits(4, capacity));
        server.try_send_chunk(detailed.clone()).unwrap();
        if capacity == 2 * exact {
            server.try_send_chunk(detailed.clone()).unwrap();
            client.try_receive_chunk().unwrap();
        } else {
            assert!(matches!(
                server.try_send_chunk(detailed.clone()),
                Err(SendRejected::Full(_))
            ));
        }
        client.try_receive_chunk().unwrap();
        server.try_send_chunk(detailed.clone()).unwrap();
        client.try_receive_chunk().unwrap();
    }
}

// 范围清单的目录对象和退出列表都进入队列字节预算，拒绝后不占用容量。
#[test]
fn range_membership_heap_is_charged_at_exact_queue_boundary() {
    let at = world_state::CommitPoint::baseline(super::fixtures::run());
    let manifest = net::BatchManifest::range(
        batch(2),
        at,
        at,
        vec![super::fixtures::key(2)],
        vec![super::fixtures::key(0), super::fixtures::key(1)],
    )
    .unwrap();
    assert_eq!(
        manifest.heap_bytes(),
        2 * size_of::<Box<[space::ChunkKey]>>() + 3 * size_of::<space::ChunkKey>()
    );
    let exact = size_of::<ServerControl>() + manifest.heap_bytes();
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let result = server.try_send_control(ServerControl::Manifest(manifest.clone()));
        if capacity == exact {
            result.unwrap();
            assert_eq!(
                client.try_receive_control().unwrap(),
                ServerControl::Manifest(manifest.clone())
            );
        } else {
            assert!(matches!(result, Err(SendRejected::TooLarge(_))));
            server
                .try_send_control(ServerControl::Cancelled(batch(2)))
                .unwrap();
            client.try_receive_control().unwrap();
        }
    }
}

// 安装和丢弃事实的区域列表都进入真实控制队列计费，出队后归还全部容量。
#[test]
fn held_fact_lists_count_toward_control_queue_budget() {
    let keys = vec![super::fixtures::key(0), super::fixtures::key(1)].into_boxed_slice();
    let controls = [
        ClientControl::Installed {
            fact: std::num::NonZeroU64::MIN,
            batch: batch(1),
            discarded: keys.clone(),
        },
        ClientControl::Discarded {
            fact: std::num::NonZeroU64::MIN,
            subscription: subscription(),
            keys,
        },
    ];
    let exact = size_of::<ClientControl>() + 2 * size_of::<space::ChunkKey>();
    for control in controls {
        for capacity in [exact - 1, exact] {
            let (mut client, mut server) = local_connection(limits(2, capacity));
            let sent = client.try_send(control.clone());
            if capacity == exact {
                sent.unwrap();
                assert!(matches!(
                    client.try_send(control.clone()),
                    Err(SendRejected::Full(_))
                ));
                assert_eq!(server.try_receive().unwrap(), control);
                client.try_send(control.clone()).unwrap();
                assert_eq!(server.try_receive().unwrap(), control);
            } else {
                assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
                client
                    .try_send(ClientControl::Cancel(subscription()))
                    .unwrap();
                server.try_receive().unwrap();
            }
        }
    }
}

// 审计页逐项计费，精确字节边界与背压重试完整保留同一页内容。
#[test]
fn audit_page_entries_are_charged_at_the_exact_queue_boundary() {
    let entry = net::HoldingEntry {
        key: super::fixtures::key(0),
        revision: world_state::ChunkRevisionId::from_hash(blake3::hash(b"page revision")),
        observed: world_state::CommitPoint::baseline(super::fixtures::run()),
    };
    let page = ClientControl::AuditPage {
        round: net::AuditId::new(subscription(), std::num::NonZeroU64::MIN),
        offset: 0,
        entries: vec![entry].into_boxed_slice(),
    };
    let exact = size_of::<ClientControl>() + size_of::<net::HoldingEntry>();
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let result = client.try_send(page.clone());
        if capacity == exact {
            result.unwrap();
            let rejected = client.try_send(page.clone()).unwrap_err();
            assert!(matches!(rejected, SendRejected::Full(_)));
            assert_eq!(server.try_receive().unwrap(), page);
            client.try_send(rejected.into_message()).unwrap();
            assert_eq!(server.try_receive().unwrap(), page);
        } else {
            assert!(matches!(result, Err(SendRejected::TooLarge(_))));
            client
                .try_send(ClientControl::Cancel(subscription()))
                .unwrap();
            assert_eq!(
                server.try_receive().unwrap(),
                ClientControl::Cancel(subscription())
            );
        }
    }
}

// 条目队列已满时失败发送反复返还预留的字节预算
#[test]
fn full_entry_queue_returns_reserved_bytes_on_each_failed_send() {
    let (mut client, mut server) = local_connection(limits(1, size_of::<ClientControl>() * 2));
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
    for _ in 0..10 {
        assert!(matches!(
            client.try_send(ClientControl::Resync(subscription())),
            Err(SendRejected::Full(_))
        ));
    }
    server.try_receive().unwrap();
    client
        .try_send(ClientControl::Resync(subscription()))
        .unwrap();
    server.try_receive().unwrap();
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
}
