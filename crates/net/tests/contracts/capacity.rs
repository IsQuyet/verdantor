//! 进程内传输队列的容量与失败恢复合同。

use std::{mem::size_of, thread};

use net::{
    ClientControl, ClientTransport, ReceiveError, ReceiveLimits, SendRejected, ServerControl,
    ServerTransport, local_connection,
};

use super::fixtures::{batch, chunk, key, limits, manifest, subscription};

fn receive_limits(owned_bytes: usize) -> ReceiveLimits {
    ReceiveLimits {
        owned_bytes: std::num::NonZeroUsize::new(owned_bytes).unwrap(),
        construction_extra_bytes: 0,
    }
}

fn assert_client_control_receive_boundary(message: &ClientControl, exact: usize) {
    for owned_bytes in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, 1_000_000));
        client.try_send(message.clone()).unwrap();
        let result = server.try_receive(receive_limits(owned_bytes));
        if owned_bytes == exact {
            assert_eq!(&result.unwrap(), message);
        } else {
            assert_eq!(result, Err(ReceiveError::TooLarge));
        }
    }
}

fn assert_server_control_receive_boundary(message: &ServerControl, exact: usize) {
    for owned_bytes in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, 1_000_000));
        server.try_send_control(message.clone()).unwrap();
        let result = client.try_receive_control(receive_limits(owned_bytes));
        if owned_bytes == exact {
            assert_eq!(&result.unwrap(), message);
        } else {
            assert_eq!(result, Err(ReceiveError::TooLarge));
        }
    }
}

fn assert_chunk_receive_boundary(message: &net::ChunkResult, exact: usize) {
    for owned_bytes in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, 1_000_000));
        server.try_send_chunk(message.clone()).unwrap();
        let result = client.try_receive_chunk(receive_limits(owned_bytes));
        if owned_bytes == exact {
            let received = result.unwrap();
            assert_eq!(received.batch, message.batch);
            assert_eq!(received.update.revision(), message.update.revision());
        } else {
            assert!(matches!(result, Err(ReceiveError::TooLarge)));
        }
    }
}

// 慢消费者只占满对应区域队列，其他控制队列仍可发送
#[test]
fn slow_consumer_fills_only_its_queue_without_blocking_other_queues() {
    let (mut client, mut server) = local_connection(limits(1, 1_000_000));
    let (release, held) = std::sync::mpsc::sync_channel(0);
    let consumer = thread::spawn(move || {
        held.recv().unwrap();
        client
            .try_receive_chunk(super::fixtures::receive_limits())
            .unwrap();
        client
    });
    server.try_send_chunk(chunk()).unwrap();
    let rejected = server.try_send_chunk(chunk()).unwrap_err();
    assert!(matches!(rejected, SendRejected::Full(_)));
    server.try_send_control(manifest(1)).unwrap();
    release.send(()).unwrap();
    let mut client = consumer.join().unwrap();
    server.try_send_chunk(rejected.into_message()).unwrap();
    assert_eq!(
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
        manifest(1)
    );
    client
        .try_receive_chunk(super::fixtures::receive_limits())
        .unwrap();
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Cancel(subscription())
    );
    client.try_send(rejected.into_message()).unwrap();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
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
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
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
            client
                .try_receive_chunk(super::fixtures::receive_limits())
                .unwrap();
        } else {
            assert!(matches!(
                server.try_send_chunk(detailed.clone()),
                Err(SendRejected::Full(_))
            ));
        }
        client
            .try_receive_chunk(super::fixtures::receive_limits())
            .unwrap();
        server.try_send_chunk(detailed.clone()).unwrap();
        client
            .try_receive_chunk(super::fixtures::receive_limits())
            .unwrap();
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
        super::fixtures::approval(1),
        vec![super::fixtures::key(2)],
        vec![super::fixtures::key(0), super::fixtures::key(1)],
    )
    .unwrap();
    assert_eq!(
        manifest.heap_bytes(),
        2 * size_of::<Box<[space::ChunkKey]>>()
            + 3 * size_of::<space::ChunkKey>()
            + size_of::<net::InterestApproval>()
    );
    let exact = size_of::<ServerControl>() + manifest.heap_bytes();
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let result = server.try_send_control(ServerControl::Manifest(manifest.clone()));
        if capacity == exact {
            result.unwrap();
            assert_eq!(
                client
                    .try_receive_control(super::fixtures::receive_limits())
                    .unwrap(),
                ServerControl::Manifest(manifest.clone())
            );
        } else {
            assert!(matches!(result, Err(SendRejected::TooLarge(_))));
            server
                .try_send_control(ServerControl::Cancelled(batch(2)))
                .unwrap();
            client
                .try_receive_control(super::fixtures::receive_limits())
                .unwrap();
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
                assert_eq!(
                    server
                        .try_receive(super::fixtures::receive_limits())
                        .unwrap(),
                    control
                );
                client.try_send(control.clone()).unwrap();
                assert_eq!(
                    server
                        .try_receive(super::fixtures::receive_limits())
                        .unwrap(),
                    control
                );
            } else {
                assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
                client
                    .try_send(ClientControl::Cancel(subscription()))
                    .unwrap();
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap();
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
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                page
            );
            client.try_send(rejected.into_message()).unwrap();
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                page
            );
        } else {
            assert!(matches!(result, Err(SendRejected::TooLarge(_))));
            client
                .try_send(ClientControl::Cancel(subscription()))
                .unwrap();
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                ClientControl::Cancel(subscription())
            );
        }
    }
}

// 缓存报价页完整拥有的条目逐项计费，超限和背压均返还原页，出队后恢复预算。
#[test]
fn cache_page_entries_are_charged_at_the_exact_queue_boundary() {
    let entries = [0_i64, 1].map(|x| net::CacheEntry {
        key: super::fixtures::key(x),
        content: world_state::ChunkContentId::from_hash(blake3::hash(&x.to_be_bytes())),
    });
    let page = ClientControl::CachePage {
        offset: 3,
        entries: entries.into(),
    };
    let exact = size_of::<ClientControl>() + size_of_val(entries.as_slice());
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let result = client.try_send(page.clone());
        if capacity == exact {
            result.unwrap();
            let rejected = client.try_send(page.clone()).unwrap_err();
            assert!(matches!(rejected, SendRejected::Full(_)));
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                page
            );
            client.try_send(rejected.into_message()).unwrap();
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                page
            );
        } else {
            let rejected = result.unwrap_err();
            assert!(matches!(rejected, SendRejected::TooLarge(_)));
            assert_eq!(rejected.into_message(), page);
            client
                .try_send(ClientControl::Cancel(subscription()))
                .unwrap();
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                ClientControl::Cancel(subscription())
            );
        }
    }
}

// 缓存命中的箱装目标及详细 Brick 历史全额计费，共享描述符不抵扣重复消息的容量。
#[test]
fn cached_target_box_and_detailed_history_are_charged_at_the_exact_queue_boundary() {
    let original = chunk();
    let world_state::UpdateResolution::Ready(snapshot) = original.update.resolve(None).unwrap()
    else {
        panic!("完整载荷不依赖基底");
    };
    let history = world_state::BrickChanges::BASELINE
        .advanced(world_state::CommitSeq::new(1), [1, 0, 0])
        .unwrap();
    assert!(history.memory_usage().heap_bytes > 0);
    let detailed = world_state::ChunkUpdate::full(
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
    );
    let control = ServerControl::CachedTarget {
        batch: original.batch,
        target: Box::new(detailed.target().clone()),
    };
    let exact = size_of::<ServerControl>()
        + size_of::<world_state::ChunkTarget>()
        + history.memory_usage().heap_bytes;
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let result = server.try_send_control(control.clone());
        if capacity == exact {
            result.unwrap();
            let rejected = server.try_send_control(control.clone()).unwrap_err();
            assert!(matches!(rejected, SendRejected::Full(_)));
            assert_eq!(
                client
                    .try_receive_control(super::fixtures::receive_limits())
                    .unwrap(),
                control
            );
            server.try_send_control(rejected.into_message()).unwrap();
            assert_eq!(
                client
                    .try_receive_control(super::fixtures::receive_limits())
                    .unwrap(),
                control
            );
        } else {
            let rejected = result.unwrap_err();
            assert!(matches!(rejected, SendRejected::TooLarge(_)));
            assert_eq!(rejected.into_message(), control);
            server
                .try_send_control(ServerControl::Cancelled(batch(1)))
                .unwrap();
            assert_eq!(
                client
                    .try_receive_control(super::fixtures::receive_limits())
                    .unwrap(),
                ServerControl::Cancelled(batch(1))
            );
        }
    }
    let (mut client, mut server) = local_connection(limits(2, 2 * exact - 1));
    server.try_send_control(control.clone()).unwrap();
    let rejected = server.try_send_control(control.clone()).unwrap_err();
    assert!(matches!(rejected, SendRejected::Full(_)));
    assert_eq!(
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
        control
    );
    server.try_send_control(rejected.into_message()).unwrap();
    assert_eq!(
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
        control
    );
    let (mut client, mut server) = local_connection(limits(2, 2 * exact));
    server.try_send_control(control.clone()).unwrap();
    server.try_send_control(control.clone()).unwrap();
    assert_eq!(
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
        control
    );
    assert_eq!(
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
        control
    );
}

// 三个真实接收入口各自使用独立连接接受恰好 E，并终止性交付拒绝 E-1。
#[test]
fn all_receive_entries_enforce_the_exact_owned_byte_limit() {
    let request = ClientControl::Cancel(subscription());
    assert_client_control_receive_boundary(&request, size_of::<ClientControl>());

    let control = ServerControl::Cancelled(batch(1));
    assert_server_control_receive_boundary(&control, size_of::<ServerControl>());

    let result = chunk();
    let chunk_bytes = size_of::<net::ChunkResult>() + result.update.memory_usage().heap_bytes;
    assert_chunk_receive_boundary(&result, chunk_bytes);
}

// 每类变长控制对象及详细历史区域对象都按 Rust 留存费用接受 E 并拒绝 E-1。
#[test]
fn variable_control_messages_and_detailed_history_enforce_receive_boundaries() {
    let manifest = manifest(1);
    let ServerControl::Manifest(manifest_value) = &manifest else {
        unreachable!();
    };
    let manifest_bytes = size_of::<ServerControl>() + manifest_value.heap_bytes();
    assert_server_control_receive_boundary(&manifest, manifest_bytes);

    let original = chunk();
    let world_state::UpdateResolution::Ready(snapshot) = original.update.resolve(None).unwrap()
    else {
        panic!("完整载荷不依赖基底");
    };
    let history = world_state::BrickChanges::BASELINE
        .advanced(world_state::CommitSeq::new(1), [1, 0, 0])
        .unwrap();
    let target = world_state::ChunkSnapshot::new(
        snapshot.key(),
        snapshot.generation(),
        snapshot.data().clone(),
        snapshot.column_versions(),
        world_state::CommitPoint::new(snapshot.changed_at().run(), world_state::CommitSeq::new(1)),
        history.clone(),
    )
    .unwrap();
    let target_update = world_state::ChunkUpdate::full(target.clone());
    let target_usage = target_update.target().memory_usage();
    let target_control = ServerControl::CachedTarget {
        batch: original.batch,
        target: Box::new(target_update.target().clone()),
    };
    assert_server_control_receive_boundary(
        &target_control,
        size_of::<ServerControl>() + target_usage.inline_bytes + target_usage.heap_bytes,
    );

    let keys = vec![key(0), key(1)].into_boxed_slice();
    for control in [
        ClientControl::Installed {
            fact: std::num::NonZeroU64::MIN,
            batch: batch(1),
            discarded: keys.clone(),
        },
        ClientControl::Discarded {
            fact: std::num::NonZeroU64::MIN,
            subscription: subscription(),
            keys: keys.clone(),
        },
    ] {
        assert_client_control_receive_boundary(
            &control,
            size_of::<ClientControl>() + size_of_val(keys.as_ref()),
        );
    }

    let entry = net::HoldingEntry {
        key: key(0),
        revision: world_state::ChunkRevisionId::from_hash(blake3::hash(b"receive audit page")),
        observed: world_state::CommitPoint::baseline(super::fixtures::run()),
    };
    let audit_page = ClientControl::AuditPage {
        round: net::AuditId::new(subscription(), std::num::NonZeroU64::MIN),
        offset: 0,
        entries: vec![entry].into_boxed_slice(),
    };
    assert_client_control_receive_boundary(
        &audit_page,
        size_of::<ClientControl>() + size_of::<net::HoldingEntry>(),
    );

    let entries = [0_i64, 1].map(|x| net::CacheEntry {
        key: key(x),
        content: world_state::ChunkContentId::from_hash(blake3::hash(&x.to_be_bytes())),
    });
    let cache_page = ClientControl::CachePage {
        offset: 0,
        entries: entries.into(),
    };
    assert_client_control_receive_boundary(
        &cache_page,
        size_of::<ClientControl>() + size_of_val(entries.as_slice()),
    );

    let detailed = net::ChunkResult {
        batch: original.batch,
        update: world_state::ChunkUpdate::full(target),
    };
    let chunk_bytes = size_of::<net::ChunkResult>() + detailed.update.memory_usage().heap_bytes;
    for owned_bytes in [chunk_bytes - 1, chunk_bytes] {
        let (mut client, mut server) = local_connection(limits(2, 1_000_000));
        server.try_send_chunk(detailed.clone()).unwrap();
        let result = client.try_receive_chunk(receive_limits(owned_bytes));
        if owned_bytes == chunk_bytes {
            let received = result.unwrap();
            assert_eq!(received.batch, detailed.batch);
            assert_eq!(received.update.revision(), detailed.update.revision());
        } else {
            assert!(matches!(result, Err(ReceiveError::TooLarge)));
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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    client
        .try_send(ClientControl::Resync(subscription()))
        .unwrap();
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
}

// 版本化需求按内联消息尺寸计费，兴趣结果另计其固定 Box 对象的 Rust 留存尺寸。
#[test]
fn interest_messages_count_inline_values_at_exact_queue_boundaries() {
    let request = super::fixtures::interest_request(1);
    let requests = [
        ClientControl::Subscribe {
            subscription: subscription(),
            request,
        },
        ClientControl::UpdateInterest {
            subscription: subscription(),
            request,
        },
    ];
    let request_bytes = size_of::<ClientControl>();
    for request in requests {
        assert_client_control_receive_boundary(&request, request_bytes);
        for capacity in [request_bytes - 1, request_bytes] {
            let (mut client, mut server) = local_connection(limits(2, capacity));
            let sent = client.try_send(request.clone());
            if capacity == request_bytes {
                sent.unwrap();
                assert_eq!(
                    server
                        .try_receive(super::fixtures::receive_limits())
                        .unwrap(),
                    request
                );
            } else {
                assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
            }
        }
    }

    let approval = super::fixtures::approval(1);
    let response = net::InterestResponse::new(
        subscription(),
        super::fixtures::interest_request(1),
        net::InterestOutcome::Accepted,
        Some(approval),
    )
    .unwrap();
    let control = ServerControl::InterestResult(Box::new(response));
    let response_bytes = size_of::<ServerControl>() + size_of::<net::InterestResponse>();
    assert_server_control_receive_boundary(&control, response_bytes);
    for capacity in [response_bytes - 1, response_bytes] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let sent = server.try_send_control(control.clone());
        if capacity == response_bytes {
            sent.unwrap();
            assert_eq!(
                client
                    .try_receive_control(super::fixtures::receive_limits())
                    .unwrap(),
                control
            );
        } else {
            assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
        }
    }
}
