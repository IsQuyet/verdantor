use std::mem::size_of;

use net::{
    ClientControl, ClientTransport, SendRejected, ServerControl, ServerTransport, local_connection,
};

use super::super::fixtures::{
    approval, batch, chunk, interest_request, key, limits, receive_limits, run, subscription,
};
use super::receive::{
    assert_client_control_receive_boundary, assert_server_control_receive_boundary,
};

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
            client.try_receive_chunk(receive_limits()).unwrap();
        } else {
            assert!(matches!(
                server.try_send_chunk(detailed.clone()),
                Err(SendRejected::Full(_))
            ));
        }
        client.try_receive_chunk(receive_limits()).unwrap();
        server.try_send_chunk(detailed.clone()).unwrap();
        client.try_receive_chunk(receive_limits()).unwrap();
    }
}

// 范围清单的目录对象和退出列表都进入队列字节预算，拒绝后不占用容量。
#[test]
fn range_membership_heap_is_charged_at_exact_queue_boundary() {
    let at = world_state::CommitPoint::baseline(run());
    let manifest = net::BatchManifest::range(
        batch(2),
        at,
        at,
        approval(1),
        vec![key(2)],
        vec![key(0), key(1)],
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
                client.try_receive_control(receive_limits()).unwrap(),
                ServerControl::Manifest(manifest.clone())
            );
        } else {
            assert!(matches!(result, Err(SendRejected::TooLarge(_))));
            server
                .try_send_control(ServerControl::Cancelled(batch(2)))
                .unwrap();
            client.try_receive_control(receive_limits()).unwrap();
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
                client.try_receive_control(receive_limits()).unwrap(),
                control
            );
            server.try_send_control(rejected.into_message()).unwrap();
            assert_eq!(
                client.try_receive_control(receive_limits()).unwrap(),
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
                client.try_receive_control(receive_limits()).unwrap(),
                ServerControl::Cancelled(batch(1))
            );
        }
    }
    let (mut client, mut server) = local_connection(limits(2, 2 * exact - 1));
    server.try_send_control(control.clone()).unwrap();
    let rejected = server.try_send_control(control.clone()).unwrap_err();
    assert!(matches!(rejected, SendRejected::Full(_)));
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        control
    );
    server.try_send_control(rejected.into_message()).unwrap();
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        control
    );
    let (mut client, mut server) = local_connection(limits(2, 2 * exact));
    server.try_send_control(control.clone()).unwrap();
    server.try_send_control(control.clone()).unwrap();
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        control
    );
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        control
    );
}

// 版本化需求按内联消息尺寸计费，兴趣结果另计其固定 Box 对象的 Rust 留存尺寸。
#[test]
fn interest_messages_count_inline_values_at_exact_queue_boundaries() {
    let request = interest_request(1);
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
                assert_eq!(server.try_receive(receive_limits()).unwrap(), request);
            } else {
                assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
            }
        }
    }

    let approval = approval(1);
    let response = net::InterestResponse::new(
        subscription(),
        interest_request(1),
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
                client.try_receive_control(receive_limits()).unwrap(),
                control
            );
        } else {
            assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
        }
    }
}
