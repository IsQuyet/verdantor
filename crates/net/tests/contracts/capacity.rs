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
