//! 进程内传输两端退出时的载荷与消息回收合同。

use std::sync::Arc;

use net::{
    ClientControl, ClientTransport, ReceiveError, SendRejected, ServerTransport, local_connection,
};

use super::fixtures::{chunk, limits, manifest, subscription};

// 接收端退出会释放排队载荷，但发送端仍存活并报告断开
#[test]
fn dropping_receiver_releases_queued_payload_and_sender_remains_alive() {
    let (client, mut server) = local_connection(limits(1, 1_000_000));
    let result = chunk();
    let held = Arc::downgrade(result.update.content());
    server.try_send_chunk(result).unwrap();
    assert_eq!(held.strong_count(), 1);
    drop(client);
    assert_eq!(held.strong_count(), 0);
    assert!(matches!(
        server.try_send_chunk(chunk()),
        Err(SendRejected::Disconnected(_))
    ));
}

// 发送端关闭后接收端先排空，断开时原样返还未接纳消息
#[test]
fn dropping_sender_drains_queued_messages_then_reports_disconnect_and_returns_rejected_message() {
    let (mut client, mut server) = local_connection(limits(1, 1_000_000));
    server.try_send_control(manifest(1)).unwrap();
    drop(server);
    assert_eq!(
        client
            .try_receive_control(super::fixtures::receive_limits())
            .unwrap(),
        manifest(1)
    );
    assert_eq!(
        client.try_receive_control(super::fixtures::receive_limits()),
        Err(ReceiveError::Disconnected)
    );
    assert!(matches!(
        client.try_receive_chunk(super::fixtures::receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    let rejected = client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap_err();
    assert!(matches!(rejected, SendRejected::Disconnected(_)));
    assert_eq!(
        rejected.into_message(),
        ClientControl::Cancel(subscription())
    );
}
