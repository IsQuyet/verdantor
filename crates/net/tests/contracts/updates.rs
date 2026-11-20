//! 完整与 Brick 补丁载荷共用传输容量模型，不以消息名称替代实际计费。

use std::mem::size_of;

use content::ContentChunk;
use net::{
    ChunkResult, ClientControl, ClientTransport, ReceiveError, SendRejected, ServerTransport,
    local_connection,
};
use voxel::{ChunkIndex, NaturalId, NaturalSample};
use world_state::{
    ChunkBase, ChunkSnapshot, ChunkUpdate, ChunkUpdateKind, ColumnVersion, CommitPoint, CommitSeq,
    UpdateResolution,
};

use super::fixtures::{batch, chunk, limits};

// 单 Brick 补丁只拥有选中载荷，精确排队界限同时计入目标历史并在出队后归还。
#[test]
fn patch_payload_has_its_own_exact_queue_budget_and_releases_it_on_receive() {
    let original = chunk();
    let UpdateResolution::Ready(base) = original.update.resolve(None).unwrap() else {
        panic!("完整载荷不依赖基底");
    };
    let mut editor = base.data().data().edit();
    editor.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), 144).unwrap(),
    );
    let target = ChunkSnapshot::new(
        base.key(),
        base.generation(),
        ContentChunk::new(base.data().content().clone(), editor.finish()).unwrap(),
        [
            ColumnVersion::from_commit(CommitSeq::new(1)),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        CommitPoint::new(base.changed_at().run(), CommitSeq::new(1)),
        base.brick_changes()
            .advanced(CommitSeq::new(1), [1, 0, 0])
            .unwrap(),
    )
    .unwrap();
    let full = ChunkUpdate::full(target);
    let patch = full
        .as_patch(ChunkBase::new(&base, CommitPoint::baseline(base.changed_at().run())).unwrap())
        .unwrap();
    assert_eq!(patch.kind(), ChunkUpdateKind::Patch);
    assert_eq!(patch.masks(), [1, 0, 0]);
    assert!(patch.memory_usage().total_bytes() < full.memory_usage().total_bytes());
    let message = ChunkResult {
        batch: batch(2),
        update: patch,
    };
    let exact = size_of::<ChunkResult>() + message.update.memory_usage().heap_bytes;
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let sent = server.try_send_chunk(message.clone());
        if capacity < exact {
            assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
            assert!(matches!(
                client.try_receive_chunk(super::fixtures::receive_limits()),
                Err(ReceiveError::Empty)
            ));
        } else {
            sent.unwrap();
            assert!(matches!(
                server.try_send_chunk(message.clone()),
                Err(SendRejected::Full(_))
            ));
            let received = client
                .try_receive_chunk(super::fixtures::receive_limits())
                .unwrap();
            assert_eq!(received.update, message.update);
            server.try_send_chunk(message.clone()).unwrap();
            assert_eq!(
                client
                    .try_receive_chunk(super::fixtures::receive_limits())
                    .unwrap()
                    .update,
                message.update
            );
        }
    }
}

// 缺基底反馈是固定大小的请求，不占安装事实号，排队失败仍能原样重发。
#[test]
fn missing_base_request_obeys_fixed_control_budget_without_consuming_capacity_on_failure() {
    let target = chunk().update.revision();
    let request = ClientControl::MissingBase {
        batch: batch(2),
        key: super::fixtures::key(0),
        target,
    };
    let exact = size_of::<ClientControl>();
    for capacity in [exact - 1, exact] {
        let (mut client, mut server) = local_connection(limits(2, capacity));
        let sent = client.try_send(request.clone());
        if capacity < exact {
            assert!(matches!(sent, Err(SendRejected::TooLarge(_))));
            assert!(matches!(
                server.try_receive(super::fixtures::receive_limits()),
                Err(ReceiveError::Empty)
            ));
        } else {
            sent.unwrap();
            let returned = client.try_send(request.clone()).unwrap_err();
            assert!(matches!(returned, SendRejected::Full(_)));
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                request
            );
            client.try_send(returned.into_message()).unwrap();
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                request
            );
        }
    }
}
