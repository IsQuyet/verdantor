//! 进程内传输的顺序、共享与并发关闭合同。

use std::{sync::Arc, thread};

use content::ContentChunk;
use net::{
    ChunkResult, ClientTransport, PayloadSharing, ReceiveError, ServerTransport, local_connection,
};
use voxel::{ChunkData, ColumnKind, VoxelSample};
use world_state::{ChunkSnapshot, ChunkUpdate, GenerationId, UpdateResolution};

use super::fixtures::{batch, chunk, key, limits, manifest, run};

// 传输保留控制流顺序、区域共享存储且允许区域先到
#[test]
fn control_is_ordered_chunks_may_arrive_first_and_payloads_remain_shared() {
    let (mut client, mut server) = local_connection(limits(4, 1_000_000));
    assert_eq!(client.payload_sharing(), PayloadSharing::Shared);
    assert_eq!(server.payload_sharing(), PayloadSharing::Shared);
    let original = chunk();
    server.try_send_chunk(original.clone()).unwrap();
    let received = client
        .try_receive_chunk(super::fixtures::receive_limits())
        .unwrap();
    assert!(Arc::ptr_eq(
        original.update.content(),
        received.update.content()
    ));
    let UpdateResolution::Ready(before) = original.update.resolve(None).unwrap() else {
        panic!("完整载荷不依赖基底");
    };
    let UpdateResolution::Ready(after) = received.update.resolve(None).unwrap() else {
        panic!("完整载荷不依赖基底");
    };
    assert!(
        before
            .data()
            .data()
            .shares_column(after.data().data(), ColumnKind::Natural)
    );
    assert!(matches!(
        client.try_receive_control(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    ));
    for serial in 1..=4 {
        server.try_send_control(manifest(serial)).unwrap();
    }
    for serial in 1..=4 {
        assert_eq!(
            client
                .try_receive_control(super::fixtures::receive_limits())
                .unwrap(),
            manifest(serial)
        );
    }
}

// 并发关闭后的失败发送必须释放未被接收的载荷
#[test]
fn queued_payload_is_recovered_when_the_receiver_disconnects_during_send() {
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let worker_barrier = Arc::clone(&barrier);
    let (jobs, requests) = std::sync::mpsc::sync_channel::<(net::LocalServer, ChunkResult)>(0);
    let (finished, results) = std::sync::mpsc::sync_channel(0);
    let worker = thread::spawn(move || {
        while let Ok((mut server, result)) = requests.recv() {
            worker_barrier.wait();
            let _ = server.try_send_chunk(result);
            if finished.send(server).is_err() {
                break;
            }
        }
    });
    for round in 0..5000 {
        let (client, server) = local_connection(limits(1, 1_000_000));
        let payload = Arc::new(content::compile(&[]).unwrap());
        let held = Arc::downgrade(&payload);
        let result = ChunkResult {
            batch: batch(1),
            update: ChunkUpdate::full(ChunkSnapshot::baseline(
                run(),
                key(0),
                GenerationId::from_hash(blake3::hash(b"race")),
                ContentChunk::new(payload, ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            )),
        };
        jobs.send((server, result)).unwrap();
        barrier.wait();
        drop(client);
        let server = results
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(held.strong_count(), 0, "round={round}");
        drop(server);
    }
    drop(jobs);
    worker.join().unwrap();
}
