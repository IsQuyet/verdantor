use std::mem::size_of;

use net::{
    ClientControl, ClientTransport, ReceiveError, ReceiveLimits, ServerControl, ServerTransport,
    local_connection,
};

use super::super::fixtures::{batch, chunk, key, limits, manifest, run, subscription};

fn receive_limits(owned_bytes: usize) -> ReceiveLimits {
    ReceiveLimits {
        owned_bytes: std::num::NonZeroUsize::new(owned_bytes).unwrap(),
        construction_extra_bytes: 0,
    }
}

pub(super) fn assert_client_control_receive_boundary(message: &ClientControl, exact: usize) {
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

pub(super) fn assert_server_control_receive_boundary(message: &ServerControl, exact: usize) {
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
        observed: world_state::CommitPoint::baseline(run()),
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
