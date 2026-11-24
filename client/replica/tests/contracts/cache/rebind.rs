use std::{sync::Arc, time::Instant};

use bevy_app::App;
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, ReceiveError, ServerControl,
    ServerTransport, SessionId,
};
use replica::{AdoptOutcome, ClientSession, ConnectionStatus, GroupId, install_client};
use voxel::Lookup;
use world_state::ChunkUpdate;

use super::super::fixtures::{approval, batch, key, receive_limits, run};
use super::fixtures::{
    connection, context, current_run, limits, manifest, quoted_app, request_single_chunk, snapshot,
    target,
};

// 缓存目标可先于清单且重复到达，所有必要项到齐并实际采用前仍没有发布确认区域。
#[test]
fn cached_targets_remain_private_until_the_complete_batch_is_adopted() {
    let old = [snapshot(0, 1), snapshot(1, 1)];
    let (mut app, mut server, sub) = quoted_app(&old);
    let first = target(0);
    let second = target(1);
    let cached = ServerControl::CachedTarget {
        batch: batch(sub, 1),
        target: Box::new(ChunkUpdate::full(first.clone()).target().clone()),
    };
    server.try_send_control(cached.clone()).unwrap();
    server.try_send_control(cached).unwrap();
    app.update();
    server.try_send_control(manifest(sub)).unwrap();
    app.update();
    let now = Instant::now();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .at(),
        None
    );
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(sub, 1),
            target: Box::new(ChunkUpdate::full(second.clone()).target().clone()),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().at(), None);
    let Lookup::Known(candidate_first) = candidate.view().held_snapshot(key(0)) else {
        panic!("缓存候选");
    };
    assert_eq!(candidate_first.revision_id(), first.revision_id());
    assert_eq!(candidate_first.changed_at(), first.changed_at());
    assert_eq!(candidate_first.generation(), first.generation());
    assert_eq!(candidate_first.brick_changes(), first.brick_changes());
    assert!(
        candidate_first
            .data()
            .data()
            .shares_column(old[0].data().data(), voxel::ColumnKind::Natural)
    );
    assert_eq!(
        client.adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(batch(sub, 1)))
    );
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().len(), 2);
    assert_eq!(old[0].changed_at().run(), run());
}

// 一项坏候选只请求该冻结目标的Full，已验证命中保留在同一完整候选中。
#[test]
fn one_wrong_cached_payload_falls_back_without_losing_other_verified_hits() {
    let good = snapshot(0, 1);
    let (mut app, mut server, sub) = quoted_app(&[Arc::clone(&good), snapshot(1, 2)]);
    let targets = [target(0), target(1)];
    server.try_send_control(manifest(sub)).unwrap();
    for target in &targets {
        server
            .try_send_control(ServerControl::CachedTarget {
                batch: batch(sub, 1),
                target: Box::new(ChunkUpdate::full(target.clone()).target().clone()),
            })
            .unwrap();
    }
    app.update();
    let now = Instant::now();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::MissingBase {
            batch: batch(sub, 1),
            key: key(1),
            target: targets[1].revision_id()
        }
    );
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .len(),
        0
    );
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 1),
            update: ChunkUpdate::full(targets[1].clone()),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    let Lookup::Known(first) = candidate.view().held_snapshot(key(0)) else {
        panic!("保留命中");
    };
    assert!(
        first
            .data()
            .data()
            .shares_column(good.data().data(), voxel::ColumnKind::Natural)
    );
    let Lookup::Known(second) = candidate.view().held_snapshot(key(1)) else {
        panic!("补齐目标");
    };
    assert_eq!(second.revision_id(), targets[1].revision_id());
    assert_eq!(
        client.adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(batch(sub, 1)))
    );
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().len(), 2);
}

// 完全缺失的缓存也只形成该目标的修复义务，不将描述符当作空气或确认载荷。
#[test]
fn a_target_without_any_local_cache_waits_for_its_frozen_full() {
    let (transport, mut server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(21)),
        limits(),
        transport,
    )
    .unwrap();
    let sub = client.request(GroupId(0), key(0), 0, 0, 0, 0).unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    app.update();
    server.try_receive(receive_limits()).unwrap();
    let target = target(0);
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(
                batch(sub, 1),
                BatchChange::Snapshot {
                    at: target.changed_at(),
                },
                approval(sub),
                vec![key(0)],
            )
            .unwrap(),
        ))
        .unwrap();
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(sub, 1),
            target: Box::new(ChunkUpdate::full(target.clone()).target().clone()),
        })
        .unwrap();
    app.update();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), Instant::now())
            .unwrap()
            .is_none()
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::MissingBase {
            batch: batch(sub, 1),
            key: key(0),
            target: target.revision_id()
        }
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .held_len(),
        0
    );
}

// 当前批次收到旧运行目标属于来源错误，不能降格成缺缓存修复。
#[test]
fn old_run_target_metadata_fails_instead_of_requesting_a_full_fallback() {
    let (mut app, mut server, sub) = quoted_app(&[snapshot(0, 1), snapshot(1, 1)]);
    let old_target = ChunkUpdate::full(snapshot(0, 1).as_ref().clone())
        .target()
        .clone();
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(sub, 1),
            target: Box::new(old_target),
        })
        .unwrap();
    app.update();
    assert!(matches!(
        app.world().resource::<ClientSession>().status(),
        ConnectionStatus::Failed(replica::ClientFault::Replica {
            error: replica::ReplicaError::SourceMismatch,
            ..
        })
    ));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .held_len(),
        0
    );
    assert!(matches!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty | ReceiveError::Disconnected)
    ));
}

// 旧生命周期的缓存目标不能混入新订阅或重新激活已经取消的组。
#[test]
fn cached_targets_from_a_cancelled_subscription_are_stale() {
    let (mut app, mut server, old) = quoted_app(&[snapshot(0, 1), snapshot(1, 1)]);
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(GroupId(0))
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(old)
    );
    let next = request_single_chunk(&mut app, key(0));
    assert!(next.serial() > old.serial());
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == next)
    );
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(old, 1),
            target: Box::new(ChunkUpdate::full(target(0)).target().clone()),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    assert_eq!(client.status(), ConnectionStatus::Online);
    assert_eq!(client.replica(GroupId(0)).unwrap().subscription(), next);
    assert_eq!(client.replica(GroupId(0)).unwrap().stats().staged_chunks, 0);
    assert!(
        client
            .prepare(GroupId(0), Instant::now())
            .unwrap()
            .is_none()
    );
}
