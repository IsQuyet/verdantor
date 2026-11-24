use std::{
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

use net::{ChunkResult, ClientControl, ReceiveError, ServerTransport};
use replica::{AdoptOutcome, ClientSession, GroupId, ReplicaError, SyncState};
use world_state::{ChunkBase, ChunkUpdate};

use super::super::fixtures::{at, batch, key, receive_limits};
use super::fixtures::{
    app, baseline, changed, delta, established, limits, snapshot, subscription, view,
};

// 错误版本基底只挂起原批，修复全量到齐后与其他参与键一起采用。
#[test]
fn wrong_base_keeps_old_view_and_other_results_until_same_batch_full_repair() {
    let (mut app, mut server, sub, base) = app(16);
    let target = changed(&base, 1, 200);
    let wrong = changed(&base, 1, 180);
    let wrong = ChunkBase {
        observed: at(0),
        revision: wrong.revision_id(),
    };
    let patch = ChunkUpdate::patch(&target, wrong).unwrap();
    let other = baseline(1);
    let old = Arc::clone(view(&app));
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: patch,
        })
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(other.clone()),
        })
        .unwrap();
    server
        .try_send_control(delta(sub, 2, 0, 1, &[key(0), key(1)]))
        .unwrap();
    app.update();
    let now = Instant::now();
    for _ in 0..3 {
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), now)
                .unwrap()
                .is_none()
        );
    }
    assert!(Arc::ptr_eq(view(&app), &old));
    assert_eq!(view(&app).at(), Some(at(0)));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .state(),
        SyncState::Following
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::MissingBase {
            batch: batch(sub, 2),
            key: key(0),
            target: target.revision_id()
        }
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(target.clone()),
        })
        .unwrap();
    app.update();
    assert!(Arc::ptr_eq(view(&app), &old));
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.view().len(), 2);
        assert_eq!(
            snapshot(candidate.view(), key(1)).revision_id(),
            other.revision_id()
        );
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 2)))
        );
    }
    assert_eq!(view(&app).at(), Some(at(1)));
    assert_eq!(
        snapshot(view(&app), key(0)).revision_id(),
        target.revision_id()
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([])
        }
    );
}

// 后批数据先到不对尚未采用的基底误报缺失，清单前结果仍遵守同一链首规则。
#[test]
fn later_patch_waits_for_prior_adoption_without_spurious_repair() {
    let (mut app, mut server, sub, base) = app(16);
    let first = changed(&base, 1, 200);
    let second = changed(&first, 2, 180);
    let patch = ChunkUpdate::patch(&second, ChunkBase::new(&first, at(1)).unwrap()).unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 3),
            update: patch,
        })
        .unwrap();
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
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(delta(sub, 2, 0, 1, &[key(0)]))
        .unwrap();
    server
        .try_send_control(delta(sub, 3, 1, 2, &[key(0)]))
        .unwrap();
    app.update();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(first),
        })
        .unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let first = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(first.id(), batch(sub, 2));
        assert!(client.prepare(GroupId(0), now).unwrap().is_none());
        client.adopt(GroupId(0), first, now).unwrap();
    }
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Installed { batch: id, .. } if id == batch(sub, 2))
    );
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let second = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(second.id(), batch(sub, 3));
        client.adopt(GroupId(0), second, now).unwrap();
    }
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Installed { batch: id, .. } if id == batch(sub, 3))
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        snapshot(view(&app), key(0)).revision_id(),
        second.revision_id()
    );
}

// 缺载荷产生的修复与真实丢弃事实分开，背压保留请求且连续事实号不跳号。
#[test]
fn repair_survives_backpressure_without_consuming_fact_capacity_or_sequence() {
    let (mut app, mut server, sub, base) = app(1);
    let target = changed(&base, 1, 200);
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(GroupId(1), key(1), 0, 0, 0, 0)
        .unwrap();
    app.update();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .discard(GroupId(0), vec![key(0)])
        .unwrap();
    server
        .try_send_control(delta(sub, 2, 0, 1, &[key(0)]))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap(),
        })
        .unwrap();
    app.update();
    let now = Instant::now();
    for _ in 0..3 {
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), now)
                .unwrap()
                .is_none()
        );
        app.update();
    }
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Subscribe { .. }
    ));
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(0)].into_boxed_slice()
        }
    );
    app.update();
    let repair = ClientControl::MissingBase {
        batch: batch(sub, 2),
        key: key(0),
        target: target.revision_id(),
    };
    assert_eq!(server.try_receive(receive_limits()).unwrap(), repair);
    for _ in 0..3 {
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), now)
                .unwrap()
                .is_none()
        );
        app.update();
        assert_eq!(
            server.try_receive(receive_limits()),
            Err(ReceiveError::Empty)
        );
    }
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(target),
        })
        .unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([])
        }
    );
}

// 修复全量不续期，超时仍使用原清单或首个数据的等待起点。
#[test]
fn full_repair_does_not_extend_original_batch_deadline() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let wrong = ChunkBase {
        observed: at(0),
        revision: changed(&base, 1, 180).revision_id(),
    };
    let mut replica = established(now, limits(), &[base]);
    let old = Arc::clone(replica.confirmed());
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::patch(&target, wrong).unwrap(),
            },
            now,
        )
        .unwrap();
    replica
        .receive_control(
            delta(subscription(), 2, 0, 1, &[key(0)]),
            now + Duration::from_secs(1),
        )
        .unwrap();
    assert!(
        replica
            .prepare(now + Duration::from_secs(2))
            .unwrap()
            .is_none()
    );
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::full(target),
            },
            now + Duration::from_secs(4),
        )
        .unwrap();
    let candidate = replica
        .prepare(now + Duration::from_secs(4))
        .unwrap()
        .unwrap();
    assert_eq!(
        replica.adopt(candidate, now + limits().max_wait),
        Err(ReplicaError::TimedOut)
    );
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    assert_eq!(replica.stats().staged_chunks, 0);
}

// 缺基底等待中的修复目标不能被另一个全量目标替换。
#[test]
fn missing_base_repair_rejects_full_for_a_different_frozen_target() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let wrong = ChunkBase {
        observed: at(0),
        revision: changed(&base, 1, 180).revision_id(),
    };
    let mut replica = established(now, limits(), std::slice::from_ref(&base));
    replica
        .receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now)
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::patch(&target, wrong).unwrap(),
            },
            now,
        )
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    assert_eq!(
        replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::full(changed(&base, 1, 180))
            },
            now
        ),
        Err(ReplicaError::ConflictingResult { key: key(0) })
    );
    assert_eq!(replica.confirmed().at(), Some(at(0)));
}
