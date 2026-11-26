use std::{num::NonZeroU64, time::Instant};

use net::{BatchChange, ClientControl, ClientTransport, ReceiveError, ServerControl};

use super::movement::{bounds, key};
use super::publication::publication_fixture_for_chunks;
use crate::tests::support::RECEIVE_LIMITS;

// 部分采用后保留未就绪成员的责任，长期缺失不消耗任何尚未冻结批次的期限。
#[test]
fn partially_ready_interest_keeps_missing_work_without_expiring_the_stream() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(1);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("清单");
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session.fixture_range(
        &mut residency,
        initial.id().subscription(),
        bounds(0, 1),
        bounds(0, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age * 3)
        .unwrap();
    assert_eq!(
        session.take_supply_work(initial.id().subscription()).2[2],
        1
    );
    assert_eq!(
        session
            .holding_boundary(initial.id().subscription())
            .unwrap()
            .at(),
        initial.change().target()
    );
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 健康空增量各自按时采用，长时间持续非空的缺失集合仍由通知责任管理。
#[test]
fn empty_deltas_preserve_missing_work_without_a_loading_deadline() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始清单");
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session.fixture_range(
        &mut residency,
        initial.id().subscription(),
        bounds(1, 2),
        bounds(0, 2),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(handoff) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("退出清单");
    };
    assert_eq!(handoff.unmaintained(), [key(0)]);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: handoff.id(),
            discarded: handoff.unmaintained().into(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    for step in 1..=8 {
        let at = now + limits.batch_max_age / 4 * step;
        let voxel::Lookup::Known(previous) = residency.snapshot(key(0)) else {
            panic!("未维护但保留驻留的区域");
        };
        let mut edit = previous.data().data().edit();
        edit.set_natural(
            voxel::ChunkIndex::new(0).unwrap(),
            voxel::NaturalSample::new(voxel::NaturalId(0), 200 + u8::try_from(step).unwrap())
                .unwrap(),
        );
        residency
            .publish(vec![world::ChunkReplacement {
                key: key(0),
                base: previous.changed_at(),
                data: content::ContentChunk::new(
                    std::sync::Arc::clone(previous.data().content()),
                    edit.finish(),
                )
                .unwrap(),
            }])
            .unwrap()
            .unwrap();
        session.supply(&mut residency, limits, 8, at).unwrap();
        let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("空增量");
        };
        assert!(matches!(delta.change(), BatchChange::Delta { .. }));
        assert!(delta.required().is_empty());
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(u64::from(step) + 2).unwrap(),
                batch: delta.id(),
                discarded: Box::new([]),
            })
            .unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 8, at)
            .unwrap();
    }
    assert_eq!(
        session.take_supply_work(initial.id().subscription()).2[2],
        1
    );
    assert_eq!(
        session
            .holding_boundary(initial.id().subscription())
            .unwrap()
            .at(),
        residency.published_at()
    );
}

// 优先级和滞回变化保留未满足需求，等待由工作责任承接并保持无整需求时钟。
#[test]
fn priority_and_retention_updates_keep_missing_work_without_a_loading_deadline() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(1);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始清单");
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    for step in 0..=8 {
        let at = now + limits.batch_max_age / 4 * step;
        session.fixture_range(
            &mut residency,
            initial.id().subscription(),
            bounds(0, 1),
            bounds(0, 1 + i64::from(step % 2)),
            u8::try_from(step).unwrap(),
        );
        session
            .requests(&mut residency, &mut 1, limits, 8, at)
            .unwrap();
        session.supply(&mut residency, limits, 8, at).unwrap();
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS),
            Err(ReceiveError::Empty)
        );
    }
    assert_eq!(
        session.take_supply_work(initial.id().subscription()).2[2],
        1
    );
}

// 非 required 维护项只推进 observed，后续 Patch 仍引用原 revision。
#[test]
fn maintained_observation_advances_without_revision_change() {
    use super::publication::{acknowledged_fixture, edited_update};
    use world_state::{ChunkBase, UpdateResolution};

    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    let original = &originals[0];
    let at = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("另一区域变化");
    };
    assert_eq!(delta.required(), [key(1)]);
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: delta.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    residency
        .publish(vec![edited_update(original, 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    client.try_receive_control(RECEIVE_LIMITS).unwrap();
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    let base = ChunkBase::new(original, at).unwrap();
    assert_eq!(patch.base(), Some(base));
    assert_eq!(base.revision, original.revision_id());
    assert_ne!(base.observed, initial.change().target());
    assert!(matches!(
        patch.resolve(Some((original, at))).unwrap(),
        UpdateResolution::Ready(_)
    ));
}

// 退出缓存冻结观察点，重入用相同切点的可验证空 Patch 交接。
#[test]
fn cache_observation_freezes_and_reentry_uses_verifiable_empty_patch() {
    use super::publication::{acknowledged_fixture, edited_update};
    use world_state::{ChunkBase, ChunkUpdateKind, UpdateResolution};

    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    let original = &originals[0];
    let at = initial.change().target();
    session.fixture_range(
        &mut residency,
        initial.id().subscription(),
        bounds(1, 1),
        bounds(0, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("缓存退出");
    };
    assert_eq!(exit.unmaintained(), [key(0)]);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: exit.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let later = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("缓存期间变化");
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: delta.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.fixture_range(
        &mut residency,
        initial.id().subscription(),
        bounds(0, 1),
        bounds(0, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(enter) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("缓存重入");
    };
    assert_eq!(enter.required(), [key(0)]);
    assert_eq!(enter.change().target(), later);
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(patch.kind(), ChunkUpdateKind::Patch);
    assert_eq!(patch.masks(), [0; 3]);
    assert_eq!(patch.base(), Some(ChunkBase::new(original, at).unwrap()));
    assert_ne!(patch.base().unwrap().observed, later);
    let UpdateResolution::Ready(reentered) = patch.resolve(Some((original, at))).unwrap() else {
        panic!("缓存观察切点上的空补丁可验证");
    };
    assert_eq!(reentered.revision_id(), original.revision_id());
    assert!(matches!(
        patch.resolve(Some((original, later))).unwrap(),
        UpdateResolution::MissingBase
    ));
}

// 连续移动不能改写旧批次，旧批回执后才按最新范围交接，不回放中间需求。
#[test]
fn movements_during_inflight_delivery_preserve_old_batch_and_coalesce_latest_range() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始清单");
    };
    for (min, max) in [(1, 2), (0, 0), (1, 1)] {
        session.fixture_range(
            &mut residency,
            initial.id().subscription(),
            bounds(min, max),
            bounds(min, max),
            0,
        );
    }
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let mut received = [
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap(),
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap(),
    ];
    received.sort_unstable_by_key(|result| result.update.key().coords());
    assert_eq!(
        received
            .iter()
            .map(|result| result.update.key())
            .collect::<Vec<_>>(),
        initial.required()
    );
    assert!(received.iter().all(|result| result.batch == initial.id()));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(latest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("最新范围");
    };
    assert_eq!(latest.unmaintained(), [key(0)]);
    assert!(latest.required().is_empty());
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert!(residency.load_requests(2).unwrap().is_empty());
}
