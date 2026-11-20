//! 移动范围交接与冻结在途批次。

use crate::tests::support::RECEIVE_LIMITS;

use std::{num::NonZeroU64, time::Instant};

use net::{BatchChange, ClientControl, ClientTransport, ReceiveError, ServerControl};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};

use super::publication::publication_fixture_for_chunks;

fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

fn bounds(min: i64, max: i64) -> VoxelBox {
    VoxelBox::new(key(min).origin(), RegionId::from(key(max)).max_inclusive()).unwrap()
}

// 持续移动时缺失集合始终非空且成员轮换，逐批健康采用跨过原总时长后仍正确收敛。
#[test]
fn rotating_missing_members_keep_a_healthy_stream_across_many_batch_ages() {
    let (mut residency, mut session, mut client, limits, initial, _) =
        super::publication::acknowledged_fixture(2);
    let base = Instant::now();
    let span = limits.batch_max_age / 4;
    let subscription = initial.id().subscription();
    for step in 1_u32..=8 {
        if step > 1 {
            for job in residency.load_requests(2).unwrap() {
                residency
                    .complete(job.run(&mut worldgen::Scratch::default()))
                    .unwrap();
            }
        }
        let x = i64::from(step);
        let at = base + span * step;
        client
            .try_send(ClientControl::UpdateInterest {
                subscription,
                load: bounds(x, x + 1),
                retention: bounds(x, x + 1),
                priority: 0,
            })
            .unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 4, 8, at)
            .unwrap();
        residency
            .evict_saved(4, world_state::SavedWatermark::baseline(residency.run_id()))
            .unwrap();
        session.supply(&mut residency, limits, 8, at).unwrap();
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("连续范围交接");
        };
        assert_eq!(manifest.unmaintained(), &[key(x - 1)]);
        let required = if step == 1 { Vec::new() } else { vec![key(x)] };
        assert_eq!(manifest.required(), required);
        if step > 1 {
            let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
            assert_eq!(update.key(), key(x));
            let world_state::UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap()
            else {
                panic!("完整进入目标");
            };
            assert_eq!(snapshot.revision_id(), update.revision());
        }
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(u64::from(step) + 1).unwrap(),
                batch: manifest.id(),
                discarded: manifest.unmaintained().into(),
            })
            .unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 4, 8, at + span / 2)
            .unwrap();
        assert_eq!(session.take_supply_work(subscription).2[2], 1);
    }
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    let at = base + span * 9;
    session.supply(&mut residency, limits, 8, at).unwrap();
    let ServerControl::Manifest(final_batch) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("稳定后补齐剩余成员");
    };
    assert_eq!(final_batch.required(), &[key(9)]);
    let final_update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(10).unwrap(),
            batch: final_batch.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, at + span / 2)
        .unwrap();
    assert_eq!(session.take_supply_work(subscription).2[2], 0);
    let held = session.holding_entries(subscription);
    assert_eq!(
        held.iter().map(|entry| entry.key).collect::<Vec<_>>(),
        [key(8), key(9)]
    );
    assert_eq!(held[1].revision, final_update.revision());
    assert_eq!(
        session.holding_boundary(subscription).unwrap().at(),
        residency.published_at()
    );
}

// 世界切点相同也能交接范围，重叠条目不传输，未就绪进入项不阻塞退出通知。
#[test]
fn moving_interest_keeps_overlap_and_supplies_only_ready_entrants_at_equal_cut() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始清单")
    };
    let mut originals = vec![
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
    ];
    originals.sort_unstable_by_key(|key| key.coords());
    assert_eq!(originals, [key(0), key(1)]);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            load: bounds(1, 2),
            retention: bounds(1, 2),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("退出清单")
    };
    assert_eq!(exit.id().subscription(), initial.id().subscription());
    assert_eq!(exit.unmaintained(), [key(0)]);
    assert!(exit.required().is_empty());
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert_eq!(
        exit.change(),
        BatchChange::Range {
            base: initial.change().target(),
            target: initial.change().target()
        }
    );
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: exit.id(),
            discarded: exit.unmaintained().into(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(enter) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("进入清单")
    };
    assert_eq!(enter.required(), [key(2)]);
    assert!(enter.unmaintained().is_empty());
    assert_eq!(enter.change().target(), initial.change().target());
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(2)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

// 真实客户端采用范围变更时保持订阅，重叠更新与进入结果共同采用，退出后可重入。
#[test]
fn actual_client_moves_and_reenters_without_restarting_confirmed_overlap() {
    let (mut residency, mut session, transport, limits) = publication_fixture_for_chunks(2);
    let voxel::Lookup::Known(original) = residency.snapshot(key(0)) else {
        panic!("驻留事实")
    };
    let mut app = super::round_trip::client_app(&original, transport, bounds(0, 1));
    let now = Instant::now();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    let first = {
        let mut client = app.world_mut().resource_mut::<replica::ClientSession>();
        let ready = client.prepare(replica::GroupId(0), now).unwrap().unwrap();
        let id = ready.id().subscription();
        client.adopt(replica::GroupId(0), ready, now).unwrap();
        id
    };
    app.update();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    for (min, max) in [(1, 2), (0, 1)] {
        let old = std::sync::Arc::clone(
            app.world()
                .resource::<replica::ClientSession>()
                .replica(replica::GroupId(0))
                .unwrap()
                .confirmed(),
        );
        let id = app
            .world_mut()
            .resource_mut::<replica::ClientSession>()
            .request(replica::GroupId(0), bounds(min, max), bounds(min, max), 0)
            .unwrap();
        assert_eq!(id, first);
        app.update();
        session
            .requests(&mut residency, &mut 1, limits, 4, 8, now)
            .unwrap();
        for job in residency.load_requests(2).unwrap() {
            residency
                .complete(job.run(&mut worldgen::Scratch::default()))
                .unwrap();
        }
        session.supply(&mut residency, limits, 8, now).unwrap();
        app.update();
        let mut client = app.world_mut().resource_mut::<replica::ClientSession>();
        let ready = client.prepare(replica::GroupId(0), now).unwrap().unwrap();
        assert!(std::sync::Arc::ptr_eq(
            client.replica(replica::GroupId(0)).unwrap().confirmed(),
            &old
        ));
        let mut keys = ready
            .view()
            .chunks()
            .map(world_state::ChunkSnapshot::key)
            .collect::<Vec<_>>();
        keys.sort_unstable_by_key(|key| key.coords());
        assert_eq!(keys, [key(min), key(max)]);
        assert_eq!(ready.view().at(), old.at());
        client.adopt(replica::GroupId(0), ready, now).unwrap();
        app.update();
        session
            .requests(&mut residency, &mut 1, limits, 4, 8, now)
            .unwrap();
    }
}

// 范围交接同时包含新进入全量与保留区域的全部新变化，不更新已结束维护的退出项。
#[test]
fn moving_handoff_covers_retained_changes_and_ready_entrant_in_one_batch() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("清单")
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
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            load: bounds(1, 2),
            retention: bounds(1, 2),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    let voxel::Lookup::Known(previous) = residency.snapshot(key(1)) else {
        panic!("驻留事实")
    };
    let mut edit = previous.data().data().edit();
    edit.set_natural(
        voxel::ChunkIndex::new(0).unwrap(),
        voxel::NaturalSample::new(voxel::NaturalId(0), 200).unwrap(),
    );
    let at = residency
        .publish(vec![world::ChunkUpdate {
            key: key(1),
            base: previous.changed_at(),
            data: content::ContentChunk::new(
                std::sync::Arc::clone(previous.data().content()),
                edit.finish(),
            )
            .unwrap(),
        }])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(handoff) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("交接清单")
    };
    assert_eq!(handoff.unmaintained(), [key(0)]);
    assert_eq!(handoff.required(), [key(1), key(2)]);
    assert_eq!(handoff.change().target(), at);
    let mut received = Vec::new();
    for _ in 0..2 {
        session.supply(&mut residency, limits, 1, now).unwrap();
        let result = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        assert_eq!(result.batch, handoff.id());
        received.push(result.update.key());
    }
    received.sort_unstable_by_key(|key| key.coords());
    assert_eq!(received, handoff.required());
}

// 部分采用后保留未就绪成员的责任，长期缺失不消耗任何尚未冻结批次的期限。
#[test]
fn partially_ready_interest_keeps_missing_work_without_expiring_the_stream() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(1);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("清单")
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            load: bounds(0, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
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
        panic!("初始清单")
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
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            load: bounds(1, 2),
            retention: bounds(0, 2),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(handoff) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("退出清单")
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
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    for step in 1..=8 {
        let at = now + limits.batch_max_age / 4 * step;
        let voxel::Lookup::Known(previous) = residency.snapshot(key(0)) else {
            panic!("未维护但保留驻留的区域")
        };
        let mut edit = previous.data().data().edit();
        edit.set_natural(
            voxel::ChunkIndex::new(0).unwrap(),
            voxel::NaturalSample::new(voxel::NaturalId(0), 200 + u8::try_from(step).unwrap())
                .unwrap(),
        );
        residency
            .publish(vec![world::ChunkUpdate {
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
            panic!("空增量")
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
            .requests(&mut residency, &mut 1, limits, 4, 8, at)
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
        panic!("初始清单")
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
        client
            .try_send(ClientControl::UpdateInterest {
                subscription: initial.id().subscription(),
                load: bounds(0, 1),
                retention: bounds(0, 1 + i64::from(step % 2)),
                priority: u8::try_from(step).unwrap(),
            })
            .unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 4, 8, at)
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
        panic!("另一区域变化")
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
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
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
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            load: bounds(1, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("缓存退出")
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
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    let later = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("缓存期间变化")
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
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            load: bounds(0, 1),
            retention: bounds(0, 1),
            priority: 0,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(enter) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("缓存重入")
    };
    assert_eq!(enter.required(), [key(0)]);
    assert_eq!(enter.change().target(), later);
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(patch.kind(), ChunkUpdateKind::Patch);
    assert_eq!(patch.masks(), [0; 3]);
    assert_eq!(patch.base(), Some(ChunkBase::new(original, at).unwrap()));
    assert_ne!(patch.base().unwrap().observed, later);
    let UpdateResolution::Ready(reentered) = patch.resolve(Some((original, at))).unwrap() else {
        panic!("缓存观察切点上的空补丁可验证")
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
        panic!("初始清单")
    };
    for (min, max) in [(1, 2), (0, 0), (1, 1)] {
        client
            .try_send(ClientControl::UpdateInterest {
                subscription: initial.id().subscription(),
                load: bounds(min, max),
                retention: bounds(min, max),
                priority: 0,
            })
            .unwrap();
    }
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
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
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(latest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("最新范围")
    };
    assert_eq!(latest.unmaintained(), [key(0)]);
    assert!(latest.required().is_empty());
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert!(residency.load_requests(2).unwrap().is_empty());
}
