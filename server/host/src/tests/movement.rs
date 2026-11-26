//! 移动范围交接与冻结在途批次。

use crate::tests::support::RECEIVE_LIMITS;

use std::{num::NonZeroU64, time::Instant};

use net::{ClientControl, ClientTransport, ReceiveError, ServerControl};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};

use super::publication::publication_fixture_for_chunks;

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

pub(super) fn bounds(min: i64, max: i64) -> VoxelBox {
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
        session.fixture_range(
            &mut residency,
            subscription,
            bounds(x, x + 1),
            bounds(x, x + 1),
            0,
        );
        session
            .requests(&mut residency, &mut 1, limits, 8, at)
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
            .requests(&mut residency, &mut 1, limits, 8, at + span / 2)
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
        .requests(&mut residency, &mut 1, limits, 8, at + span / 2)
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
        panic!("初始清单");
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
    session.fixture_range(
        &mut residency,
        initial.id().subscription(),
        bounds(1, 2),
        bounds(1, 2),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("退出清单");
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
        net::BatchChange::Range {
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
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(enter) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("进入清单");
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
        panic!("驻留事实");
    };
    let mut app = super::round_trip::client_app(&original, transport, bounds(0, 1));
    let now = Instant::now();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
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
        .requests(&mut residency, &mut 1, limits, 8, now)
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
            .request(replica::GroupId(0), key(min), 1, 0, 0, 0)
            .unwrap();
        assert_eq!(id, first);
        // 此用例验证一般范围的客户端采用与回执；观察几何接纳由兴趣合同测试覆盖。
        session.fixture_range(&mut residency, id, bounds(min, max), bounds(min, max), 0);
        app.update();
        session
            .requests(&mut residency, &mut 1, limits, 8, now)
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
            .requests(&mut residency, &mut 1, limits, 8, now)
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
        panic!("清单");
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
        bounds(1, 2),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    let voxel::Lookup::Known(previous) = residency.snapshot(key(1)) else {
        panic!("驻留事实");
    };
    let mut edit = previous.data().data().edit();
    edit.set_natural(
        voxel::ChunkIndex::new(0).unwrap(),
        voxel::NaturalSample::new(voxel::NaturalId(0), 200).unwrap(),
    );
    let at = residency
        .publish(vec![world::ChunkReplacement {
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
        panic!("交接清单");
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
