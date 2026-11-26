//! 真实客户端采用回执与权威补差的纵向交接。

use crate::tests::support::RECEIVE_LIMITS;

use std::{
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_app::App;
use replica::{AdoptOutcome, ClientLimits, ClientSession, GroupId, ReplicaLimits, install_client};
use voxel::Lookup;
use world::ChunkReplacement;
use world_state::CommitSeq;

use super::publication::publication_fixture;

pub(super) fn client_app(
    original: &world_state::ChunkSnapshot,
    transport: net::LocalClient,
    bounds: space::VoxelBox,
) -> App {
    let count = |value| NonZeroUsize::new(value).unwrap();
    let replica = ReplicaLimits {
        pending_batches: count(4),
        chunks_per_batch: count(128),
        staged_chunks: count(128),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(128),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    };
    let client_limits = ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(1),
        pending_facts: count(16),
        pending_fact_bytes: count(1_000_000),
        receive: RECEIVE_LIMITS,
        receive_control: count(8),
        receive_chunks: count(8),
        send_control: count(8),
        resync_attempts: count(2),
        replica,
    };
    let mut client = ClientSession::new(
        original.changed_at().run(),
        Arc::clone(original.data().content()),
        net::SessionId::new(uuid::Uuid::from_u128(2)),
        client_limits,
        transport,
    )
    .unwrap();
    let request = crate::tests::support::request(bounds, 0, 1);
    client
        .request(
            GroupId(0),
            request.center(),
            request.display_radius(),
            0,
            0,
            0,
        )
        .unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    app.update();
    app
}

fn acknowledged_client_fixture() -> (
    world::Residency<worldgen::TerrainGenerator>,
    crate::session::Session,
    App,
    crate::SessionLimits,
) {
    let (mut residency, mut server, transport, limits) =
        super::publication::publication_fixture_for_chunks(2);
    let first = space::ChunkKey::new(space::SpaceId(1), [0, 32, 0]).unwrap();
    let second = space::ChunkKey::new(space::SpaceId(1), [1, 32, 0]).unwrap();
    let Lookup::Known(original) = residency.snapshot(first) else {
        panic!("驻留事实")
    };
    let bounds = space::VoxelBox::new(
        first.origin(),
        space::RegionId::from(second).max_inclusive(),
    )
    .unwrap();
    let mut app = client_app(&original, transport, bounds);
    let now = Instant::now();
    server
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    server.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let prepared = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), prepared, now).unwrap();
    }
    app.update();
    server
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    (residency, server, app, limits)
}

// 两个真实 Patch 分帧到达时，确认视图保持旧批，齐备后一次原子采用与 ACK 才解锁后继。
#[test]
fn multi_key_patch_batch_installs_atomically_and_single_ack_unblocks_successor() {
    use super::publication::edited_update;
    use space::{ChunkKey, SpaceId};

    let (mut residency, mut server, mut app, limits) = acknowledged_client_fixture();
    let first = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let second = ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap();
    let now = Instant::now();
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    let mut updates = Vec::new();
    for key in [first, second] {
        let Lookup::Known(snapshot) = residency.snapshot(key) else {
            panic!("双 key 驻留事实")
        };
        updates.push(edited_update(&snapshot, 200));
    }
    let c = residency.publish(updates).unwrap().unwrap();
    // 先发清单与一个 Patch，客户端不能从部分结果准备或安装。
    server.supply(&mut residency, limits, 2, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert!(client.prepare(GroupId(0), now).unwrap().is_none());
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
    }
    let Lookup::Known(current) = residency.snapshot(first) else {
        panic!("C 事实")
    };
    let d = residency
        .publish(vec![edited_update(&current, 201)])
        .unwrap()
        .unwrap();
    server.supply(&mut residency, limits, 1, now).unwrap();
    app.update();
    let prepared = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    assert_eq!(prepared.view().at(), Some(c));
    for key in [first, second] {
        let Lookup::Known(snapshot) = prepared.view().snapshot(key) else {
            panic!("C 双 key 原子候选")
        };
        assert_eq!(snapshot.changed_at(), c);
        assert_eq!(
            snapshot
                .data()
                .data()
                .get(voxel::ChunkIndex::new(0).unwrap())
                .natural
                .density(),
            200
        );
    }
    // 未采用时服务端仍不能发送 D，旧确认对象也不能被候选准备改写。
    server.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    assert!(Arc::ptr_eq(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
        &old
    ));
    app.world_mut()
        .resource_mut::<ClientSession>()
        .adopt(GroupId(0), prepared, now)
        .unwrap();
    app.update();
    server
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    server.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let successor = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(successor.view().at(), Some(d));
    assert_eq!(
        client.replica(GroupId(0)).unwrap().confirmed().at(),
        Some(c)
    );
    client.adopt(GroupId(0), successor, now).unwrap();
    assert_eq!(
        client.replica(GroupId(0)).unwrap().confirmed().at(),
        Some(d)
    );
}

// 真实客户端在 Patch 冻结后丢弃基底，发 MissingBase 修复 C，不能混入已发布的 D。
#[test]
fn actual_client_repairs_discarded_base_and_atomically_adopts_frozen_batch() {
    use super::publication::edited_update;
    use space::{ChunkKey, SpaceId};

    let (mut residency, mut server, mut app, limits) = acknowledged_client_fixture();
    let keys = [0, 1].map(|x| ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap());
    let now = Instant::now();
    let mut updates = Vec::new();
    for key in keys {
        let Lookup::Known(snapshot) = residency.snapshot(key) else {
            panic!("双 key 驻留事实")
        };
        updates.push(edited_update(&snapshot, 200));
    }
    let c = residency.publish(updates).unwrap().unwrap();
    // 初发已从服务端 H 冻结成 Patch，但客户端尚未接收。
    server.supply(&mut residency, limits, 8, now).unwrap();
    let old = {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.discard(GroupId(0), vec![keys[0]]).unwrap(), 1);
        Arc::clone(client.replica(GroupId(0)).unwrap().confirmed())
    };
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert!(client.prepare(GroupId(0), now).unwrap().is_none());
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
        let Lookup::Known(unchanged) = old.snapshot(keys[1]) else {
            panic!("旧确认的另一 key")
        };
        assert_eq!(unchanged.changed_at().seq(), CommitSeq::BASELINE);
    }
    let Lookup::Known(frozen) = residency.snapshot(keys[0]) else {
        panic!("C 事实")
    };
    let d = residency
        .publish(vec![edited_update(&frozen, 201)])
        .unwrap()
        .unwrap();
    // App 的真实控制发送先交丢弃事实，再交无 fact 的 MissingBase。
    app.update();
    server
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    server.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    let prepared = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    assert_eq!(prepared.view().at(), Some(c));
    assert_eq!(prepared.id().subscription(), old.subscription());
    assert_eq!(prepared.id().serial().get(), 2);
    for key in keys {
        let Lookup::Known(snapshot) = prepared.view().snapshot(key) else {
            panic!("修复完成后的 C 原子候选")
        };
        assert_eq!(snapshot.changed_at(), c);
        assert_eq!(
            snapshot
                .data()
                .data()
                .get(voxel::ChunkIndex::new(0).unwrap())
                .natural
                .density(),
            200
        );
    }
    assert!(Arc::ptr_eq(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
        &old
    ));
    app.world_mut()
        .resource_mut::<ClientSession>()
        .adopt(GroupId(0), prepared, now)
        .unwrap();
    app.update();
    server
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    server.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let successor = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(successor.view().at(), Some(d));
    assert_eq!(
        client.replica(GroupId(0)).unwrap().confirmed().at(),
        Some(c)
    );
    client.adopt(GroupId(0), successor, now).unwrap();
}

// 实际采用触发回执，服务端按确认基底持续补差，准备和接收都不能提前确认。
#[test]
fn actual_adoption_receipts_drive_successive_authoritative_deltas() {
    let (mut residency, mut server, transport, limits) = publication_fixture();
    let key = space::ChunkKey::new(space::SpaceId(1), [0, 32, 0]).unwrap();
    let Lookup::Known(original) = residency.snapshot(key) else {
        panic!("已驻留事实")
    };
    let bounds =
        space::VoxelBox::new(key.origin(), space::RegionId::from(key).max_inclusive()).unwrap();
    let mut app = client_app(&original, transport, bounds);
    let now = Instant::now();
    server
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    server.supply(&mut residency, limits, 8, now).unwrap();
    app.update();
    for sequence in 0..=2 {
        let candidate = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .unwrap();
        assert_eq!(
            candidate.view().at().unwrap().seq(),
            CommitSeq::new(sequence)
        );
        // 候选已经齐全，但没有采用时服务端不会补发下一批。
        server
            .requests(&mut residency, &mut 1, limits, 8, now)
            .unwrap();
        app.world_mut()
            .resource_mut::<ClientSession>()
            .adopt(GroupId(0), candidate, now)
            .map(|outcome| assert!(matches!(outcome, AdoptOutcome::Applied(_))))
            .unwrap();
        app.update();
        server
            .requests(&mut residency, &mut 1, limits, 8, now)
            .unwrap();
        if sequence == 2 {
            break;
        }
        let Lookup::Known(previous) = residency.snapshot(key) else {
            panic!("已驻留事实")
        };
        let data = if sequence == 0 {
            let mut edit = previous.data().data().edit();
            edit.set_natural(
                voxel::ChunkIndex::new(0).unwrap(),
                voxel::NaturalSample::new(voxel::NaturalId(0), 200).unwrap(),
            );
            content::ContentChunk::new(Arc::clone(previous.data().content()), edit.finish())
                .unwrap()
        } else {
            original.data().clone()
        };
        residency
            .publish(vec![ChunkReplacement {
                key,
                base: previous.changed_at(),
                data,
            }])
            .unwrap()
            .unwrap();
        server.supply(&mut residency, limits, 8, now).unwrap();
        app.update();
        assert_eq!(
            app.world()
                .resource::<ClientSession>()
                .replica(GroupId(0))
                .unwrap()
                .confirmed()
                .at()
                .unwrap()
                .seq(),
            CommitSeq::new(sequence)
        );
    }
    let client = app.world().resource::<ClientSession>();
    let confirmed = client.replica(GroupId(0)).unwrap().confirmed();
    let Lookup::Known(current) = confirmed.snapshot(key) else {
        panic!("确认事实")
    };
    assert_eq!(
        current
            .data()
            .data()
            .differing_bricks(original.data().data()),
        [0; 3]
    );
    assert_eq!(current.brick_changes().since(CommitSeq::new(1)), [1, 0, 0]);
}
