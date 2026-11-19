//! 真实客户端采用回执与权威补差的纵向交接。

use std::{
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_app::App;
use replica::{AdoptOutcome, ClientLimits, ClientSession, GroupId, ReplicaLimits, install_client};
use voxel::Lookup;
use world::ChunkUpdate;
use world_state::CommitSeq;

use super::publication::publication_fixture;

pub(super) fn client_app(
    original: &world_state::ChunkSnapshot,
    transport: net::LocalClient,
    bounds: space::VoxelBox,
) -> App {
    let count = |value| NonZeroUsize::new(value).unwrap();
    let client_limits = ClientLimits {
        groups: count(1),
        pending_facts: count(16),
        pending_fact_bytes: count(1_000_000),
        receive_control: count(8),
        receive_chunks: count(8),
        send_control: count(8),
        resync_attempts: count(2),
        replica: ReplicaLimits {
            pending_batches: count(4),
            chunks_per_batch: count(2),
            staged_chunks: count(4),
            staged_bytes: count(1_000_000),
            confirmed_chunks: count(2),
            confirmed_bytes: count(1_000_000),
            max_wait: Duration::from_secs(5),
        },
    };
    let mut client = ClientSession::new(
        original.changed_at().run(),
        Arc::clone(original.data().content()),
        net::SessionId::new(uuid::Uuid::from_u128(2)),
        client_limits,
        transport,
    );
    client.request(GroupId(0), bounds, bounds, 0).unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    app.update();
    app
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
        .requests(&mut residency, &mut 1, limits, 2, 8, now)
        .unwrap();
    server.supply(&residency, limits, 8, now).unwrap();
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
            .requests(&mut residency, &mut 1, limits, 2, 8, now)
            .unwrap();
        app.world_mut()
            .resource_mut::<ClientSession>()
            .adopt(GroupId(0), candidate, now)
            .map(|outcome| assert!(matches!(outcome, AdoptOutcome::Applied(_))))
            .unwrap();
        app.update();
        server
            .requests(&mut residency, &mut 1, limits, 2, 8, now)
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
            .publish(vec![ChunkUpdate {
                key,
                base: previous.changed_at(),
                data,
            }])
            .unwrap()
            .unwrap();
        server.supply(&residency, limits, 8, now).unwrap();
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
