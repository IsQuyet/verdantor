//! 权威发布与跨 tick 传输的一致切点。

use crate::tests::support::RECEIVE_LIMITS;

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{ContentChunk, PackSource, compile};
use net::{
    BatchId, ClientControl, ClientTransport, LocalLimits, QueueLimits, ServerControl, SessionId,
    SubscriptionId, local_connection,
};
use space::{ChunkKey, SpaceId, VoxelBox};
use voxel::{ChunkIndex, NaturalId, NaturalSample};
use world::{ChunkUpdate, Residency};
use world_state::{CommitSeq, RunEpoch, WorldId, WorldRun};

use crate::{ServerConnection, SessionLimits, session::Session};

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

fn batch() -> BatchId {
    BatchId::new(
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
        NonZeroU64::MIN,
    )
}

pub(crate) fn publication_fixture() -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    publication_fixture_for_chunks(1)
}

pub(super) fn publication_fixture_for_chunks(
    chunks: i64,
) -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    publication_fixture_for_chunks_with_control_capacity(chunks, 8)
}

pub(super) fn publication_fixture_for_chunks_with_control_capacity(
    chunks: i64,
    control_messages: usize,
) -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let generator = worldgen::TerrainGenerator::new(
        Arc::new(compile(&[source]).unwrap()),
        worldgen::TerrainParameters::default(),
        &worldgen::TerrainBindings::default(),
    )
    .unwrap();
    let count = |n| NonZeroUsize::new(n).unwrap();
    let mut residency = Residency::new(
        run(),
        Arc::new(generator),
        world::ResidencyLimits {
            max_interest_work: count(2),
            max_in_flight: count(2),
            max_resident_chunks: count(4),
            max_resident_bytes: count(1_000_000),
        },
    );
    let queue = QueueLimits {
        messages: count(8),
        bytes: count(1_000_000),
    };
    let control = QueueLimits {
        messages: count(control_messages),
        bytes: queue.bytes,
    };
    let (mut client, server) = local_connection(LocalLimits {
        requests: queue,
        control,
        chunks: queue,
    });
    let mut session = Session::new(ServerConnection::new(
        batch().subscription().session(),
        server,
    ));
    let first = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let last = ChunkKey::new(SpaceId(1), [chunks - 1, 32, 0]).unwrap();
    let bounds =
        VoxelBox::new(first.origin(), space::RegionId::from(last).max_inclusive()).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: batch().subscription(),
            load: bounds,
            retention: bounds,
            priority: 0,
        })
        .unwrap();
    let limits = SessionLimits {
        connections: count(1),
        subscriptions_per_connection: count(1),
        held_chunks_per_subscription: count(4),
        receive: RECEIVE_LIMITS,
        pending_payload_bytes: count(1_000_000),
        batch_max_age: Duration::from_secs(5),
        audit: crate::HostAuditLimits::for_capacity(count(4), Duration::from_secs(5)).unwrap(),
        cache: crate::HostCacheLimits::for_capacity(count(4), Duration::from_secs(5)).unwrap(),
    };
    session
        .requests(&mut residency, &mut 0, limits, 2, 1, Instant::now())
        .unwrap();
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    (residency, session, client, limits)
}

pub(crate) fn acknowledged_fixture(
    chunks: i64,
) -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
    net::BatchManifest,
    Vec<world_state::ChunkSnapshot>,
) {
    acknowledged_fixture_with_control_capacity(chunks, 8)
}

pub(crate) fn acknowledged_fixture_with_control_capacity(
    chunks: i64,
    control_messages: usize,
) -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
    net::BatchManifest,
    Vec<world_state::ChunkSnapshot>,
) {
    let (mut residency, mut session, mut client, limits) =
        publication_fixture_for_chunks_with_control_capacity(chunks, control_messages);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始清单")
    };
    let snapshots = (0..chunks)
        .map(|_| {
            let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
            let world_state::UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap()
            else {
                panic!("初始完整目标")
            };
            snapshot
        })
        .collect();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 4, 8, now)
        .unwrap();
    (residency, session, client, limits, manifest, snapshots)
}

pub(crate) fn edited_update(snapshot: &world_state::ChunkSnapshot, density: u8) -> ChunkUpdate {
    let mut edit = snapshot.data().data().edit();
    edit.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), density).unwrap(),
    );
    ChunkUpdate {
        key: snapshot.key(),
        base: snapshot.changed_at(),
        data: ContentChunk::new(Arc::clone(snapshot.data().content()), edit.finish()).unwrap(),
    }
}

// 发送清单绑定真实发布切点，跨 tick 发送时仍保持该切点的冻结载荷与历史。
#[test]
fn supply_binds_published_cut_and_keeps_in_flight_snapshot_frozen() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let voxel::Lookup::Known(original) = residency.snapshot(key) else {
        panic!("已驻留事实")
    };
    let mut editor = original.data().data().edit();
    editor.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), 200).unwrap(),
    );
    let data = ContentChunk::new(Arc::clone(original.data().content()), editor.finish()).unwrap();
    let first = residency
        .publish(vec![ChunkUpdate {
            key,
            base: original.changed_at(),
            data,
        }])
        .unwrap()
        .unwrap();
    let now = Instant::now();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("首个发送结果必须是快照清单");
    };
    assert_eq!(manifest.change().target(), first);
    assert_eq!(first.seq(), CommitSeq::new(1));
    residency
        .publish(vec![ChunkUpdate {
            key,
            base: first,
            data: original.data().clone(),
        }])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    let world_state::UpdateResolution::Ready(frozen) = update.resolve(None).unwrap() else {
        panic!("初始完整载荷")
    };
    assert_eq!(frozen.changed_at(), first);
    assert_eq!(frozen.brick_changes().since(CommitSeq::BASELINE), [1, 0, 0]);
    assert_eq!(
        frozen
            .data()
            .data()
            .get(ChunkIndex::new(0).unwrap())
            .natural
            .density(),
        200
    );
    assert_eq!(residency.published_at().seq(), CommitSeq::new(2));
}
