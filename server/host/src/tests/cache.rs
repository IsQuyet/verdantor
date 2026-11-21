//! 缓存报价的逐页接纳、冻结目标省载荷、实际采用授信与单项修复。

use crate::tests::support::RECEIVE_LIMITS;

use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    time::{Duration, Instant},
};

use net::{
    CacheEntry, ClientControl, ClientTransport, LocalLimits, QueueLimits, ReceiveError,
    ServerControl, SessionId, SubscriptionId, local_connection,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};
use voxel::{ChunkIndex, Lookup, NaturalId, NaturalSample};
use world_state::{ChunkSnapshot, ChunkUpdateKind};

use crate::{DisconnectReason, ServerConnection, SessionLimits, session::Session};

use super::publication::{edited_update, publication_fixture_for_chunks};

type CacheFixture = (
    world::Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
    Vec<ChunkSnapshot>,
);

fn subscription() -> SubscriptionId {
    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(3)), NonZeroU64::MIN)
}

fn bounds(snapshots: &[ChunkSnapshot]) -> VoxelBox {
    VoxelBox::new(
        snapshots.first().unwrap().key().origin(),
        RegionId::from(snapshots.last().unwrap().key()).max_inclusive(),
    )
    .unwrap()
}

fn cache_fixture(chunks: i64) -> CacheFixture {
    let (mut residency, mut previous, previous_client, mut limits) =
        publication_fixture_for_chunks(chunks);
    limits.held_chunks_per_subscription = NonZeroUsize::new(128).unwrap();
    previous.disconnect(DisconnectReason::PeerClosed, &mut residency);
    drop(previous_client);
    let updates = (0..chunks)
        .map(|x| {
            let key = ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap();
            let Lookup::Known(snapshot) = residency.snapshot(key) else {
                panic!("初始驻留区域");
            };
            let mut editor = snapshot.data().data().edit();
            editor.set_natural(
                ChunkIndex::from_coords([1, 2, 3]).unwrap(),
                NaturalSample::saturated(NaturalId(1)),
            );
            world::ChunkUpdate {
                key,
                base: snapshot.changed_at(),
                data: content::ContentChunk::new(
                    std::sync::Arc::clone(snapshot.data().content()),
                    editor.finish(),
                )
                .unwrap(),
            }
        })
        .collect();
    residency.publish(updates).unwrap().unwrap();
    let snapshots = (0..chunks)
        .map(|x| {
            let Lookup::Known(snapshot) =
                residency.snapshot(ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap())
            else {
                panic!("详细载荷");
            };
            snapshot
        })
        .collect();
    let queue = QueueLimits {
        messages: NonZeroUsize::new(8).unwrap(),
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    let (client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let session = Session::new(ServerConnection::new(subscription().session(), server));
    (residency, session, client, limits, snapshots)
}

fn quoted_fixture(chunks: i64) -> CacheFixture {
    let (mut residency, mut session, mut client, limits, snapshots) = cache_fixture(chunks);
    let now = Instant::now();
    client
        .try_send(ClientControl::CacheOffer {
            world: residency.run_id().world,
            content: residency.content_id(),
            entries: u64::try_from(snapshots.len()).unwrap(),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    for (offset, snapshot) in snapshots.iter().enumerate() {
        session.supply(&mut residency, limits, 8, now).unwrap();
        let ServerControl::CacheRead {
            offset: read,
            credit,
        } = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("缓存分页请求");
        };
        assert_eq!(read, u64::try_from(offset).unwrap());
        assert_eq!(credit, NonZeroU32::MIN);
        client
            .try_send(ClientControl::CachePage {
                offset: read,
                entries: vec![CacheEntry {
                    key: snapshot.key(),
                    content: snapshot.content_id(),
                }]
                .into_boxed_slice(),
            })
            .unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 8, now)
            .unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::CacheReady { accepted: true }
    );
    (residency, session, client, limits, snapshots)
}

// 首次目标命中只交付当前描述符，提示不成为 H 或 Patch 基底，实际 Installed 才授信。
#[test]
fn matching_cache_avoids_payload_and_only_installation_acknowledges_the_target() {
    let (mut residency, mut session, mut client, limits, snapshots) = quoted_fixture(2);
    let now = Instant::now();
    let bounds = bounds(&snapshots);
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(),
            request: crate::tests::support::request(bounds, 0, 1),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::InterestResult(response) =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("兴趣处理结果");
    };
    assert_eq!(response.outcome(), net::InterestOutcome::Accepted);
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("首次清单");
    };
    assert_eq!(
        manifest.required(),
        [snapshots[0].key(), snapshots[1].key()]
    );
    for snapshot in &snapshots {
        let ServerControl::CachedTarget { batch, target } =
            client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("命中描述符");
        };
        assert_eq!(batch, manifest.id());
        assert_eq!(target.revision(), snapshot.revision_id());
        assert_eq!(target.content_id(), snapshot.content_id());
        assert_eq!(
            target.rebind_cached(snapshot).unwrap().changed_at(),
            snapshot.changed_at()
        );
    }
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert_eq!(session.held_len(subscription()), 0);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let held = session.holding_entries(subscription());
    assert_eq!(held.len(), 2);
    assert_eq!(held[0].revision, snapshots[0].revision_id());
    assert_eq!(held[1].revision, snapshots[1].revision_id());
    assert!(
        held.iter()
            .all(|entry| entry.observed == manifest.change().target())
    );
    residency
        .publish(vec![edited_update(&snapshots[0], 180)])
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert!(matches!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::Manifest(_)
    ));
    let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(update.kind(), ChunkUpdateKind::Patch);
    assert_eq!(update.base().unwrap().revision, snapshots[0].revision_id());
}

// 单项缓存失效只补同一冻结 Full，世界继续编辑和重复修复请求都不改写该目标。
#[test]
fn cache_miss_repairs_only_the_original_frozen_target_once() {
    let (mut residency, mut session, mut client, limits, snapshots) = quoted_fixture(2);
    let now = Instant::now();
    let bounds = bounds(&snapshots);
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(),
            request: crate::tests::support::request(bounds, 0, 1),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::InterestResult(response) =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("兴趣处理结果");
    };
    assert_eq!(response.outcome(), net::InterestOutcome::Accepted);
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("首次清单");
    };
    let ServerControl::CachedTarget { batch, target } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("首项命中");
    };
    assert_eq!(batch, manifest.id());
    let ServerControl::CachedTarget { target: other, .. } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("另一项命中");
    };
    assert_eq!(other.key(), snapshots[1].key());
    assert_eq!(session.held_len(subscription()), 0);
    residency
        .publish(vec![edited_update(&snapshots[0], 180)])
        .unwrap();
    let request = ClientControl::MissingBase {
        batch,
        key: target.key(),
        target: target.revision(),
    };
    client.try_send(request.clone()).unwrap();
    client.try_send(request.clone()).unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let full = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(full.batch, batch);
    assert_eq!(full.update.kind(), ChunkUpdateKind::Full);
    assert_eq!(full.update.target(), target.as_ref());
    let Lookup::Known(current) = residency.snapshot(target.key()) else {
        panic!("最新世界");
    };
    assert_ne!(current.revision_id(), target.revision());
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client.try_send(request).unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert_eq!(session.held_len(subscription()), 0);
}

// 完整报价内的未知摘要仍走 Full，且整连接只缓存提示而不提前授信。
#[test]
fn unknown_content_claim_receives_full_and_cannot_request_a_repair() {
    let (mut residency, mut session, mut client, limits, snapshots) = cache_fixture(1);
    let now = Instant::now();
    client
        .try_send(ClientControl::CacheOffer {
            world: residency.run_id().world,
            content: residency.content_id(),
            entries: 1,
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert!(matches!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::CacheRead { .. }
    ));
    client
        .try_send(ClientControl::CachePage {
            offset: 0,
            entries: vec![CacheEntry {
                key: snapshots[0].key(),
                content: world_state::ChunkContentId::from_hash(blake3::hash(b"unknown content")),
            }]
            .into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::CacheReady { accepted: true }
    );
    let bounds = bounds(&snapshots);
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(),
            request: crate::tests::support::request(bounds, 0, 1),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::InterestResult(response) =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("兴趣处理结果");
    };
    assert_eq!(response.outcome(), net::InterestOutcome::Accepted);
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("首次清单");
    };
    let full = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(full.update.kind(), ChunkUpdateKind::Full);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert_eq!(session.held_len(subscription()), 0);
    client
        .try_send(ClientControl::MissingBase {
            batch: manifest.id(),
            key: full.update.key(),
            target: full.update.revision(),
        })
        .unwrap();
    assert!(matches!(
        session.requests(&mut residency, &mut 1, limits, 8, now),
        Err(DisconnectReason::InvalidRequest)
    ));
}

// 报价未完成时不接受首次订阅，其他连接仍可正常得到区域事实。
#[test]
fn an_incomplete_offer_gates_only_its_own_connection() {
    let (mut residency, mut pending, mut client, limits, snapshots) = cache_fixture(1);
    let now = Instant::now();
    client
        .try_send(ClientControl::CacheOffer {
            world: residency.run_id().world,
            content: residency.content_id(),
            entries: 1,
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    pending
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    pending.supply(&mut residency, limits, 8, now).unwrap();
    assert!(matches!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::CacheRead { .. }
    ));
    let queue = QueueLimits {
        messages: NonZeroUsize::new(8).unwrap(),
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    let (mut other_client, other_server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let other_id = SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(4)), NonZeroU64::MIN);
    let mut other = Session::new(ServerConnection::new(other_id.session(), other_server));
    let bounds = bounds(&snapshots);
    other_client
        .try_send(ClientControl::Subscribe {
            subscription: other_id,
            request: crate::tests::support::request(bounds, 0, 1),
        })
        .unwrap();
    other
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    other.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::InterestResult(response) =
        other_client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("独立连接兴趣结果");
    };
    assert_eq!(response.outcome(), net::InterestOutcome::Accepted);
    assert!(matches!(
        other_client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::Manifest(_)
    ));
    assert_eq!(
        other_client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .kind(),
        ChunkUpdateKind::Full
    );
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(),
            request: crate::tests::support::request(bounds, 0, 1),
        })
        .unwrap();
    assert!(matches!(
        pending.requests(&mut residency, &mut 2, limits, 8, now),
        Err(DisconnectReason::InvalidRequest)
    ));
}

// 报价整账与审计互相独立，断线后每 tick 只退休有限提示项。
#[test]
fn disconnected_session_retires_cache_hints_across_ticks() {
    let (mut residency, mut session, _client, mut limits, _snapshots) = quoted_fixture(2);
    limits.cache.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let now = Instant::now();
    assert_eq!(session.cached_entries(), 2);
    session.disconnect(DisconnectReason::PeerClosed, &mut residency);
    assert_eq!(session.cached_entries(), 2);
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert_eq!(session.cached_entries(), 1);
    assert_eq!(session.cache_work(), 1);
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert_eq!(session.cached_entries(), 0);
    assert_eq!(session.cache_work(), 1);
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert_eq!(session.cached_entries(), 0);
    assert_eq!(session.cache_work(), 0);
}

// 报价无进展及发送背压均沿固定等待期限结束，不影响世界发布与其他连接。
#[test]
fn cache_offer_has_an_absolute_wait_deadline() {
    let (mut residency, mut session, mut client, limits, _) = cache_fixture(1);
    let now = Instant::now();
    client
        .try_send(ClientControl::CacheOffer {
            world: residency.run_id().world,
            content: residency.content_id(),
            entries: 1,
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert!(matches!(
        session.supply(
            &mut residency,
            limits,
            0,
            now + limits.cache.max_duration + Duration::from_nanos(1)
        ),
        Err(DisconnectReason::TimedOut)
    ));
    assert_eq!(session.cached_entries(), 0);
}
