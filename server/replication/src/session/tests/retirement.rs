use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    time::Instant,
};

use net::{
    CacheEntry, ClientControl, ClientTransport, HoldingDigestBuilder, LocalLimits, QueueLimits,
    ServerControl, SubscriptionId,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};

use super::super::Session;
use crate::{
    AcceptRejected, ConnectionEnd, ConnectionReceipt, DisconnectReason, SessionLimits,
    admission::AdmissionGuard,
    tests::{publication::acknowledged_fixture, support::RECEIVE_LIMITS},
};

struct Fixture {
    admission: AdmissionGuard,
    world: world::Residency<worldgen::TerrainGenerator>,
    session: Session,
    client: net::LocalClient,
    receipt: ConnectionReceipt,
    limits: SessionLimits,
    now: Instant,
}

fn connection() -> (net::LocalClient, net::LocalServer) {
    let queue = QueueLimits {
        messages: NonZeroUsize::new(16).unwrap(),
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    net::local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    })
}

fn fixture() -> Fixture {
    let (mut world, previous, _client, mut limits, _, _) = acknowledged_fixture(2);
    previous.finish(&mut world);
    limits.cache.entries_per_tick_per_connection = NonZeroUsize::MIN;
    limits.audit.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let admission = AdmissionGuard::new(NonZeroUsize::MIN).unwrap();
    let acceptor = admission.acceptor();
    let (mut client, server) = connection();
    let receipt = acceptor.accept(server).unwrap();
    let mut session = Session::new(admission.control().take_connection().unwrap());
    let now = Instant::now();
    client
        .try_send(ClientControl::CacheOffer {
            world: world.run_id().world,
            content: world.content_id(),
            entries: 4,
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut world, &mut 1, limits, 8, now)
        .unwrap();
    for offset in 0..4 {
        session.supply(&mut world, limits, 1, now).unwrap();
        assert!(
            matches!(client.try_receive_control(RECEIVE_LIMITS).unwrap(), ServerControl::CacheRead { offset: read, .. } if read == offset)
        );
        client
            .try_send(ClientControl::CachePage {
                offset,
                entries: vec![CacheEntry {
                    key: ChunkKey::new(SpaceId(1), [i64::try_from(offset).unwrap(), 32, 0])
                        .unwrap(),
                    content: world_state::ChunkContentId::from_hash(blake3::hash(
                        &offset.to_le_bytes(),
                    )),
                }]
                .into_boxed_slice(),
            })
            .unwrap();
        session
            .requests(&mut world, &mut 1, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
    }
    session.supply(&mut world, limits, 1, now).unwrap();
    assert!(matches!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::CacheReady { accepted: true }
    ));
    assert_eq!(session.cached_entries(), 4);
    Fixture {
        admission,
        world,
        session,
        client,
        receipt,
        limits,
        now,
    }
}

fn freeze_audit(f: &mut Fixture) {
    let id = SubscriptionId::new(f.receipt.session(), NonZeroU64::MIN);
    let first = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let last = ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap();
    let bounds = VoxelBox::new(first.origin(), RegionId::from(last).max_inclusive()).unwrap();
    f.session.fixture_range(&mut f.world, id, bounds, bounds, 0);
    f.session.supply(&mut f.world, f.limits, 8, f.now).unwrap();
    let ServerControl::Manifest(manifest) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("维护清单");
    };
    for _ in 0..2 {
        f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.session
        .requests(&mut f.world, &mut 1, f.limits, 8, f.now)
        .unwrap();
    f.session.audit_due(id, f.now);
    f.session.supply(&mut f.world, f.limits, 8, f.now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计冻结请求");
    };
    let mut digest = HoldingDigestBuilder::new(f.world.content_id(), boundary);
    for entry in f.session.holding_entries(id) {
        digest.push(entry).unwrap();
    }
    f.client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest.finish(),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    f.session
        .requests(&mut f.world, &mut 1, f.limits, 8, f.now)
        .unwrap();
    assert!(f.session.has_audit());
}

// 终态立即可读，缓存提示每次只退役预算内一项；读端不延迟最终槽位归还。
#[test]
fn published_end_does_not_release_a_slot_before_cache_retirement_finishes() {
    let mut f = fixture();
    let acceptor = f.admission.acceptor();
    let (_next_client, offered) = connection();
    f.session
        .disconnect(DisconnectReason::TimedOut, &mut f.world);
    assert!(matches!(
        f.receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::TimedOut))
    ));
    assert_eq!(f.session.cached_entries(), 4);
    let Err(AcceptRejected::Full(mut returned)) = acceptor.accept(offered) else {
        panic!("清理仍占槽");
    };
    for remaining in (0..4).rev() {
        f.session.supply(&mut f.world, f.limits, 0, f.now).unwrap();
        assert_eq!(f.session.cached_entries(), remaining);
        assert_eq!(f.session.cache_work(), 1);
        assert_eq!(f.session.retirement_complete(), remaining == 0);
        let Err(AcceptRejected::Full(transport)) = acceptor.accept(returned) else {
            panic!("尚未移出会话仍占槽");
        };
        returned = transport;
    }
    drop(f.session);
    let next = acceptor.accept(returned).unwrap();
    assert_ne!(next.session(), f.receipt.session());
    assert!(matches!(
        f.receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::TimedOut))
    ));
    f.admission.close();
    assert!(matches!(next.end(), Some(ConnectionEnd::HostEnded)));
}

// 缓存与审计各自只消费一份预算，缓存清完仍由审计持槽，全部清理完成后才移出会话。
#[test]
fn audit_and_cache_both_gate_slot_release_without_double_spending_retirement_work() {
    let mut f = fixture();
    freeze_audit(&mut f);
    let acceptor = f.admission.acceptor();
    f.session
        .disconnect(DisconnectReason::PeerClosed, &mut f.world);
    for remaining in (0..4).rev() {
        f.session.supply(&mut f.world, f.limits, 0, f.now).unwrap();
        assert_eq!(f.session.cached_entries(), remaining);
        assert!(f.session.has_audit());
        assert!(!f.session.retirement_complete());
    }
    let (_next_client, offered) = connection();
    let Err(AcceptRejected::Full(returned)) = acceptor.accept(offered) else {
        panic!("审计清理仍占槽");
    };
    f.session.supply(&mut f.world, f.limits, 0, f.now).unwrap();
    assert!(!f.session.has_audit());
    assert!(f.session.retirement_complete());
    drop(f.session);
    let next = acceptor.accept(returned).unwrap();
    assert_ne!(next.session(), f.receipt.session());
    assert!(matches!(
        f.receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::PeerClosed))
    ));
}
