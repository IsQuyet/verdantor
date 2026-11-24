use std::{
    num::{NonZeroU32, NonZeroUsize},
    time::{Duration, Instant},
};

use net::{
    ClientControl, ClientTransport, LocalLimits, QueueLimits, ServerControl, SubscriptionId,
    local_connection,
};
use world_state::ChunkUpdateKind;

use super::cache::{bounds, cache_fixture, quoted_fixture, subscription};
use crate::{DisconnectReason, session::Session, tests::support::RECEIVE_LIMITS};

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
    let other_id = SubscriptionId::new(
        net::SessionId::new(uuid::Uuid::from_u128(4)),
        std::num::NonZeroU64::MIN,
    );
    let mut other = Session::fixture(other_id.session(), other_server);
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
