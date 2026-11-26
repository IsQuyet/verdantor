use std::{
    num::{NonZeroU32, NonZeroUsize},
    time::{Duration, Instant},
};

use net::{
    ClientControl, ClientTransport, LocalLimits, QueueLimits, ReceiveError, local_connection,
};

use super::super::Session;
use super::deadlines_receipts::patch_fixture;
use crate::{
    DisconnectReason,
    tests::{
        publication::{acknowledged_fixture, publication_fixture},
        support::RECEIVE_LIMITS,
    },
};

// tick 开头合法的修复，在实际 Chunk 发送前到界仍被拒，传输没有接纳迟到结果。
#[test]
fn repair_send_resamples_the_age_at_the_actual_attempt() {
    let mut fixture = patch_fixture();
    fixture
        .client
        .try_send(ClientControl::MissingBase {
            batch: fixture.manifest.id(),
            key: fixture.patch.update.key(),
            target: fixture.patch.update.revision(),
        })
        .unwrap();
    fixture
        .session
        .requests(&mut fixture.world, &mut 1, fixture.limits, 1, fixture.now)
        .unwrap();
    let before = fixture.session.last_fact.clone();
    let mut samples = 0;
    let mut clock = || {
        samples += 1;
        fixture.now
            + if samples < 8 {
                Duration::ZERO
            } else {
                fixture.limits.batch_max_age
            }
    };
    let result =
        fixture
            .session
            .supply_with_clock(&mut fixture.world, fixture.limits, 1, &mut clock);
    assert!(matches!(result, Err(DisconnectReason::TimedOut)));
    assert_eq!(samples, 8);
    assert!(
        fixture.session.subscriptions[&1]
            .delivery
            .as_ref()
            .unwrap()
            .repair_result()
            .is_some()
    );
    assert_eq!(fixture.session.last_fact, before);
    assert!(matches!(
        fixture.client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

// 材化后已发布的 Manifest 在真正发送点重新核界，tick 初始时间不会替代发送时间。
#[test]
fn initial_manifest_send_resamples_the_age_at_the_actual_attempt() {
    let (mut world, mut session, mut client, limits) = publication_fixture();
    let now = Instant::now();
    let mut samples = 0;
    let mut clock = || {
        samples += 1;
        now + if samples < 10 {
            Duration::ZERO
        } else {
            limits.batch_max_age
        }
    };
    let result = session.supply_with_clock(&mut world, limits, 1, &mut clock);
    assert!(matches!(result, Err(DisconnectReason::TimedOut)));
    assert_eq!(samples, 10);
    assert!(session.last_fact.is_none());
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(session.subscriptions[&1].reconciliation.has_pending());
}

// cache 的 Read/Ready 发送都使用实际尝试采样，到界时保持原轮次而不接纳控制消息。
#[test]
fn cache_controls_keep_their_deadline_at_the_actual_send_point() {
    for entries in [0, 1] {
        let (mut world, mut session, _, limits) = publication_fixture();
        session.disconnect(DisconnectReason::PeerClosed, &mut world);
        let queue = QueueLimits {
            messages: NonZeroUsize::new(8).unwrap(),
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
        };
        let (mut client, server) = local_connection(LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let mut session = Session::fixture(session.id, server);
        let now = Instant::now();
        client
            .try_send(ClientControl::CacheOffer {
                world: world.run_id().world,
                content: world.content_id(),
                entries,
                page_entries: NonZeroU32::MIN,
            })
            .unwrap();
        session
            .requests(&mut world, &mut 1, limits, 1, now)
            .unwrap();
        let mut samples = 0;
        let mut clock = || {
            samples += 1;
            now + if samples < 6 {
                Duration::ZERO
            } else {
                limits.cache.max_duration
            }
        };
        let result = session.supply_with_clock(&mut world, limits, 1, &mut clock);
        assert!(matches!(result, Err(DisconnectReason::TimedOut)));
        assert_eq!(samples, 6);
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS),
            Err(ReceiveError::Empty)
        );
    }
}

// 审计 Begin 在 tick 起点未到界、实际发送点到界时终结，不提前宣布新审计责任。
#[test]
fn audit_begin_keeps_its_deadline_at_the_actual_send_point() {
    let (mut world, mut session, mut client, limits, initial, _) = acknowledged_fixture(1);
    let now = Instant::now();
    session.audit_due(initial.id().subscription(), now);
    session.supply(&mut world, limits, 0, now).unwrap();
    let mut samples = 0;
    let mut clock = || {
        samples += 1;
        now + if samples < 7 {
            Duration::ZERO
        } else {
            limits.audit.max_duration
        }
    };
    let result = session.supply_with_clock(&mut world, limits, 1, &mut clock);
    assert!(matches!(result, Err(DisconnectReason::TimedOut)));
    assert_eq!(samples, 7);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}
