use std::{
    num::NonZeroU64,
    time::{Duration, Instant},
};

#[cfg(feature = "profiling")]
use std::sync::{Arc, Mutex};

use net::{BatchManifest, ChunkResult, ClientControl, ClientTransport, ServerControl};

use super::super::Session;
#[cfg(feature = "profiling")]
use super::fixtures::ProfilingCapture;
use crate::{
    DisconnectReason, SessionLimits,
    tests::{
        publication::{acknowledged_fixture, edited_update},
        support::RECEIVE_LIMITS,
    },
};

type Residency = world::Residency<worldgen::TerrainGenerator>;

pub(super) struct PatchFixture {
    pub(super) world: Residency,
    pub(super) session: Session,
    pub(super) client: net::LocalClient,
    pub(super) limits: SessionLimits,
    pub(super) manifest: BatchManifest,
    pub(super) patch: ChunkResult,
    pub(super) now: Instant,
}

pub(super) fn patch_fixture() -> PatchFixture {
    let (mut world, mut session, mut client, limits, _, originals) = acknowledged_fixture(1);
    let now = Instant::now();
    world
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("冻结 Patch 清单");
    };
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    PatchFixture {
        world,
        session,
        client,
        limits,
        manifest,
        patch,
        now,
    }
}

// 入口和真正 ACK 生效点都受同一绝对界保护，到界不会推进 H/M、LastFact 或取走 Pending。
#[test]
fn installed_checks_the_absolute_age_at_entry_and_at_the_commit_point() {
    for commit_only in [false, true] {
        for boundary in 0..3 {
            let mut fixture = patch_fixture();
            let age = fixture.limits.batch_max_age;
            let elapsed = match boundary {
                0 => age.checked_sub(Duration::from_nanos(1)).unwrap(),
                1 => age,
                _ => age + Duration::from_nanos(1),
            };
            let at = fixture.now + elapsed;
            let id = fixture.manifest.id().subscription();
            let before = (
                fixture.session.holding_boundary(id),
                fixture.session.holding_entries(id),
                fixture.session.last_fact.clone(),
                fixture.session.pending_payload_bytes().unwrap(),
            );
            fixture
                .client
                .try_send(ClientControl::Installed {
                    fact: NonZeroU64::new(2).unwrap(),
                    batch: fixture.manifest.id(),
                    discarded: Box::new([]),
                })
                .unwrap();
            let mut samples = 0;
            let mut clock = || {
                samples += 1;
                if commit_only && samples < 4 {
                    fixture.now
                } else {
                    at
                }
            };
            let result = fixture.session.requests_with_clock(
                &mut fixture.world,
                &mut 1,
                fixture.limits,
                1,
                &mut clock,
            );
            if boundary == 0 {
                result.unwrap();
                assert_eq!(
                    fixture.session.holding_entries(id)[0].revision,
                    fixture.patch.update.revision()
                );
                assert_eq!(fixture.session.last_fact.as_ref().unwrap().0.get(), 2);
                assert!(
                    !fixture.session.subscriptions[&1]
                        .reconciliation
                        .has_pending()
                );
            } else {
                assert!(matches!(result, Err(DisconnectReason::TimedOut)));
                assert_eq!(
                    (
                        fixture.session.holding_boundary(id),
                        fixture.session.holding_entries(id),
                        fixture.session.last_fact.clone(),
                        fixture.session.pending_payload_bytes().unwrap()
                    ),
                    before
                );
                assert!(
                    fixture.session.subscriptions[&1]
                        .reconciliation
                        .has_pending()
                );
            }
        }
    }
}

// ACK 提交点时钟超时记录为 TimedOut，保持原冻结事实且只发一次错误结果。
#[cfg(feature = "profiling")]
#[test]
fn scoped_subscriber_preserves_acknowledgement_timeout_reason() {
    use tracing_subscriber::layer::SubscriberExt;

    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let mut fixture = patch_fixture();
        records.lock().unwrap().clear();
        let age = fixture.limits.batch_max_age;
        let id = fixture.manifest.id().subscription();
        let before = (
            fixture.session.holding_boundary(id),
            fixture.session.holding_entries(id),
            fixture.session.last_fact.clone(),
            fixture.session.pending_payload_bytes().unwrap(),
        );
        fixture
            .client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(2).unwrap(),
                batch: fixture.manifest.id(),
                discarded: Box::new([]),
            })
            .unwrap();
        let mut samples = 0;
        let mut clock = || {
            samples += 1;
            if samples < 4 {
                fixture.now
            } else {
                fixture.now + age
            }
        };
        let result = fixture.session.requests_with_clock(
            &mut fixture.world,
            &mut 1,
            fixture.limits,
            1,
            &mut clock,
        );
        assert!(matches!(result, Err(DisconnectReason::TimedOut)));
        assert_eq!(samples, 4);
        assert_eq!(
            (
                fixture.session.holding_boundary(id),
                fixture.session.holding_entries(id),
                fixture.session.last_fact.clone(),
                fixture.session.pending_payload_bytes().unwrap(),
            ),
            before
        );
        assert!(
            fixture.session.subscriptions[&1]
                .reconciliation
                .has_pending()
        );
    });
    let records = records.lock().unwrap();
    let mut events = records
        .iter()
        .filter(|record| record.contains("replication.sync.receipt.result"));
    let event = events.next().expect("ACK 超时结果事件");
    assert!(event.contains("outcome=\"timed_out\""), "{event}");
    assert!(event.contains("error=TimedOut"));
    assert!(event.contains("batch=Some("));
    assert!(events.next().is_none());
}

// MissingBase 到界时保持原修复状态，期限前的合法请求只登记同一目标的单例修复意图。
#[test]
fn missing_base_checks_the_age_before_changing_repair_intent() {
    for commit_only in [false, true] {
        for boundary in 0..3 {
            let mut fixture = patch_fixture();
            let age = fixture.limits.batch_max_age;
            let elapsed = match boundary {
                0 => age.checked_sub(Duration::from_nanos(1)).unwrap(),
                1 => age,
                _ => age + Duration::from_nanos(1),
            };
            let at = fixture.now + elapsed;
            let before = (
                fixture
                    .session
                    .holding_boundary(fixture.manifest.id().subscription()),
                fixture.session.last_fact.clone(),
                fixture.session.pending_payload_bytes().unwrap(),
            );
            fixture
                .client
                .try_send(ClientControl::MissingBase {
                    batch: fixture.manifest.id(),
                    key: fixture.patch.update.key(),
                    target: fixture.patch.update.revision(),
                })
                .unwrap();
            let mut samples = 0;
            let mut clock = || {
                samples += 1;
                if commit_only && samples < 4 {
                    fixture.now
                } else {
                    at
                }
            };
            let result = fixture.session.requests_with_clock(
                &mut fixture.world,
                &mut 1,
                fixture.limits,
                1,
                &mut clock,
            );
            if boundary == 0 {
                result.unwrap();
            } else {
                assert!(matches!(result, Err(DisconnectReason::TimedOut)));
            }
            assert_eq!(
                fixture.session.subscriptions[&1]
                    .reconciliation
                    .next_repair()
                    .is_some(),
                boundary == 0
            );
            assert_eq!(
                (
                    fixture
                        .session
                        .holding_boundary(fixture.manifest.id().subscription()),
                    fixture.session.last_fact.clone(),
                    fixture.session.pending_payload_bytes().unwrap()
                ),
                before
            );
        }
    }
}

// 取消、Resync、重复事实与丢弃都先核到界状态，旧 owner 证据不会被输入路径提前清除。
#[test]
fn removal_duplicate_and_discard_paths_preserve_expired_batch_evidence() {
    for action in 0..4 {
        let mut fixture = patch_fixture();
        let id = fixture.manifest.id().subscription();
        let control = match action {
            0 => ClientControl::Cancel(id),
            1 => ClientControl::Resync(id),
            2 => fixture.session.last_fact.as_ref().unwrap().1.clone(),
            _ => ClientControl::Discarded {
                fact: NonZeroU64::new(2).unwrap(),
                subscription: id,
                keys: vec![fixture.patch.update.key()].into_boxed_slice(),
            },
        };
        let before = (
            fixture.session.holding_boundary(id),
            fixture.session.holding_entries(id),
            fixture.session.last_fact.clone(),
            fixture.session.pending_payload_bytes().unwrap(),
        );
        fixture.client.try_send(control).unwrap();
        let mut samples = 0;
        let mut clock = || {
            samples += 1;
            fixture.now
                + if samples < 3 {
                    Duration::ZERO
                } else {
                    fixture.limits.batch_max_age
                }
        };
        let result = fixture.session.requests_with_clock(
            &mut fixture.world,
            &mut 1,
            fixture.limits,
            1,
            &mut clock,
        );
        assert!(matches!(result, Err(DisconnectReason::TimedOut)));
        assert_eq!(
            (
                fixture.session.holding_boundary(id),
                fixture.session.holding_entries(id),
                fixture.session.last_fact.clone(),
                fixture.session.pending_payload_bytes().unwrap()
            ),
            before
        );
        assert!(
            fixture.session.subscriptions[&1]
                .reconciliation
                .has_pending()
        );
    }
}

// 已完成批次的相同事实可继续幂等，退休后的旧起点不再是活跃责任。
#[test]
fn completed_facts_remain_idempotent_after_the_retired_batch_age() {
    let mut fixture = patch_fixture();
    let ack = ClientControl::Installed {
        fact: NonZeroU64::new(2).unwrap(),
        batch: fixture.manifest.id(),
        discarded: Box::new([]),
    };
    fixture.client.try_send(ack.clone()).unwrap();
    fixture
        .session
        .requests(&mut fixture.world, &mut 1, fixture.limits, 1, fixture.now)
        .unwrap();
    let before = fixture
        .session
        .holding_entries(fixture.manifest.id().subscription());
    fixture.client.try_send(ack).unwrap();
    fixture
        .session
        .requests(
            &mut fixture.world,
            &mut 1,
            fixture.limits,
            1,
            fixture.now + fixture.limits.batch_max_age * 2,
        )
        .unwrap();
    assert_eq!(
        fixture
            .session
            .holding_entries(fixture.manifest.id().subscription()),
        before
    );
    assert_eq!(fixture.session.pending_payload_bytes().unwrap(), 0);
}
