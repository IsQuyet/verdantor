//! 持有账审计的冻结前缀、分页原子性、供给门控与有界推进。

use crate::tests::support::RECEIVE_LIMITS;

use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    time::{Duration, Instant},
};

use net::{
    AuditEnd, AuditOutcome, AuditStop, ClientControl, ClientTransport, HoldingBoundary,
    HoldingDigest, HoldingDigestBuilder, HoldingEntry, ReceiveError, ServerControl,
};

use super::publication::{
    acknowledged_fixture, acknowledged_fixture_with_control_capacity, publication_fixture,
};

fn digest(
    snapshot: &world_state::ChunkSnapshot,
    boundary: HoldingBoundary,
    entries: &[HoldingEntry],
) -> HoldingDigest {
    let mut builder = HoldingDigestBuilder::new(snapshot.data().content().id(), boundary);
    for &entry in entries {
        builder.push(entry).unwrap();
    }
    builder.finish()
}

fn entry(snapshot: &world_state::ChunkSnapshot, at: world_state::CommitPoint) -> HoldingEntry {
    HoldingEntry {
        key: snapshot.key(),
        revision: snapshot.revision_id(),
        observed: at,
    }
}

fn audit_read(round: net::AuditId, offset: u64) -> ServerControl {
    ServerControl::AuditRead {
        round,
        offset,
        credit: NonZeroU32::MIN,
    }
}

struct MultipageAudit {
    residency: world::Residency<worldgen::TerrainGenerator>,
    session: crate::session::Session,
    client: net::LocalClient,
    limits: crate::SessionLimits,
    original: Vec<HoldingEntry>,
    claims: Vec<HoldingEntry>,
    round: net::AuditId,
    boundary: HoldingBoundary,
    now: Instant,
}

fn multipage_audit() -> MultipageAudit {
    multipage_audit_with_control_capacity(8)
}

fn multipage_audit_with_control_capacity(control_messages: usize) -> MultipageAudit {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture_with_control_capacity(2, control_messages);
    limits.audit.page_entries = NonZeroU32::MIN;
    let now = Instant::now();
    let original = session.holding_entries(manifest.id().subscription());
    let mut claims = original.clone();
    claims[0].revision = world_state::ChunkRevisionId::from_hash(blake3::hash(b"unknown revision"));
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    assert_eq!(
        boundary,
        HoldingBoundary::new(manifest.id(), manifest.change().target())
    );
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &claims),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    MultipageAudit {
        residency,
        session,
        client,
        limits,
        original,
        claims,
        round,
        boundary,
        now,
    }
}

// 最后丢弃即使晚于开轮仍先于 Frozen 结算，摘要匹配后直到结束屏障都保持供给门控。
#[test]
fn in_flight_discard_is_settled_before_the_frozen_prefix() {
    let (mut residency, mut session, mut client, limits, manifest, snapshots) =
        acknowledged_fixture(1);
    let now = Instant::now();
    let subscription = manifest.id().subscription();
    session.audit_due(subscription, now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    client
        .try_send(ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription,
            keys: vec![snapshots[0].key()].into_boxed_slice(),
        })
        .unwrap();
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: NonZeroU64::new(2),
            digest: digest(&snapshots[0], boundary, &[]),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round,
            outcome: AuditOutcome::Matched
        }
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    client
        .try_send(ClientControl::AuditEnded {
            round,
            end: AuditEnd::Finished,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Matched
        }
    );
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("结束后补齐");
    };
    assert_eq!(refill.required(), [snapshots[0].key()]);
}

// 已冻结批次即使零发送预算也阻止开轮，真正 Installed 后审计优先于后继 prepare。
#[test]
fn pending_batch_drains_before_audit_and_no_successor_steals_the_boundary() {
    let (mut residency, mut session, mut client, limits) = publication_fixture();
    let now = Instant::now();
    session.supply(&mut residency, limits, 0, now).unwrap();
    let subscription = net::SubscriptionId::new(
        net::SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::MIN,
    );
    session.audit_due(subscription, now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("先交付原批");
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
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
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert!(
        matches!(client.try_receive_control(RECEIVE_LIMITS).unwrap(), ServerControl::AuditBegin { boundary, .. } if boundary.batch() == manifest.id())
    );
}

// 一页元数据逐预算验证，完整清单采用后保留维护边界并按缺口发送 Full。
#[test]
fn empty_inventory_atomically_removes_held_entries_and_refills_after_close() {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture(1);
    limits.audit.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &[]),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let mut outcome = None;
    for _ in 0..32 {
        session.supply(&mut residency, limits, 8, now).unwrap();
        assert!(session.audit_work() <= 1);
        if let Ok(ServerControl::AuditFinish {
            outcome: finished, ..
        }) = client.try_receive_control(RECEIVE_LIMITS)
        {
            outcome = Some(finished);
            break;
        }
    }
    assert_eq!(outcome, Some(AuditOutcome::Reconciled));
    client
        .try_send(ClientControl::AuditEnded {
            round,
            end: AuditEnd::Finished,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    for _ in 0..32 {
        session.supply(&mut residency, limits, 8, now).unwrap();
        if let Ok(ServerControl::AuditClosed { outcome, .. }) =
            client.try_receive_control(RECEIVE_LIMITS)
        {
            assert_eq!(outcome, AuditOutcome::Reconciled);
            break;
        }
    }
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("缺口补齐");
    };
    assert_eq!(refill.change().target(), boundary.at());
    assert_eq!(
        refill.id().serial().get(),
        boundary.batch().serial().get() + 1
    );
    assert_eq!(refill.required(), [snapshots[0].key()]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .kind(),
        world_state::ChunkUpdateKind::Full
    );
}

// 坏末页只终止本轮验证，不提前替换在线持有账，下一轮仍可与原账匹配。
#[test]
fn invalid_page_order_is_rejected_before_replacing_the_online_ledger() {
    let (mut residency, mut session, mut client, limits, manifest, snapshots) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    let original = session.holding_entries(manifest.id().subscription());
    let mut claims = snapshots
        .iter()
        .map(|snapshot| entry(snapshot, boundary.at()))
        .collect::<Vec<_>>();
    claims[0].revision = world_state::ChunkRevisionId::from_hash(blake3::hash(b"untrusted claim"));
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &claims),
            page_entries: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditRead { offset, credit, .. } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("拉页");
    };
    assert_eq!(offset, 0);
    assert_eq!(credit.get(), 2);
    claims.swap(0, 1);
    client
        .try_send(ClientControl::AuditPage {
            round,
            offset,
            entries: claims.into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    assert!(matches!(
        session.supply(&mut residency, limits, 8, now),
        Err(crate::DisconnectReason::InvalidRequest)
    ));
    assert_eq!(
        session.holding_entries(manifest.id().subscription()),
        original
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

// 两页齐备并通过摘要才原子换账，未知声明补 Full，原可信项继续免传且采用边界不变。
#[test]
fn complete_multipage_inventory_preserves_the_boundary_and_refills_only_unknown_claims() {
    let mut audit = multipage_audit();
    let MultipageAudit {
        residency,
        session,
        client,
        limits,
        original,
        claims,
        round,
        boundary,
        now,
    } = &mut audit;
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 0)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 0,
            entries: vec![claims[0]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(session.holding_entries(round.subscription()), *original);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 1)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 1,
            entries: vec![claims[1]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(session.holding_entries(round.subscription()), *claims);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round: *round,
            outcome: AuditOutcome::Reconciled,
        }
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    client
        .try_send(ClientControl::AuditEnded {
            round: *round,
            end: AuditEnd::Finished,
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditClosed {
            round: *round,
            outcome: AuditOutcome::Reconciled,
        }
    );
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("未知声明补齐");
    };
    assert_eq!(refill.id().subscription(), boundary.batch().subscription());
    assert_eq!(
        refill.id().serial().get(),
        boundary.batch().serial().get() + 1
    );
    assert!(
        matches!(refill.change(), net::BatchChange::Range { base, target }
        if base == boundary.at() && target == base)
    );
    assert!(refill.unmaintained().is_empty());
    assert_eq!(refill.required(), [claims[0].key]);
    let update = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(
        (update.key(), update.kind()),
        (claims[0].key, world_state::ChunkUpdateKind::Full)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 坏末页保持原账，失败候选交给断线后的有限预算退休，避免失败 tick 同步释放整账。
#[test]
fn a_validly_ordered_last_page_with_wrong_digest_keeps_the_entire_original_ledger() {
    let mut audit = multipage_audit();
    audit.limits.audit.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let MultipageAudit {
        residency,
        session,
        client,
        limits,
        original,
        claims,
        round,
        now,
        ..
    } = &mut audit;
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 0)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 0,
            entries: vec![claims[0]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    let mut next_read = None;
    for _ in 0..16 {
        session.supply(residency, *limits, 8, *now).unwrap();
        assert!(session.audit_work() <= 1);
        assert_eq!(session.holding_entries(round.subscription()), *original);
        if let Ok(control) = client.try_receive_control(RECEIVE_LIMITS) {
            next_read = Some(control);
            break;
        }
    }
    assert_eq!(next_read, Some(audit_read(*round, 1)));
    let mut last = claims[1];
    last.revision = world_state::ChunkRevisionId::from_hash(blake3::hash(b"wrong final digest"));
    assert_eq!(last.key, claims[1].key);
    assert!(claims[0].key.coords() < last.key.coords());
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 1,
            entries: vec![last].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(session.holding_entries(round.subscription()), *original);
    assert!(matches!(
        session.supply(residency, *limits, 8, *now),
        Err(crate::DisconnectReason::InvalidRequest)
    ));
    assert_eq!(session.holding_entries(round.subscription()), *original);
    assert!(session.replacement_retirement_pending());
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
    session.disconnect(crate::DisconnectReason::InvalidRequest, residency);
    assert!(session.replacement_retirement_pending());
    session.supply(residency, *limits, 0, *now).unwrap();
    assert!(session.replacement_retirement_pending());
    for _ in 0..32 {
        session.supply(residency, *limits, 0, *now).unwrap();
        if !session.has_audit() {
            break;
        }
    }
    assert!(!session.has_audit());
    assert!(!session.replacement_retirement_pending());
}

// Frozen 收到当场绑定前缀，后续同一接收批次的其他订阅事实不改变本轮冻结账。
#[test]
fn later_facts_from_another_subscription_do_not_move_the_audit_cut() {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture(1);
    limits.subscriptions_per_connection = NonZeroUsize::new(2).unwrap();
    limits.audit.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let now = Instant::now();
    let first = manifest.id().subscription();
    let second = net::SubscriptionId::new(first.session(), NonZeroU64::new(2).unwrap());
    let bounds = space::VoxelBox::new(
        snapshots[0].key().origin(),
        space::RegionId::from(snapshots[0].key()).max_inclusive(),
    )
    .unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: second,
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
        panic!("第二订阅兴趣结果");
    };
    assert_eq!(response.outcome(), net::InterestOutcome::Accepted);
    let ServerControl::Manifest(other) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("第二订阅快照");
    };
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: other.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.audit_due(first, now);
    session.audit_due(second, now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("首订阅审计");
    };
    assert_eq!(round.subscription(), first);
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: NonZeroU64::new(2),
            digest: digest(
                &snapshots[0],
                boundary,
                &[entry(&snapshots[0], boundary.at())],
            ),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    client
        .try_send(ClientControl::Discarded {
            fact: NonZeroU64::new(3).unwrap(),
            subscription: second,
            keys: vec![snapshots[0].key()].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let mut matched = false;
    let mut refilled = false;
    for _ in 0..12 {
        session.supply(&mut residency, limits, 8, now).unwrap();
        assert!(session.audit_work() <= 1);
        while let Ok(control) = client.try_receive_control(RECEIVE_LIMITS) {
            match control {
                ServerControl::AuditFinish {
                    outcome: AuditOutcome::Matched,
                    ..
                } => matched = true,
                ServerControl::Manifest(refill) => {
                    assert_eq!(refill.id().subscription(), second);
                    refilled = true;
                }
                _ => panic!("非预期控制"),
            }
        }
    }
    assert!(matched);
    assert!(refilled);
}

// 提前取消可先于 Frozen，Closed 后旧订阅仍保持退役门控直至 Cancel 到达。
#[test]
fn stopped_round_keeps_the_old_subscription_gated_until_cancel() {
    let (mut residency, mut session, mut client, limits, manifest, _) = acknowledged_fixture(1);
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, .. } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    client
        .try_send(ClientControl::AuditEnded {
            round,
            end: AuditEnd::Stopped(AuditStop::Cancelled),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Cancelled)
        }
    );
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    let original = manifest.approval();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: manifest.id().subscription(),
            request: net::InterestRequest::new(
                net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
                original.center(),
                0,
                0,
                0,
                0,
                original.capacity(),
            ),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::InterestResult(response) =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("退役订阅请求结果");
    };
    assert_eq!(
        response.outcome(),
        net::InterestOutcome::Rejected(net::InterestRejection::InvalidRequest)
    );
    assert_eq!(response.approved(), Some(original));
    client
        .try_send(ClientControl::Cancel(manifest.id().subscription()))
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    assert!(!session.wants(manifest.required()[0]));
}

// Begin 已进入控制队列时旧组仍可先取消，迟到开始按旧身份收尾且不要求活组存在。
#[test]
fn cancellation_crossing_a_queued_begin_closes_without_an_active_subscription() {
    let (mut residency, mut session, mut client, limits, manifest, _) = acknowledged_fixture(1);
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    client
        .try_send(ClientControl::Cancel(manifest.id().subscription()))
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let ServerControl::AuditBegin { round, .. } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("迟到开始");
    };
    client
        .try_send(ClientControl::AuditEnded {
            round,
            end: AuditEnd::Stopped(AuditStop::Cancelled),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Cancelled)
        }
    );
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(!session.wants(manifest.required()[0]));
}

// 正常期限到达时先兑现超时并拒绝迟到页推进，再发送有序 Finish。
#[test]
fn late_audit_page_is_ignored_before_any_inventory_work() {
    let mut fixture = multipage_audit();
    let MultipageAudit {
        residency,
        session,
        client,
        limits,
        claims,
        round,
        now,
        ..
    } = &mut fixture;
    let expired = *now + limits.audit.max_duration;
    assert!(matches!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditRead { round: actual, offset: 0, .. } if actual == *round
    ));
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 0,
            entries: vec![claims[0]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, expired)
        .unwrap();
    session.supply(residency, *limits, 8, expired).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round: *round,
            outcome: AuditOutcome::Aborted(AuditStop::TimedOut),
        }
    );
}

// Reconciled 安装后的迟到 Ended 终止连接，已提交持有账和边界保持不变。
#[test]
fn late_ended_after_reconciliation_preserves_the_committed_host_ledger() {
    let mut fixture = multipage_audit();
    let MultipageAudit {
        residency,
        session,
        client,
        limits,
        claims,
        round,
        boundary,
        now,
        ..
    } = &mut fixture;
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 0)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 0,
            entries: vec![claims[0]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 1)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 1,
            entries: vec![claims[1]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round: *round,
            outcome: AuditOutcome::Reconciled,
        }
    );
    assert_eq!(session.holding_entries(round.subscription()), *claims);
    let ended = ClientControl::AuditEnded {
        round: *round,
        end: AuditEnd::Finished,
    };
    client.try_send(ended).unwrap();
    let expired = *now + limits.audit.max_duration;
    assert!(matches!(
        session.requests(residency, &mut 1, *limits, 8, expired),
        Err(crate::DisconnectReason::TimedOut)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(session.has_audit());
    assert_eq!(session.holding_entries(round.subscription()), *claims);
    assert_eq!(
        session.holding_boundary(round.subscription()),
        Some(*boundary)
    );
}

// 控制队列满时真实阻塞 AuditClosed；到原期限超时后，清空队列也不会迟发 Close。
#[test]
fn full_control_queue_keeps_reconciled_close_pending_until_the_original_deadline() {
    let mut fixture = multipage_audit_with_control_capacity(1);
    fixture.limits.audit.entries_per_tick_per_connection = NonZeroUsize::new(100).unwrap();
    let MultipageAudit {
        residency,
        session,
        client,
        limits,
        claims,
        round,
        boundary,
        now,
        ..
    } = &mut fixture;
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 0)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 0,
            entries: vec![claims[0]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        audit_read(*round, 1)
    );
    client
        .try_send(ClientControl::AuditPage {
            round: *round,
            offset: 1,
            entries: vec![claims[1]].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    session.supply(residency, *limits, 8, *now).unwrap();
    assert_eq!(session.holding_entries(round.subscription()), *claims);

    // 保留 Finish 占据容量为一的服务端控制队列。
    client
        .try_send(ClientControl::AuditEnded {
            round: *round,
            end: AuditEnd::Finished,
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, *now)
        .unwrap();
    for second in 1..=4 {
        let retry_at = *now + Duration::from_secs(second);
        session.supply(residency, *limits, 8, retry_at).unwrap();
        assert!(session.has_audit());
        assert_eq!(session.holding_entries(round.subscription()), *claims);
        assert_eq!(
            session.holding_boundary(round.subscription()),
            Some(*boundary)
        );
    }

    let expired = *now + limits.audit.max_duration;
    assert!(matches!(
        session.supply(residency, *limits, 8, expired),
        Err(crate::DisconnectReason::TimedOut)
    ));
    assert!(session.has_audit());
    assert_eq!(session.holding_entries(round.subscription()), *claims);
    assert_eq!(
        session.holding_boundary(round.subscription()),
        Some(*boundary)
    );
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round: *round,
            outcome: AuditOutcome::Reconciled,
        }
    );
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        session.supply(residency, *limits, 8, expired),
        Err(crate::DisconnectReason::TimedOut)
    ));
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// Closing 中重复 Stopped 不重置结束期限，恰到原期限时 owner 仍向宿主报告 TimedOut。
#[test]
fn repeated_stopped_ended_does_not_restart_the_closing_deadline() {
    let mut fixture = multipage_audit();
    let MultipageAudit {
        residency,
        session,
        client,
        limits,
        round,
        now,
        ..
    } = &mut fixture;
    let first_stop = *now + Duration::from_secs(1);
    client
        .try_send(ClientControl::AuditEnded {
            round: *round,
            end: AuditEnd::Stopped(AuditStop::Cancelled),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, first_stop)
        .unwrap();
    let repeated_stop = (first_stop + limits.audit.max_duration)
        .checked_sub(Duration::from_nanos(1))
        .unwrap();
    client
        .try_send(ClientControl::AuditEnded {
            round: *round,
            end: AuditEnd::Stopped(AuditStop::Recovering),
        })
        .unwrap();
    session
        .requests(residency, &mut 1, *limits, 8, repeated_stop)
        .unwrap();
    let expired = first_stop + limits.audit.max_duration;
    client
        .try_send(ClientControl::AuditEnded {
            round: *round,
            end: AuditEnd::Stopped(AuditStop::Recovering),
        })
        .unwrap();
    assert!(matches!(
        session.requests(residency, &mut 1, *limits, 8, expired),
        Err(crate::DisconnectReason::TimedOut)
    ));
    assert!(session.has_audit());
}

// Cancel 与 Resync 恰在正常期限到达时先兑现 TimedOut，再按同一轮 Finish 有序结束。
#[test]
fn cancel_and_resync_at_the_round_deadline_preserve_the_timeout_outcome() {
    for resync in [false, true] {
        let (mut residency, mut session, mut client, limits, manifest, _) = acknowledged_fixture(1);
        let now = Instant::now();
        let subscription = manifest.id().subscription();
        session.audit_due(subscription, now);
        session.supply(&mut residency, limits, 8, now).unwrap();
        let ServerControl::AuditBegin { round, .. } =
            client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("审计开始");
        };
        let expired = now + limits.audit.max_duration;
        client
            .try_send(if resync {
                ClientControl::Resync(subscription)
            } else {
                ClientControl::Cancel(subscription)
            })
            .unwrap();
        session
            .requests(&mut residency, &mut 1, limits, 8, expired)
            .unwrap();
        session.supply(&mut residency, limits, 8, expired).unwrap();
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::AuditFinish {
                round,
                outcome: AuditOutcome::Aborted(AuditStop::TimedOut),
            }
        );
    }
}

// 正常期限和结束期限各自固定，重复或迟到控制不会续期。
#[test]
fn audit_timeout_enters_ordered_finish_then_disconnects_an_unresponsive_peer() {
    let (mut residency, mut session, mut client, limits, manifest, _) = acknowledged_fixture(1);
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, .. } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    let expired = now + limits.audit.max_duration;
    session.supply(&mut residency, limits, 8, expired).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::TimedOut)
        }
    );
    client
        .try_send(ClientControl::AuditEnded {
            round,
            end: AuditEnd::Stopped(AuditStop::TimedOut),
        })
        .unwrap();
    assert!(matches!(
        session.requests(
            &mut residency,
            &mut 1,
            limits,
            8,
            expired + limits.audit.max_duration
        ),
        Err(crate::DisconnectReason::TimedOut)
    ));
    assert!(session.has_audit());
}

// 首次确认后的周期期限由宿主实际触发，无关稳定 tick 不为期限续期。
#[test]
fn periodic_audit_begins_at_the_configured_interval() {
    let (mut residency, mut session, mut client, mut limits, manifest, _) = acknowledged_fixture(1);
    limits.audit.interval = Duration::from_millis(10);
    let now = Instant::now();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    session
        .supply(&mut residency, limits, 8, now + Duration::from_millis(9))
        .unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    session
        .supply(&mut residency, limits, 8, now + limits.audit.interval)
        .unwrap();
    assert!(
        matches!(client.try_receive_control(RECEIVE_LIMITS).unwrap(), ServerControl::AuditBegin { round, boundary } if round.subscription() == manifest.id().subscription() && boundary.batch() == manifest.id())
    );
}

// 目标持有账的导出根按预算退休，Closed 在清理完成后发出且不超过每帧步数。
#[test]
fn completed_audit_retires_snapshot_roots_before_releasing_the_round() {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture(2);
    limits.audit.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    let entries: Vec<_> = snapshots
        .iter()
        .map(|snapshot| entry(snapshot, boundary.at()))
        .collect();
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &entries),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let mut finished = false;
    for _ in 0..32 {
        session.supply(&mut residency, limits, 8, now).unwrap();
        assert!(session.audit_work() <= 1);
        if let Ok(ServerControl::AuditFinish { outcome, .. }) =
            client.try_receive_control(RECEIVE_LIMITS)
        {
            assert_eq!(outcome, AuditOutcome::Matched);
            finished = true;
            break;
        }
    }
    assert!(finished);
    client
        .try_send(ClientControl::AuditEnded {
            round,
            end: AuditEnd::Finished,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let mut closed = false;
    for _ in 0..32 {
        session.supply(&mut residency, limits, 8, now).unwrap();
        assert!(session.audit_work() <= 1);
        if let Ok(ServerControl::AuditClosed { outcome, .. }) =
            client.try_receive_control(RECEIVE_LIMITS)
        {
            assert_eq!(outcome, AuditOutcome::Matched);
            closed = true;
            break;
        }
    }
    assert!(closed);
    assert_eq!(
        session.holding_entries(manifest.id().subscription()),
        entries
    );
}

// 未发送的 Begin 没有对端冻结责任，取消后静默撤销整轮且不泄漏无来源 Finish。
#[test]
fn cancelling_before_begin_is_sent_silently_retires_the_unannounced_round() {
    let (mut residency, mut session, mut client, limits, manifest, _) = acknowledged_fixture(1);
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert!(session.has_audit());
    client
        .try_send(ClientControl::Cancel(manifest.id().subscription()))
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    assert!(!session.has_audit());
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 容量拒绝固定最终结果，原开轮期限到达后不改写为另一项终止结果。
#[test]
fn capacity_abort_keeps_its_outcome_until_the_ending_deadline() {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture(2);
    limits.held_chunks_per_subscription = NonZeroUsize::MIN;
    limits.audit =
        crate::HostAuditLimits::for_capacity(NonZeroUsize::MIN, limits.batch_max_age).unwrap();
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    let frozen_at = now + Duration::from_secs(1);
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &[]),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, frozen_at)
        .unwrap();
    session
        .supply(&mut residency, limits, 8, frozen_at)
        .unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::AuditFinish {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Capacity)
        }
    );
    session
        .supply(&mut residency, limits, 8, now + limits.audit.max_duration)
        .unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        session.supply(
            &mut residency,
            limits,
            8,
            frozen_at + limits.audit.max_duration
        ),
        Err(crate::DisconnectReason::TimedOut)
    ));
}

// 断开连接后审计对象继续按有限预算退休，不随结束报告保留到宿主停止。
#[test]
fn disconnected_sessions_release_frozen_audit_roots_across_bounded_cleanup_ticks() {
    let (mut residency, mut session, mut client, mut limits, manifest, snapshots) =
        acknowledged_fixture(2);
    limits.audit.entries_per_tick_per_connection = NonZeroUsize::MIN;
    let now = Instant::now();
    session.audit_due(manifest.id().subscription(), now);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计开始");
    };
    let entries: Vec<_> = snapshots
        .iter()
        .map(|snapshot| entry(snapshot, boundary.at()))
        .collect();
    client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: digest(&snapshots[0], boundary, &entries),
            page_entries: NonZeroU32::MIN,
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    session.disconnect(crate::DisconnectReason::PeerClosed, &mut residency);
    assert!(session.has_audit());
    session.supply(&mut residency, limits, 0, now).unwrap();
    assert!(session.has_audit());
    for _ in 0..32 {
        session.supply(&mut residency, limits, 0, now).unwrap();
        if !session.has_audit() {
            break;
        }
    }
    assert!(!session.has_audit());
    let receipt = session.receipt();
    session.finish(&mut residency);
    assert!(matches!(
        receipt.end(),
        Some(crate::ConnectionEnd::Disconnected(
            crate::DisconnectReason::PeerClosed
        ))
    ));
}

// 配置预算由持有容量推导，聚合溢出和不足一个字节均被拒绝。
#[test]
fn audit_budget_checks_exact_capacity_and_aggregate_overflow() {
    let mut limits =
        crate::HostAuditLimits::for_capacity(NonZeroUsize::new(4).unwrap(), Duration::from_secs(5))
            .unwrap();
    assert!(limits.valid(4, 1));
    limits.metadata_bytes_per_connection =
        NonZeroUsize::new(limits.metadata_bytes_per_connection.get() - 1).unwrap();
    assert!(!limits.valid(4, 1));
    assert!(!limits.valid(4, usize::MAX));
    assert!(crate::HostAuditLimits::for_capacity(NonZeroUsize::MIN, Duration::ZERO).is_err());
}
