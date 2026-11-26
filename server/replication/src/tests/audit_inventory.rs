use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    time::Instant,
};

use net::{AuditEnd, AuditOutcome, ClientControl, ClientTransport, ReceiveError, ServerControl};

use super::{
    audit_support::{MultipageAudit, audit_read, digest, entry, multipage_audit},
    publication::{acknowledged_fixture, publication_fixture},
};
use crate::tests::support::RECEIVE_LIMITS;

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
