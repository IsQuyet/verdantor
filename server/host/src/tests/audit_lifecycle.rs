use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    time::{Duration, Instant},
};

use net::{
    AuditEnd, AuditOutcome, AuditStop, ClientControl, ClientTransport, ReceiveError, ServerControl,
};

use super::{
    audit_support::{
        MultipageAudit, audit_read, digest, entry, multipage_audit,
        multipage_audit_with_control_capacity,
    },
    publication::acknowledged_fixture,
};
use crate::tests::support::RECEIVE_LIMITS;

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
