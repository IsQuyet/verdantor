use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    time::{Duration, Instant},
};

use net::{
    AuditEnd, AuditOutcome, AuditStop, ClientControl, ClientTransport, ReceiveError, ServerControl,
};

use super::{
    audit_support::{MultipageAudit, digest, entry, multipage_audit},
    publication::acknowledged_fixture,
};
use crate::tests::support::RECEIVE_LIMITS;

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
