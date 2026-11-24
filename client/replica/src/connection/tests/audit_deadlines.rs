use std::{num::NonZeroU64, time::Instant};

use net::{
    AuditId, AuditOutcome, AuditStop, ClientControl, ReceiveError, ServerControl, ServerTransport,
};
use space::{ChunkKey, SpaceId};

use super::super::outbound::SendProgress;
use super::fixtures::{established_client, receive_limits};
use crate::{
    ClientFault, GroupId,
    audit::ClientAudit,
    facts::{AuditBarrier, Fact, Facts},
};

// 恰到正常期限的 Read 不分配新页，迟到 Finish 保留 TimedOut stop 并按结束屏障收尾。
#[test]
fn late_audit_read_and_finish_preserve_the_timed_out_stop() {
    let (mut client, _, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    let now = Instant::now();
    client.begin_audit(round, boundary, now).unwrap();
    client.audit.as_mut().unwrap().force_frozen_for_test();
    let expired = now + client.limits.audit.max_duration;
    client
        .receive_control(
            ServerControl::AuditRead {
                round,
                offset: 0,
                credit: std::num::NonZeroU32::MIN,
            },
            expired,
        )
        .unwrap();
    client
        .receive_control(
            ServerControl::AuditFinish {
                round,
                outcome: AuditOutcome::Reconciled,
            },
            expired,
        )
        .unwrap();
    let through = client.fact_prefix();
    client
        .audit
        .as_mut()
        .unwrap()
        .advance(expired, client.limits.audit, through, &mut client.facts)
        .unwrap();
    assert!(matches!(
        client.facts.front().unwrap().control(),
        net::ClientControl::AuditEnded {
            round: actual,
            end: net::AuditEnd::Stopped(AuditStop::TimedOut)
        } if actual == round
    ));
}

// send_page 的独立期限检查阻止已构造页面进入传输，并以原页状态启动正常超时收尾。
#[test]
fn page_send_checks_the_deadline_before_transport_acceptance() {
    let (mut client, mut server, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let now = Instant::now();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    client.audit = Some(ClientAudit::new(round, Some(GroupId(0)), boundary, now));
    let page = ClientControl::AuditPage {
        round,
        offset: 0,
        entries: vec![net::HoldingEntry {
            key: ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap(),
            revision: world_state::ChunkRevisionId::from_hash(blake3::hash(b"outgoing-page")),
            observed: boundary.at(),
        }]
        .into_boxed_slice(),
    };
    client.audit.as_mut().unwrap().queue_page_for_test(page);
    assert!(matches!(
        client.send_page(now + client.limits.audit.max_duration),
        Ok(SendProgress::Idle)
    ));
    assert!(client.audit.as_mut().unwrap().take_page().is_none());
    assert!(matches!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    ));
    let mut facts = Facts::default();
    let through = client.fact_prefix();
    client
        .audit
        .as_mut()
        .unwrap()
        .advance(
            now + client.limits.audit.max_duration,
            client.limits.audit,
            through,
            &mut facts,
        )
        .unwrap();
    assert!(matches!(
        facts.front().unwrap().control(),
        ClientControl::AuditEnded {
            round: actual,
            end: net::AuditEnd::Stopped(AuditStop::TimedOut)
        } if actual == round
    ));
}

// Frozen 超过正常期限时仅跳过该屏障，Numbered 事实保持原 FIFO、序号与发送义务。
#[test]
fn expired_frozen_barrier_is_skipped_without_losing_numbered_facts() {
    let (mut client, mut server, subscription, key) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let now = Instant::now();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    let mut audit = ClientAudit::new(round, Some(GroupId(0)), boundary, now);
    audit.queue_frozen_for_test();
    client.audit = Some(audit);
    let first = NonZeroU64::MIN;
    let second = NonZeroU64::new(2).unwrap();
    client.facts.push(
        first,
        Fact::Discarded {
            subscription,
            keys: vec![key].into_boxed_slice(),
        },
    );
    client
        .facts
        .push_barrier(AuditBarrier::Frozen {
            round,
            boundary,
            through: Some(first),
            digest: net::HoldingDigestBuilder::new(client.content.id(), boundary).finish(),
            page_entries: std::num::NonZeroU32::MIN,
        })
        .unwrap();
    client.facts.push(
        second,
        Fact::Discarded {
            subscription,
            keys: Box::new([]),
        },
    );
    let expired = now + client.limits.audit.max_duration;
    assert!(matches!(client.send_fact(expired), Ok(SendProgress::Sent)));
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::AuditFrozen { .. }
    ));
    assert!(matches!(client.send_fact(expired), Ok(SendProgress::Sent)));
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::Discarded { fact, .. } if fact == second
    ));
    assert!(matches!(client.send_fact(expired), Ok(SendProgress::Sent)));
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: first,
            subscription,
            keys: vec![key].into_boxed_slice(),
        }
    );
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: second,
            subscription,
            keys: Box::new([]),
        }
    );
    let mut barriers = Facts::default();
    let through = client.fact_prefix();
    client
        .audit
        .as_mut()
        .unwrap()
        .advance(expired, client.limits.audit, through, &mut barriers)
        .unwrap();
    assert!(matches!(
        barriers.front().unwrap().control(),
        ClientControl::AuditEnded {
            round: actual,
            end: net::AuditEnd::Stopped(AuditStop::TimedOut)
        } if actual == round
    ));
}

// 多次用户停止保留第一次结束握手起点，不会因更新 stop 原因延长期限。
#[test]
fn repeated_stop_reasons_do_not_restart_the_ending_deadline() {
    let (mut client, _, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let started = Instant::now();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    client.begin_audit(round, boundary, started).unwrap();
    let first_stop = started + std::time::Duration::from_secs(1);
    let repeated_stop = first_stop + std::time::Duration::from_secs(2);
    let audit = client.audit.as_mut().unwrap();
    audit.stop(AuditStop::Cancelled, first_stop);
    audit.stop(AuditStop::Recovering, repeated_stop);
    assert_eq!(
        audit.check_deadline(
            (first_stop + client.limits.audit.max_duration)
                .checked_sub(std::time::Duration::from_nanos(1))
                .unwrap(),
            client.limits.audit,
        ),
        Ok(())
    );
    assert_eq!(
        audit.check_deadline(
            first_stop + client.limits.audit.max_duration,
            client.limits.audit
        ),
        Err(ClientFault::AuditTimedOut)
    );
}

// ending deadline 在发送端兑现；Ended 不会被 pop，后续 Numbered 队列和期限起点保持原样。
#[test]
fn expired_ended_barrier_fails_before_popping_any_fact() {
    let (mut client, mut server, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let started = Instant::now();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    let mut audit = ClientAudit::new(round, Some(GroupId(0)), boundary, started);
    let ending_at = started + std::time::Duration::from_secs(1);
    audit.force_ended_for_test(AuditOutcome::Reconciled, ending_at);
    audit.queue_ended_for_test();
    client.audit = Some(audit);
    client
        .facts
        .push_barrier(AuditBarrier::Ended {
            round,
            end: net::AuditEnd::Finished,
        })
        .unwrap();
    client.facts.push(
        NonZeroU64::MIN,
        Fact::Discarded {
            subscription,
            keys: Box::new([]),
        },
    );
    let expired = ending_at + client.limits.audit.max_duration;
    assert!(matches!(
        client.send_fact(expired),
        Err(ClientFault::AuditTimedOut)
    ));
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::AuditEnded { round: actual, .. } if actual == round
    ));
    client.facts.pop();
    assert!(matches!(
        client.facts.front().unwrap().control(),
        ClientControl::Discarded {
            fact: NonZeroU64::MIN,
            ..
        }
    ));
    assert_eq!(
        client
            .audit
            .as_mut()
            .unwrap()
            .check_deadline(expired, client.limits.audit),
        Err(ClientFault::AuditTimedOut)
    );
    assert!(matches!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    ));
}

// 迟到 Closed 在删除唯一轮次 owner 前兑现结束期限，仍保留可诊断的审计超时状态。
#[test]
fn late_audit_closed_does_not_retire_the_round_owner() {
    let (mut client, _, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    let now = Instant::now();
    client.begin_audit(round, boundary, now).unwrap();
    client
        .audit
        .as_mut()
        .unwrap()
        .force_ended_for_test(AuditOutcome::Reconciled, now);
    let expired = now + client.limits.audit.max_duration;
    assert_eq!(
        client.receive_control(
            ServerControl::AuditClosed {
                round,
                outcome: AuditOutcome::Reconciled,
            },
            expired,
        ),
        Err(ClientFault::AuditTimedOut)
    );
    assert!(client.audit.is_some());

    let (mut client, _, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    let now = Instant::now();
    client.begin_audit(round, boundary, now).unwrap();
    client
        .audit
        .as_mut()
        .unwrap()
        .force_ended_for_test(AuditOutcome::Reconciled, now);
    client
        .receive_control(
            ServerControl::AuditClosed {
                round,
                outcome: AuditOutcome::Reconciled,
            },
            (now + client.limits.audit.max_duration)
                .checked_sub(std::time::Duration::from_nanos(1))
                .unwrap(),
        )
        .unwrap();
    assert!(client.audit.is_none());
}
