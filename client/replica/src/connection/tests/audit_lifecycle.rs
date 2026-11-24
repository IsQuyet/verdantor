use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Instant,
};

use net::{AuditId, AuditOutcome, AuditStop, ClientControl, ServerControl, ServerTransport};

use super::super::session::ConnectionStatus;
use super::fixtures::{established_client, receive_limits};
use crate::{ClientError, ClientFault, GroupId};

// 审计取消的重请求不预分配身份，结束屏障与旧Cancel完成后才接受新生命周期。
#[test]
fn cancelled_audit_retires_before_accepting_a_new_subscription() {
    let (mut client, mut server, subscription, key) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    assert!(client.cancel(GroupId(0)));
    let next = client.next_serial;
    assert_eq!(
        client.request(GroupId(0), key, 0, 0, 0, 0),
        Err(ClientError::AuditRetiring)
    );
    assert_eq!(client.next_serial, next);
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditEnded {
            round,
            end: net::AuditEnd::Stopped(AuditStop::Cancelled)
        }
    );
    server
        .try_send_control(ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Cancelled),
        })
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.request(GroupId(0), key, 0, 0, 0, 0),
        Err(ClientError::AuditRetiring)
    );
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(subscription)
    );
    let new = client.request(GroupId(0), key, 0, 0, 0, 0).unwrap();
    assert_ne!(new, subscription);
    client.send();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == new)
    );
}

// 已预分配的新订阅遇到旧Begin后放弃旧号，其他组可先发更高号，退役后重分配更高身份。
#[test]
fn late_old_audit_rebinds_a_preallocated_subscription_after_other_groups() {
    let (mut client, mut server, old, key) = established_client();
    client.limits.groups = NonZeroUsize::new(2).unwrap();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    client.cancel(GroupId(0));
    let abandoned = client.request(GroupId(0), key, 0, 0, 0, 0).unwrap();
    let other = client.request(GroupId(1), key, 0, 0, 0, 0).unwrap();
    assert!(abandoned.serial() < other.serial());
    let round = AuditId::new(old, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    let controls: Vec<_> =
        std::iter::from_fn(|| server.try_receive(receive_limits()).ok()).collect();
    assert!(controls.contains(&ClientControl::AuditEnded {
        round,
        end: net::AuditEnd::Stopped(AuditStop::Cancelled)
    }));
    assert!(controls.iter().any(|control| matches!(control, ClientControl::Subscribe { subscription, .. } if *subscription == other)));
    assert!(!controls.iter().any(|control| matches!(control, ClientControl::Subscribe { subscription, .. } if *subscription == abandoned)));
    server
        .try_send_control(ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Cancelled),
        })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(old)
    );
    let ClientControl::Subscribe {
        subscription: rebound,
        ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("退役后的新订阅");
    };
    assert!(rebound.serial() > other.serial());
    assert_eq!(client.replica(GroupId(0)).unwrap().subscription(), rebound);
    assert_eq!(client.groups[&GroupId(0)].attempts, 0);
}

// 旧Cancel已经发出且组已移除后，迟到Begin仍按旧身份完成有界结束握手。
#[test]
fn late_audit_begin_after_cancel_uses_an_orphan_round() {
    let (mut client, mut server, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    client.cancel(GroupId(0));
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(subscription)
    );
    assert_eq!(client.group_count(), 0);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditEnded {
            round,
            end: net::AuditEnd::Stopped(AuditStop::Cancelled)
        }
    );
    server
        .try_send_control(ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Cancelled),
        })
        .unwrap();
    client.receive(Instant::now());
    assert!(client.audit.is_none());
    assert_eq!(client.status(), ConnectionStatus::Online);
}

// 审计实际布局峰值恰好足够时可冻结，少一字节只结束本轮且保留确认状态。
#[test]
fn audit_metadata_budget_accepts_exact_charge_and_rejects_one_byte_less() {
    for short in [false, true] {
        let (mut client, mut server, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let required = crate::ClientAuditLimits::required_bytes(
            client.limits.replica,
            1,
            client.limits.audit.page_entries.get() as usize,
        )
        .unwrap();
        client.limits.audit.metadata_bytes =
            NonZeroUsize::new(required - usize::from(short)).unwrap();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        client.begin_audit(round, boundary, Instant::now()).unwrap();
        client.send();
        let control = server.try_receive(receive_limits()).unwrap();
        if short {
            assert_eq!(
                control,
                ClientControl::AuditEnded {
                    round,
                    end: net::AuditEnd::Stopped(AuditStop::Capacity)
                }
            );
        } else {
            assert!(
                matches!(control, ClientControl::AuditFrozen { round: actual, .. } if actual == round)
            );
        }
        assert_eq!(
            client
                .replica(GroupId(0))
                .unwrap()
                .confirmed()
                .holding_boundary(),
            Some(boundary)
        );
        assert_eq!(client.fact_prefix(), Some(NonZeroU64::MIN));
    }
}

// 精确预算以下只停止审计，目标确认与其他生命周期保留，结束握手无法推进则有固定超时。
#[test]
fn audit_capacity_and_absolute_timeout_end_without_producing_facts() {
    let (mut client, mut server, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    client.limits.audit.metadata_bytes = NonZeroUsize::MIN;
    let before = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
    let now = Instant::now();
    client.begin_audit(round, boundary, now).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditEnded {
            round,
            end: net::AuditEnd::Stopped(AuditStop::Capacity)
        }
    );
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &before
    ));
    assert_eq!(client.next_fact.map(NonZeroU64::get), Some(2));
    let mut audit = client.audit.take().unwrap();
    assert_eq!(
        audit.advance(
            now + client.limits.audit.max_duration * 2,
            client.limits.audit,
            client.fact_prefix(),
            &mut client.facts
        ),
        Err(ClientFault::AuditTimedOut)
    );
}

// 断连后仍按原发送更新预算清理审计输入和树，失败状态与最后确认视图保持不变。
#[test]
fn disconnected_audit_retires_without_reactivating_the_connection() {
    let (mut client, _server, subscription, _) = established_client();
    client.limits.audit.entries_per_tick = NonZeroUsize::MIN;
    let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    client
        .begin_audit(round, old.holding_boundary().unwrap(), Instant::now())
        .unwrap();
    client.send();
    assert!(client.audit.is_some());
    client.disconnect();
    for _ in 0..8 {
        client.send();
    }
    assert!(client.audit.is_none());
    assert_eq!(client.status(), ConnectionStatus::Disconnected);
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
}

// 不匹配的credit和offset不进入复制状态，正式连接在协议错误时结束。
#[test]
fn audit_rejects_out_of_order_page_credit() {
    let (mut client, mut server, subscription, _) = established_client();
    let boundary = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .holding_boundary()
        .unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    client.receive(Instant::now());
    client.send();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditFrozen { .. }
    ));
    server
        .try_send_control(ServerControl::AuditRead {
            round,
            offset: 1,
            credit: std::num::NonZeroU32::MIN,
        })
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.status(),
        ConnectionStatus::Failed(ClientFault::AuditProtocol)
    );
}
