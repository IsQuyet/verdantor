use std::{num::NonZeroU64, sync::Arc};

use net::{
    BatchId, ClientControl, ClientTransport, InterestCapacity, InterestOutcome, InterestRejection,
    ReceiveError, ServerControl, SubscriptionId,
};
use space::ChunkRange;
use voxel::Lookup;

use super::interest_fixtures::{Fixture, capacity, cube_client, key, request, version};
use crate::tests::support::RECEIVE_LIMITS;

// 控制满时原 Box 原位重试，持续新尝试只占一个槽，并完整报告最高进度及当前成功批准。
#[test]
fn backpressure_and_merging_keep_one_reliable_latest_result_slot() {
    let mut f = Fixture::new(128, 128, 1);
    let filler = ServerControl::Cancelled(BatchId::new(f.id(1), NonZeroU64::MIN));
    f.session
        .connection
        .as_mut()
        .unwrap()
        .try_send_control(filler.clone())
        .unwrap();
    for v in 1..=100 {
        f.client
            .try_send(if v == 1 {
                ClientControl::Subscribe {
                    subscription: f.id(1),
                    request: request(v, key(0), 0, 0, 0, capacity(1)),
                }
            } else {
                ClientControl::UpdateInterest {
                    subscription: f.id(1),
                    request: request(v, key(10), 0, 0, 0, capacity(0)),
                }
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        assert_eq!(f.session.interests.len(), 1);
        assert_eq!(
            f.session.interests[&1]
                .pending
                .as_ref()
                .unwrap()
                .processed_version(),
            version(v)
        );
    }
    let object = std::ptr::from_ref(f.session.interests[&1].pending.as_deref().unwrap());
    for _ in 0..3 {
        f.supply(1).unwrap();
        assert!(std::ptr::eq(
            f.session.interests[&1].pending.as_deref().unwrap(),
            object
        ));
    }
    assert_eq!(
        f.client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        filler
    );
    f.supply(1).unwrap();
    let response = f.response();
    assert_eq!(response.processed_version(), version(100));
    assert_eq!(response.approved().unwrap().request_version(), version(1));
    assert_eq!(
        response.outcome(),
        InterestOutcome::Rejected(InterestRejection::Capacity)
    );
    assert!(f.session.interests[&1].pending.is_none());
    assert_eq!(
        f.client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 每个组的 M/required/staged 独立计数；持续活跃的两个可靠结果 owner 在单消息预算下轮转。
#[test]
fn per_subscription_counts_and_one_message_result_fairness_are_independent() {
    let mut f = Fixture::new(2, 2, 256);
    for serial in 1..=2 {
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(serial),
                request: request(1, key(i64::try_from(serial).unwrap()), 0, 0, 0, capacity(1)),
            })
            .unwrap();
    }
    f.requests().unwrap();
    assert_eq!(f.world.desired_len(), 2);
    for v in 2..=8 {
        f.supply(1).unwrap();
        let first = f.response();
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: first.subscription(),
                request: request(v, first.approved().unwrap().center(), 0, 0, 0, capacity(1)),
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        let second = f.response();
        assert_ne!(first.subscription(), second.subscription());
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: second.subscription(),
                request: request(v, second.approved().unwrap().center(), 0, 0, 0, capacity(1)),
            })
            .unwrap();
        f.requests().unwrap();
    }
}

// 旧 manifest/载荷在新版批准后仍按自己的批准完成 Installed，下一批才绑定新中心与范围。
#[test]
fn a_new_approval_does_not_rewrite_the_frozen_batch_or_its_installation() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(0).unwrap();
    let old = f.session.interests[&1].result.approved().unwrap();
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(2, key(10), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(8).unwrap();
    let current = f.response().approved().unwrap();
    assert_eq!(current.request_version(), version(2));
    let ServerControl::Manifest(manifest) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("旧冻结批");
    };
    assert_eq!(manifest.approval(), old);
    assert_eq!(manifest.required(), [key(0)]);
    assert_eq!(
        f.client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(0)
    );
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: manifest.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&1].result.approved(), Some(current));
    assert_eq!(
        f.session.holding_boundary(f.id(1)).unwrap().batch(),
        manifest.id()
    );
    f.generate();
    f.supply(8).unwrap();
    let ServerControl::Manifest(next) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("新批准批");
    };
    assert_eq!(next.approval(), current);
    assert_eq!(next.unmaintained(), [key(0)]);
    assert_eq!(next.required(), [key(10)]);
}

// 显示和 retention 改变而 L 相同，只发送新批准；旧 M 保持有效且无需伪造数据批次。
#[test]
fn changed_display_and_retention_with_the_same_load_need_only_an_interest_result() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 1, 0, 0, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(64).unwrap();
    f.response();
    let ServerControl::Manifest(initial) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始批");
    };
    for _ in 0..27 {
        f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(2, key(0), 0, 1, 3, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(64).unwrap();
    let approved = f.response().approved().unwrap();
    assert_eq!(approved.display_radius(), 0);
    assert_eq!(approved.required_input_halo(), 1);
    assert_eq!(approved.retention_extra(), 3);
    assert_eq!(f.world.desired_len(), 27);
    assert_eq!(
        f.session.holding_boundary(f.id(1)).unwrap().batch(),
        initial.id()
    );
    assert_eq!(
        f.client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        f.client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

// 新协议的真实客户端经过批准、完整批采用及 Installed 移动，部分近处结果保持旧完整视图。
#[test]
fn actual_client_uses_approved_cubes_and_atomically_installs_the_complete_movement_batch() {
    use replica::{ClientSession, GroupId};

    let Fixture {
        mut world,
        mut session,
        client: transport,
        limits,
        mut next_interest,
        now,
    } = Fixture::new(256, 256, 256);
    let id = SubscriptionId::new(session.id, NonZeroU64::MIN);
    let mut app = cube_client(world.run_id(), session.id, transport);
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    let jobs = world.load_requests(256).unwrap();
    assert_eq!(jobs.len(), 27);
    for job in jobs {
        world.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut world, limits, 64, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.approval().center(), key(0));
        assert_eq!(candidate.view().chunks().count(), 27);
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.request(GroupId(0), key(1), 1, 0, 0, 0).unwrap(), id);
    }
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    let jobs = world.load_requests(256).unwrap();
    assert_eq!(jobs.len(), 9);
    for job in jobs {
        world.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut world, limits, 3, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert!(client.prepare(GroupId(0), now).unwrap().is_none());
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
    }
    session.supply(&mut world, limits, 64, now).unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.approval().center(), key(1));
        assert_eq!(candidate.approval().request_version(), version(2));
        let range = ChunkRange::around(key(1), 1);
        assert_eq!(candidate.view().chunks().count(), 27);
        assert!(
            candidate
                .view()
                .chunks()
                .all(|snapshot| range.contains(snapshot.key()))
        );
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    session
        .requests(&mut world, &mut next_interest, limits, 64, now)
        .unwrap();
    assert_eq!(session.held_len(id), 27);
    assert_eq!(
        session.interests[&1].result.approved().unwrap().center(),
        key(1)
    );
}

// 审计 Frozen 后的新需求按版本拒绝，审计边界和旧批准仍完整保留；停止后仍需先取消生命周期。
#[test]
fn interest_requests_during_a_frozen_audit_keep_the_old_approval_and_boundary() {
    use net::HoldingDigestBuilder;

    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(8).unwrap();
    let approved = f.response().approved();
    let ServerControl::Manifest(initial) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始批");
    };
    f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    f.session.audit_due(f.id(1), f.now);
    f.supply(8).unwrap();
    let ServerControl::AuditBegin { round, boundary } =
        f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("审计 Begin");
    };
    let mut builder = HoldingDigestBuilder::new(f.world.content_id(), boundary);
    for entry in f.session.holding_entries(f.id(1)) {
        builder.push(entry).unwrap();
    }
    f.client
        .try_send(ClientControl::AuditFrozen {
            round,
            boundary,
            through: Some(NonZeroU64::MIN),
            digest: builder.finish(),
            page_entries: std::num::NonZeroU32::MIN,
        })
        .unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(2, key(10), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(
        f.session.interests[&1].result.outcome(),
        InterestOutcome::Rejected(InterestRejection::InvalidRequest)
    );
    assert_eq!(f.session.interests[&1].result.approved(), approved);
    assert_eq!(f.session.holding_boundary(f.id(1)), Some(boundary));
    assert_eq!(f.world.desired_len(), 1);
    assert_eq!(
        f.session.subscriptions[&1].range,
        ChunkRange::around(key(0), 0)
    );
}

// 新范围缩小也先保护完整旧 M 和非空 H；拒绝后连同当前补丁冻结与确认边界一起保留。
#[test]
fn smaller_candidate_limits_cannot_erase_existing_maintenance_holdings_or_pending_work() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 1, 0, 0, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(64).unwrap();
    let approved = f.response().approved();
    let ServerControl::Manifest(initial) = f.client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始批");
    };
    for _ in 0..27 {
        f.client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    f.client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    f.requests().unwrap();
    let holdings = f.session.holding_entries(f.id(1));
    let boundary = f.session.holding_boundary(f.id(1));
    let Lookup::Known(original) = f.world.snapshot(key(0)) else {
        panic!("确认来源");
    };
    f.world
        .publish(vec![crate::tests::publication::edited_update(
            &original, 200,
        )])
        .unwrap();
    f.supply(0).unwrap();
    let bytes = f.session.subscriptions[&1].reconciliation.payload_bytes();
    let head = f.session.subscriptions[&1]
        .delivery
        .as_ref()
        .unwrap()
        .head();
    for (v, cap) in [
        (2, InterestCapacity::new(26, 27, 27)),
        (3, InterestCapacity::new(27, 26, 27)),
        (4, InterestCapacity::new(27, 27, 26)),
    ] {
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: request(v, key(50), 0, 0, 0, cap),
            })
            .unwrap();
        f.requests().unwrap();
        assert_eq!(
            f.session.interests[&1].result.outcome(),
            InterestOutcome::Rejected(InterestRejection::Capacity)
        );
        assert_eq!(f.session.interests[&1].result.approved(), approved);
        assert_eq!(f.session.holding_entries(f.id(1)), holdings);
        assert_eq!(f.session.holding_boundary(f.id(1)), boundary);
        assert_eq!(
            f.session.subscriptions[&1].reconciliation.payload_bytes(),
            bytes
        );
        assert_eq!(
            f.session.subscriptions[&1]
                .delivery
                .as_ref()
                .unwrap()
                .head(),
            head
        );
        assert_eq!(
            f.session.subscriptions[&1].range,
            ChunkRange::around(key(0), 1)
        );
    }
}
