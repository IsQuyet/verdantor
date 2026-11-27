use std::{
    collections::{HashMap, HashSet},
    num::{NonZeroU64, NonZeroUsize},
    time::Duration,
};

use net::{ClientControl, ServerControl};
use space::{ChunkKey, SpaceId};
use voxel::Lookup;

use super::super::{delivery::Channel, scheduling::OwnerSlot};
use super::scheduling_fixtures::{
    acknowledge_all, drain, line_key, quoted_three_members, two_subscriptions,
};
use crate::tests::publication::edited_update;

// 所有订阅共享 L；本轮第二批额度不足保持待准备，前批 Installed 后沿原责任继续。
#[test]
fn connection_reservation_is_shared_across_subscriptions_and_reused_after_installation() {
    let (mut measured_world, mut measured_session, limits, _, measured_now) = two_subscriptions();
    measured_session
        .supply(&mut measured_world, limits, 0, measured_now)
        .unwrap();
    // 从各初始批次真实 owner 与布局独立重算额度，不用连接或 pending 的 total 缓存作 oracle。
    let simultaneous = measured_session
        .subscriptions
        .values()
        .map(|subscription| {
            subscription
                .reconciliation
                .initial_full_owned_bytes(subscription.delivery.as_ref().unwrap())
        })
        .sum::<usize>();
    let (mut world, mut session, mut limits, state, now) = two_subscriptions();
    limits.pending_payload_bytes = NonZeroUsize::new(simultaneous - 1).unwrap();
    session.supply(&mut world, limits, 0, now).unwrap();
    assert_eq!(
        session
            .subscriptions
            .values()
            .filter(|subscription| subscription.reconciliation.has_pending())
            .count(),
        1
    );
    assert!(session.pending_payload_bytes().unwrap() < limits.pending_payload_bytes.get());
    session.supply(&mut world, limits, 8, now).unwrap();
    let mut fact = 0;
    acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
    session.supply(&mut world, limits, 0, now).unwrap();
    assert!(!session.subscriptions[&1].reconciliation.has_pending());
    assert!(session.subscriptions[&2].reconciliation.has_pending());
    assert!(session.pending_payload_bytes().unwrap() <= limits.pending_payload_bytes.get());
}

// 发送游标偏向清单时，覆盖本次编辑的完整批次仍须等生效回执进入同一有序控制流。
#[test]
fn manifest_covering_an_edit_waits_for_the_edit_outcome() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 8, now).unwrap();
    let mut fact = 0;
    acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let Lookup::Known(snapshot) = world.snapshot(key) else {
        panic!("真实驻留事实");
    };
    let at = world
        .publish(vec![edited_update(&snapshot, 200)])
        .unwrap()
        .unwrap();
    let command = edit::EditCommand {
        op_id: edit::OpId::FIRST,
        shape: edit::EditShape::Voxel(key.origin()),
        mode: edit::EditMode::Remove(voxel::ColumnKind::Natural),
        precondition: edit::Precondition::None,
    };
    let outcome = net::EditOutcome::Applied { at };
    session
        .edit
        .push_dispatch(command, crate::EditDispatch::Ready(outcome));
    session.scheduler.after = Some(OwnerSlot::Interest(1));
    session.supply(&mut world, limits, 1, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert_eq!(
        controls,
        [ServerControl::EditOutcome {
            op_id: command.op_id,
            outcome
        }]
    );
    session.supply(&mut world, limits, 1, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(
        matches!(controls.as_slice(), [ServerControl::Manifest(manifest)] if manifest.change().target() == at)
    );
}

// 同订阅的旧 manifest 已接纳；可靠兴趣结果遇到 Control Full 时，旧批 Chunk 仍使用独立通道。
#[test]
fn blocked_interest_result_does_not_hide_the_same_subscriptions_inflight_chunk() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 1, now).unwrap();
    let old = {
        let mut queue = state.lock().unwrap();
        let ServerControl::Manifest(manifest) = queue.controls.front().unwrap() else {
            panic!("已接纳的旧 manifest");
        };
        let old = manifest.id();
        queue.control_limit = queue.control_bytes;
        queue.requests.push_back(ClientControl::UpdateInterest {
            subscription: old.subscription(),
            request: crate::tests::support::request(session.subscriptions[&1].load, 1, 2),
        });
        old
    };
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 1, now).unwrap();
    let queue = state.lock().unwrap();
    assert_eq!(queue.chunks.len(), 1);
    assert_eq!(queue.chunks.front().unwrap().batch, old);
    assert_eq!(queue.log.last().unwrap().channel, Channel::Chunk);
    assert!(session.interests[&1].pending.is_some());
    assert_eq!(
        session.subscriptions[&1]
            .delivery
            .as_ref()
            .map(crate::session::Delivery::head),
        None
    );
}

// 两组每 tick 都更新结果，sends=1 仍分别给旧批实际发送机会，完整 Installed 持续解锁下一批。
#[test]
fn continuous_interest_results_and_two_active_batches_share_a_single_message_budget_fairly() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let mut manifests = HashSet::new();
    let mut chunks = HashSet::new();
    let mut adopted = HashMap::new();
    let mut responses = HashMap::new();
    let mut fact = 0;
    for tick in 0..64 {
        {
            let mut queue = state.lock().unwrap();
            for subscription in session.subscriptions.values() {
                queue.requests.push_back(ClientControl::UpdateInterest {
                    subscription: subscription.id,
                    request: crate::tests::support::request(subscription.load, 0, tick + 2),
                });
            }
        }
        let at = now + Duration::from_millis(tick);
        session.requests(&mut world, &mut 2, limits, 8, at).unwrap();
        let Lookup::Known(snapshot) = world.snapshot(key) else {
            panic!("真实驻留事实");
        };
        world
            .publish(vec![edited_update(
                &snapshot,
                if tick % 2 == 0 { 200 } else { 201 },
            )])
            .unwrap();
        session.supply(&mut world, limits, 1, at).unwrap();
        let mut queue = state.lock().unwrap();
        let (controls, updates) = drain(&mut queue);
        for control in controls {
            match control {
                ServerControl::Manifest(manifest) => {
                    manifests.insert(manifest.id());
                }
                ServerControl::InterestResult(response) => {
                    *responses
                        .entry(response.subscription().serial().get())
                        .or_insert(0) += 1;
                }
                _ => panic!("结果和批次控制"),
            }
        }
        for update in updates {
            chunks.insert(update.batch);
        }
        for batch in manifests.intersection(&chunks).copied().collect::<Vec<_>>() {
            manifests.remove(&batch);
            chunks.remove(&batch);
            fact += 1;
            *adopted
                .entry(batch.subscription().serial().get())
                .or_insert(0) += 1;
            queue.requests.push_back(ClientControl::Installed {
                fact: NonZeroU64::new(fact).unwrap(),
                batch,
                discarded: Box::new([]),
            });
        }
    }
    assert!(adopted[&1] >= 6 && adopted[&2] >= 6);
    assert!(responses[&1] >= 12 && responses[&2] >= 12);
    assert!(i64::from(adopted[&1]).abs_diff(i64::from(adopted[&2])) <= 1);
    assert_eq!(state.lock().unwrap().log.len(), 64);
}

// 结果 owner 刚服务即取消时，过期游标直接取现存后继，单消息探查不会反复漏掉旧组数据。
#[test]
fn cancelling_the_last_served_interest_owner_does_not_leave_a_ghost_delivery_slot() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 1, now).unwrap();
    let old = {
        let queue = state.lock().unwrap();
        let ServerControl::Manifest(manifest) = queue.controls.front().unwrap() else {
            panic!("第一组旧批");
        };
        manifest.id()
    };
    let second = session.subscriptions[&2].id;
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::UpdateInterest {
            subscription: second,
            request: crate::tests::support::request(session.subscriptions[&2].load, 1, 2),
        });
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 1, now).unwrap();
    assert_eq!(session.scheduler.after, Some(OwnerSlot::Interest(2)));
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::Cancel(second));
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    assert_eq!(session.interests.len(), 1);
    let before = state.lock().unwrap().log.len();
    session.supply(&mut world, limits, 1, now).unwrap();
    let queue = state.lock().unwrap();
    assert_eq!(queue.log.len(), before + 1);
    assert_eq!(queue.chunks.front().unwrap().batch, old);
    assert_eq!(session.scheduler.after, Some(OwnerSlot::Subscription(1)));
}

// 真实 Cache/Full 共同按冻结中心距离接纳，近处队首背压不会被另一通道或更新中心越过。
#[test]
fn mixed_cache_and_full_transport_acceptance_keeps_frozen_distance_order_under_backpressure() {
    for cached_x in [0, 1] {
        let (mut world, mut session, limits, state, now) = quoted_three_members(cached_x);
        session.supply(&mut world, limits, 2, now).unwrap();
        let (controls, chunks) = drain(&mut state.lock().unwrap());
        assert!(chunks.is_empty());
        let [
            ServerControl::InterestResult(response),
            ServerControl::Manifest(manifest),
        ] = controls.as_slice()
        else {
            panic!("批准结果与先决清单");
        };
        assert_eq!(response.approved(), Some(manifest.approval()));
        assert_eq!(manifest.required(), [line_key(0), line_key(1), line_key(2)]);
        let original = manifest.clone();
        let reserved = session.pending_payload_bytes().unwrap();
        let before = state.lock().unwrap().log.len();
        {
            let mut queue = state.lock().unwrap();
            queue.block_chunk = cached_x == 0;
            queue.block_control = cached_x == 1;
        }
        session.supply(&mut world, limits, 8, now).unwrap();
        assert_eq!(state.lock().unwrap().log.len(), before);
        let changed = net::InterestRequest::new(
            net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
            line_key(2),
            1,
            0,
            0,
            0,
            original.approval().capacity(),
        );
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::UpdateInterest {
                subscription: original.id().subscription(),
                request: changed,
            });
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        assert_eq!(session.pending_payload_bytes().unwrap(), reserved);
        {
            let mut queue = state.lock().unwrap();
            queue.block_control = false;
            queue.block_chunk = false;
        }
        session.supply(&mut world, limits, 8, now).unwrap();
        let queue = state.lock().unwrap();
        let accepted = queue
            .log
            .iter()
            .filter(|item| item.batch == Some(original.id()))
            .map(|item| (item.channel, item.key))
            .collect::<Vec<_>>();
        let channel = |x| {
            if x == cached_x {
                Channel::Control
            } else {
                Channel::Chunk
            }
        };
        assert_eq!(
            accepted,
            [
                (Channel::Control, None),
                (channel(1), Some(line_key(1))),
                (channel(0), Some(line_key(0))),
                (channel(2), Some(line_key(2)))
            ]
        );
        assert_eq!(original.approval().center(), line_key(1));
        assert_eq!(
            session.interests[&1].result.approved().unwrap().center(),
            line_key(2)
        );
    }
}

// 下一批使用新批准中心，旧批按原上下文 Installed 后，规范清单和实际距离顺序分别正确。
#[test]
fn the_next_batch_uses_the_new_approved_center_without_changing_manifest_order() {
    let (mut world, mut session, limits, state, now) = quoted_three_members(0);
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    let ServerControl::Manifest(initial) = &controls[1] else {
        panic!("旧批清单");
    };
    let demand = net::InterestRequest::new(
        net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
        line_key(2),
        1,
        0,
        0,
        0,
        initial.approval().capacity(),
    );
    {
        let mut queue = state.lock().unwrap();
        queue.log.clear();
        queue.requests.push_back(ClientControl::UpdateInterest {
            subscription: initial.id().subscription(),
            request: demand,
        });
        queue.requests.push_back(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        });
    }
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    let updates = [line_key(1), line_key(2)]
        .into_iter()
        .map(|key| {
            let Lookup::Known(snapshot) = world.snapshot(key) else {
                panic!("下一批来源");
            };
            edited_update(&snapshot, 200)
        })
        .collect();
    world.publish(updates).unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    let queue = state.lock().unwrap();
    let manifest = queue
        .controls
        .iter()
        .find_map(|control| match control {
            ServerControl::Manifest(manifest) => Some(manifest),
            _ => None,
        })
        .unwrap();
    assert_eq!(manifest.approval().center(), line_key(2));
    assert_eq!(manifest.required(), [line_key(1), line_key(2)]);
    assert_eq!(manifest.unmaintained(), [line_key(0)]);
    let sent = queue
        .log
        .iter()
        .filter(|item| item.batch == Some(manifest.id()))
        .map(|item| item.key)
        .collect::<Vec<_>>();
    assert_eq!(sent, [None, Some(line_key(2)), Some(line_key(1))]);
    assert_eq!(
        session
            .holding_boundary(initial.id().subscription())
            .unwrap()
            .batch(),
        initial.id()
    );
}
