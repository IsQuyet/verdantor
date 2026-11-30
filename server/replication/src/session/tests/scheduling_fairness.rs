use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU64,
    time::Duration,
};

use net::{ClientControl, HoldingDigestBuilder, HoldingEntry, ServerControl, SubscriptionId};
use space::{ChunkKey, SpaceId};
use voxel::Lookup;

use super::super::{
    delivery::Channel,
    scheduling::{ItemIdentity, OwnerSlot},
};
use super::scheduling_fixtures::{
    acknowledge_all, chunk_bytes, dense_subscriptions, drain, pop_chunk, two_subscriptions,
};
use crate::{DisconnectReason, audit::AuditControlId, tests::publication::edited_update};

// 两个订阅持续有后继更新，sends=1 仍轮转实际接纳项，固定表起点不会占满发送预算。
#[test]
fn sustained_active_subscriptions_make_fair_progress_with_one_send_per_tick() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let mut manifests = HashSet::new();
    let mut chunks = HashSet::new();
    let mut adopted = HashMap::new();
    let mut fact = 0;
    for tick in 0..80 {
        let at = now + Duration::from_millis(tick);
        session.requests(&mut world, &mut 2, limits, 8, at).unwrap();
        let Lookup::Known(snapshot) = world.snapshot(key) else {
            panic!("驻留事实");
        };
        world
            .publish(vec![edited_update(
                &snapshot,
                if tick % 2 == 0 { 200 } else { 201 },
            )])
            .unwrap();
        session.supply(&mut world, limits, 1, at).unwrap();
        assert!(session.pending_payload_bytes().unwrap() <= limits.pending_payload_bytes.get());
        let mut state = state.lock().unwrap();
        let (controls, updates) = drain(&mut state);
        for control in controls {
            if let ServerControl::Manifest(manifest) = control {
                manifests.insert(manifest.id());
            }
        }
        for update in updates {
            chunks.insert(update.batch);
        }
        let ready = manifests.intersection(&chunks).copied().collect::<Vec<_>>();
        for batch in ready {
            manifests.remove(&batch);
            chunks.remove(&batch);
            fact += 1;
            *adopted
                .entry(batch.subscription().serial().get())
                .or_insert(0) += 1;
            state.requests.push_back(ClientControl::Installed {
                fact: NonZeroU64::new(fact).unwrap(),
                batch,
                discarded: Box::new([]),
            });
        }
    }
    assert!(adopted[&1] >= 15 && adopted[&2] >= 15);
    assert!(i64::from(adopted[&1]).abs_diff(i64::from(adopted[&2])) <= 1);
    let state = state.lock().unwrap();
    assert_eq!(state.log.len(), 80);
    assert!(
        state
            .log
            .windows(2)
            .all(|pair| pair[0].batch.unwrap().subscription()
                != pair[1].batch.unwrap().subscription())
    );
}

// 控制与区域各保留一项责任；一条通道满时另一通道仍服务其他订阅。
#[test]
fn blocked_control_and_chunk_channels_do_not_block_the_other_channel() {
    for blocked in [Channel::Control, Channel::Chunk] {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        session.supply(&mut world, limits, 1, now).unwrap();
        drain(&mut state.lock().unwrap());
        {
            let mut queue = state.lock().unwrap();
            queue.block_control = blocked == Channel::Control;
            queue.block_chunk = blocked == Channel::Chunk;
        }
        session.scheduler.after = Some(if blocked == Channel::Control {
            OwnerSlot::Subscription(1)
        } else {
            OwnerSlot::Audit
        });
        let before = state.lock().unwrap().log.len();
        session.supply(&mut world, limits, 1, now).unwrap();
        let queue = state.lock().unwrap();
        assert_eq!(queue.log.len(), before + 1);
        assert_ne!(queue.log.last().unwrap().channel, blocked);
        assert!(session.scheduler.responsibility(blocked).is_some());
    }
}

// 单项超出队列上限立即报告 MessageTooLarge，不建立永久等待责任。
#[test]
fn oversized_head_reports_a_terminal_message_size_fault() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    state.lock().unwrap().control_limit = 1;
    assert!(matches!(
        session.supply(&mut world, limits, 1, now),
        Err(DisconnectReason::MessageTooLarge)
    ));
    assert!(session.scheduler.control.is_none());
}

// 大 Full 修复取得字节积累责任后，同通道的小 Patch 不消费逐步释放的空间。
#[test]
fn large_repair_accumulates_bytes_without_small_updates_stealing_capacity() {
    let (mut world, mut session, limits, state, now) = dense_subscriptions();
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let Lookup::Known(current) = world.snapshot(key) else {
        panic!("详细驻留载荷");
    };
    world.publish(vec![edited_update(&current, 200)]).unwrap();
    session.supply(&mut world, limits, 2, now).unwrap();
    session.supply(&mut world, limits, 1, now).unwrap();
    let filler = pop_chunk(&mut state.lock().unwrap());
    assert_eq!(filler.batch.subscription().serial().get(), 1);
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::MissingBase {
            batch: filler.batch,
            key,
            target: filler.update.revision(),
        });
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 0, now).unwrap();
    let repair = session.subscriptions[&1]
        .delivery
        .as_ref()
        .unwrap()
        .repair_result()
        .unwrap();
    let big = chunk_bytes(repair);
    let small = chunk_bytes(&filler);
    assert!(big > 2 * small);
    {
        let mut queue = state.lock().unwrap();
        queue.chunk_limit = big + 2 * small;
        for _ in 0..4 {
            queue.chunks.push_back(filler.clone());
            queue.chunk_bytes += small;
        }
    }
    session.scheduler.after = Some(OwnerSlot::Audit);
    let accepted = state.lock().unwrap().log.len();
    session.supply(&mut world, limits, 8, now).unwrap();
    let responsibility = session.scheduler.chunk;
    assert_eq!(responsibility.unwrap().owner, OwnerSlot::Subscription(1));
    assert_eq!(state.lock().unwrap().log.len(), accepted);
    {
        let mut queue = state.lock().unwrap();
        queue.block_control = true;
        queue.requests.push_back(ClientControl::UpdateInterest {
            subscription: filler.batch.subscription(),
            request: crate::tests::support::request(session.subscriptions[&1].load, 0, 2),
        });
    }
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    session.supply(&mut world, limits, 8, now).unwrap();
    assert_eq!(session.scheduler.chunk, responsibility);
    assert!(session.interests[&1].pending.is_some());
    pop_chunk(&mut state.lock().unwrap());
    session.supply(&mut world, limits, 8, now).unwrap();
    assert_eq!(session.scheduler.chunk, responsibility);
    assert_eq!(state.lock().unwrap().log.len(), accepted);
    pop_chunk(&mut state.lock().unwrap());
    session.supply(&mut world, limits, 1, now).unwrap();
    let queue = state.lock().unwrap();
    assert_eq!(queue.log.len(), accepted + 1);
    assert_eq!(
        queue
            .log
            .last()
            .unwrap()
            .batch
            .unwrap()
            .subscription()
            .serial()
            .get(),
        1
    );
    assert_eq!(queue.log.last().unwrap().key, Some(key));
    drop(queue);
    drain(&mut state.lock().unwrap());
    session.supply(&mut world, limits, 1, now).unwrap();
    assert_eq!(
        state
            .lock()
            .unwrap()
            .log
            .last()
            .unwrap()
            .batch
            .unwrap()
            .subscription()
            .serial()
            .get(),
        2
    );
}

// 过期 Read 先转换为 Finish，旧 token 失效后按 RR 让另一组 manifest 先获得控制通道。
#[test]
fn expired_audit_read_token_cannot_send_a_new_control_generation() {
    for at_actual_attempt in [false, true] {
        let (mut world, mut session, mut limits, state, now) = two_subscriptions();
        limits.batch_max_age = Duration::from_secs(20);
        let mut fact = 0;
        session.supply(&mut world, limits, 8, now).unwrap();
        acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
        let subscription = SubscriptionId::new(session.id, NonZeroU64::MIN);
        session.audit_due(subscription, now);
        session.supply(&mut world, limits, 8, now).unwrap();
        let (controls, _) = drain(&mut state.lock().unwrap());
        let [ServerControl::AuditBegin { round, boundary }] = controls.as_slice() else {
            panic!("审计 Begin");
        };
        let (round, boundary) = (*round, *boundary);
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let mut builder = HoldingDigestBuilder::new(world.content_id(), boundary);
        builder
            .push(HoldingEntry {
                key,
                revision: world_state::ChunkRevisionId::from_hash(blake3::hash(b"unknown-held")),
                observed: boundary.at(),
            })
            .unwrap();
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::AuditFrozen {
                round,
                boundary,
                through: NonZeroU64::new(fact),
                digest: builder.finish(),
                page_entries: std::num::NonZeroU32::MIN,
            });
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        state.lock().unwrap().block_control = true;
        session.supply(&mut world, limits, 1, now).unwrap();
        let old = session.scheduler.control.unwrap();
        assert!(
            matches!(old.item, ItemIdentity::Audit(actual, AuditControlId::Read { offset: 0, .. }) if actual == round)
        );
        let Lookup::Known(snapshot) = world.snapshot(key) else {
            panic!("当前事实");
        };
        world.publish(vec![edited_update(&snapshot, 200)]).unwrap();
        session.supply(&mut world, limits, 1, now).unwrap();
        assert_eq!(session.scheduler.control, Some(old));
        state.lock().unwrap().block_control = false;
        if at_actual_attempt {
            let mut samples = 0;
            let mut clock = || {
                samples += 1;
                // 两个兴趣结果与编辑回执/运动回执/水位 owner 各增加一次空槽探查，失效仍发生在 Audit 的实际尝试点。
                if samples < 14 {
                    now
                } else {
                    now + limits.audit.max_duration
                }
            };
            session
                .supply_with_clock(&mut world, limits, 1, &mut clock)
                .unwrap();
            let queue = state.lock().unwrap();
            assert!(
                queue.controls.is_empty(),
                "unexpected controls: {:?}",
                queue.controls
            );
        }
        session
            .supply(&mut world, limits, 1, now + limits.audit.max_duration)
            .unwrap();
        let queue = state.lock().unwrap();
        assert!(
            matches!(queue.controls.front(), Some(ServerControl::Manifest(manifest)) if manifest.id().subscription().serial().get() == 2)
        );
        assert_eq!(queue.controls.len(), 1);
        drop(queue);
        session
            .supply(&mut world, limits, 1, now + limits.audit.max_duration)
            .unwrap();
        assert!(
            matches!(state.lock().unwrap().controls.back(), Some(ServerControl::AuditFinish { round: actual, outcome: net::AuditOutcome::Aborted(net::AuditStop::TimedOut) }) if *actual == round)
        );
    }
}

// 责任订阅取消后 token 随真实 owner 失效，其他订阅马上使用原受阻通道。
#[test]
fn cancellation_releases_channel_responsibility_for_other_subscriptions() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 1, now).unwrap();
    state.lock().unwrap().block_chunk = true;
    session.scheduler.after = Some(OwnerSlot::Audit);
    session.supply(&mut world, limits, 1, now).unwrap();
    assert_eq!(
        session.scheduler.chunk.unwrap().owner,
        OwnerSlot::Subscription(1)
    );
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::Cancel(SubscriptionId::new(
            session.id,
            NonZeroU64::MIN,
        )));
    session
        .requests(&mut world, &mut 2, limits, 8, now)
        .unwrap();
    state.lock().unwrap().block_chunk = false;
    session.supply(&mut world, limits, 1, now).unwrap();
    assert!(!session.subscriptions.contains_key(&1));
    assert!(session.scheduler.chunk.is_none());
    assert_eq!(
        state
            .lock()
            .unwrap()
            .log
            .last()
            .unwrap()
            .batch
            .unwrap()
            .subscription()
            .serial()
            .get(),
        2
    );
}
