use std::{num::NonZeroU64, time::Instant};

use net::{BatchChange, ClientControl, ClientTransport, ReceiveError, ServerControl};
use voxel::Lookup;
use world::InterestId;
use world_state::SavedWatermark;

use super::{
    incremental_support::{bounds, empty_fixture, key, subscription},
    publication::{acknowledged_fixture, edited_update},
};
use crate::tests::support::RECEIVE_LIMITS;

// 完整确认后稳定 tick 不查询快照，单 key 净发布只查询该 key，消费后清空表容量。
#[test]
fn stable_ticks_check_zero_snapshots_and_single_publication_checks_one() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(initial.id().subscription());
    for _ in 0..16 {
        session.supply(&mut residency, limits, 8, now).unwrap();
    }
    assert_eq!(session.take_supply_work(initial.id().subscription()).0, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    let at = residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("单键增量");
    };
    assert_eq!(delta.required(), [originals[0].key()]);
    assert_eq!(delta.change().target(), at);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        originals[0].key()
    );
    let (checks, changes, sizes) = session.take_supply_work(initial.id().subscription());
    assert_eq!(checks, 1);
    assert_eq!(changes, 0);
    assert_eq!(sizes, [0, 0, 0, 0, 0, 0, 2]);
}

// 大范围移动只触达两个进出面，已 Resident 的进入项在生成通知之外也立即检查。
#[test]
fn moving_large_range_touches_only_boundary_and_checks_resident_entrant() {
    let (mut residency, mut session, mut client, limits) = empty_fixture();
    let now = Instant::now();
    residency
        .set_interest(
            InterestId(99),
            bounds(32, 32),
            bounds(32, 32),
            0,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in residency.load_requests(128).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(0, 31),
        bounds(0, 32),
        0,
    );
    session
        .requests(&mut residency, &mut 0, limits, 8, now)
        .unwrap();
    for job in residency.load_requests(128).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 128, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("初始范围");
    };
    assert_eq!(initial.required().len(), 32);
    for _ in 0..32 {
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: initial.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 32);
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(1, 32),
        bounds(0, 32),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 128, now).unwrap();
    let ServerControl::Manifest(moved) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("面交接");
    };
    assert_eq!(moved.unmaintained(), [key(0)]);
    assert_eq!(moved.required(), [key(32)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(32)
    );
    let (checks, changes, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 1);
    assert_eq!(changes, 2);
    assert_eq!(sizes, [0, 0, 1, 0, 0, 0, 32]);
    assert!(residency.load_requests(128).unwrap().is_empty());
}

// take 后未知进入项交给通知等待，稳定 tick 与无关 cut 不重复扫描，也不启动整需求期限。
#[test]
fn unavailable_entrant_waits_for_generation_without_polling_or_a_loading_deadline() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(1, 2),
        bounds(0, 2),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("未就绪前先退出");
    };
    assert_eq!(exit.unmaintained(), [key(0)]);
    assert!(exit.required().is_empty());
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: exit.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age / 4)
        .unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    let at = residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap()
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age / 2)
        .unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("无关空 Delta");
    };
    assert!(delta.required().is_empty());
    assert_eq!(
        delta.change(),
        BatchChange::Delta {
            base: initial.change().target(),
            target: at
        }
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: delta.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(
            &mut residency,
            &mut 1,
            limits,
            8,
            now + limits.batch_max_age / 2,
        )
        .unwrap();
    session
        .supply(&mut residency, limits, 8, now + limits.batch_max_age * 3)
        .unwrap();
    let (checks, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 0);
    assert_eq!(sizes[0], 0);
    assert_eq!(sizes[2], 1);
}

// 已维护区域在 take 后缺快照时阻塞 cut，其他 ready 变化保留到 Installed 通知重试。
#[test]
fn blocked_build_keeps_taken_ready_changes_until_generation_notification() {
    let (mut residency, mut session, mut client, limits, initial, originals) =
        acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(1, 1),
        bounds(1, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    assert_eq!(
        residency
            .evict_saved(1, SavedWatermark::baseline(residency.run_id()))
            .unwrap(),
        [key(0)]
    );
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(0, 1),
        bounds(0, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let at = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let (checks, _, sizes) = session.take_supply_work(subscription(1));
    // 无分配的资格预检已发现必要成员未驻留，本轮保留两项工作且不进入指纹规划。
    assert_eq!(checks, 0);
    assert_eq!(sizes[0], 2);
    assert_eq!(sizes[3], 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    for job in residency.load_requests(2).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(delta) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("重试保留变化");
    };
    assert_eq!(
        delta.change(),
        BatchChange::Delta {
            base: initial.change().target(),
            target: at
        }
    );
    assert_eq!(delta.required(), [key(1)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(1)
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 2);
}

// blocked 键退出后立即解除屏障，已 take 的另一个变化随退出交接，不越过为空 Delta。
#[test]
fn leaving_blocked_member_releases_cut_and_preserves_other_taken_change() {
    let (mut residency, mut session, mut client, limits, _, originals) = acknowledged_fixture(2);
    let now = Instant::now();
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(1, 1),
        bounds(1, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    residency
        .evict_saved(1, SavedWatermark::baseline(residency.run_id()))
        .unwrap();
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(0, 1),
        bounds(0, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let at = residency
        .publish(vec![edited_update(&originals[1], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(1, 1),
        bounds(1, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(handoff) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("解除阻塞后交接");
    };
    assert_eq!(handoff.change().target(), at);
    assert_eq!(handoff.unmaintained(), [key(0)]);
    assert_eq!(handoff.required(), [key(1)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(1)
    );
}

// pending 保持 C，D 的通知留在 world，ACK 后下一批仍检查 D；Drop 无新 cut 直接触发补齐。
#[test]
fn frozen_batch_preserves_later_notification_and_drop_refills_without_new_cut() {
    let (mut residency, mut session, mut client, limits, _, originals) = acknowledged_fixture(1);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    let c = residency
        .publish(vec![edited_update(&originals[0], 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(frozen) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("C 清单");
    };
    let Lookup::Known(snapshot) = residency.snapshot(key(0)) else {
        panic!("C");
    };
    let d = residency
        .publish(vec![edited_update(&snapshot, 201)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap().update;
    assert_eq!(patch.changed_at(), c);
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: frozen.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(next) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("D 清单");
    };
    assert_eq!(next.change(), BatchChange::Delta { base: c, target: d });
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .changed_at(),
        d
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: next.id(),
            discarded: Box::new([]),
        })
        .unwrap();
    client
        .try_send(ClientControl::Discarded {
            fact: NonZeroU64::new(4).unwrap(),
            subscription: subscription(1),
            keys: vec![key(0)].into_boxed_slice(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(refill) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("Drop 补齐");
    };
    assert_eq!(refill.change().target(), d);
    assert_eq!(refill.required(), [key(0)]);
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .kind(),
        world_state::ChunkUpdateKind::Full
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
}
