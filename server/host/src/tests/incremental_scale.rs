use std::{num::NonZeroU64, time::Instant};

use net::{ClientControl, ClientTransport, ReceiveError, ServerControl};
use voxel::Lookup;

use super::{
    incremental_support::{bounds, cube_bounds, cube_fixture, empty_fixture, key, subscription},
    publication::{acknowledged_fixture, edited_update, publication_fixture_for_chunks},
};
use crate::tests::support::RECEIVE_LIMITS;

// pending 的 required 退出、返回再退出，最终只保留最新范围及旧安装产生的退出义务。
#[test]
fn consecutive_pending_movements_keep_installation_exit_obligations() {
    let (mut residency, mut session, mut client, limits) = publication_fixture_for_chunks(2);
    let now = Instant::now();
    session.supply(&mut residency, limits, 1, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("旧冻结范围");
    };
    for (first, last) in [(2, 2), (0, 1), (1, 1)] {
        session.fixture_range(
            &mut residency,
            subscription(1),
            bounds(first, last),
            bounds(first, last),
            0,
        );
    }
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let mut delivered = [
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
    ];
    delivered.sort_unstable_by_key(|key| key.coords());
    assert_eq!(delivered, [key(0), key(1)]);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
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
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(latest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("最终退出");
    };
    assert_eq!(latest.unmaintained(), [key(0)]);
    assert!(latest.required().is_empty());
    let (_, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(sizes[2], 0);
    assert_eq!(sizes[6], 1);
    assert!(residency.load_requests(2).unwrap().is_empty());
}

// 独立订阅分别消费自己的通知，同一发布仅触达包含该键的订阅，稳定后均为零检查。
#[test]
fn independent_subscriptions_keep_separate_notification_and_work_sets() {
    let (mut residency, mut session, mut client, limits) = empty_fixture();
    let now = Instant::now();
    for serial in 1..=2 {
        let x = i64::try_from(serial - 1).unwrap();
        session.fixture_range(
            &mut residency,
            subscription(serial),
            bounds(x, x),
            bounds(x, x),
            0,
        );
    }
    session
        .requests(&mut residency, &mut 0, limits, 8, now)
        .unwrap();
    for job in residency.load_requests(128).unwrap() {
        residency
            .complete(job.run(&mut worldgen::Scratch::default()))
            .unwrap();
    }
    session.supply(&mut residency, limits, 128, now).unwrap();
    let mut manifests = Vec::new();
    for _ in 0..2 {
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("独立初始清单");
        };
        manifests.push(manifest);
    }
    for _ in 0..2 {
        client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
    }
    for (index, manifest) in manifests.iter().enumerate() {
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(u64::try_from(index + 1).unwrap()).unwrap(),
                batch: manifest.id(),
                discarded: Box::new([]),
            })
            .unwrap();
    }
    session
        .requests(&mut residency, &mut 2, limits, 8, now)
        .unwrap();
    for serial in 1..=2 {
        assert_eq!(session.take_supply_work(subscription(serial)).0, 1);
    }
    let Lookup::Known(original) = residency.snapshot(key(0)) else {
        panic!("第一个订阅事实");
    };
    let at = residency
        .publish(vec![edited_update(&original, 200)])
        .unwrap()
        .unwrap();
    session.supply(&mut residency, limits, 128, now).unwrap();
    for index in 0..2 {
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("独立切点");
        };
        assert_eq!(manifest.change().target(), at);
        if manifest.id().subscription() == subscription(1) {
            assert_eq!(manifest.required(), [key(0)]);
        } else {
            assert!(manifest.required().is_empty());
        }
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(3 + index).unwrap(),
                batch: manifest.id(),
                discarded: Box::new([]),
            })
            .unwrap();
    }
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(0)
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
    assert_eq!(session.take_supply_work(subscription(2)).0, 0);
    session
        .requests(&mut residency, &mut 2, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 128, now).unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    assert_eq!(session.take_supply_work(subscription(2)).0, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(
        client.try_receive_chunk(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    ));
}

// pending 退出批不能被重入追溯改写，ACK 后重新登记 missing 并只补重入键。
#[test]
fn reentry_before_exit_acknowledgement_keeps_dirty_and_refills_after_installation() {
    let (mut residency, mut session, mut client, limits, _, _) = acknowledged_fixture(2);
    let now = Instant::now();
    session.take_supply_work(subscription(1));
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(1, 1),
        bounds(0, 1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(exit) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("冻结退出");
    };
    assert_eq!(exit.unmaintained(), [key(0)]);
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
    session.supply(&mut residency, limits, 8, now).unwrap();
    let (checks, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 0);
    assert_eq!(sizes[0], 1);
    assert_eq!(sizes[2], 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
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
    let (_, _, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(sizes[0], 1);
    assert_eq!(sizes[2], 1);
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(reentry) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("重入补齐");
    };
    assert_eq!(reentry.required(), [key(0)]);
    assert!(reentry.unmaintained().is_empty());
    assert_eq!(reentry.change().target(), exit.change().target());
    assert_eq!(
        client
            .try_receive_chunk(RECEIVE_LIMITS)
            .unwrap()
            .update
            .key(),
        key(0)
    );
    assert_eq!(session.take_supply_work(subscription(1)).0, 1);
}

// 19³ 的真实初始采用后移动一个 Chunk，仅处理进出各 361 个成员，6498 个交集不读快照。
#[test]
fn moving_nineteen_cubed_interest_checks_only_entering_face() {
    let (mut residency, mut session, mut client, limits) = cube_fixture();
    let now = Instant::now();
    session.fixture_range(
        &mut residency,
        subscription(1),
        cube_bounds(0),
        cube_bounds(0),
        0,
    );
    session
        .requests(&mut residency, &mut 0, limits, 8, now)
        .unwrap();
    let jobs = residency.load_requests(8000).unwrap();
    assert_eq!(jobs.len(), 6859);
    for job in jobs {
        residency.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut residency, limits, 8000, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("19³ 初始清单");
    };
    assert_eq!(initial.required().len(), 6859);
    for _ in 0..6859 {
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
    let (checks, changes, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 6859);
    assert_eq!(changes, 6859);
    assert_eq!(sizes, [0, 0, 0, 0, 0, 0, 6859]);
    session.fixture_range(
        &mut residency,
        subscription(1),
        cube_bounds(1),
        cube_bounds(1),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let jobs = residency.load_requests(8000).unwrap();
    assert_eq!(jobs.len(), 361);
    for job in jobs {
        residency.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut residency, limits, 8000, now).unwrap();
    let ServerControl::Manifest(moved) = client.try_receive_control(RECEIVE_LIMITS).unwrap() else {
        panic!("361 面交接");
    };
    assert_eq!(moved.required().len(), 361);
    assert_eq!(moved.unmaintained().len(), 361);
    assert!(moved.required().iter().all(|key| key.coords()[0] == 19));
    assert!(moved.unmaintained().iter().all(|key| key.coords()[0] == 0));
    for _ in 0..361 {
        assert_eq!(
            client
                .try_receive_chunk(RECEIVE_LIMITS)
                .unwrap()
                .update
                .key()
                .coords()[0],
            19
        );
    }
    let (checks, changes, sizes) = session.take_supply_work(subscription(1));
    assert_eq!(checks, 361);
    assert_eq!(changes, 722);
    assert_eq!(6859 - checks, 6498);
    assert_eq!(sizes, [0, 0, 361, 0, 0, 0, 6859]);
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: moved.id(),
            discarded: moved.unmaintained().into(),
        })
        .unwrap();
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    session.supply(&mut residency, limits, 8000, now).unwrap();
    assert_eq!(session.take_supply_work(subscription(1)).0, 0);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}

// 1024→1 的真实需求收缩释放 current-load 表的高水位容量，初始 ACK 也释放 missing 表。
#[test]
fn shrinking_interest_compacts_current_load_key_tables() {
    let (mut residency, mut session, mut client, limits) = cube_fixture();
    let now = Instant::now();
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(0, 1023),
        bounds(0, 1023),
        0,
    );
    session
        .requests(&mut residency, &mut 0, limits, 8, now)
        .unwrap();
    let before = session.supply_key_capacities(subscription(1));
    assert!(before[0] >= 1024);
    assert!(before[1] >= 1024);
    assert!(before[2] >= 1024);
    session.fixture_range(
        &mut residency,
        subscription(1),
        bounds(0, 0),
        bounds(0, 0),
        0,
    );
    session
        .requests(&mut residency, &mut 1, limits, 8, now)
        .unwrap();
    let after = session.supply_key_capacities(subscription(1));
    assert!(after[..3].iter().all(|&capacity| capacity <= 4));
    assert_eq!(&after[3..], &[0, 0]);
    let jobs = residency.load_requests(8000).unwrap();
    assert_eq!(jobs.len(), 1);
    for job in jobs {
        residency.complete(job.run(&mut ())).unwrap();
    }
    session.supply(&mut residency, limits, 8, now).unwrap();
    let ServerControl::Manifest(initial) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
    else {
        panic!("收缩后初始采用");
    };
    assert_eq!(initial.required(), [key(0)]);
    client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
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
    let capacities = session.supply_key_capacities(subscription(1));
    assert!(capacities[0] <= 4);
    assert_eq!(&capacities[1..], &[0, 0, 0, 0]);
    session.supply(&mut residency, limits, 8, now).unwrap();
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(ReceiveError::Empty)
    );
}
