use std::time::Duration;

use net::{ClientControl, ClientTransport, InterestCapacity, InterestOutcome, InterestRejection};
use space::{ChunkKey, ChunkRange, SpaceId, VoxelBox, WorldPos};
use voxel::Lookup;

use super::interest_fixtures::{Fixture, capacity, count, key, request, version};
use crate::DisconnectReason;

// r/e 服从服务端配置，h 与明确中心保持原值，世界端点的裁剪同时用于计数和真实兴趣。
#[test]
fn policy_clips_only_preferences_and_keeps_the_boundary_center_and_input_halo() {
    let mut f = Fixture::new(128, 128, 256);
    f.limits.interest.max_display_radius = 1;
    f.limits.interest.max_retention_extra = 2;
    let center = ChunkKey::containing(WorldPos::new(SpaceId(u32::MAX), [i64::MAX; 3]));
    let demand = request(1, center, u32::MAX, 1, u32::MAX, capacity(27));
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: demand,
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(1).unwrap();
    let response = f.response();
    assert_eq!(response.outcome(), InterestOutcome::Accepted);
    let approved = response.approved().unwrap();
    assert_eq!(approved.request(), demand);
    assert_eq!(approved.center(), center);
    assert_eq!(approved.display_radius(), 1);
    assert_eq!(approved.required_input_halo(), 1);
    assert_eq!(approved.retention_extra(), 2);
    let subscription = &f.session.subscriptions[&1];
    assert_eq!(
        subscription.load,
        VoxelBox::from(&ChunkRange::around(center, 2))
    );
    assert_eq!(
        subscription.retention,
        VoxelBox::from(&ChunkRange::around(center, 4))
    );
    assert_eq!(f.world.desired_len(), 27);
    let generated = f.generate();
    assert_eq!(generated.len(), 27);
    assert_eq!(generated[0], center);
    assert!(
        generated
            .iter()
            .all(|key| ChunkRange::around(center, 2).contains(*key))
    );
}

// 维护规模、单批必要项和该组累计暂存三项各自独立受检，整组最坏原子变化不能靠初发分窗规避。
#[test]
fn every_client_count_is_checked_before_approving_the_complete_load_set() {
    for cap in [
        InterestCapacity::new(26, 27, 27),
        InterestCapacity::new(27, 26, 27),
        InterestCapacity::new(27, 27, 26),
        capacity(0),
    ] {
        let mut f = Fixture::new(128, 128, 256);
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(1),
                request: request(1, key(0), 1, 0, 0, cap),
            })
            .unwrap();
        f.requests().unwrap();
        assert_eq!(f.world.desired_len(), 0);
        assert_eq!(f.next_interest, 0);
        assert!(f.session.subscriptions.is_empty());
        assert_eq!(f.session.interests.len(), 1);
        f.supply(1).unwrap();
        let rejected = f.response();
        assert_eq!(
            rejected.outcome(),
            InterestOutcome::Rejected(InterestRejection::Capacity)
        );
        assert_eq!(rejected.approved(), None);
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: request(2, key(0), 1, 0, 0, capacity(27)),
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        assert_eq!(f.response().outcome(), InterestOutcome::Accepted);
        assert_eq!(f.world.desired_len(), 27);
    }
}

// 同版相同正文重送原结果，冲突正文回送明确结果，旧请求完整保留最高进度与待回复槽。
#[test]
fn retries_conflicts_stale_requests_and_exhausted_versions_preserve_authoritative_progress() {
    let mut f = Fixture::new(128, 128, 256);
    let first = request(1, key(0), 0, 0, 0, capacity(1));
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: first,
        })
        .unwrap();
    f.requests().unwrap();
    f.supply(1).unwrap();
    let accepted = f.response();
    let approved = accepted.approved().unwrap();
    for demand in [first, request(1, key(10), 0, 0, 0, capacity(1)), first] {
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: demand,
            })
            .unwrap();
        f.requests().unwrap();
        f.supply(1).unwrap();
        let response = f.response();
        assert_eq!(response.approved(), Some(approved));
        if demand == first {
            assert_eq!(response, accepted);
        } else {
            assert_eq!(
                response.outcome(),
                InterestOutcome::Rejected(InterestRejection::VersionConflict)
            );
        }
        assert_eq!(f.session.interests[&1].request, first);
    }
    let rejected = request(2, key(20), 0, 0, 0, capacity(0));
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: rejected,
        })
        .unwrap();
    f.requests().unwrap();
    let highest = f.session.interests[&1].result;
    let slot = std::ptr::from_ref(f.session.interests[&1].pending.as_deref().unwrap());
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: first,
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&1].result, highest);
    assert!(std::ptr::eq(
        f.session.interests[&1].pending.as_deref().unwrap(),
        slot
    ));
    assert_eq!(highest.processed_version(), version(2));
    assert_eq!(highest.approved(), Some(approved));
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: request(u64::MAX, key(30), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    let exhausted = f.session.interests[&1].result;
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(1),
            request: first,
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&1].result, exhausted);
    assert_eq!(exhausted.processed_version(), version(u64::MAX));
    assert_eq!(exhausted.approved().unwrap().center(), key(30));
}

// 新版容量/非法请求只推进尝试事实；旧 world、确认、待交付对象、差额和批次绝对期限全部保留。
#[test]
fn rejected_updates_leave_world_reconciliation_frozen_delivery_and_original_deadline_unchanged() {
    let mut f = Fixture::new(128, 128, 256);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(1, key(0), 1, 0, 0, capacity(27)),
        })
        .unwrap();
    f.requests().unwrap();
    f.generate();
    f.supply(1).unwrap();
    let approved = f.response().approved();
    let original = &f.session.subscriptions[&1];
    let range = original.range.clone();
    let bytes = original.reconciliation.payload_bytes();
    let sizes = original.reconciliation.work_sizes();
    let capacities = original.reconciliation.key_capacities();
    let head = original.delivery.as_ref().unwrap().head();
    let object = std::ptr::from_ref(original.delivery.as_ref().unwrap());
    for demand in [
        request(2, key(50), 1, 0, 0, capacity(26)),
        request(3, key(50), 0, 3, 0, capacity(1024)),
    ] {
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: demand,
            })
            .unwrap();
        f.requests().unwrap();
        let current = &f.session.subscriptions[&1];
        assert_eq!(current.range, range);
        assert_eq!(f.world.desired_len(), 27);
        assert_eq!(current.reconciliation.payload_bytes(), bytes);
        assert_eq!(current.reconciliation.work_sizes(), sizes);
        assert_eq!(current.reconciliation.key_capacities(), capacities);
        assert_eq!(current.reconciliation.confirmed_position(), None);
        assert_eq!(current.reconciliation.held_len(), 0);
        assert_eq!(current.delivery.as_ref().unwrap().head(), head);
        assert!(std::ptr::eq(current.delivery.as_ref().unwrap(), object));
        assert_eq!(f.session.interests[&1].result.approved(), approved);
    }
    assert_eq!(
        f.session.interests[&1].result.outcome(),
        InterestOutcome::Rejected(InterestRejection::InvalidRequest)
    );
    f.now += f
        .limits
        .batch_max_age
        .checked_sub(Duration::from_nanos(1))
        .unwrap();
    f.supply(0).unwrap();
    f.now += Duration::from_nanos(1);
    assert!(matches!(f.supply(0), Err(DisconnectReason::TimedOut)));
    assert!(f.world.load_requests(128).unwrap().is_empty());
}

// world 工作预算或含 retention 保护的 K 失败时，拒绝在任何兴趣变更前完成。
#[test]
fn world_work_and_retained_residency_capacity_fail_atomically() {
    for work_failure in [true, false] {
        let mut f = Fixture::new(if work_failure { 1 } else { 128 }, 1, 256);
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(1),
                request: request(1, key(0), 0, 0, 0, capacity(128)),
            })
            .unwrap();
        f.requests().unwrap();
        f.generate();
        f.supply(1).unwrap();
        let approved = f.response().approved();
        let original = f.session.subscriptions[&1].range.clone();
        let demand = if work_failure {
            request(2, key(8), 1, 0, 0, capacity(128))
        } else {
            request(2, key(8), 0, 0, 8, capacity(128))
        };
        f.client
            .try_send(ClientControl::UpdateInterest {
                subscription: f.id(1),
                request: demand,
            })
            .unwrap();
        f.requests().unwrap();
        assert_eq!(
            f.session.interests[&1].result.outcome(),
            InterestOutcome::Rejected(InterestRejection::Capacity)
        );
        assert_eq!(f.session.interests[&1].result.approved(), approved);
        assert_eq!(f.session.subscriptions[&1].range, original);
        assert_eq!(f.world.desired_len(), 1);
        assert!(matches!(f.world.snapshot(key(0)), Lookup::Known(_)));
        assert!(f.world.load_requests(128).unwrap().is_empty());
    }
}

// 首次拒绝保留有界生命周期及结果责任，不能靠连续拒绝绕过订阅额度；取消后新身份才可占槽。
#[test]
fn first_rejections_consume_subscription_slots_and_cancel_retires_the_result_responsibility() {
    let mut f = Fixture::new(128, 128, 256);
    f.limits.subscriptions_per_connection = count(2);
    for serial in 1..=2 {
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(serial),
                request: request(1, key(0), 0, 3, 0, capacity(1)),
            })
            .unwrap();
    }
    f.requests().unwrap();
    assert_eq!(f.session.interests.len(), 2);
    assert!(f.session.subscriptions.is_empty());
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(3),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    assert!(matches!(f.requests(), Err(DisconnectReason::Capacity)));
    f.client.try_send(ClientControl::Cancel(f.id(1))).unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests.len(), 1);
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(4),
            request: request(1, key(0), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(1),
            request: request(2, key(10), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests.len(), 2);
    assert!(!f.session.interests.contains_key(&1));
    assert_eq!(f.world.desired_len(), 1);
}

// world 容量拒绝消耗尝试版；资源后来释放时同版重试仍回原结果，显式新版才重新接纳。
#[test]
fn rejected_versions_do_not_reexecute_admission_after_world_capacity_is_released() {
    let mut f = Fixture::new(1, 1, 256);
    for serial in 1..=2 {
        f.client
            .try_send(ClientControl::Subscribe {
                subscription: f.id(serial),
                request: request(1, key(i64::try_from(serial).unwrap()), 0, 0, 0, capacity(1)),
            })
            .unwrap();
    }
    f.requests().unwrap();
    let rejected = f.session.interests[&2].result;
    assert_eq!(
        rejected.outcome(),
        InterestOutcome::Rejected(InterestRejection::Capacity)
    );
    f.client.try_send(ClientControl::Cancel(f.id(1))).unwrap();
    f.requests().unwrap();
    f.client
        .try_send(ClientControl::Subscribe {
            subscription: f.id(2),
            request: request(1, key(2), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(f.session.interests[&2].result, rejected);
    assert_eq!(f.world.desired_len(), 0);
    f.client
        .try_send(ClientControl::UpdateInterest {
            subscription: f.id(2),
            request: request(2, key(2), 0, 0, 0, capacity(1)),
        })
        .unwrap();
    f.requests().unwrap();
    assert_eq!(
        f.session.interests[&2].result.outcome(),
        InterestOutcome::Accepted
    );
    assert_eq!(f.world.desired_len(), 1);
}
