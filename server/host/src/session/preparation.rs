use std::{num::NonZeroU64, time::Instant};

use world::Residency;
use worldgen::Generator;

use crate::{
    DisconnectReason, SessionLimits,
    reconciliation::{
        PreparationCapacity, PreparationOutcome, PreparationReadiness, PreparationStamp,
    },
};

use super::{
    delivery::Delivery,
    owner::{Session, Subscription},
};

struct PreparationWait {
    needed: usize,
    total: usize,
    stamp: PreparationStamp,
}

/// 顺位随持续可服务资格保留；等待只持有轻身份与数值，不占已接纳的 B。
pub(super) struct PreparationTicket {
    order: NonZeroU64,
    waiting: Option<PreparationWait>,
}

impl Subscription {
    pub(super) fn materialize_repair(&mut self) -> Result<(), DisconnectReason> {
        if self.delivery.is_none()
            && let Some(result) = self.reconciliation.next_repair()
        {
            let delivery = Delivery::repair(result);
            self.reconciliation
                .check_repair_bytes(delivery.owned_bytes())?;
            self.delivery = Some(delivery);
        }
        Ok(())
    }
}

impl Session {
    pub(super) fn prepare_round<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        clock: &mut impl FnMut() -> Instant,
        mut reserved: usize,
    ) -> Result<(), DisconnectReason> {
        self.refresh_preparations(residency)?;
        let total = limits.pending_payload_bytes.get();
        for _ in 0..self.subscriptions.len() {
            let Some(key) = self
                .subscriptions
                .iter()
                .filter_map(|(&key, subscription)| {
                    subscription
                        .preparation
                        .as_ref()
                        .map(|ticket| (key, ticket.order))
                })
                .min_by_key(|&(_, order)| order)
                .map(|(key, _)| key)
            else {
                break;
            };
            let available = total
                .checked_sub(reserved)
                .ok_or(DisconnectReason::DeliveryInvariant("准备剩余额度下溢"))?;
            let subscription = self
                .subscriptions
                .get_mut(&key)
                .ok_or(DisconnectReason::DeliveryInvariant("准备队首消失"))?;
            if subscription
                .preparation
                .as_ref()
                .and_then(|ticket| ticket.waiting.as_ref())
                .is_some_and(|waiting| {
                    waiting.total == total
                        && subscription
                            .reconciliation
                            .matches_preparation(&waiting.stamp)
                        && available < waiting.needed
                })
            {
                break;
            }
            let approval = self
                .interests
                .get(&key)
                .and_then(|state| state.result.approved())
                .ok_or(DisconnectReason::DeliveryInvariant("活跃订阅缺少批准"))?;
            let outcome = subscription.reconciliation.prepare(
                approval,
                residency,
                PreparationCapacity { available, total },
                limits.batch_max_age,
                clock,
                |key, content| self.cache.matches(key, content),
            )?;
            match outcome {
                PreparationOutcome::Idle | PreparationOutcome::NotReady => {
                    subscription.preparation = None;
                }
                PreparationOutcome::Admitted(delivery) => {
                    reserved = reserved
                        .checked_add(subscription.reconciliation.payload_bytes())
                        .ok_or(DisconnectReason::DeliveryInvariant("准备批次预留合计溢出"))?;
                    subscription.delivery = Some(delivery);
                    subscription.preparation = None;
                }
                PreparationOutcome::Waiting { needed } => {
                    if needed <= available || needed > total {
                        return Err(DisconnectReason::DeliveryInvariant("准备等待阈值无效"));
                    }
                    let stamp = subscription.reconciliation.preparation_stamp();
                    let ticket = subscription
                        .preparation
                        .as_mut()
                        .ok_or(DisconnectReason::DeliveryInvariant("准备等待顺位缺失"))?;
                    ticket.waiting = Some(PreparationWait {
                        needed,
                        total,
                        stamp,
                    });
                    // 队首积累后续归还的额度，已有 pending 继续发送与接收 Installed。
                    break;
                }
            }
        }
        Ok(())
    }

    fn refresh_preparations<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
    ) -> Result<(), DisconnectReason> {
        let audit = self.audit.as_ref().map(|audit| audit.id().subscription());
        for subscription in self.subscriptions.values_mut() {
            if subscription.delivery.is_some() || subscription.reconciliation.has_pending() {
                subscription.preparation = None;
                subscription.materialize_repair()?;
                continue;
            }
            if subscription.retiring
                || audit == Some(subscription.id)
                || self.draining_audit == Some(subscription.id)
            {
                subscription.preparation = None;
                continue;
            }
            let changes = residency
                .take_interest_changes(subscription.interest)
                .ok_or(DisconnectReason::InvalidRequest)?;
            // take 后检查工作由 reconciliation 独占，额度等待保留该责任及顺位。
            subscription.reconciliation.changes(changes);
            match subscription.reconciliation.preparation_readiness(residency) {
                PreparationReadiness::Idle | PreparationReadiness::NotReady => {
                    subscription.preparation = None;
                }
                PreparationReadiness::Ready if subscription.preparation.is_none() => {
                    let order = self
                        .prepare_serial
                        .ok_or(DisconnectReason::DeliveryInvariant("准备顺位序号耗尽"))?;
                    self.prepare_serial = order.checked_add(1);
                    subscription.preparation = Some(PreparationTicket {
                        order,
                        waiting: None,
                    });
                }
                PreparationReadiness::Ready => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, num::NonZeroUsize};

    use net::SubscriptionId;

    use super::*;
    use crate::tests::publication::{acknowledged_fixture, edited_update};

    // 审计暂停释放资格，后继顺位保留并可获接纳，原确认边界不被准备仲裁改写。
    #[test]
    fn audit_pause_releases_qualification_and_preserves_the_follower_order() {
        let (mut world, mut session, _client, mut limits, initial, original) =
            acknowledged_fixture(1);
        limits.subscriptions_per_connection = NonZeroUsize::new(2).unwrap();
        let now = Instant::now();
        let load = session.subscriptions[&1].load;
        let second = SubscriptionId::new(session.id, NonZeroU64::new(2).unwrap());
        session.fixture_range(&mut world, second, load, load, 0);
        session
            .requests(&mut world, &mut 1, limits, 8, now)
            .unwrap();
        world
            .publish(vec![edited_update(&original[0], 200)])
            .unwrap();
        session.refresh_preparations(&mut world).unwrap();
        let first = session.subscriptions[&1]
            .preparation
            .as_ref()
            .unwrap()
            .order;
        let follower = session.subscriptions[&2]
            .preparation
            .as_ref()
            .unwrap()
            .order;
        assert!(first < follower);
        session.audit_due(initial.id().subscription(), now);
        session.start_audit(limits, now).unwrap();
        session.refresh_preparations(&mut world).unwrap();
        assert!(session.subscriptions[&1].preparation.is_none());
        assert_eq!(
            session.subscriptions[&2]
                .preparation
                .as_ref()
                .unwrap()
                .order,
            follower
        );
        session
            .prepare_round(&mut world, limits, &mut || now, 0)
            .unwrap();
        assert!(session.subscriptions[&2].reconciliation.has_pending());
        assert!(!session.subscriptions[&1].reconciliation.has_pending());
        assert_eq!(
            session
                .holding_boundary(initial.id().subscription())
                .unwrap()
                .batch(),
            initial.id()
        );
    }

    // 旧版本重复通知在实际检查后发现无批次工作，会消费顺位且保持无批次时钟。
    #[test]
    fn unchanged_notifications_release_the_order_without_materializing_a_batch() {
        let (mut world, mut session, _, limits, initial, original) = acknowledged_fixture(1);
        session
            .subscriptions
            .get_mut(&1)
            .unwrap()
            .reconciliation
            .changes(HashSet::from([original[0].key()]));
        session.refresh_preparations(&mut world).unwrap();
        assert!(session.subscriptions[&1].preparation.is_some());
        let mut samples = 0;
        session
            .prepare_round(
                &mut world,
                limits,
                &mut || {
                    samples += 1;
                    Instant::now()
                },
                0,
            )
            .unwrap();
        assert_eq!(samples, 0);
        assert!(session.subscriptions[&1].preparation.is_none());
        assert!(!session.subscriptions[&1].reconciliation.has_pending());
        assert_eq!(session.pending_payload_bytes().unwrap(), 0);
        assert_eq!(
            session
                .holding_boundary(initial.id().subscription())
                .unwrap()
                .batch(),
            initial.id()
        );
    }
}
