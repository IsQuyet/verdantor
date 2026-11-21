use std::time::Instant;

use net::{
    ClientControl, InterestApproval, InterestOutcome, InterestRejection, InterestRequest,
    InterestResponse, SendRejected, ServerControl, ServerTransport, SubscriptionId,
};
use space::{ChunkRange, VoxelBox};
use world::{InterestId, InterestOrder, Residency, ResidencyError};
use worldgen::Generator;

use crate::{DisconnectReason, HostInterestLimits, SessionLimits, reconciliation::Reconciliation};

use super::owner::{Session, Subscription};

/// 每个生命周期只保留最高尝试及其权威结果；待发送槽可以合并为最新完整状态。
pub(super) struct InterestState {
    pub(super) request: InterestRequest,
    pub(super) result: InterestResponse,
    pub(super) pending: Option<Box<InterestResponse>>,
}

impl InterestState {
    fn new(request: InterestRequest, result: InterestResponse) -> Self {
        Self {
            request,
            result,
            pending: Some(Box::new(result)),
        }
    }

    pub(super) fn send(
        &mut self,
        transport: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        let response = self
            .pending
            .take()
            .ok_or(DisconnectReason::DeliveryInvariant("兴趣结果发送责任缺失"))?;
        match transport.try_send_control(ServerControl::InterestResult(response)) {
            Ok(()) => Ok(true),
            Err(SendRejected::Full(ServerControl::InterestResult(response))) => {
                self.pending = Some(response);
                Ok(false)
            }
            Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                "传输归还错误的兴趣结果类型",
            )),
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }
}

struct ApprovedRange {
    approval: InterestApproval,
    load: ChunkRange,
    retention: ChunkRange,
}

impl ApprovedRange {
    fn prepare(
        id: SubscriptionId,
        request: InterestRequest,
        policy: HostInterestLimits,
    ) -> Result<Self, InterestRejection> {
        // Generator 对任意 SpaceId 提供生成输入，ChunkKey 已保证可寻址坐标。
        // h 由消费方推导，host 只检查供给能力并原样承接。
        if request.required_input_halo() > policy.max_input_halo {
            return Err(InterestRejection::InvalidRequest);
        }
        let radius = request.display_radius().min(policy.max_display_radius);
        let extra = request.retention_extra().min(policy.max_retention_extra);
        let load_radius = u64::from(radius)
            .checked_add(u64::from(request.required_input_halo()))
            .ok_or(InterestRejection::Capacity)?;
        let retention_radius = load_radius
            .checked_add(u64::from(extra))
            .ok_or(InterestRejection::Capacity)?;
        let approval = InterestApproval::from_request(id, request, radius, extra)
            .map_err(|_| InterestRejection::InvalidRequest)?;
        Ok(Self {
            approval,
            load: ChunkRange::around(request.center(), load_radius),
            retention: ChunkRange::around(request.center(), retention_radius),
        })
    }

    fn check_capacity(
        &self,
        previous: Option<&Subscription>,
        limits: SessionLimits,
    ) -> Result<(), InterestRejection> {
        let count = self
            .load
            .bounded_len(limits.held_chunks_per_subscription.get())
            .ok_or(InterestRejection::Capacity)?;
        let (maintenance, required) = previous.map_or((0, 0), |subscription| {
            subscription.reconciliation.input_commitments()
        });
        let capacity = self.approval.capacity();
        // 完整 M 可能在同一切点全部变化，必要更新保持原子；初发窗口不能降低此安全界。
        // 每组最多一个在途批，Installed 后才冻结下一批，因此 staged 的峰值取最大值。
        let maintenance = count.max(maintenance);
        let required = maintenance.max(required);
        if u64::try_from(maintenance)
            .ok()
            .is_none_or(|count| count > capacity.maintenance_chunks())
            || u64::try_from(required)
                .ok()
                .is_none_or(|count| count > capacity.required_per_batch())
            || u64::try_from(required)
                .ok()
                .is_none_or(|count| count > capacity.staged_chunks())
        {
            return Err(InterestRejection::Capacity);
        }
        Ok(())
    }
}

impl Session {
    pub(super) fn interest_control<G: Generator + 'static>(
        &mut self,
        control: &ClientControl,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let (id, request, subscribe) = match *control {
            ClientControl::Subscribe {
                subscription,
                request,
            } => (subscription, Some(request), true),
            ClientControl::UpdateInterest {
                subscription,
                request,
            } => (subscription, Some(request), false),
            ClientControl::Cancel(id) | ClientControl::Resync(id) => (id, None, false),
            _ => return Err(DisconnectReason::InvalidRequest),
        };
        if id.session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        let serial = id.serial().get();
        let Some(request) = request else {
            self.remove_subscription(id, residency, limits, now)?;
            self.latest_serial = self.latest_serial.max(serial);
            return Ok(());
        };
        if let Some(state) = self.interests.get_mut(&serial) {
            match request.version().cmp(&state.request.version()) {
                std::cmp::Ordering::Less => return Ok(()),
                std::cmp::Ordering::Equal => {
                    let response = if request == state.request {
                        state.result
                    } else {
                        response(
                            id,
                            request,
                            InterestOutcome::Rejected(InterestRejection::VersionConflict),
                            state.result.approved(),
                        )?
                    };
                    state.pending = Some(Box::new(response));
                    return Ok(());
                }
                std::cmp::Ordering::Greater => {}
            }
        } else {
            if serial <= self.latest_serial {
                return Ok(());
            }
            if !subscribe {
                return Err(DisconnectReason::InvalidRequest);
            }
            // 首次拒绝也占此槽，拒绝流量与批准流量共用同一个生命周期数量上限。
            if self.interests.len() >= limits.subscriptions_per_connection.get() {
                return Err(DisconnectReason::Capacity);
            }
        }
        self.cache.seal(now)?;
        let approved = self
            .interests
            .get(&serial)
            .and_then(|state| state.result.approved());
        let attempt = self.approve(id, request, residency, *next_interest, limits);
        let result = match attempt {
            Ok((range, interest, accepted)) => {
                // world 已完成全部受检接纳，此后只有无失败的本地事实发布。
                let load = VoxelBox::from(&range.load);
                let retention = VoxelBox::from(&range.retention);
                if let Some(subscription) = self.subscriptions.get_mut(&serial) {
                    subscription
                        .reconciliation
                        .change_range(Some(&subscription.range), &range.load);
                    subscription.load = load;
                    subscription.retention = retention;
                    subscription.priority = request.priority();
                    subscription.range = range.load;
                } else {
                    *next_interest = interest.0;
                    let mut reconciliation = Reconciliation::new();
                    reconciliation.change_range(None, &range.load);
                    self.subscriptions.insert(
                        serial,
                        Subscription {
                            id,
                            interest,
                            load,
                            retention,
                            priority: request.priority(),
                            range: range.load,
                            reconciliation,
                            delivery: None,
                            preparation: None,
                            audit_at: None,
                            retiring: false,
                        },
                    );
                }
                accepted
            }
            Err(reason) => response(id, request, InterestOutcome::Rejected(reason), approved)?,
        };
        self.interests
            .insert(serial, InterestState::new(request, result));
        self.latest_serial = self.latest_serial.max(serial);
        Ok(())
    }

    fn approve<G: Generator + 'static>(
        &self,
        id: SubscriptionId,
        request: InterestRequest,
        residency: &mut Residency<G>,
        next_interest: u64,
        limits: SessionLimits,
    ) -> Result<(ApprovedRange, InterestId, InterestResponse), InterestRejection> {
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.id().subscription() == id && !audit.accepts_facts())
        {
            return Err(InterestRejection::InvalidRequest);
        }
        let previous = self.subscriptions.get(&id.serial().get());
        if previous.is_some_and(|subscription| subscription.retiring) {
            return Err(InterestRejection::InvalidRequest);
        }
        let range = ApprovedRange::prepare(id, request, limits.interest)?;
        range.check_capacity(previous, limits)?;
        let interest = match previous {
            Some(previous) => previous.interest,
            None => InterestId(
                next_interest
                    .checked_add(1)
                    .ok_or(InterestRejection::Capacity)?,
            ),
        };
        // 响应也在 world 变更前构造并校验；固定槽不依赖传输接纳。
        let accepted =
            InterestResponse::new(id, request, InterestOutcome::Accepted, Some(range.approval))
                .map_err(|_| InterestRejection::InvalidRequest)?;
        residency
            .set_interest(
                interest,
                VoxelBox::from(&range.load),
                VoxelBox::from(&range.retention),
                request.priority(),
                InterestOrder::DistanceFrom(request.center()),
            )
            .map_err(|error| match error {
                ResidencyError::InterestBudget { .. } | ResidencyError::ResidencyBudget { .. } => {
                    InterestRejection::Capacity
                }
                _ => InterestRejection::InvalidRequest,
            })?;
        Ok((range, interest, accepted))
    }

    fn remove_subscription<G: Generator + 'static>(
        &mut self,
        id: SubscriptionId,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        if let Some(audit) = &mut self.audit
            && audit.id().subscription() == id
        {
            audit.check_deadline(now, limits.audit)?;
        }
        if self.draining_audit == Some(id) {
            self.draining_audit = None;
        }
        self.interests.remove(&id.serial().get());
        if let Some(previous) = self.subscriptions.remove(&id.serial().get()) {
            residency.remove_interest(previous.interest);
        }
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.id().subscription() == id && !audit.announced())
        {
            self.audit = None;
        } else if let Some(audit) = &mut self.audit
            && audit.id().subscription() == id
        {
            audit.removed(now);
        }
        Ok(())
    }
}

#[cfg(test)]
impl Session {
    /// 通用范围状态机夹具，直接装配领域范围；观察协议接纳测试使用真实控制入口。
    pub(crate) fn fixture_range<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        id: SubscriptionId,
        load: VoxelBox,
        retention: VoxelBox,
        priority: u8,
    ) {
        self.cache.seal(Instant::now()).unwrap();
        let serial = id.serial().get();
        let version = self
            .interests
            .get(&serial)
            .map_or(1, |state| state.request.version().get().get() + 1);
        let template = crate::tests::support::request(load, priority, version);
        let count = u64::try_from(ChunkRange::from_box(load).bounded_len(usize::MAX).unwrap())
            .unwrap()
            .max(128);
        let request = InterestRequest::new(
            template.version(),
            template.center(),
            template.display_radius(),
            0,
            0,
            priority,
            net::InterestCapacity::new(count, count, count),
        );
        let approval =
            InterestApproval::from_request(id, request, request.display_radius(), 0).unwrap();
        let interest = self
            .subscriptions
            .get(&serial)
            .map_or(InterestId(serial), |subscription| subscription.interest);
        residency
            .set_interest(
                interest,
                load,
                retention,
                priority,
                InterestOrder::DistanceFrom(request.center()),
            )
            .unwrap();
        let range = ChunkRange::from_box(load);
        if let Some(subscription) = self.subscriptions.get_mut(&serial) {
            subscription
                .reconciliation
                .change_range(Some(&subscription.range), &range);
            subscription.load = load;
            subscription.retention = retention;
            subscription.priority = priority;
            subscription.range = range;
        } else {
            let mut reconciliation = Reconciliation::new();
            reconciliation.change_range(None, &range);
            self.subscriptions.insert(
                serial,
                Subscription {
                    id,
                    interest,
                    load,
                    retention,
                    priority,
                    range,
                    reconciliation,
                    delivery: None,
                    preparation: None,
                    audit_at: None,
                    retiring: false,
                },
            );
        }
        let result =
            InterestResponse::new(id, request, InterestOutcome::Accepted, Some(approval)).unwrap();
        self.interests.insert(
            serial,
            InterestState {
                request,
                result,
                pending: None,
            },
        );
        self.latest_serial = self.latest_serial.max(serial);
    }
}

fn response(
    id: SubscriptionId,
    request: InterestRequest,
    outcome: InterestOutcome,
    approved: Option<InterestApproval>,
) -> Result<InterestResponse, DisconnectReason> {
    InterestResponse::new(id, request, outcome, approved)
        .map_err(|_| DisconnectReason::DeliveryInvariant("兴趣结果与当前批准关系不一致"))
}
