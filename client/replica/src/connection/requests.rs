use std::{sync::Arc, time::Instant};

use net::{AuditStop, InterestApproval, SubscriptionId};
use space::ChunkKey;

use super::{
    interest::{Interest, InterestState},
    prediction::Prediction,
    session::{ClientSession, ConnectionStatus, Group, Retirement},
};
use crate::{ClientError, ClientFault, ExitPolicy, GroupId, Replica, facts::Fact};

impl ClientSession {
    /// 设置本组最新的中心、显示半径、必需输入边带、额外保留半径与优先级。
    ///
    /// 三项半径均以 Chunk 为单位；较小优先级值先调度。控制队列满时保留期望事实，反复移动
    /// 只替换该组最新需求，不丢失其他组的需求；
    /// 实际发送时才分配订阅内递增版本，并从会话的 `ReplicaLimits` 声明客户端能力。
    /// 返回身份表示本次接纳的生命周期，而非就绪凭证。审计退役期间返回 `AuditRetiring`，
    /// 调用方须保留重试义务。
    ///
    /// # Errors
    ///
    /// 连接结束、新组超预算、订阅身份或需求版本耗尽时拒绝，不改变已接纳需求与批准。
    pub fn request(
        &mut self,
        id: GroupId,
        center: ChunkKey,
        display_radius: u32,
        required_input_halo: u32,
        retention_extra: u32,
        priority: u8,
    ) -> Result<SubscriptionId, ClientError> {
        self.request_with_interest(
            id,
            Interest {
                center,
                display_radius,
                required_input_halo,
                retention_extra,
                priority,
            },
        )
    }

    fn request_with_interest(
        &mut self,
        id: GroupId,
        desired: Interest,
    ) -> Result<SubscriptionId, ClientError> {
        if self.status() != ConnectionStatus::Online {
            return Err(ClientError::ConnectionClosed);
        }
        if let Some(group) = self.groups.get_mut(&id) {
            if group.audit_retiring {
                return Err(ClientError::AuditRetiring);
            }
            if group.desired.is_some() {
                if group.desired == Some(desired) {
                    return Ok(group.replica.subscription());
                }
                if group.interest.last_request.is_some() && group.interest.next_version.is_none() {
                    return Err(ClientError::InterestVersionExhausted);
                }
                group.desired = Some(desired);
                return Ok(group.replica.subscription());
            }
        } else if self.groups.len() == self.limits.groups.get() {
            return Err(ClientError::GroupLimit);
        }
        let subscription = self.allocate().ok_or(ClientError::CounterExhausted)?;
        if let Some(group) = self.groups.get_mut(&id) {
            group
                .replica
                .restart(subscription)
                .map_err(ClientError::Replica)?;
            group.desired = Some(desired);
            group.interest.restart();
            group.retirement = Retirement::None;
        } else {
            self.groups.insert(
                id,
                Group {
                    replica: Replica::new(
                        self.run,
                        Arc::clone(&self.content),
                        subscription,
                        self.limits.replica,
                    ),
                    desired: Some(desired),
                    sent: None,
                    interest: InterestState::new(),
                    retirement: Retirement::None,
                    attempts: 0,
                    audit_retiring: false,
                    prediction: Prediction::default(),
                },
            );
        }
        Ok(subscription)
    }

    /// 明确重试本组最近发送的相同偏好，以新的尝试版本表达。
    ///
    /// 重复调用在控制背压期间合并为一个待发送义务；版本仅在传输接纳新请求后消耗。
    /// 尚未发送首个请求时无需额外义务，首发仍会按版本一执行。普通 `request` 对同偏好持续合并，
    /// 不会隐式触发重试。
    ///
    /// # Errors
    ///
    /// 连接已关闭、本组没有当前需求或订阅内需求版本耗尽时拒绝，保留现有批准和重试状态。
    pub fn retry_interest(&mut self, id: GroupId) -> Result<(), ClientError> {
        if self.status() != ConnectionStatus::Online {
            return Err(ClientError::ConnectionClosed);
        }
        let Some(group) = self.groups.get_mut(&id) else {
            return Err(ClientError::InterestInactive);
        };
        if group.desired.is_none() {
            return Err(ClientError::InterestInactive);
        }
        if group.interest.last_request.is_none() || group.sent != Some(group.replica.subscription())
        {
            return Ok(());
        }
        if group.interest.retry_pending {
            return Ok(());
        }
        if group.interest.next_version.is_none() {
            return Err(ClientError::InterestVersionExhausted);
        }
        group.interest.retry_pending = true;
        Ok(())
    }

    /// 当前订阅的有效服务端批准；拒绝结果继续沿用已知成功批准。
    #[must_use]
    pub fn interest_approval(&self, id: GroupId) -> Option<InterestApproval> {
        self.groups.get(&id)?.interest.approval
    }

    /// 取消本组并作废候选，必要取消消息在控制背压下仍保持待发送。
    pub fn cancel(&mut self, id: GroupId) -> bool {
        let now = Instant::now();
        let audit_timed_out = self.audit.as_mut().is_some_and(|audit| {
            audit.group == Some(id) && audit.check_deadline(now, self.limits.audit).is_err()
        });
        if audit_timed_out {
            self.fail(ClientFault::AuditTimedOut);
            return self.groups.contains_key(&id);
        }
        let Some(group) = self.groups.get_mut(&id) else {
            return false;
        };
        group.replica.invalidate();
        group
            .prediction
            .clear(self.limits.replica.confirmed_chunks.get());
        group.desired = None;
        group.retirement = Retirement::Cancel;
        if let Some(audit) = &mut self.audit
            && audit.group == Some(id)
        {
            audit.stop(AuditStop::Cancelled, Instant::now());
            group.audit_retiring = true;
        }
        if group.sent.is_none() && !group.audit_retiring {
            self.groups.remove(&id);
        }
        true
    }

    /// 设置后续采用的范围退出载荷策略，缓存仍计入本组持有预算。
    pub fn set_exit_policy(&mut self, id: GroupId, policy: ExitPolicy) -> bool {
        let Some(group) = self.groups.get_mut(&id) else {
            return false;
        };
        group.replica.set_exit_policy(policy);
        true
    }

    /// 实际丢弃本组持有的载荷，不改变维护合同或世界观察切点。
    ///
    /// # Errors
    ///
    /// 连接结束、事实身份耗尽或待发事实容量不足时不丢弃任何载荷。
    pub fn discard(&mut self, id: GroupId, mut keys: Vec<ChunkKey>) -> Result<usize, ClientError> {
        if self.status() != ConnectionStatus::Online {
            return Err(ClientError::ConnectionClosed);
        }
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.group == Some(id))
        {
            return Err(ClientError::AuditFrozen);
        }
        let Some(group) = self.groups.get(&id) else {
            return Ok(0);
        };
        if group.desired.is_none()
            || group.sent != Some(group.replica.subscription())
            || group.replica.confirmed().subscription() != group.replica.subscription()
        {
            return Err(ClientError::InactiveGroup);
        }
        keys.sort_unstable_by_key(|key| (key.space().0, key.coords()));
        keys.dedup();
        keys.retain(|&key| {
            matches!(
                group.replica.confirmed().held_snapshot(key),
                voxel::Lookup::Known(_)
            )
        });
        if keys.is_empty() {
            return Ok(0);
        }
        let serial = self.next_fact.ok_or(ClientError::CounterExhausted)?;
        let count = keys.len();
        let fact = Fact::Discarded {
            subscription: group.replica.subscription(),
            keys: keys.clone().into_boxed_slice(),
        };
        self.facts.check(&fact, self.limits)?;
        if let Some(group) = self.groups.get_mut(&id) {
            group.replica.discard(&keys).map_err(ClientError::Replica)?;
            group.reconcile_prediction(&self.content, self.limits.replica.confirmed_chunks.get());
        }
        self.facts.push(serial, fact);
        self.next_fact = serial.checked_add(1);
        Ok(count)
    }
}
