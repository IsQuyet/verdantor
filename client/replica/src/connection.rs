use std::{collections::BTreeMap, num::NonZeroU64, sync::Arc, time::Instant};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use net::{
    AuditId, AuditOutcome, AuditStop, ClientControl, ClientTransport, InterestApproval,
    InterestCapacity, InterestRequest, InterestResponse, InterestVersion, ReceiveError,
    SendRejected, ServerControl, SessionId, SubscriptionId,
};
use space::ChunkKey;
use world_state::WorldRun;

use crate::{
    AdoptOutcome, CacheError, CachedChunks, ClientError, ClientFault, ClientLimits, ExitPolicy,
    GroupId, PreparedBatch, Replica, ReplicaError, SyncState, ViewChanges,
    audit::ClientAudit,
    cache::CacheExchange,
    facts::{Fact, Facts},
};

/// 连接生命周期状态，数据完整性仍由各组副本表达。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionStatus {
    /// 可以继续接收与提交需求。
    Online,
    /// 对端或调用方已经关闭连接。
    Disconnected,
    /// 无法继续保持同步合同。
    Failed(ClientFault),
}

enum Link {
    Online(Box<dyn ClientTransport + Send + Sync>),
    Disconnected,
    Failed(ClientFault),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Interest {
    center: ChunkKey,
    display_radius: u32,
    required_input_halo: u32,
    retention_extra: u32,
    priority: u8,
}

impl Interest {
    fn request(self, version: InterestVersion, capacity: InterestCapacity) -> InterestRequest {
        InterestRequest::new(
            version,
            self.center,
            self.display_radius,
            self.required_input_halo,
            self.retention_extra,
            self.priority,
            capacity,
        )
    }

    fn matches_request(self, request: InterestRequest) -> bool {
        self.center == request.center()
            && self.display_radius == request.display_radius()
            && self.required_input_halo == request.required_input_halo()
            && self.retention_extra == request.retention_extra()
            && self.priority == request.priority()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InterestState {
    next_version: Option<InterestVersion>,
    last_request: Option<InterestRequest>,
    processed_version: Option<InterestVersion>,
    approval: Option<InterestApproval>,
    retry_pending: bool,
}

impl InterestState {
    const fn new() -> Self {
        Self {
            next_version: Some(InterestVersion::new(NonZeroU64::MIN)),
            last_request: None,
            processed_version: None,
            approval: None,
            retry_pending: false,
        }
    }

    fn restart(&mut self) {
        *self = Self::new();
    }

    fn validate_approval(
        &self,
        subscription: SubscriptionId,
        incoming: InterestApproval,
        capacity: InterestCapacity,
    ) -> Result<(), ClientFault> {
        let Some(request) = self.last_request else {
            return Err(ClientFault::InterestProtocol);
        };
        if incoming.subscription() != subscription
            || incoming.capacity() != capacity
            || incoming.request_version() > request.version()
            || (incoming.request_version() == request.version() && incoming.request() != request)
            || self.approval.is_some_and(|current| {
                current.request_version() == incoming.request_version() && current != incoming
            })
        {
            return Err(ClientFault::InterestProtocol);
        }
        Ok(())
    }

    fn receive(
        &mut self,
        response: InterestResponse,
        capacity: InterestCapacity,
    ) -> Result<(), ClientFault> {
        let Some(request) = self.last_request else {
            return Err(ClientFault::InterestProtocol);
        };
        let processed = response.processed_version();
        if processed > request.version() {
            return Err(ClientFault::InterestProtocol);
        }
        if let Some(approval) = response.approved() {
            self.validate_approval(response.subscription(), approval, capacity)?;
        }
        if self
            .processed_version
            .is_some_and(|previous| processed <= previous)
        {
            return Ok(());
        }
        if let (Some(current), Some(incoming)) = (self.approval, response.approved())
            && incoming.request_version() < current.request_version()
        {
            return Err(ClientFault::InterestProtocol);
        }
        self.processed_version = Some(processed);
        if let Some(approved) = response.approved() {
            self.approval = Some(approved);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Retirement {
    None,
    Cancel,
    Resync,
    DeferredRestart,
    DeferredRecovery,
}

struct Group {
    replica: Replica,
    desired: Option<Interest>,
    sent: Option<SubscriptionId>,
    interest: InterestState,
    retirement: Retirement,
    attempts: usize,
    audit_retiring: bool,
}

/// 客户端连接与完整组的所有者，合并尚未发送的最新需求，不积累逐次移动命令。
///
/// 普通需求更新保持订阅和在途装配，每组只保留最新需求及已发送需求。
/// 显式取消和故障恢复才退役生命周期。跨组事务由服务端先建立共同边界，不能拆开确认。
#[derive(Resource)]
pub struct ClientSession {
    run: WorldRun,
    content: Arc<CompiledContent>,
    session: SessionId,
    next_serial: Option<NonZeroU64>,
    next_fact: Option<NonZeroU64>,
    limits: ClientLimits,
    interest_capacity: InterestCapacity,
    link: Link,
    groups: BTreeMap<GroupId, Group>,
    facts: Facts,
    cache: Option<CacheExchange>,
    audit: Option<ClientAudit>,
    latest_audit: u64,
    last_closed_audit: Option<(AuditId, AuditOutcome)>,
    send_class: u8,
    group_cursor: usize,
}

impl ClientSession {
    /// 接入已建立的连接，不创建权威世界、生成器或隐藏的 I/O 线程。
    ///
    /// # Errors
    ///
    /// 单连接接收对象 E 与解码构造暂态 D 的上界无法表示时拒绝配置。失败时传输会随调用
    /// 结束释放，接收入口不会被调用。
    pub fn new(
        run: WorldRun,
        content: Arc<CompiledContent>,
        session: SessionId,
        limits: ClientLimits,
        transport: impl ClientTransport + Send + Sync + 'static,
    ) -> Result<Self, ClientError> {
        limits
            .receive
            .checked_max_bytes()
            .ok_or(ClientError::InvalidReceiveLimits)?;
        let interest_capacity = InterestCapacity::new(
            u64::try_from(limits.replica.confirmed_chunks.get())
                .map_err(|_| ClientError::InterestRangeOverflow)?,
            u64::try_from(limits.replica.chunks_per_batch.get())
                .map_err(|_| ClientError::InterestRangeOverflow)?,
            u64::try_from(limits.replica.staged_chunks.get())
                .map_err(|_| ClientError::InterestRangeOverflow)?,
        );
        Ok(Self {
            run,
            content,
            session,
            next_serial: Some(NonZeroU64::MIN),
            next_fact: Some(NonZeroU64::MIN),
            limits,
            interest_capacity,
            link: Link::Online(Box::new(transport)),
            groups: BTreeMap::new(),
            facts: Facts::default(),
            cache: None,
            audit: None,
            latest_audit: 0,
            last_closed_audit: None,
            send_class: 0,
            group_cursor: 0,
        })
    }

    /// 在首次请求前移交候选缓存，随后需求可以合并，但报价完成前暂缓发送订阅。
    ///
    /// 缓存仅按内容提示供给，本连接仍须验证每个当前冻结目标并整批采用。
    ///
    /// # Errors
    ///
    /// 连接结束、已经请求或报价、世界或内容解释不符、计数不可表示时，返回原因和
    /// 完整原缓存。失败不修改连接或候选目录。
    pub fn import_cache(
        &mut self,
        cache: CachedChunks,
    ) -> Result<(), (CacheError, Box<CachedChunks>)> {
        let error = if self.status() != ConnectionStatus::Online {
            Some(CacheError::ConnectionClosed)
        } else if self.cache.is_some() || self.next_serial != Some(NonZeroU64::MIN) {
            Some(CacheError::AlreadyActive)
        } else if !cache.compatible(self.run.world, self.content.id()) {
            Some(CacheError::SourceMismatch)
        } else {
            None
        };
        if let Some(error) = error {
            return Err((error, Box::new(cache)));
        }
        let Ok(entries) = u64::try_from(cache.len()) else {
            return Err((CacheError::Capacity, Box::new(cache)));
        };
        self.cache = Some(CacheExchange::new(cache, entries));
        Ok(())
    }

    /// 本连接的会话身份，连接结束后保持不变。
    #[must_use]
    pub const fn id(&self) -> SessionId {
        self.session
    }

    /// 当前连接状态。
    #[must_use]
    pub const fn status(&self) -> ConnectionStatus {
        match self.link {
            Link::Online(_) => ConnectionStatus::Online,
            Link::Disconnected => ConnectionStatus::Disconnected,
            Link::Failed(fault) => ConnectionStatus::Failed(fault),
        }
    }

    fn fact_prefix(&self) -> Option<NonZeroU64> {
        match self.next_fact {
            Some(next) => NonZeroU64::new(next.get() - 1),
            None => Some(NonZeroU64::MAX),
        }
    }

    fn allocate(&mut self) -> Option<SubscriptionId> {
        let serial = self.next_serial?;
        self.next_serial = serial.checked_add(1);
        Some(SubscriptionId::new(self.session, serial))
    }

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
        }
        self.facts.push(serial, fact);
        self.next_fact = serial.checked_add(1);
        Ok(count)
    }

    /// 取得本组只读副本，重订阅等待时仍可读到此前完整确认状态。
    #[must_use]
    pub fn replica(&self, id: GroupId) -> Option<&Replica> {
        self.groups.get(&id).map(|group| &group.replica)
    }

    /// 向本组的唯一消费方交接确认视图变化，取走后由消费方保留未完成义务。
    pub fn take_changes(&mut self, id: GroupId) -> Option<ViewChanges> {
        self.groups.get_mut(&id)?.replica.take_changes()
    }

    /// 当前仍占目录容量的组，包含等待服务端取消的组。
    pub fn group_ids(&self) -> impl Iterator<Item = GroupId> + '_ {
        self.groups.keys().copied()
    }

    /// 当前组数，不包含已经完成取消的组。
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// 应用层在采用阶段为本组准备候选，不在接收阶段自动发布。
    ///
    /// 上次采用回执尚未交给传输时暂不准备下一批，其他丢弃事实由连接有界排队。
    ///
    /// # Errors
    ///
    /// 完整性、容量或时间错误时保留旧视图，连接层按故障性质恢复或结束连接。
    pub fn prepare(
        &mut self,
        id: GroupId,
        now: Instant,
    ) -> Result<Option<PreparedBatch>, ReplicaError> {
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.group == Some(id))
        {
            return Ok(None);
        }
        let result = self.groups.get_mut(&id).map_or(Ok(None), |group| {
            if self.facts.installed(group.replica.subscription()) {
                Ok(None)
            } else {
                group.replica.prepare(now)
            }
        });
        if let Err(error) = result {
            self.handle_error(id, error);
        }
        result
    }

    /// 应用层配套交互状态准备完成后，在独占采用阶段发布整组候选。
    ///
    /// 仅成功采用登记安装回执，待发送事实保留到传输接纳，先于该订阅的退役消息发送。
    ///
    /// # Errors
    ///
    /// 事实容量或身份不足时返回 FactCapacity，不发布且可重新准备候选。
    /// 事实预检通过后，失效凭证返回 Stale。候选超时则安排重新同步。
    pub fn adopt(
        &mut self,
        id: GroupId,
        candidate: PreparedBatch,
        now: Instant,
    ) -> Result<AdoptOutcome, ReplicaError> {
        #[cfg(feature = "profiling")]
        let profile_batch = candidate.id();
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replica.group.adopt",
            group = ?id,
            subscription = ?profile_batch.subscription(),
            batch = ?profile_batch,
        )
        .entered();
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.group == Some(id))
        {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", group = ?id, subscription = ?profile_batch.subscription(), batch = ?profile_batch, outcome = "audit_frozen", "replica.group.adopt.result");
            return Ok(AdoptOutcome::Stale);
        }
        let fact = Fact::Installed {
            batch: candidate.id(),
            discarded: candidate.discarded.clone(),
        };
        let Some(serial) = self.next_fact else {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", group = ?id, subscription = ?profile_batch.subscription(), batch = ?profile_batch, outcome = "installed_fact_identity_exhausted", "replica.group.adopt.result");
            return Err(ReplicaError::FactCapacity);
        };
        if self.facts.check(&fact, self.limits).is_err() {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", group = ?id, subscription = ?profile_batch.subscription(), batch = ?profile_batch, outcome = "installed_fact_capacity_blocked", "replica.group.adopt.result");
            return Err(ReplicaError::FactCapacity);
        }
        let result = if let Some(group) = self.groups.get_mut(&id) {
            group.replica.adopt(candidate, now)
        } else {
            Ok(AdoptOutcome::Stale)
        };
        match result {
            Ok(AdoptOutcome::Applied(_)) => {
                self.facts.push(serial, fact);
                self.next_fact = serial.checked_add(1);
                if let Some(group) = self.groups.get_mut(&id) {
                    group.attempts = 0;
                }
            }
            Err(error) => self.handle_error(id, error),
            Ok(AdoptOutcome::Stale) => {}
        }
        #[cfg(feature = "profiling")]
        tracing::info!(
            target: "verdantor::profiling",
            group = ?id,
            subscription = ?profile_batch.subscription(),
            batch = ?profile_batch,
            result = ?result,
            fact_serial = serial.get(),
            "replica.group.adopt.result",
        );
        result
    }

    /// 关闭连接并作废所有在途组，保留最后完整视图供断线表现使用。
    pub fn disconnect(&mut self) {
        if !matches!(self.link, Link::Failed(_)) {
            self.link = Link::Disconnected;
        }
        for group in self.groups.values_mut() {
            group.replica.invalidate();
        }
    }

    fn fail(&mut self, fault: ClientFault) {
        self.link = Link::Failed(fault);
        for group in self.groups.values_mut() {
            group.replica.invalidate();
        }
    }

    fn handle_error(&mut self, id: GroupId, error: ReplicaError) {
        if !matches!(
            error,
            ReplicaError::BaseMismatch
                | ReplicaError::Capacity
                | ReplicaError::TimedOut
                | ReplicaError::FactCapacity
        ) {
            self.fail(ClientFault::Replica { group: id, error });
        }
    }

    fn group_for(&self, subscription: SubscriptionId) -> Option<GroupId> {
        self.groups.iter().find_map(|(&id, group)| {
            (group.desired.is_some()
                && group.sent == Some(subscription)
                && group.replica.subscription() == subscription)
                .then_some(id)
        })
    }

    fn validate_manifest_approval(
        &self,
        subscription: SubscriptionId,
        approval: InterestApproval,
    ) -> Result<(), ClientFault> {
        let Some(id) = self.group_for(subscription) else {
            return Ok(());
        };
        let group = self.groups.get(&id).ok_or(ClientFault::InterestProtocol)?;
        group
            .interest
            .validate_approval(subscription, approval, self.interest_capacity)
    }

    fn receive_control(&mut self, control: ServerControl, now: Instant) -> Result<(), ClientFault> {
        match control {
            ServerControl::InterestResult(response) => {
                let response = *response;
                if let Some(id) = self.group_for(response.subscription())
                    && let Some(group) = self.groups.get_mut(&id)
                {
                    group.interest.receive(response, self.interest_capacity)?;
                }
                Ok(())
            }
            ServerControl::CacheRead { offset, credit } => self
                .cache
                .as_mut()
                .ok_or(ClientFault::CacheProtocol)?
                .read(offset, credit, now),
            ServerControl::CacheReady { accepted } => self
                .cache
                .as_mut()
                .ok_or(ClientFault::CacheProtocol)?
                .finish(accepted, now),
            ServerControl::CachedTarget { batch, target } => {
                if let Some(id) = self.group_for(batch.subscription()) {
                    let cached = self
                        .cache
                        .as_ref()
                        .and_then(|cache| cache.get(target.key()));
                    let result = self
                        .groups
                        .get_mut(&id)
                        .map(|group| group.replica.receive_cached(batch, *target, cached, now));
                    if let Some(Err(error)) = result {
                        self.handle_error(id, error);
                    }
                }
                Ok(())
            }
            ServerControl::AuditBegin { round, boundary } => self.begin_audit(round, boundary, now),
            ServerControl::AuditRead {
                round,
                offset,
                credit,
            } => self.receive_audit_read(round, offset, credit, now),
            ServerControl::AuditFinish { round, outcome } => {
                if self.last_closed_audit == Some((round, outcome)) {
                    return Ok(());
                }
                let audit = self
                    .audit
                    .as_mut()
                    .filter(|audit| audit.round == round)
                    .ok_or(ClientFault::AuditProtocol)?;
                audit.finish(outcome, now, self.limits.audit)
            }
            ServerControl::AuditClosed { round, outcome } => {
                if self.last_closed_audit == Some((round, outcome)) {
                    return Ok(());
                }
                let audit = self
                    .audit
                    .as_mut()
                    .filter(|audit| audit.round == round)
                    .ok_or(ClientFault::AuditProtocol)?;
                audit.closed(outcome, now, self.limits.audit)?;
                self.last_closed_audit = Some((round, outcome));
                self.audit = None;
                Ok(())
            }
            control => {
                let subscription = match &control {
                    ServerControl::Manifest(manifest) => manifest.id().subscription(),
                    ServerControl::Cancelled(batch) => batch.subscription(),
                    _ => return Err(ClientFault::AuditProtocol),
                };
                if let Some(id) = self.group_for(subscription) {
                    if let ServerControl::Manifest(manifest) = &control {
                        self.validate_manifest_approval(subscription, manifest.approval())?;
                    }
                    let result = self
                        .groups
                        .get_mut(&id)
                        .map(|group| group.replica.receive_control(control, now));
                    if let Some(Err(error)) = result {
                        self.handle_error(id, error);
                    }
                }
                Ok(())
            }
        }
    }

    fn receive_audit_read(
        &mut self,
        round: AuditId,
        offset: u64,
        credit: std::num::NonZeroU32,
        now: Instant,
    ) -> Result<(), ClientFault> {
        if self
            .last_closed_audit
            .is_some_and(|(closed, _)| closed == round)
        {
            return Ok(());
        }
        let audit = self
            .audit
            .as_mut()
            .filter(|audit| audit.round == round)
            .ok_or(ClientFault::AuditProtocol)?;
        audit.read(offset, credit, self.limits.audit, now)
    }

    fn begin_audit(
        &mut self,
        round: AuditId,
        boundary: net::HoldingBoundary,
        now: Instant,
    ) -> Result<(), ClientFault> {
        if round.subscription().session() != self.session
            || boundary.batch().subscription() != round.subscription()
        {
            return Err(ClientFault::AuditProtocol);
        }
        if let Some(audit) = &self.audit {
            return if audit.round == round && audit.boundary() == boundary {
                Ok(())
            } else {
                Err(ClientFault::AuditProtocol)
            };
        }
        if round.serial().get() <= self.latest_audit {
            return Err(ClientFault::AuditProtocol);
        }
        self.latest_audit = round.serial().get();
        let group_id = self
            .groups
            .iter()
            .find_map(|(&id, group)| (group.sent == Some(round.subscription())).then_some(id));
        let mut audit = ClientAudit::new(round, group_id, boundary, now);
        if let Some(id) = group_id {
            let group = self.groups.get_mut(&id).ok_or(ClientFault::AuditProtocol)?;
            group.replica.freeze_candidates();
            if group.desired.is_none() {
                group.audit_retiring = true;
                audit.stop(AuditStop::Cancelled, now);
            } else if group.replica.subscription() != round.subscription() {
                group.audit_retiring = true;
                group.retirement = Retirement::DeferredRestart;
                audit.stop(AuditStop::Cancelled, now);
            } else if group.replica.state() == SyncState::NeedsResync {
                group.audit_retiring = true;
                group.retirement = Retirement::DeferredRecovery;
                audit.stop(AuditStop::Recovering, now);
            } else {
                audit.begin(
                    self.content.id(),
                    group.replica.confirmed(),
                    self.limits.replica,
                    self.limits.audit,
                    now,
                );
            }
        } else {
            audit.stop(AuditStop::Cancelled, now);
        }
        self.audit = Some(audit);
        Ok(())
    }

    pub(crate) fn receive(&mut self, now: Instant) {
        for _ in 0..self.limits.receive_control.get() {
            let incoming = match &mut self.link {
                Link::Online(transport) => transport.try_receive_control(self.limits.receive),
                _ => return,
            };
            match incoming {
                Ok(control) => {
                    if let Err(fault) = self.receive_control(control, now) {
                        self.fail(fault);
                        return;
                    }
                }
                Err(ReceiveError::Empty) => break,
                Err(ReceiveError::Disconnected) => {
                    self.disconnect();
                    return;
                }
                Err(ReceiveError::TooLarge) => {
                    self.fail(ClientFault::MessageTooLarge);
                    return;
                }
            }
        }
        for _ in 0..self.limits.receive_chunks.get() {
            let incoming = match &mut self.link {
                Link::Online(transport) => transport.try_receive_chunk(self.limits.receive),
                _ => return,
            };
            match incoming {
                Ok(result) => {
                    if let Some(id) = self.group_for(result.batch.subscription())
                        && let Some(group) = self.groups.get_mut(&id)
                        && let Err(error) = group.replica.receive_chunk(result, now)
                    {
                        self.handle_error(id, error);
                    }
                }
                Err(ReceiveError::Empty) => break,
                Err(ReceiveError::Disconnected) => {
                    self.disconnect();
                    return;
                }
                Err(ReceiveError::TooLarge) => {
                    self.fail(ClientFault::MessageTooLarge);
                    return;
                }
            }
        }
        for group in self.groups.values_mut() {
            group.replica.expire(now);
        }
    }

    fn recover(&mut self, now: Instant) -> Result<(), ClientFault> {
        let failed: Vec<_> = self
            .groups
            .iter()
            .filter_map(|(&id, group)| {
                (group.desired.is_some()
                    && group.replica.state() == SyncState::NeedsResync
                    && group.retirement != Retirement::DeferredRecovery)
                    .then_some(id)
            })
            .collect();
        for id in failed {
            if let Some(audit) = &mut self.audit
                && audit.group == Some(id)
            {
                audit.check_deadline(now, self.limits.audit)?;
                audit.stop(AuditStop::Recovering, now);
                if let Some(group) = self.groups.get_mut(&id) {
                    group.audit_retiring = true;
                    group.retirement = Retirement::DeferredRecovery;
                }
                continue;
            }
            if self
                .groups
                .get(&id)
                .is_some_and(|group| group.attempts >= self.limits.resync_attempts.get())
            {
                return Err(ClientFault::ResyncLimit { group: id });
            }
            let subscription = self.allocate().ok_or(ClientFault::CounterExhausted)?;
            if let Some(group) = self.groups.get_mut(&id) {
                group
                    .replica
                    .restart(subscription)
                    .map_err(|error| ClientFault::Replica { group: id, error })?;
                group.interest.restart();
                group.attempts += 1;
                group.retirement = Retirement::Resync;
            }
        }
        Ok(())
    }

    pub(crate) fn send(&mut self) {
        if self.status() != ConnectionStatus::Online {
            if self.audit.as_mut().is_some_and(|audit| {
                audit.retire_disconnected(self.limits.audit.entries_per_tick.get())
            }) {
                self.audit = None;
            }
            if self
                .cache
                .as_mut()
                .is_some_and(CacheExchange::retire_disconnected)
            {
                self.cache = None;
            }
            return;
        }
        let now = Instant::now();
        let result = self.recover(now).and_then(|()| {
            if let Some(cache) = &mut self.cache {
                cache.advance(now)?;
            }
            let through = self.fact_prefix();
            if let Some(audit) = &mut self.audit {
                audit.advance(now, self.limits.audit, through, &mut self.facts)?;
            }
            self.send_latest()
        });
        match result {
            Err(fault) => self.fail(fault),
            Ok(()) if self.status() == ConnectionStatus::Disconnected => self.disconnect(),
            Ok(()) => {}
        }
    }

    fn send_latest(&mut self) -> Result<(), ClientFault> {
        if self.cache.as_ref().is_some_and(|cache| !cache.ready()) {
            self.send_cache()?;
            return Ok(());
        }
        let mut sent = 0;
        let mut idle = 0;
        while sent < self.limits.send_control.get() && idle < 3 {
            let class = self.send_class;
            let progress = match class {
                0 => self.send_fact(Instant::now())?,
                1 => self.send_page(Instant::now())?,
                _ => self.send_group_control()?,
            };
            match progress {
                SendProgress::Sent => {
                    self.send_class = (class + 1) % 3;
                    sent += 1;
                    idle = 0;
                }
                SendProgress::Idle => {
                    self.send_class = (class + 1) % 3;
                    idle += 1;
                }
                // 字节背压保留本类的服务责任，后到小消息不能抢走正在积累的空间。
                SendProgress::Blocked => break,
            }
        }
        Ok(())
    }

    fn send_cache(&mut self) -> Result<(), ClientFault> {
        let Some(cache) = &mut self.cache else {
            return Ok(());
        };
        let now = Instant::now();
        let Some((control, sent)) = cache.take_control(now)? else {
            return Ok(());
        };
        let Link::Online(transport) = &mut self.link else {
            cache.return_control(control);
            return Ok(());
        };
        match transport.try_send(control) {
            Ok(()) => cache.control_sent(sent, now),
            Err(SendRejected::Full(control)) => {
                cache.return_control(control);
                Ok(())
            }
            Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => {
                self.link = Link::Disconnected;
                Ok(())
            }
        }
    }

    fn send_fact(&mut self, now: Instant) -> Result<SendProgress, ClientFault> {
        if self.facts.front().is_none() {
            return Ok(SendProgress::Idle);
        }
        if let Some(audit) = &mut self.audit {
            audit.check_deadline(now, self.limits.audit)?;
        }
        if let Some(crate::facts::QueuedFact::Barrier(barrier)) = self.facts.front() {
            let (round, frozen) = match barrier {
                crate::facts::AuditBarrier::Frozen { round, .. } => (*round, true),
                crate::facts::AuditBarrier::Ended { round, .. } => (*round, false),
            };
            let audit = self
                .audit
                .as_ref()
                .filter(|audit| audit.round == round)
                .ok_or(ClientFault::AuditProtocol)?;
            if frozen && !audit.can_send_frozen() {
                self.facts.pop();
                return Ok(SendProgress::Sent);
            }
        }
        let Some(pending) = self.facts.front() else {
            return Ok(SendProgress::Idle);
        };
        let control = pending.control();
        #[cfg(feature = "profiling")]
        let installed_receipt = match &control {
            ClientControl::Installed { fact, batch, .. } => Some((*fact, *batch)),
            _ => None,
        };
        #[cfg(feature = "profiling")]
        let _installed_span = installed_receipt.map(|(fact, batch)| {
            tracing::info_span!(
                target: "verdantor::profiling",
                "replica.installed.send",
                subscription = ?batch.subscription(),
                batch = ?batch,
                fact_serial = fact.get(),
            )
            .entered()
        });
        let barrier = matches!(
            control,
            ClientControl::AuditFrozen { .. } | ClientControl::AuditEnded { .. }
        );
        let notification = barrier.then(|| control.clone());
        let sent = match send_one(&mut self.link, control) {
            Ok(sent) => sent,
            Err(error) => {
                #[cfg(feature = "profiling")]
                if let Some((fact, batch)) = installed_receipt {
                    tracing::info!(
                        target: "verdantor::profiling",
                        subscription = ?batch.subscription(),
                        batch = ?batch,
                        fact_serial = fact.get(),
                        outcome = "message_too_large",
                        "replica.installed.send.result",
                    );
                }
                return Err(error);
            }
        };
        if !sent {
            #[cfg(feature = "profiling")]
            if let Some((fact, batch)) = installed_receipt {
                tracing::info!(
                    target: "verdantor::profiling",
                    subscription = ?batch.subscription(),
                    batch = ?batch,
                    fact_serial = fact.get(),
                    outcome = if self.status() == ConnectionStatus::Online {
                        "capacity_blocked"
                    } else {
                        "disconnected"
                    },
                    "replica.installed.send.result",
                );
            }
            return Ok(SendProgress::Blocked);
        }
        self.facts.pop();
        #[cfg(feature = "profiling")]
        if let Some((fact, batch)) = installed_receipt {
            tracing::info!(
                target: "verdantor::profiling",
                subscription = ?batch.subscription(),
                batch = ?batch,
                fact_serial = fact.get(),
                outcome = "accepted_by_transport",
                "replica.installed.send.result",
            );
        }
        if let Some(control) = notification {
            self.audit
                .as_mut()
                .ok_or(ClientFault::AuditProtocol)?
                .sent(&control)?;
        }
        Ok(SendProgress::Sent)
    }

    fn send_page(&mut self, now: Instant) -> Result<SendProgress, ClientFault> {
        let Some(audit) = &mut self.audit else {
            return Ok(SendProgress::Idle);
        };
        audit.check_deadline(now, self.limits.audit)?;
        let Some(control) = audit.take_page() else {
            return Ok(SendProgress::Idle);
        };
        let (offset, len) = match &control {
            ClientControl::AuditPage {
                offset, entries, ..
            } => (*offset, entries.len()),
            _ => return Err(ClientFault::AuditProtocol),
        };
        let Link::Online(transport) = &mut self.link else {
            audit.return_page(control);
            return Ok(SendProgress::Blocked);
        };
        match transport.try_send(control) {
            Ok(()) => {
                audit.page_sent(offset, len)?;
                Ok(SendProgress::Sent)
            }
            Err(SendRejected::Full(control)) => {
                audit.return_page(control);
                Ok(SendProgress::Blocked)
            }
            Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => {
                self.link = Link::Disconnected;
                Ok(SendProgress::Blocked)
            }
        }
    }

    fn send_group_control(&mut self) -> Result<SendProgress, ClientFault> {
        let mut order: Vec<_> = self
            .groups
            .iter()
            .map(|(&id, group)| (group.replica.subscription().serial(), id))
            .collect();
        order.sort_unstable();
        if order.is_empty() {
            return Ok(SendProgress::Idle);
        }
        let start = self.group_cursor % order.len();
        for offset in 0..order.len() {
            let index = (start + offset) % order.len();
            let id = order[index].1;
            if self
                .audit
                .as_ref()
                .is_some_and(|audit| audit.group == Some(id))
            {
                continue;
            }
            if let Some(control) = self.group_control(id)? {
                if !send_one(&mut self.link, control.clone())? {
                    return Ok(SendProgress::Blocked);
                }
                self.group_cursor = if matches!(control, ClientControl::Subscribe { .. }) {
                    0
                } else {
                    index + 1
                };
                self.group_control_sent(id, &control)?;
                return Ok(SendProgress::Sent);
            }
        }
        Ok(SendProgress::Idle)
    }

    fn group_control(&mut self, id: GroupId) -> Result<Option<ClientControl>, ClientFault> {
        let Some(group) = self.groups.get(&id) else {
            return Ok(None);
        };
        let desired = group.desired.map(|_| group.replica.subscription());
        if (group.sent != desired
            || matches!(
                group.retirement,
                Retirement::DeferredRecovery | Retirement::DeferredRestart
            ))
            && let Some(sent) = group.sent
        {
            if self.facts.contains_subscription(sent) {
                return Ok(None);
            }
            return Ok(Some(
                if matches!(
                    group.retirement,
                    Retirement::Resync | Retirement::DeferredRecovery
                ) {
                    ClientControl::Resync(sent)
                } else {
                    ClientControl::Cancel(sent)
                },
            ));
        }
        if let Some(interest) = group.desired {
            if group
                .sent
                .is_some_and(|sent| self.facts.contains_subscription(sent))
            {
                return Ok(None);
            }
            let changed = group
                .interest
                .last_request
                .is_none_or(|request| !interest.matches_request(request));
            if group.sent.is_none() || changed || group.interest.retry_pending {
                let subscription = group.replica.subscription();
                if group.sent.is_none()
                    && self.groups.iter().any(|(&other_id, other)| {
                        let auditing = self
                            .audit
                            .as_ref()
                            .is_some_and(|audit| audit.group == Some(other_id));
                        other.desired.is_some()
                            && other.sent != Some(other.replica.subscription())
                            && !matches!(
                                other.retirement,
                                Retirement::DeferredRestart | Retirement::DeferredRecovery
                            )
                            && !auditing
                            && other.replica.subscription().serial() < subscription.serial()
                    })
                {
                    // 新订阅仍按已分配序号发送，避免其他组先发更高身份使本组被服务端过滤。
                    return Ok(None);
                }
                let version = group
                    .interest
                    .next_version
                    .ok_or(ClientFault::InterestProtocol)?;
                let request = interest.request(version, self.interest_capacity);
                let control = if group.sent.is_none() {
                    ClientControl::Subscribe {
                        subscription,
                        request,
                    }
                } else {
                    ClientControl::UpdateInterest {
                        subscription,
                        request,
                    }
                };
                return Ok(Some(control));
            }
            return Ok(group.replica.next_repair());
        }
        if group.sent.is_none() {
            self.groups.remove(&id);
        }
        Ok(None)
    }

    fn group_control_sent(
        &mut self,
        id: GroupId,
        control: &ClientControl,
    ) -> Result<(), ClientFault> {
        match control {
            ClientControl::Cancel(_) | ClientControl::Resync(_) => {
                let recovery = self
                    .groups
                    .get(&id)
                    .is_some_and(|group| group.retirement == Retirement::DeferredRecovery);
                let restart = self
                    .groups
                    .get(&id)
                    .is_some_and(|group| group.retirement == Retirement::DeferredRestart);
                if recovery || restart {
                    if recovery
                        && self.groups.get(&id).is_some_and(|group| {
                            group.attempts >= self.limits.resync_attempts.get()
                        })
                    {
                        return Err(ClientFault::ResyncLimit { group: id });
                    }
                    let subscription = self.allocate().ok_or(ClientFault::CounterExhausted)?;
                    let group = self.groups.get_mut(&id).ok_or(ClientFault::AuditProtocol)?;
                    group
                        .replica
                        .restart(subscription)
                        .map_err(|error| ClientFault::Replica { group: id, error })?;
                    group.interest.restart();
                    group.attempts += usize::from(recovery);
                }
                if let Some(group) = self.groups.get_mut(&id) {
                    group.sent = None;
                    group.retirement = Retirement::None;
                    group.audit_retiring = false;
                    if group.desired.is_none() {
                        self.groups.remove(&id);
                    }
                }
            }
            ClientControl::Subscribe {
                subscription,
                request,
            }
            | ClientControl::UpdateInterest {
                subscription,
                request,
            } => {
                let group = self.groups.get_mut(&id).ok_or(ClientFault::AuditProtocol)?;
                group.sent = Some(*subscription);
                group.interest.last_request = Some(*request);
                group.interest.next_version = request.version().checked_next();
                group.interest.retry_pending = false;
            }
            ClientControl::MissingBase { .. } => {
                if let Some(group) = self.groups.get_mut(&id) {
                    group.replica.repair_sent(control);
                }
            }
            _ => return Err(ClientFault::AuditProtocol),
        }
        Ok(())
    }
}

enum SendProgress {
    Sent,
    Idle,
    Blocked,
}

fn send_one(link: &mut Link, message: ClientControl) -> Result<bool, ClientFault> {
    let Link::Online(transport) = link else {
        return Ok(false);
    };
    match transport.try_send(message) {
        Ok(()) => Ok(true),
        // 需求事实仍由组持有，下次按最新事实重建控制消息，不另建无界重试队列。
        Err(SendRejected::Full(_)) => Ok(false),
        Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
        Err(SendRejected::Disconnected(_)) => {
            *link = Link::Disconnected;
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::NonZeroUsize,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use net::{InterestOutcome, ServerTransport};
    use space::{SpaceId, WorldPos};
    use world_state::{RunEpoch, WorldId};

    use super::*;
    use crate::ReplicaLimits;
    use crate::facts::AuditBarrier;

    fn receive_limits() -> net::ReceiveLimits {
        net::ReceiveLimits {
            owned_bytes: NonZeroUsize::new(128 * 1024 * 1024).unwrap(),
            construction_extra_bytes: 0,
        }
    }

    fn test_key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }

    fn test_approval(client: &ClientSession, id: GroupId) -> InterestApproval {
        let group = &client.groups[&id];
        let request = group.interest.last_request.unwrap();
        approval_for_request(
            group.replica.subscription(),
            request,
            request.display_radius(),
            request.retention_extra(),
        )
    }

    fn approval_for_request(
        subscription: SubscriptionId,
        request: InterestRequest,
        display_radius: u32,
        retention_extra: u32,
    ) -> InterestApproval {
        InterestApproval::from_request(subscription, request, display_radius, retention_extra)
            .unwrap()
    }

    fn altered_interest_response(
        subscription: SubscriptionId,
        previous: InterestRequest,
        current: InterestRequest,
        mutation: usize,
    ) -> InterestResponse {
        let alter = |request: InterestRequest, version, center, halo, capacity| {
            InterestRequest::new(
                version,
                center,
                request.display_radius(),
                halo,
                request.retention_extra(),
                request.priority(),
                capacity,
            )
        };
        let (processed, outcome, approved) = match mutation {
            0 => {
                let request = alter(
                    current,
                    current.version(),
                    test_key(2),
                    current.required_input_halo(),
                    current.capacity(),
                );
                let approval = approval_for_request(subscription, request, 2, 3);
                (request, InterestOutcome::Accepted, Some(approval))
            }
            1 => {
                let request = alter(
                    current,
                    current.version(),
                    current.center(),
                    current.required_input_halo() + 1,
                    current.capacity(),
                );
                let approval = approval_for_request(subscription, request, 2, 3);
                (request, InterestOutcome::Accepted, Some(approval))
            }
            2 => {
                let capacity = current.capacity();
                let altered_capacity = InterestCapacity::new(
                    capacity.maintenance_chunks() + 1,
                    capacity.required_per_batch(),
                    capacity.staged_chunks(),
                );
                let request = alter(
                    current,
                    current.version(),
                    current.center(),
                    current.required_input_halo(),
                    altered_capacity,
                );
                let approval = approval_for_request(subscription, request, 2, 3);
                (request, InterestOutcome::Accepted, Some(approval))
            }
            3 => {
                let request = alter(
                    current,
                    current.version().checked_next().unwrap(),
                    current.center(),
                    current.required_input_halo(),
                    current.capacity(),
                );
                let approval = approval_for_request(subscription, request, 2, 3);
                (request, InterestOutcome::Accepted, Some(approval))
            }
            _ => {
                let request = alter(
                    previous,
                    previous.version(),
                    test_key(3),
                    previous.required_input_halo(),
                    previous.capacity(),
                );
                let approval = approval_for_request(subscription, request, 0, 0);
                (
                    current,
                    InterestOutcome::Rejected(net::InterestRejection::Capacity),
                    Some(approval),
                )
            }
        };
        InterestResponse::new(subscription, processed, outcome, approved).unwrap()
    }

    fn altered_manifest_approval(
        subscription: SubscriptionId,
        request: InterestRequest,
        mutation: usize,
    ) -> (InterestApproval, ChunkKey) {
        match mutation {
            0 => {
                let future = InterestRequest::new(
                    request.version().checked_next().unwrap(),
                    request.center(),
                    request.display_radius(),
                    request.required_input_halo(),
                    request.retention_extra(),
                    request.priority(),
                    request.capacity(),
                );
                (
                    approval_for_request(subscription, future, 1, 1),
                    test_key(0),
                )
            }
            1 => {
                let capacity = request.capacity();
                let altered = InterestRequest::new(
                    request.version(),
                    request.center(),
                    request.display_radius(),
                    request.required_input_halo(),
                    request.retention_extra(),
                    request.priority(),
                    InterestCapacity::new(
                        capacity.maintenance_chunks() + 1,
                        capacity.required_per_batch(),
                        capacity.staged_chunks(),
                    ),
                );
                (
                    approval_for_request(subscription, altered, 1, 1),
                    test_key(0),
                )
            }
            2 => {
                let altered = InterestRequest::new(
                    request.version(),
                    test_key(1),
                    request.display_radius(),
                    request.required_input_halo(),
                    request.retention_extra(),
                    request.priority(),
                    request.capacity(),
                );
                (
                    approval_for_request(subscription, altered, 1, 1),
                    test_key(1),
                )
            }
            _ => (
                approval_for_request(subscription, request, 0, 1),
                test_key(0),
            ),
        }
    }

    fn interest_result(
        subscription: SubscriptionId,
        request: InterestRequest,
        outcome: InterestOutcome,
        approved: Option<InterestApproval>,
    ) -> ServerControl {
        ServerControl::InterestResult(Box::new(
            InterestResponse::new(subscription, request, outcome, approved).unwrap(),
        ))
    }

    struct SharedLocalClient(Arc<std::sync::Mutex<net::LocalClient>>);

    struct CountedTransport {
        inner: net::LocalClient,
        reads: Arc<AtomicUsize>,
    }

    impl ClientTransport for CountedTransport {
        fn payload_sharing(&self) -> net::PayloadSharing {
            self.inner.payload_sharing()
        }

        fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
            self.inner.try_send(message)
        }

        fn try_receive_control(
            &mut self,
            limits: net::ReceiveLimits,
        ) -> Result<ServerControl, ReceiveError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.try_receive_control(limits)
        }

        fn try_receive_chunk(
            &mut self,
            limits: net::ReceiveLimits,
        ) -> Result<net::ChunkResult, ReceiveError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.try_receive_chunk(limits)
        }
    }

    impl ClientTransport for SharedLocalClient {
        fn payload_sharing(&self) -> net::PayloadSharing {
            self.0.lock().unwrap().payload_sharing()
        }

        fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
            self.0.lock().unwrap().try_send(message)
        }

        fn try_receive_control(
            &mut self,
            limits: net::ReceiveLimits,
        ) -> Result<ServerControl, ReceiveError> {
            self.0.lock().unwrap().try_receive_control(limits)
        }

        fn try_receive_chunk(
            &mut self,
            limits: net::ReceiveLimits,
        ) -> Result<net::ChunkResult, ReceiveError> {
            self.0.lock().unwrap().try_receive_chunk(limits)
        }
    }

    fn established_client() -> (ClientSession, net::LocalServer, SubscriptionId, ChunkKey) {
        let min = NonZeroUsize::MIN;
        let count = NonZeroUsize::new(8).unwrap();
        let queue = net::QueueLimits {
            messages: count,
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
        };
        let (transport, mut server) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let content = Arc::new(content::compile(&[]).unwrap());
        let replica = ReplicaLimits {
            pending_batches: count,
            chunks_per_batch: NonZeroUsize::new(7).unwrap(),
            staged_chunks: NonZeroUsize::new(11).unwrap(),
            staged_bytes: queue.bytes,
            rebuild_bytes: queue.bytes,
            confirmed_chunks: NonZeroUsize::new(5).unwrap(),
            confirmed_bytes: queue.bytes,
            max_wait: std::time::Duration::from_secs(5),
        };
        let limits = ClientLimits {
            audit: crate::ClientAuditLimits::for_replica(replica).unwrap(),
            groups: min,
            pending_facts: count,
            pending_fact_bytes: queue.bytes,
            receive: net::ReceiveLimits {
                owned_bytes: queue.bytes,
                construction_extra_bytes: 0,
            },
            receive_control: count,
            receive_chunks: count,
            send_control: count,
            resync_attempts: min,
            replica,
        };
        let mut client = ClientSession::new(
            run,
            Arc::clone(&content),
            SessionId::new(uuid::Uuid::from_u128(2)),
            limits,
            transport,
        )
        .unwrap();
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let subscription = client.request(GroupId(0), key, 0, 0, 0, 0).unwrap();
        client.send();
        server.try_receive(receive_limits()).unwrap();
        let batch = net::BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Snapshot {
                        at: world_state::CommitPoint::baseline(run),
                    },
                    test_approval(&client, GroupId(0)),
                    vec![key],
                )
                .unwrap(),
            ))
            .unwrap();
        server
            .try_send_chunk(net::ChunkResult {
                batch,
                update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                    run,
                    key,
                    world_state::GenerationId::from_hash(blake3::hash(b"fact-exhaustion")),
                    content::ContentChunk::new(
                        content,
                        voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                    )
                    .unwrap(),
                )),
            })
            .unwrap();
        let now = Instant::now();
        client.receive(now);
        let ready = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), ready, now).unwrap();
        client.send();
        server.try_receive(receive_limits()).unwrap();
        (client, server, subscription, key)
    }

    // 三项外发能力分别来自确认维护、单批必要项和全局暂存限额。
    #[test]
    fn interest_capacity_uses_the_three_replica_limits() {
        let (client, _server, _, _) = established_client();
        let request = client.groups[&GroupId(0)].interest.last_request.unwrap();

        assert_eq!(request.capacity(), InterestCapacity::new(5, 7, 11));
    }

    // 重复观察相同偏好不分配新需求版本，也不产生重复控制消息。
    #[test]
    fn unchanged_interest_preferences_do_not_advance_the_version() {
        let (mut client, mut server, subscription, _) = established_client();
        let request = client.groups[&GroupId(0)].interest.last_request.unwrap();

        assert_eq!(
            client.request(
                GroupId(0),
                request.center(),
                request.display_radius(),
                request.required_input_halo(),
                request.retention_extra(),
                request.priority(),
            ),
            Ok(subscription)
        );
        client.send();

        assert_eq!(
            client.groups[&GroupId(0)].interest.last_request.unwrap(),
            request
        );
        assert_eq!(
            server.try_receive(receive_limits()),
            Err(ReceiveError::Empty)
        );
    }

    // 明确重试只创建一个义务，背压期间保留版本，成功发送后才推进。
    #[test]
    fn explicit_interest_retry_coalesces_and_waits_for_transport_acceptance() {
        let (mut client, mut server, subscription, _) = established_client();
        let request1 = client.groups[&GroupId(0)].interest.last_request.unwrap();
        let approval1 = approval_for_request(subscription, request1, 0, 0);
        server
            .try_send_control(interest_result(
                subscription,
                request1,
                InterestOutcome::Accepted,
                Some(approval1),
            ))
            .unwrap();
        client.receive(Instant::now());

        client.request(GroupId(0), test_key(1), 2, 1, 3, 0).unwrap();
        client.send();
        let ClientControl::UpdateInterest {
            request: request2, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("第二版兴趣需求");
        };
        server
            .try_send_control(interest_result(
                subscription,
                request2,
                InterestOutcome::Rejected(net::InterestRejection::Capacity),
                Some(approval1),
            ))
            .unwrap();
        client.receive(Instant::now());
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval1));

        assert_eq!(
            client.request(
                GroupId(0),
                request2.center(),
                request2.display_radius(),
                request2.required_input_halo(),
                request2.retention_extra(),
                request2.priority(),
            ),
            Ok(subscription)
        );
        client.send();
        assert_eq!(
            server.try_receive(receive_limits()),
            Err(ReceiveError::Empty)
        );

        let Link::Online(transport) = &mut client.link else {
            panic!("在线连接");
        };
        for _ in 0..client.limits.send_control.get() {
            transport
                .try_send(ClientControl::Cancel(subscription))
                .unwrap();
        }
        client.retry_interest(GroupId(0)).unwrap();
        client.retry_interest(GroupId(0)).unwrap();
        client.send();
        let group = &client.groups[&GroupId(0)];
        assert!(group.interest.retry_pending);
        assert_eq!(group.interest.last_request, Some(request2));
        assert_eq!(group.interest.next_version.unwrap().get().get(), 3);

        for _ in 0..client.limits.send_control.get() {
            assert_eq!(
                server.try_receive(receive_limits()).unwrap(),
                ClientControl::Cancel(subscription)
            );
        }
        client.send();
        let ClientControl::UpdateInterest {
            subscription: retried_subscription,
            request: request3,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("显式重试");
        };
        assert_eq!(retried_subscription, subscription);
        assert_eq!(request3.version().get().get(), 3);
        assert_eq!(request3.center(), request2.center());
        assert_eq!(request3.display_radius(), request2.display_radius());
        assert_eq!(
            request3.required_input_halo(),
            request2.required_input_halo()
        );
        assert_eq!(request3.retention_extra(), request2.retention_extra());
        assert_eq!(request3.priority(), request2.priority());
        assert!(!client.groups[&GroupId(0)].interest.retry_pending);
        assert_eq!(
            client.groups[&GroupId(0)]
                .interest
                .next_version
                .unwrap()
                .get()
                .get(),
            4
        );
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval1));
    }

    // 未知批准正文、固定能力或版本超出已发送事实时终止连接并保留旧确认状态。
    #[test]
    fn altered_interest_approvals_fail_against_known_requests_and_capabilities() {
        for mutation in 0..5 {
            let (mut client, mut server, subscription, _) = established_client();
            let request1 = client.groups[&GroupId(0)].interest.last_request.unwrap();
            let approval1 = approval_for_request(subscription, request1, 0, 0);
            server
                .try_send_control(interest_result(
                    subscription,
                    request1,
                    InterestOutcome::Accepted,
                    Some(approval1),
                ))
                .unwrap();
            client.receive(Instant::now());

            client.request(GroupId(0), test_key(1), 2, 1, 3, 4).unwrap();
            client.send();
            let ClientControl::UpdateInterest {
                request: request2, ..
            } = server.try_receive(receive_limits()).unwrap()
            else {
                panic!("第二版兴趣需求");
            };
            let response = altered_interest_response(subscription, request1, request2, mutation);
            server
                .try_send_control(ServerControl::InterestResult(Box::new(response)))
                .unwrap();
            let previous_view = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
            client.receive(Instant::now());

            assert_eq!(
                client.status(),
                ConnectionStatus::Failed(ClientFault::InterestProtocol)
            );
            assert_eq!(client.interest_approval(GroupId(0)), Some(approval1));
            assert!(Arc::ptr_eq(
                client.replica(GroupId(0)).unwrap().confirmed(),
                &previous_view
            ));
        }
    }

    // 批次批准必须符合已知请求、能力和同版批准事实。
    #[test]
    fn altered_manifest_approvals_fail_against_known_requests_and_capabilities() {
        for mutation in 0..4 {
            let (mut client, mut server, subscription, _) = established_client();
            client.request(GroupId(0), test_key(0), 2, 0, 2, 0).unwrap();
            client.send();
            let ClientControl::UpdateInterest { request, .. } =
                server.try_receive(receive_limits()).unwrap()
            else {
                panic!("扩展兴趣需求");
            };
            let current_approval = approval_for_request(subscription, request, 1, 1);
            server
                .try_send_control(interest_result(
                    subscription,
                    request,
                    InterestOutcome::Accepted,
                    Some(current_approval),
                ))
                .unwrap();
            client.receive(Instant::now());

            let (approval, member) = altered_manifest_approval(subscription, request, mutation);
            let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
            server
                .try_send_control(ServerControl::Manifest(
                    net::BatchManifest::new(
                        batch,
                        net::BatchChange::Delta {
                            base: world_state::CommitPoint::baseline(client.run),
                            target: world_state::CommitPoint::new(
                                client.run,
                                world_state::CommitSeq::new(1),
                            ),
                        },
                        approval,
                        vec![member],
                    )
                    .unwrap(),
                ))
                .unwrap();
            let previous_view = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
            client.receive(Instant::now());

            assert_eq!(
                client.status(),
                ConnectionStatus::Failed(ClientFault::InterestProtocol)
            );
            assert_eq!(client.interest_approval(GroupId(0)), Some(current_approval));
            assert!(Arc::ptr_eq(
                client.replica(GroupId(0)).unwrap().confirmed(),
                &previous_view
            ));
        }
    }

    // 迟到旧接受结果不能覆盖新批准，后续容量拒绝继续保留此前有效批准。
    #[test]
    fn interest_results_ignore_old_versions_and_rejections_preserve_approval() {
        let (mut client, mut server, subscription, _) = established_client();
        let request1 = client.groups[&GroupId(0)].interest.last_request.unwrap();
        let approval1 = approval_for_request(subscription, request1, 0, 0);

        client.request(GroupId(0), test_key(1), 2, 1, 3, 0).unwrap();
        client.send();
        let ClientControl::UpdateInterest {
            subscription: sent_subscription,
            request: request2,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("第二版兴趣需求");
        };
        assert_eq!(sent_subscription, subscription);
        assert_eq!(request2.version().get().get(), 2);
        let approval2 = approval_for_request(subscription, request2, 1, 2);
        server
            .try_send_control(interest_result(
                subscription,
                request2,
                InterestOutcome::Accepted,
                Some(approval2),
            ))
            .unwrap();
        client.receive(Instant::now());
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval2));

        server
            .try_send_control(interest_result(
                subscription,
                request1,
                InterestOutcome::Accepted,
                Some(approval1),
            ))
            .unwrap();
        client.receive(Instant::now());
        assert_eq!(
            client.groups[&GroupId(0)].interest.processed_version,
            Some(request2.version())
        );
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval2));

        client.request(GroupId(0), test_key(1), 2, 1, 3, 1).unwrap();
        client.send();
        let ClientControl::UpdateInterest {
            request: request3, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("第三版兴趣需求");
        };
        assert_eq!(request3.version().get().get(), 3);
        server
            .try_send_control(interest_result(
                subscription,
                request3,
                InterestOutcome::Rejected(net::InterestRejection::Capacity),
                Some(approval2),
            ))
            .unwrap();
        client.receive(Instant::now());

        assert_eq!(
            client.groups[&GroupId(0)].interest.processed_version,
            Some(request3.version())
        );
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval2));
    }

    // 旧冻结批准的必要项即使超出当前目标也整体采用，回执不回写当前批准。
    #[test]
    fn old_manifest_context_adopts_required_members_outside_the_current_target() {
        let (mut client, mut server, subscription, _) = established_client();
        let current_center = test_key(10);
        client.request(GroupId(0), test_key(0), 1, 0, 0, 0).unwrap();
        client.send();
        let ClientControl::UpdateInterest {
            request: request2, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("第二版兴趣需求");
        };
        let approval2 = approval_for_request(subscription, request2, 1, 0);
        server
            .try_send_control(interest_result(
                subscription,
                request2,
                InterestOutcome::Accepted,
                Some(approval2),
            ))
            .unwrap();
        client.receive(Instant::now());

        client
            .request(GroupId(0), current_center, 0, 0, 0, 0)
            .unwrap();
        client.send();
        let ClientControl::UpdateInterest {
            request: request3, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("第三版兴趣需求");
        };
        let approval3 = approval_for_request(subscription, request3, 0, 0);
        server
            .try_send_control(interest_result(
                subscription,
                request3,
                InterestOutcome::Accepted,
                Some(approval3),
            ))
            .unwrap();
        client.receive(Instant::now());

        let run = client.run;
        let old_required = test_key(1);
        let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Delta {
                        base: world_state::CommitPoint::baseline(run),
                        target: world_state::CommitPoint::new(run, world_state::CommitSeq::new(1)),
                    },
                    approval2,
                    vec![old_required],
                )
                .unwrap(),
            ))
            .unwrap();
        server
            .try_send_chunk(net::ChunkResult {
                batch,
                update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                    run,
                    old_required,
                    world_state::GenerationId::from_hash(blake3::hash(b"frozen approval batch")),
                    content::ContentChunk::new(
                        Arc::clone(&client.content),
                        voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                    )
                    .unwrap(),
                )),
            })
            .unwrap();
        client.receive(Instant::now());
        let candidate = client.prepare(GroupId(0), Instant::now()).unwrap().unwrap();

        assert_eq!(candidate.approval(), approval2);
        assert!(candidate.view().maintains(old_required));
        assert!(!candidate.view().maintains(current_center));
        client.adopt(GroupId(0), candidate, Instant::now()).unwrap();
        client.send();

        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Installed {
                fact: NonZeroU64::new(2).unwrap(),
                batch,
                discarded: Box::new([]),
            }
        );
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval3));
    }

    // 新订阅重新从版本一开始，旧订阅结果不迁入新的批准状态。
    #[test]
    fn new_subscription_restarts_interest_versions_and_approval_state() {
        let (mut client, mut server, old_subscription, _) = established_client();
        let old_request = client.groups[&GroupId(0)].interest.last_request.unwrap();
        let old_approval = approval_for_request(old_subscription, old_request, 0, 0);
        server
            .try_send_control(interest_result(
                old_subscription,
                old_request,
                InterestOutcome::Accepted,
                Some(old_approval),
            ))
            .unwrap();
        client.receive(Instant::now());
        assert_eq!(client.interest_approval(GroupId(0)), Some(old_approval));

        client.cancel(GroupId(0));
        client.send();
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Cancel(old_subscription)
        );
        let new_subscription = client.request(GroupId(0), test_key(2), 1, 1, 0, 0).unwrap();
        client.send();
        let ClientControl::Subscribe {
            subscription,
            request,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("新订阅");
        };
        assert_eq!(subscription, new_subscription);
        assert_eq!(request.version().get().get(), 1);
        assert_eq!(client.groups[&GroupId(0)].interest.processed_version, None);
        assert_eq!(client.interest_approval(GroupId(0)), None);

        server
            .try_send_control(interest_result(
                old_subscription,
                old_request,
                InterestOutcome::Accepted,
                Some(old_approval),
            ))
            .unwrap();
        client.receive(Instant::now());
        assert_eq!(client.groups[&GroupId(0)].interest.processed_version, None);
        assert_eq!(client.interest_approval(GroupId(0)), None);
    }

    // 需求版本耗尽时拒绝偏好变化并保留当前批准与已发送请求。
    #[test]
    fn exhausted_interest_version_rejects_changes_without_losing_approval() {
        let (mut client, mut server, subscription, _) = established_client();
        let request = client.groups[&GroupId(0)].interest.last_request.unwrap();
        let approval = approval_for_request(subscription, request, 0, 0);
        server
            .try_send_control(interest_result(
                subscription,
                request,
                InterestOutcome::Accepted,
                Some(approval),
            ))
            .unwrap();
        client.receive(Instant::now());
        client
            .groups
            .get_mut(&GroupId(0))
            .unwrap()
            .interest
            .next_version = None;

        assert_eq!(
            client.request(GroupId(0), test_key(1), 1, 0, 0, 0),
            Err(ClientError::InterestVersionExhausted)
        );
        assert_eq!(
            client.groups[&GroupId(0)].interest.last_request,
            Some(request)
        );
        assert_eq!(
            client.retry_interest(GroupId(0)),
            Err(ClientError::InterestVersionExhausted)
        );
        assert!(!client.groups[&GroupId(0)].interest.retry_pending);
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval));
    }

    fn receive_session_limits(receive: net::ReceiveLimits) -> ClientLimits {
        let count = NonZeroUsize::new;
        let replica = ReplicaLimits {
            pending_batches: count(1).unwrap(),
            chunks_per_batch: count(1).unwrap(),
            staged_chunks: count(1).unwrap(),
            staged_bytes: count(1_000).unwrap(),
            rebuild_bytes: count(1_000).unwrap(),
            confirmed_chunks: count(1).unwrap(),
            confirmed_bytes: count(1_000).unwrap(),
            max_wait: std::time::Duration::from_secs(1),
        };
        ClientLimits {
            audit: crate::ClientAuditLimits::for_replica(replica).unwrap(),
            groups: count(1).unwrap(),
            pending_facts: count(1).unwrap(),
            pending_fact_bytes: count(1_000).unwrap(),
            receive,
            receive_control: count(1).unwrap(),
            receive_chunks: count(1).unwrap(),
            send_control: count(1).unwrap(),
            resync_attempts: count(1).unwrap(),
            replica,
        }
    }

    // 连接构造以同一 checked E+D 模型拒绝溢出，且接纳前不调用任何接收入口。
    #[test]
    fn constructor_rejects_unrepresentable_receive_limits_before_transport_reads() {
        let (client, _server) = net::local_connection(net::LocalLimits {
            requests: net::QueueLimits {
                messages: NonZeroUsize::MIN,
                bytes: NonZeroUsize::new(1_000).unwrap(),
            },
            control: net::QueueLimits {
                messages: NonZeroUsize::MIN,
                bytes: NonZeroUsize::new(1_000).unwrap(),
            },
            chunks: net::QueueLimits {
                messages: NonZeroUsize::MIN,
                bytes: NonZeroUsize::new(1_000).unwrap(),
            },
        });
        let reads = Arc::new(AtomicUsize::new(0));
        let exact_boundary = net::ReceiveLimits {
            owned_bytes: NonZeroUsize::MIN,
            construction_extra_bytes: usize::MAX - 1,
        };
        assert_eq!(exact_boundary.checked_max_bytes(), Some(usize::MAX));
        assert!(
            ClientSession::new(
                WorldRun {
                    world: WorldId::new(uuid::Uuid::from_u128(1)),
                    epoch: RunEpoch::FIRST,
                },
                Arc::new(content::compile(&[]).unwrap()),
                SessionId::new(uuid::Uuid::from_u128(2)),
                receive_session_limits(exact_boundary),
                CountedTransport {
                    inner: client,
                    reads: Arc::clone(&reads),
                },
            )
            .is_ok()
        );
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        let (client, _server) = net::local_connection(net::LocalLimits {
            requests: net::QueueLimits {
                messages: NonZeroUsize::MIN,
                bytes: NonZeroUsize::new(1_000).unwrap(),
            },
            control: net::QueueLimits {
                messages: NonZeroUsize::MIN,
                bytes: NonZeroUsize::new(1_000).unwrap(),
            },
            chunks: net::QueueLimits {
                messages: NonZeroUsize::MIN,
                bytes: NonZeroUsize::new(1_000).unwrap(),
            },
        });
        let result = ClientSession::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(content::compile(&[]).unwrap()),
            SessionId::new(uuid::Uuid::from_u128(2)),
            receive_session_limits(net::ReceiveLimits {
                owned_bytes: NonZeroUsize::MIN,
                construction_extra_bytes: usize::MAX,
            }),
            CountedTransport {
                inner: client,
                reads: Arc::clone(&reads),
            },
        );
        assert!(matches!(result, Err(ClientError::InvalidReceiveLimits)));
        assert_eq!(reads.load(Ordering::Relaxed), 0);
    }

    fn confirmed_shared_client() -> (
        ClientSession,
        net::LocalServer,
        Arc<std::sync::Mutex<net::LocalClient>>,
        SubscriptionId,
    ) {
        let count = NonZeroUsize::new;
        let queue = net::QueueLimits {
            messages: count(8).unwrap(),
            bytes: count(1_000_000).unwrap(),
        };
        let (transport, mut server) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let shared = Arc::new(std::sync::Mutex::new(transport));
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let content = Arc::new(content::compile(&[]).unwrap());
        let replica_limits = ReplicaLimits {
            pending_batches: count(4).unwrap(),
            chunks_per_batch: count(4).unwrap(),
            staged_chunks: count(4).unwrap(),
            staged_bytes: queue.bytes,
            rebuild_bytes: queue.bytes,
            confirmed_chunks: count(4).unwrap(),
            confirmed_bytes: queue.bytes,
            max_wait: std::time::Duration::from_secs(5),
        };
        let limits = ClientLimits {
            audit: crate::ClientAuditLimits::for_replica(replica_limits).unwrap(),
            groups: count(1).unwrap(),
            pending_facts: count(4).unwrap(),
            pending_fact_bytes: queue.bytes,
            receive: receive_limits(),
            receive_control: count(8).unwrap(),
            receive_chunks: count(8).unwrap(),
            send_control: count(8).unwrap(),
            resync_attempts: count(2).unwrap(),
            replica: replica_limits,
        };
        let mut client = ClientSession::new(
            run,
            Arc::clone(&content),
            SessionId::new(uuid::Uuid::from_u128(2)),
            limits,
            SharedLocalClient(Arc::clone(&shared)),
        )
        .unwrap();
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let subscription = client.request(GroupId(0), key, 0, 0, 0, 0).unwrap();
        client.send();
        server.try_receive(receive_limits()).unwrap();
        let first_batch = net::BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    first_batch,
                    net::BatchChange::Snapshot {
                        at: world_state::CommitPoint::baseline(run),
                    },
                    test_approval(&client, GroupId(0)),
                    vec![key],
                )
                .unwrap(),
            ))
            .unwrap();
        server
            .try_send_chunk(net::ChunkResult {
                batch: first_batch,
                update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                    run,
                    key,
                    world_state::GenerationId::from_hash(blake3::hash(b"confirmed baseline")),
                    content::ContentChunk::new(
                        Arc::clone(&content),
                        voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                    )
                    .unwrap(),
                )),
            })
            .unwrap();
        let now = Instant::now();
        client.receive(now);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), candidate, now).unwrap();
        client.send();
        server.try_receive(receive_limits()).unwrap();
        (client, server, shared, subscription)
    }

    // 接收超限立即终止真实会话，保留完整确认与事实前缀，不读取后续控制或区域消息。
    #[test]
    fn oversized_receive_terminates_session_without_consuming_following_messages() {
        let (mut client, mut server, shared, subscription) = confirmed_shared_client();
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let content = Arc::new(content::compile(&[]).unwrap());
        let confirmed_at = client.replica(GroupId(0)).unwrap().confirmed().at();
        let fact_prefix = client.fact_prefix();
        client.limits.receive.owned_bytes =
            NonZeroUsize::new(std::mem::size_of::<ServerControl>()).unwrap();
        let oversized_batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    oversized_batch,
                    net::BatchChange::Snapshot {
                        at: world_state::CommitPoint::baseline(run),
                    },
                    test_approval(&client, GroupId(0)),
                    vec![ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap()],
                )
                .unwrap(),
            ))
            .unwrap();
        let following_control = ServerControl::Cancelled(oversized_batch);
        server.try_send_control(following_control.clone()).unwrap();
        let following_chunk = net::ChunkResult {
            batch: oversized_batch,
            update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                run,
                ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap(),
                world_state::GenerationId::from_hash(blake3::hash(b"following chunk")),
                content::ContentChunk::new(
                    content,
                    voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                )
                .unwrap(),
            )),
        };
        server.try_send_chunk(following_chunk.clone()).unwrap();

        client.receive(Instant::now());

        assert_eq!(
            client.status(),
            ConnectionStatus::Failed(ClientFault::MessageTooLarge)
        );
        assert_eq!(
            client.replica(GroupId(0)).unwrap().confirmed().at(),
            confirmed_at
        );
        assert_eq!(client.fact_prefix(), fact_prefix);
        let mut transport = shared.lock().unwrap();
        assert_eq!(
            transport.try_receive_control(receive_limits()).unwrap(),
            following_control
        );
        let received_chunk = transport.try_receive_chunk(receive_limits()).unwrap();
        assert_eq!(received_chunk.batch, following_chunk.batch);
        assert_eq!(received_chunk.update, following_chunk.update);
    }

    // 接收区域超限立即终止连接，未读取后继区域消息。
    #[test]
    fn oversized_chunk_terminates_session_without_consuming_following_chunks() {
        let (mut client, mut server, shared, subscription) = confirmed_shared_client();
        let confirmed_at = client.replica(GroupId(0)).unwrap().confirmed().at();
        let fact_prefix = client.fact_prefix();
        let key = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .snapshot(ChunkKey::new(SpaceId(1), [0; 3]).unwrap());
        let voxel::Lookup::Known(snapshot) = key else {
            panic!("已确认视图应含测试区域");
        };
        let chunk = net::ChunkResult {
            batch: net::BatchId::new(subscription, NonZeroU64::new(2).unwrap()),
            update: world_state::ChunkUpdate::full(snapshot.clone()),
        };
        let charge =
            std::mem::size_of::<net::ChunkResult>() + chunk.update.memory_usage().heap_bytes;
        client.limits.receive.owned_bytes = NonZeroUsize::new(charge - 1).unwrap();
        server.try_send_chunk(chunk.clone()).unwrap();
        server.try_send_chunk(chunk.clone()).unwrap();

        client.receive(Instant::now());

        assert_eq!(
            client.status(),
            ConnectionStatus::Failed(ClientFault::MessageTooLarge)
        );
        assert_eq!(
            client.replica(GroupId(0)).unwrap().confirmed().at(),
            confirmed_at
        );
        assert_eq!(client.fact_prefix(), fact_prefix);
        let mut transport = shared.lock().unwrap();
        let received = transport.try_receive_chunk(receive_limits()).unwrap();
        assert_eq!(received.batch, chunk.batch);
        assert_eq!(received.update, chunk.update);
        assert!(matches!(
            transport.try_receive_chunk(receive_limits()),
            Err(ReceiveError::Empty)
        ));
    }

    // 已发生前缀由下一事实号唯一派生，初始、常规和耗尽边界均不另存水位。
    #[test]
    fn produced_fact_prefix_is_derived_from_the_next_number() {
        let (mut client, _server, _, _) = established_client();
        for (next, expected) in [
            (Some(NonZeroU64::MIN), None),
            (NonZeroU64::new(2), Some(NonZeroU64::MIN)),
            (Some(NonZeroU64::MAX), NonZeroU64::new(u64::MAX - 1)),
            (None, Some(NonZeroU64::MAX)),
        ] {
            client.next_fact = next;
            assert_eq!(client.fact_prefix(), expected);
        }
    }

    // 最后事实号可分配给已发生的丢弃，待发槽占用此号后不能再采用新事实。
    #[test]
    fn final_fact_sequence_is_reserved_before_mutating_held_state() {
        let (mut client, mut server, subscription, key) = established_client();
        client.next_fact = Some(NonZeroU64::MAX);
        assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
        assert!(client.next_fact.is_none());
        assert_eq!(client.fact_prefix(), Some(NonZeroU64::MAX));
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::Discarded {
                fact: NonZeroU64::MAX,
                ..
            }
        ));
        let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
        let run = client.run;
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Delta {
                        base: world_state::CommitPoint::baseline(run),
                        target: world_state::CommitPoint::new(run, world_state::CommitSeq::new(1)),
                    },
                    test_approval(&client, GroupId(0)),
                    vec![],
                )
                .unwrap(),
            ))
            .unwrap();
        let now = Instant::now();
        client.receive(now);
        let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
        let ready = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(
            client.adopt(GroupId(0), ready, now),
            Err(ReplicaError::FactCapacity)
        );
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
        client.send();
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Discarded {
                fact: NonZeroU64::MAX,
                subscription,
                keys: vec![key].into_boxed_slice()
            }
        );
        assert!(client.next_fact.is_none());
    }

    // 实际丢弃即固定事实号，多轮发送背压沿用同一号且不重复推进已发生前缀。
    #[test]
    fn backpressure_keeps_the_fact_number_assigned_at_discard() {
        let (mut client, mut server, subscription, key) = established_client();
        let blocker = ClientControl::Cancel(subscription);
        let Link::Online(transport) = &mut client.link else {
            panic!("测试连接应在线");
        };
        for _ in 0..client.limits.send_control.get() {
            transport.try_send(blocker.clone()).unwrap();
        }
        let serial = client.next_fact.unwrap();
        assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
        assert_eq!(client.next_fact, serial.checked_add(1));
        for _ in 0..3 {
            client.send();
            assert_eq!(client.next_fact, serial.checked_add(1));
            assert!(
                matches!(client.facts.front().unwrap().control(), ClientControl::Discarded { fact, .. } if fact == serial)
            );
        }
        for _ in 0..client.limits.send_control.get() {
            assert_eq!(server.try_receive(receive_limits()).unwrap(), blocker);
        }
        client.send();
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Discarded {
                fact: serial,
                subscription,
                keys: vec![key].into_boxed_slice(),
            }
        );
        assert!(client.facts.front().is_none());
        assert_eq!(client.next_fact, serial.checked_add(1));
    }

    // 准备和失效采用保留事实前缀，成功采用在发送前即固定下一事实号。
    #[test]
    fn only_successful_adoption_advances_the_produced_fact_prefix() {
        let (mut client, mut server, subscription, _) = established_client();
        let expected = client.next_fact;
        let prefix = client.fact_prefix();
        let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
        let run = client.run;
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Delta {
                        base: world_state::CommitPoint::baseline(run),
                        target: world_state::CommitPoint::new(run, world_state::CommitSeq::new(1)),
                    },
                    test_approval(&client, GroupId(0)),
                    vec![],
                )
                .unwrap(),
            ))
            .unwrap();
        let now = Instant::now();
        client.receive(now);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(client.next_fact, expected);
        assert_eq!(
            client.adopt(GroupId(99), candidate, now),
            Ok(AdoptOutcome::Stale)
        );
        assert_eq!(client.next_fact, expected);
        assert_eq!(client.fact_prefix(), prefix);
        assert!(client.facts.front().is_none());
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert!(matches!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(_))
        ));
        assert_eq!(client.next_fact, expected.unwrap().checked_add(1));
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::Installed { fact, batch: installed, .. }
                if Some(fact) == expected && installed == batch
        ));
    }

    // 固定编号与载荷一起计费，少一字节时拒绝丢弃且保持事实前缀和确认图。
    #[test]
    fn numbered_fact_budget_is_checked_before_discard() {
        let (mut client, _server, _, key) = established_client();
        let bytes = size_of::<crate::facts::QueuedFact>() + size_of::<ChunkKey>();
        client.limits.pending_fact_bytes = NonZeroUsize::new(bytes - 1).unwrap();
        let expected = client.next_fact;
        let prefix = client.fact_prefix();
        let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
        assert_eq!(
            client.discard(GroupId(0), vec![key]),
            Err(ClientError::FactCapacity)
        );
        assert_eq!(client.next_fact, expected);
        assert_eq!(client.fact_prefix(), prefix);
        assert!(client.facts.front().is_none());
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
        client.limits.pending_fact_bytes = NonZeroUsize::new(bytes).unwrap();
        assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
        assert_eq!(client.next_fact, expected.unwrap().checked_add(1));
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::Discarded { fact, .. } if Some(fact) == expected
        ));
    }

    // 耗尽事实号时拒绝丢弃并保持当前确认视图，不复用过去的事实身份。
    #[test]
    fn exhausted_fact_sequence_rejects_discard_without_changing_confirmation() {
        let (mut client, _server, _, key) = established_client();
        client.next_fact = None;
        let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
        assert_eq!(
            client.discard(GroupId(0), vec![key]),
            Err(ClientError::CounterExhausted)
        );
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
        assert!(matches!(old.snapshot(key), voxel::Lookup::Known(_)));
    }

    // 单组冻结暂停采用与丢弃，其他组新事实可越过未完成的摘要构建继续发送。
    #[test]
    fn audit_freezes_one_group_without_blocking_other_facts() {
        let (mut client, mut server, subscription, key) = established_client();
        client.limits.groups = NonZeroUsize::new(2).unwrap();
        client.limits.audit.entries_per_tick = NonZeroUsize::MIN;
        let other = client.request(GroupId(1), key, 0, 0, 0, 0).unwrap();
        client.send();
        assert!(
            matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == other)
        );
        let batch = net::BatchId::new(other, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Snapshot {
                        at: world_state::CommitPoint::baseline(client.run),
                    },
                    test_approval(&client, GroupId(1)),
                    Vec::new(),
                )
                .unwrap(),
            ))
            .unwrap();
        client.receive(Instant::now());
        let other_candidate = client.prepare(GroupId(1), Instant::now()).unwrap().unwrap();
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
        assert!(
            client
                .prepare(GroupId(0), Instant::now())
                .unwrap()
                .is_none()
        );
        assert_eq!(
            client.discard(GroupId(0), vec![key]),
            Err(ClientError::AuditFrozen)
        );
        assert_eq!(
            client.adopt(GroupId(1), other_candidate, Instant::now()),
            Ok(AdoptOutcome::Applied(batch))
        );
        client.send();
        assert!(
            matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Installed { fact, batch: actual, .. } if fact.get() == 2 && actual == batch)
        );
        assert_eq!(
            server.try_receive(receive_limits()),
            Err(ReceiveError::Empty)
        );
        client.send();
        assert!(
            matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::AuditFrozen { round: actual, through, .. } if actual == round && through.map(NonZeroU64::get) == Some(2))
        );
        assert_eq!(client.next_fact.map(NonZeroU64::get), Some(3));
    }

    // 冻结屏障在真实背压下保留原F，分页按credit复制并保持原事实前缀。
    #[test]
    fn audit_barrier_and_page_survive_transport_backpressure() {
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
        let blocker = ClientControl::Cancel(subscription);
        let Link::Online(transport) = &mut client.link else {
            panic!("在线连接");
        };
        for _ in 0..8 {
            transport.try_send(blocker.clone()).unwrap();
        }
        client.send();
        client.send();
        assert!(
            matches!(client.facts.front().unwrap().control(), ClientControl::AuditFrozen { through: Some(value), .. } if value == NonZeroU64::MIN)
        );
        for _ in 0..8 {
            assert_eq!(server.try_receive(receive_limits()).unwrap(), blocker);
        }
        client.send();
        let ClientControl::AuditFrozen {
            digest, through, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("摘要屏障");
        };
        assert_eq!(through, Some(NonZeroU64::MIN));
        assert_eq!(digest.count(), 1);
        server
            .try_send_control(ServerControl::AuditRead {
                round,
                offset: 0,
                credit: std::num::NonZeroU32::MIN,
            })
            .unwrap();
        client.receive(Instant::now());
        client.send();
        let ClientControl::AuditPage {
            round: actual,
            offset,
            entries,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("持有页");
        };
        assert_eq!(actual, round);
        assert_eq!(offset, 0);
        assert_eq!(entries.len(), 1);
        let mut builder = net::HoldingDigestBuilder::new(client.content.id(), boundary);
        builder.push(entries[0]).unwrap();
        assert_eq!(builder.finish(), digest);
        server
            .try_send_control(ServerControl::AuditFinish {
                round,
                outcome: AuditOutcome::Reconciled,
            })
            .unwrap();
        client.receive(Instant::now());
        client.send();
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::AuditEnded {
                round,
                end: net::AuditEnd::Finished
            }
        );
        server
            .try_send_control(ServerControl::AuditClosed {
                round,
                outcome: AuditOutcome::Reconciled,
            })
            .unwrap();
        client.receive(Instant::now());
        assert!(client.audit.is_none());
        assert_eq!(client.next_fact.map(NonZeroU64::get), Some(2));
    }

    fn establish_other_empty_group(
        client: &mut ClientSession,
        server: &mut net::LocalServer,
        key: ChunkKey,
    ) -> SubscriptionId {
        client.limits.groups = NonZeroUsize::new(2).unwrap();
        let other = client.request(GroupId(1), key, 0, 0, 0, 0).unwrap();
        client.send();
        server.try_receive(receive_limits()).unwrap();
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    net::BatchId::new(other, NonZeroU64::MIN),
                    net::BatchChange::Snapshot {
                        at: world_state::CommitPoint::baseline(client.run),
                    },
                    test_approval(client, GroupId(1)),
                    Vec::new(),
                )
                .unwrap(),
            ))
            .unwrap();
        client.receive(Instant::now());
        let candidate = client.prepare(GroupId(1), Instant::now()).unwrap().unwrap();
        client.adopt(GroupId(1), candidate, Instant::now()).unwrap();
        client.send();
        server.try_receive(receive_limits()).unwrap();
        other
    }

    // 持续小事实只能使用轮到自己的服务机会，大页遇字节背压后仍须等到足够发送空间。
    #[test]
    fn audit_page_makes_progress_while_other_groups_produce_small_facts() {
        let (mut client, mut server, subscription, key) = established_client();
        let other = establish_other_empty_group(&mut client, &mut server, key);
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
        let probe_manifest = net::BatchManifest::new(
            net::BatchId::new(other, NonZeroU64::new(2).unwrap()),
            net::BatchChange::Delta {
                base: world_state::CommitPoint::baseline(client.run),
                target: world_state::CommitPoint::new(client.run, world_state::CommitSeq::new(1)),
            },
            test_approval(&client, GroupId(1)),
            Vec::new(),
        )
        .unwrap();
        let bytes = (size_of::<ClientControl>() + size_of::<net::HoldingEntry>())
            .max(size_of::<ServerControl>() + probe_manifest.heap_bytes());
        let queue = net::QueueLimits {
            messages: NonZeroUsize::new(16).unwrap(),
            bytes: NonZeroUsize::new(bytes).unwrap(),
        };
        let (transport, next_server) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        client.link = Link::Online(Box::new(transport));
        server = next_server;
        server
            .try_send_control(ServerControl::AuditRead {
                round,
                offset: 0,
                credit: std::num::NonZeroU32::MIN,
            })
            .unwrap();
        client.receive(Instant::now());
        let Link::Online(transport) = &mut client.link else {
            panic!("在线连接");
        };
        let queued = bytes / size_of::<ClientControl>();
        for _ in 0..queued {
            transport
                .try_send(ClientControl::Cancel(subscription))
                .unwrap();
        }
        client.send_class = 1;
        client.send();
        let mut delivered = false;
        for seq in 1..=16 {
            if matches!(
                server.try_receive(receive_limits()).unwrap(),
                ClientControl::AuditPage { .. }
            ) {
                delivered = true;
                break;
            }
            server
                .try_send_control(ServerControl::Manifest(
                    net::BatchManifest::new(
                        net::BatchId::new(other, NonZeroU64::new(seq + 1).unwrap()),
                        net::BatchChange::Delta {
                            base: world_state::CommitPoint::new(
                                client.run,
                                world_state::CommitSeq::new(seq - 1),
                            ),
                            target: world_state::CommitPoint::new(
                                client.run,
                                world_state::CommitSeq::new(seq),
                            ),
                        },
                        test_approval(&client, GroupId(1)),
                        Vec::new(),
                    )
                    .unwrap(),
                ))
                .unwrap();
            client.receive(Instant::now());
            if let Some(candidate) = client.prepare(GroupId(1), Instant::now()).unwrap() {
                client.adopt(GroupId(1), candidate, Instant::now()).unwrap();
            }
            client.send();
        }
        assert!(delivered, "持续小事实不应耗尽大页积累字节空间的机会");
    }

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

    // 最后一个订阅号可使用且耗尽后保留原需求而不回绕。
    #[test]
    fn final_subscription_id_is_usable_and_exhaustion_preserves_interest_without_wrapping() {
        let min = NonZeroUsize::MIN;
        let queue = net::QueueLimits {
            messages: min,
            bytes: min,
        };
        let (transport, _server) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let replica = ReplicaLimits {
            pending_batches: min,
            chunks_per_batch: min,
            staged_chunks: min,
            staged_bytes: min,
            rebuild_bytes: min,
            confirmed_chunks: min,
            confirmed_bytes: min,
            max_wait: std::time::Duration::from_secs(1),
        };
        let limits = ClientLimits {
            audit: crate::ClientAuditLimits::for_replica(replica).unwrap(),
            groups: min,
            pending_facts: min,
            pending_fact_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            receive: net::ReceiveLimits {
                owned_bytes: NonZeroUsize::new(128 * 1024 * 1024).unwrap(),
                construction_extra_bytes: 0,
            },
            receive_control: min,
            receive_chunks: min,
            send_control: min,
            resync_attempts: min,
            replica,
        };
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let mut client = ClientSession::new(
            run,
            Arc::new(content::compile(&[]).unwrap()),
            SessionId::new(uuid::Uuid::from_u128(2)),
            limits,
            transport,
        )
        .unwrap();
        client.next_serial = Some(NonZeroU64::MAX);
        let pos = WorldPos::new(SpaceId(1), [0; 3]);
        let center = ChunkKey::containing(pos);
        let last = client.request(GroupId(0), center, 0, 0, 0, 0).unwrap();
        assert_eq!(last.serial(), NonZeroU64::MAX);
        assert_eq!(client.request(GroupId(0), center, 0, 0, 0, 1), Ok(last));
        assert!(client.cancel(GroupId(0)));
        assert_eq!(
            client.request(GroupId(0), center, 0, 0, 0, 0),
            Err(ClientError::CounterExhausted)
        );
        assert_eq!(client.group_count(), 0);
        assert_eq!(client.status(), ConnectionStatus::Online);
    }

    // 恰到正常期限的 Read 不分配新页，迟到 Finish 保留 TimedOut stop 并按结束屏障收尾。
    #[test]
    fn late_audit_read_and_finish_preserve_the_timed_out_stop() {
        let (mut client, _, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        let now = Instant::now();
        client.begin_audit(round, boundary, now).unwrap();
        client.audit.as_mut().unwrap().force_frozen_for_test();
        let expired = now + client.limits.audit.max_duration;
        client
            .receive_control(
                ServerControl::AuditRead {
                    round,
                    offset: 0,
                    credit: std::num::NonZeroU32::MIN,
                },
                expired,
            )
            .unwrap();
        client
            .receive_control(
                ServerControl::AuditFinish {
                    round,
                    outcome: AuditOutcome::Reconciled,
                },
                expired,
            )
            .unwrap();
        let through = client.fact_prefix();
        client
            .audit
            .as_mut()
            .unwrap()
            .advance(expired, client.limits.audit, through, &mut client.facts)
            .unwrap();
        assert!(matches!(
            client.facts.front().unwrap().control(),
            net::ClientControl::AuditEnded {
                round: actual,
                end: net::AuditEnd::Stopped(AuditStop::TimedOut)
            } if actual == round
        ));
    }

    // send_page 的独立期限检查阻止已构造页面进入传输，并以原页状态启动正常超时收尾。
    #[test]
    fn page_send_checks_the_deadline_before_transport_acceptance() {
        let (mut client, mut server, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let now = Instant::now();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        client.audit = Some(ClientAudit::new(round, Some(GroupId(0)), boundary, now));
        let page = ClientControl::AuditPage {
            round,
            offset: 0,
            entries: vec![net::HoldingEntry {
                key: ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap(),
                revision: world_state::ChunkRevisionId::from_hash(blake3::hash(b"outgoing-page")),
                observed: boundary.at(),
            }]
            .into_boxed_slice(),
        };
        client.audit.as_mut().unwrap().queue_page_for_test(page);
        assert!(matches!(
            client.send_page(now + client.limits.audit.max_duration),
            Ok(SendProgress::Idle)
        ));
        assert!(client.audit.as_mut().unwrap().take_page().is_none());
        assert!(matches!(
            server.try_receive(receive_limits()),
            Err(ReceiveError::Empty)
        ));
        let mut facts = Facts::default();
        let through = client.fact_prefix();
        client
            .audit
            .as_mut()
            .unwrap()
            .advance(
                now + client.limits.audit.max_duration,
                client.limits.audit,
                through,
                &mut facts,
            )
            .unwrap();
        assert!(matches!(
            facts.front().unwrap().control(),
            ClientControl::AuditEnded {
                round: actual,
                end: net::AuditEnd::Stopped(AuditStop::TimedOut)
            } if actual == round
        ));
    }

    // Frozen 超过正常期限时仅跳过该屏障，Numbered 事实保持原 FIFO、序号与发送义务。
    #[test]
    fn expired_frozen_barrier_is_skipped_without_losing_numbered_facts() {
        let (mut client, mut server, subscription, key) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let now = Instant::now();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        let mut audit = ClientAudit::new(round, Some(GroupId(0)), boundary, now);
        audit.queue_frozen_for_test();
        client.audit = Some(audit);
        let first = NonZeroU64::MIN;
        let second = NonZeroU64::new(2).unwrap();
        client.facts.push(
            first,
            Fact::Discarded {
                subscription,
                keys: vec![key].into_boxed_slice(),
            },
        );
        client
            .facts
            .push_barrier(AuditBarrier::Frozen {
                round,
                boundary,
                through: Some(first),
                digest: net::HoldingDigestBuilder::new(client.content.id(), boundary).finish(),
                page_entries: std::num::NonZeroU32::MIN,
            })
            .unwrap();
        client.facts.push(
            second,
            Fact::Discarded {
                subscription,
                keys: Box::new([]),
            },
        );
        let expired = now + client.limits.audit.max_duration;
        assert!(matches!(client.send_fact(expired), Ok(SendProgress::Sent)));
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::AuditFrozen { .. }
        ));
        assert!(matches!(client.send_fact(expired), Ok(SendProgress::Sent)));
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::Discarded { fact, .. } if fact == second
        ));
        assert!(matches!(client.send_fact(expired), Ok(SendProgress::Sent)));
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Discarded {
                fact: first,
                subscription,
                keys: vec![key].into_boxed_slice(),
            }
        );
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Discarded {
                fact: second,
                subscription,
                keys: Box::new([]),
            }
        );
        let mut barriers = Facts::default();
        let through = client.fact_prefix();
        client
            .audit
            .as_mut()
            .unwrap()
            .advance(expired, client.limits.audit, through, &mut barriers)
            .unwrap();
        assert!(matches!(
            barriers.front().unwrap().control(),
            ClientControl::AuditEnded {
                round: actual,
                end: net::AuditEnd::Stopped(AuditStop::TimedOut)
            } if actual == round
        ));
    }

    // 多次用户停止保留第一次结束握手起点，不会因更新 stop 原因延长期限。
    #[test]
    fn repeated_stop_reasons_do_not_restart_the_ending_deadline() {
        let (mut client, _, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let started = Instant::now();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        client.begin_audit(round, boundary, started).unwrap();
        let first_stop = started + std::time::Duration::from_secs(1);
        let repeated_stop = first_stop + std::time::Duration::from_secs(2);
        let audit = client.audit.as_mut().unwrap();
        audit.stop(AuditStop::Cancelled, first_stop);
        audit.stop(AuditStop::Recovering, repeated_stop);
        assert_eq!(
            audit.check_deadline(
                (first_stop + client.limits.audit.max_duration)
                    .checked_sub(std::time::Duration::from_nanos(1))
                    .unwrap(),
                client.limits.audit,
            ),
            Ok(())
        );
        assert_eq!(
            audit.check_deadline(
                first_stop + client.limits.audit.max_duration,
                client.limits.audit
            ),
            Err(ClientFault::AuditTimedOut)
        );
    }

    // ending deadline 在发送端兑现；Ended 不会被 pop，后续 Numbered 队列和期限起点保持原样。
    #[test]
    fn expired_ended_barrier_fails_before_popping_any_fact() {
        let (mut client, mut server, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let started = Instant::now();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        let mut audit = ClientAudit::new(round, Some(GroupId(0)), boundary, started);
        let ending_at = started + std::time::Duration::from_secs(1);
        audit.force_ended_for_test(AuditOutcome::Reconciled, ending_at);
        audit.queue_ended_for_test();
        client.audit = Some(audit);
        client
            .facts
            .push_barrier(AuditBarrier::Ended {
                round,
                end: net::AuditEnd::Finished,
            })
            .unwrap();
        client.facts.push(
            NonZeroU64::MIN,
            Fact::Discarded {
                subscription,
                keys: Box::new([]),
            },
        );
        let expired = ending_at + client.limits.audit.max_duration;
        assert!(matches!(
            client.send_fact(expired),
            Err(ClientFault::AuditTimedOut)
        ));
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::AuditEnded { round: actual, .. } if actual == round
        ));
        client.facts.pop();
        assert!(matches!(
            client.facts.front().unwrap().control(),
            ClientControl::Discarded {
                fact: NonZeroU64::MIN,
                ..
            }
        ));
        assert_eq!(
            client
                .audit
                .as_mut()
                .unwrap()
                .check_deadline(expired, client.limits.audit),
            Err(ClientFault::AuditTimedOut)
        );
        assert!(matches!(
            server.try_receive(receive_limits()),
            Err(ReceiveError::Empty)
        ));
    }

    // 迟到 Closed 在删除唯一轮次 owner 前兑现结束期限，仍保留可诊断的审计超时状态。
    #[test]
    fn late_audit_closed_does_not_retire_the_round_owner() {
        let (mut client, _, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        let now = Instant::now();
        client.begin_audit(round, boundary, now).unwrap();
        client
            .audit
            .as_mut()
            .unwrap()
            .force_ended_for_test(AuditOutcome::Reconciled, now);
        let expired = now + client.limits.audit.max_duration;
        assert_eq!(
            client.receive_control(
                ServerControl::AuditClosed {
                    round,
                    outcome: AuditOutcome::Reconciled,
                },
                expired,
            ),
            Err(ClientFault::AuditTimedOut)
        );
        assert!(client.audit.is_some());

        let (mut client, _, subscription, _) = established_client();
        let boundary = client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .holding_boundary()
            .unwrap();
        let round = AuditId::new(subscription, NonZeroU64::MIN);
        let now = Instant::now();
        client.begin_audit(round, boundary, now).unwrap();
        client
            .audit
            .as_mut()
            .unwrap()
            .force_ended_for_test(AuditOutcome::Reconciled, now);
        client
            .receive_control(
                ServerControl::AuditClosed {
                    round,
                    outcome: AuditOutcome::Reconciled,
                },
                (now + client.limits.audit.max_duration)
                    .checked_sub(std::time::Duration::from_nanos(1))
                    .unwrap(),
            )
            .unwrap();
        assert!(client.audit.is_none());
    }
}
