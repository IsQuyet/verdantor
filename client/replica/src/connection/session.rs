use std::{collections::BTreeMap, num::NonZeroU64, sync::Arc};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use net::{
    AuditId, AuditOutcome, ClientTransport, InterestApproval, InterestCapacity, MovementSwitch,
    MovementSwitchOutcome, SessionId, SubscriptionId,
};
use world_state::WorldRun;

use super::{
    edit::EditClientState,
    interest::{Interest, InterestState},
    motion_stream::MotionState,
    prediction::Prediction,
};
use crate::{
    CacheError, CachedChunks, ClientError, ClientFault, ClientLimits, GroupId, Replica,
    ReplicaError, SyncState, ViewChanges, audit::ClientAudit, cache::CacheExchange, facts::Facts,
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

pub(super) enum Link {
    Online(Box<dyn ClientTransport + Send + Sync>),
    Disconnected,
    Failed(ClientFault),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Retirement {
    None,
    Cancel,
    Resync,
    DeferredRestart,
    DeferredRecovery,
}

pub(super) struct PendingMovementSwitch {
    pub(super) request: MovementSwitch,
    pub(super) sent: bool,
}

pub(super) struct Group {
    pub(super) replica: Replica,
    pub(super) desired: Option<Interest>,
    pub(super) sent: Option<SubscriptionId>,
    pub(super) interest: InterestState,
    pub(super) retirement: Retirement,
    pub(super) attempts: usize,
    pub(super) audit_retiring: bool,
    pub(super) prediction: Prediction,
}

/// 客户端连接与完整组的所有者，合并尚未发送的最新需求，不积累逐次移动命令。
///
/// 普通需求更新保持订阅和在途装配，每组只保留最新需求及已发送需求。
/// 显式取消和故障恢复才退役生命周期。跨组事务由服务端先建立共同边界，不能拆开确认。
#[derive(Resource)]
pub struct ClientSession {
    pub(super) run: WorldRun,
    pub(super) content: Arc<CompiledContent>,
    pub(super) session: SessionId,
    pub(super) next_serial: Option<NonZeroU64>,
    pub(super) next_fact: Option<NonZeroU64>,
    pub(super) limits: ClientLimits,
    pub(super) interest_capacity: InterestCapacity,
    pub(super) link: Link,
    pub(super) groups: BTreeMap<GroupId, Group>,
    pub(super) facts: Facts,
    pub(super) cache: Option<CacheExchange>,
    pub(super) audit: Option<ClientAudit>,
    pub(super) latest_audit: u64,
    pub(super) last_closed_audit: Option<(AuditId, AuditOutcome)>,
    pub(super) edit: EditClientState,
    pub(super) motion: Option<MotionState>,
    pub(super) movement_switch: Option<PendingMovementSwitch>,
    pub(super) movement_switch_outcome: Option<MovementSwitchOutcome>,
    pub(super) send_class: u8,
    pub(super) group_cursor: usize,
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
            edit: EditClientState::default(),
            motion: None,
            movement_switch: None,
            movement_switch_outcome: None,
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

    /// 本连接绑定的世界与启动世代身份。
    #[must_use]
    pub const fn run(&self) -> WorldRun {
        self.run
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

    pub(super) fn fact_prefix(&self) -> Option<NonZeroU64> {
        match self.next_fact {
            Some(next) => NonZeroU64::new(next.get() - 1),
            None => Some(NonZeroU64::MAX),
        }
    }

    pub(super) fn allocate(&mut self) -> Option<SubscriptionId> {
        let serial = self.next_serial?;
        self.next_serial = serial.checked_add(1);
        Some(SubscriptionId::new(self.session, serial))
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

    /// 关闭连接并作废所有在途组，保留最后完整视图供断线表现使用。
    pub fn disconnect(&mut self) {
        if !matches!(self.link, Link::Failed(_)) {
            self.link = Link::Disconnected;
        }
        self.edit.clear_outbound();
        self.movement_switch = None;
        self.clear_motion();
        for group in self.groups.values_mut() {
            group.replica.invalidate();
            group
                .prediction
                .clear(self.limits.replica.confirmed_chunks.get());
        }
    }

    pub(super) fn fail(&mut self, fault: ClientFault) {
        self.link = Link::Failed(fault);
        self.edit.clear_outbound();
        self.movement_switch = None;
        self.clear_motion();
        for group in self.groups.values_mut() {
            group.replica.invalidate();
            group
                .prediction
                .clear(self.limits.replica.confirmed_chunks.get());
        }
    }

    pub(super) fn handle_error(&mut self, id: GroupId, error: ReplicaError) {
        if let Some(group) = self.groups.get_mut(&id)
            && group.replica.state() == SyncState::NeedsResync
        {
            group
                .prediction
                .clear(self.limits.replica.confirmed_chunks.get());
        }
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

    pub(super) fn group_for(&self, subscription: SubscriptionId) -> Option<GroupId> {
        self.groups.iter().find_map(|(&id, group)| {
            (group.desired.is_some()
                && group.sent == Some(subscription)
                && group.replica.subscription() == subscription)
                .then_some(id)
        })
    }

    pub(super) fn validate_manifest_approval(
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
}
