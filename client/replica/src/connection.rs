use std::{
    collections::BTreeMap,
    fmt,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Instant,
};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use net::{
    ClientControl, ClientTransport, ReceiveError, SendError, ServerControl, SessionId,
    SubscriptionId,
};
use space::VoxelBox;
use world_state::WorldRun;

use crate::{AdoptOutcome, PreparedBatch, Replica, ReplicaError, ReplicaLimits, SyncState};

/// 客户端观察来源的本地组身份，不充当会话、世界或持久身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GroupId(pub u64);

/// 连接收发与需求合并预算，区域装配预算逐完整组计算。
#[derive(Debug, Clone, Copy)]
pub struct ClientLimits {
    /// 包括尚待取消完成的组数，控制背压不能使取消目录无界增长。
    pub groups: NonZeroUsize,
    /// 每次更新最多接收的控制消息数。
    pub receive_control: NonZeroUsize,
    /// 每次更新最多接收的区域结果数。
    pub receive_chunks: NonZeroUsize,
    /// 每次更新最多成功发送的控制消息数。
    pub send_control: NonZeroUsize,
    /// 每组连续失败后允许重新建立完整快照的次数，采用成功后归零。
    pub resync_attempts: NonZeroUsize,
    /// 每组各自的装配与确认预算，总组数另由 groups 约束。
    pub replica: ReplicaLimits,
}

/// 本地需求尚未接纳，现有连接与其他组不受影响。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientError {
    /// 已安装连接，不能覆盖状态或重复登记系统。
    AlreadyInstalled,
    /// 连接已经结束，须建立新的会话。
    ConnectionClosed,
    /// 滞回范围没有包含同空间加载范围。
    InvalidRetention,
    /// 新组会超过预算，已有组的最新需求仍可合并更新。
    GroupLimit,
    /// 本会话的订阅序号耗尽。
    CounterExhausted,
    /// 局部订阅生命周期操作失败。
    Replica(ReplicaError),
}
impl fmt::Display for ClientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyInstalled => formatter.write_str("客户端 App 已安装连接"),
            Self::ConnectionClosed => formatter.write_str("客户端连接已经结束"),
            Self::InvalidRetention => formatter.write_str("滞回范围必须包含同空间加载范围"),
            Self::GroupLimit => formatter.write_str("客户端订阅组数超出预算"),
            Self::CounterExhausted => formatter.write_str("客户端订阅序号耗尽"),
            Self::Replica(error) => write!(formatter, "客户端订阅操作失败：{error}"),
        }
    }
}
impl std::error::Error for ClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Replica(error) => Some(error),
            _ => None,
        }
    }
}

/// 连接不能继续可靠同步的明确原因，最后完整确认状态仍可读取。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientFault {
    /// 单条控制消息超过传输上限。
    MessageTooLarge,
    /// 本会话订阅号耗尽，不能复用旧身份。
    CounterExhausted,
    /// 结果不满足来源或逻辑一致性合同。
    Replica {
        /// 失败的完整组。
        group: GroupId,
        /// 领域诊断。
        error: ReplicaError,
    },
    /// 同一组无法在预算内恢复，结束慢连接而不是无限重试。
    ResyncLimit {
        /// 连续失败的组。
        group: GroupId,
    },
}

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
#[derive(Clone, Copy, PartialEq, Eq)]
struct Interest {
    load: VoxelBox,
    retention: VoxelBox,
    priority: u8,
}
struct Group {
    replica: Replica,
    desired: Option<Interest>,
    sent: Option<SubscriptionId>,
    resync_retirement: bool,
    attempts: usize,
}

/// 客户端连接与完整组的所有者，合并尚未发送的最新需求，不积累逐次移动命令。
///
/// 每组最多保留一个服务端仍可能持有的订阅和一个最新期望订阅。变更或取消
/// 一个组不会重启无关组。跨组事务必须由服务端先建立完整共同边界，不能拆开确认。
#[derive(Resource)]
pub struct ClientSession {
    run: WorldRun,
    content: Arc<CompiledContent>,
    session: SessionId,
    next_serial: Option<NonZeroU64>,
    limits: ClientLimits,
    link: Link,
    groups: BTreeMap<GroupId, Group>,
}
impl ClientSession {
    /// 接入已建立的连接，不创建权威世界、生成器或隐藏的 I/O 线程。
    #[must_use]
    pub fn new(
        run: WorldRun,
        content: Arc<CompiledContent>,
        session: SessionId,
        limits: ClientLimits,
        transport: impl ClientTransport + Send + Sync + 'static,
    ) -> Self {
        Self {
            run,
            content,
            session,
            next_serial: Some(NonZeroU64::MIN),
            limits,
            link: Link::Online(Box::new(transport)),
            groups: BTreeMap::new(),
        }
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

    fn allocate(&mut self) -> Option<SubscriptionId> {
        let serial = self.next_serial?;
        self.next_serial = serial.checked_add(1);
        Some(SubscriptionId::new(self.session, serial))
    }

    /// 设置本组最新需求，相同需求不换生命周期。返回当前期望订阅，尚不表示已供给。
    ///
    /// 控制队列满时保留期望事实。反复移动只替换该组最新需求，不丢失其他组的需求。
    ///
    /// # Errors
    ///
    /// 连接结束、范围无效、新组超预算或身份耗尽时拒绝，不改变已接纳需求。
    pub fn request(
        &mut self,
        id: GroupId,
        load: VoxelBox,
        retention: VoxelBox,
        priority: u8,
    ) -> Result<SubscriptionId, ClientError> {
        if self.status() != ConnectionStatus::Online {
            return Err(ClientError::ConnectionClosed);
        }
        if !retention.contains(load.min()) || !retention.contains(load.max_inclusive()) {
            return Err(ClientError::InvalidRetention);
        }
        let desired = Interest {
            load,
            retention,
            priority,
        };
        if let Some(group) = self.groups.get(&id) {
            if group.desired == Some(desired) {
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
            group.resync_retirement = false;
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
                    resync_retirement: false,
                    attempts: 0,
                },
            );
        }
        Ok(subscription)
    }

    /// 取消本组并作废候选，必要取消消息在控制背压下仍保持待发送。
    pub fn cancel(&mut self, id: GroupId) -> bool {
        let Some(group) = self.groups.get_mut(&id) else {
            return false;
        };
        group.replica.invalidate();
        group.desired = None;
        group.resync_retirement = false;
        if group.sent.is_none() {
            self.groups.remove(&id);
        }
        true
    }

    /// 取得本组只读副本，重订阅等待时仍可读到此前完整确认状态。
    #[must_use]
    pub fn replica(&self, id: GroupId) -> Option<&Replica> {
        self.groups.get(&id).map(|group| &group.replica)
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
    /// # Errors
    ///
    /// 完整性、容量或时间错误时保留旧视图，连接层按故障性质恢复或结束连接。
    pub fn prepare(
        &mut self,
        id: GroupId,
        now: Instant,
    ) -> Result<Option<PreparedBatch>, ReplicaError> {
        let result = self
            .groups
            .get_mut(&id)
            .map_or(Ok(None), |group| group.replica.prepare(now));
        if let Err(error) = result {
            self.handle_error(id, error);
        }
        result
    }

    /// 应用层配套交互状态准备完成后，在独占采用阶段发布整组候选。
    ///
    /// # Errors
    ///
    /// 候选等待超时则不发布，连接层安排重新同步。失效凭证返回 Stale。
    pub fn adopt(
        &mut self,
        id: GroupId,
        candidate: PreparedBatch,
        now: Instant,
    ) -> Result<AdoptOutcome, ReplicaError> {
        let result = if let Some(group) = self.groups.get_mut(&id) {
            group.replica.adopt(candidate, now)
        } else {
            Ok(AdoptOutcome::Stale)
        };
        match result {
            Ok(AdoptOutcome::Applied(_)) => {
                if let Some(group) = self.groups.get_mut(&id) {
                    group.attempts = 0;
                }
            }
            Err(error) => self.handle_error(id, error),
            Ok(AdoptOutcome::Stale) => {}
        }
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
            ReplicaError::BaseMismatch | ReplicaError::Capacity | ReplicaError::TimedOut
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

    pub(crate) fn receive(&mut self, now: Instant) {
        for _ in 0..self.limits.receive_control.get() {
            let incoming = match &mut self.link {
                Link::Online(transport) => transport.try_receive_control(),
                _ => return,
            };
            match incoming {
                Ok(control) => {
                    let subscription = match &control {
                        ServerControl::Manifest(manifest) => manifest.id().subscription(),
                        ServerControl::Cancelled(batch) => batch.subscription(),
                    };
                    if let Some(id) = self.group_for(subscription)
                        && let Some(group) = self.groups.get_mut(&id)
                        && let Err(error) = group.replica.receive_control(control, now)
                    {
                        self.handle_error(id, error);
                    }
                }
                Err(ReceiveError::Empty) => break,
                Err(ReceiveError::Disconnected) => {
                    self.disconnect();
                    return;
                }
            }
        }
        for _ in 0..self.limits.receive_chunks.get() {
            let incoming = match &mut self.link {
                Link::Online(transport) => transport.try_receive_chunk(),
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
            }
        }
        for group in self.groups.values_mut() {
            group.replica.expire(now);
        }
    }

    fn recover(&mut self) -> Result<(), ClientFault> {
        let failed: Vec<_> = self
            .groups
            .iter()
            .filter_map(|(&id, group)| {
                (group.desired.is_some() && group.replica.state() == SyncState::NeedsResync)
                    .then_some(id)
            })
            .collect();
        for id in failed {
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
                group.attempts += 1;
                group.resync_retirement = true;
            }
        }
        Ok(())
    }

    pub(crate) fn send(&mut self) {
        if self.status() != ConnectionStatus::Online {
            return;
        }
        match self.recover().and_then(|()| self.send_latest()) {
            Err(fault) => self.fail(fault),
            Ok(()) if self.status() == ConnectionStatus::Disconnected => self.disconnect(),
            Ok(()) => {}
        }
    }

    fn send_latest(&mut self) -> Result<(), ClientFault> {
        let mut order: Vec<_> = self
            .groups
            .iter()
            .map(|(&id, group)| (group.replica.subscription().serial(), id))
            .collect();
        order.sort_unstable();
        let mut budget = self.limits.send_control.get();
        for (_, id) in order {
            let Some(group) = self.groups.get_mut(&id) else {
                continue;
            };
            let desired = group.desired.map(|_| group.replica.subscription());
            if group.sent != desired
                && let Some(sent) = group.sent
            {
                if budget == 0 {
                    break;
                }
                let control = if group.resync_retirement {
                    ClientControl::Resync(sent)
                } else {
                    ClientControl::Cancel(sent)
                };
                if !send_one(&mut self.link, control)? {
                    break;
                }
                group.sent = None;
                group.resync_retirement = false;
                budget -= 1;
            }
            if let Some(interest) = group.desired {
                if group.sent.is_none() {
                    if budget == 0 {
                        break;
                    }
                    let subscription = group.replica.subscription();
                    if !send_one(
                        &mut self.link,
                        ClientControl::Subscribe {
                            subscription,
                            load: interest.load,
                            retention: interest.retention,
                            priority: interest.priority,
                        },
                    )? {
                        break;
                    }
                    group.sent = Some(subscription);
                    budget -= 1;
                }
            } else if group.sent.is_none() {
                self.groups.remove(&id);
            }
        }
        Ok(())
    }
}

fn send_one(link: &mut Link, message: ClientControl) -> Result<bool, ClientFault> {
    let Link::Online(transport) = link else {
        return Ok(false);
    };
    match transport.try_send(message) {
        Ok(()) => Ok(true),
        // 需求事实仍由组持有，下次按最新事实重建控制消息，不另建无界重试队列。
        Err(SendError::Full(_)) => Ok(false),
        Err(SendError::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
        Err(SendError::Disconnected(_)) => {
            *link = Link::Disconnected;
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use space::{SpaceId, WorldPos};
    use world_state::{RunEpoch, WorldId};

    #[test]
    fn 最后一个订阅号可使用且耗尽后保留原需求而不回绕() {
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
        let limits = ClientLimits {
            groups: min,
            receive_control: min,
            receive_chunks: min,
            send_control: min,
            resync_attempts: min,
            replica: ReplicaLimits {
                pending_batches: min,
                chunks_per_batch: min,
                staged_chunks: min,
                staged_bytes: min,
                confirmed_chunks: min,
                confirmed_bytes: min,
                max_wait: std::time::Duration::from_secs(1),
            },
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
        );
        client.next_serial = Some(NonZeroU64::MAX);
        let pos = WorldPos::new(SpaceId(1), [0; 3]);
        let bounds = VoxelBox::new(pos, pos).unwrap();
        let last = client.request(GroupId(0), bounds, bounds, 0).unwrap();
        assert_eq!(last.serial(), NonZeroU64::MAX);
        assert_eq!(
            client.request(GroupId(0), bounds, bounds, 1),
            Err(ClientError::CounterExhausted)
        );
        assert_eq!(client.replica(GroupId(0)).unwrap().subscription(), last);
        assert_eq!(
            client.groups[&GroupId(0)]
                .desired
                .map(|interest| interest.priority),
            Some(0)
        );
        assert_eq!(client.status(), ConnectionStatus::Online);
    }
}
