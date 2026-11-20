use std::{collections::BTreeMap, num::NonZeroU64, sync::Arc, time::Instant};

use bevy_ecs::prelude::Resource;
use content::CompiledContent;
use net::{
    ClientControl, ClientTransport, ReceiveError, SendRejected, ServerControl, SessionId,
    SubscriptionId,
};
use space::{ChunkKey, VoxelBox};
use world_state::WorldRun;

use crate::{
    AdoptOutcome, ClientError, ClientFault, ClientLimits, ExitPolicy, GroupId, PreparedBatch,
    Replica, ReplicaError, SyncState, ViewChanges,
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
    sent_interest: Option<Interest>,
    resync_retirement: bool,
    attempts: usize,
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
    link: Link,
    groups: BTreeMap<GroupId, Group>,
    facts: Facts,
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
            next_fact: Some(NonZeroU64::MIN),
            limits,
            link: Link::Online(Box::new(transport)),
            groups: BTreeMap::new(),
            facts: Facts::default(),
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

    /// 设置本组最新需求，移动和优先级更新保持生命周期，返回订阅身份而非就绪凭证。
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
        if let Some(group) = self.groups.get_mut(&id) {
            if group.desired.is_some() {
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
                    sent_interest: None,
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
        let fact = Fact::Installed {
            batch: candidate.id(),
            discarded: candidate.discarded.clone(),
        };
        let serial = self.next_fact.ok_or(ReplicaError::FactCapacity)?;
        if self.facts.check(&fact, self.limits).is_err() {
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
        // 已采用事实先于任何订阅退役，采用后同帧移动也不会丢失旧生命周期的回执。
        while let Some(pending) = self.facts.front() {
            if budget == 0 {
                return Ok(());
            }
            if !send_one(&mut self.link, pending.control())? {
                return Ok(());
            }
            self.facts.pop();
            budget -= 1;
        }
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
                group.sent_interest = None;
                group.resync_retirement = false;
                budget -= 1;
            }
            if let Some(interest) = group.desired {
                if group.sent.is_none() || group.sent_interest != Some(interest) {
                    if budget == 0 {
                        break;
                    }
                    let subscription = group.replica.subscription();
                    let control = if group.sent.is_some() {
                        ClientControl::UpdateInterest {
                            subscription,
                            load: interest.load,
                            retention: interest.retention,
                            priority: interest.priority,
                        }
                    } else {
                        ClientControl::Subscribe {
                            subscription,
                            load: interest.load,
                            retention: interest.retention,
                            priority: interest.priority,
                        }
                    };
                    if !send_one(&mut self.link, control)? {
                        break;
                    }
                    group.sent = Some(subscription);
                    group.sent_interest = Some(interest);
                    budget -= 1;
                }
                if group.sent == Some(group.replica.subscription()) {
                    while let Some(control) = group.replica.next_repair() {
                        if budget == 0 {
                            return Ok(());
                        }
                        if !send_one(&mut self.link, control.clone())? {
                            return Ok(());
                        }
                        group.replica.repair_sent(&control);
                        budget -= 1;
                    }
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
    use std::num::NonZeroUsize;

    use net::ServerTransport;
    use space::{SpaceId, WorldPos};
    use world_state::{RunEpoch, WorldId};

    use super::*;
    use crate::ReplicaLimits;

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
        let limits = ClientLimits {
            groups: min,
            pending_facts: count,
            pending_fact_bytes: queue.bytes,
            receive_control: count,
            receive_chunks: count,
            send_control: count,
            resync_attempts: min,
            replica: ReplicaLimits {
                pending_batches: count,
                chunks_per_batch: count,
                staged_chunks: count,
                staged_bytes: queue.bytes,
                confirmed_chunks: count,
                confirmed_bytes: queue.bytes,
                max_wait: std::time::Duration::from_secs(5),
            },
        };
        let mut client = ClientSession::new(
            run,
            Arc::clone(&content),
            SessionId::new(uuid::Uuid::from_u128(2)),
            limits,
            transport,
        );
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let bounds = VoxelBox::new(key.origin(), key.origin()).unwrap();
        let subscription = client.request(GroupId(0), bounds, bounds, 0).unwrap();
        client.send();
        server.try_receive().unwrap();
        let batch = net::BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Snapshot {
                        at: world_state::CommitPoint::baseline(run),
                    },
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
        server.try_receive().unwrap();
        (client, server, subscription, key)
    }

    // 最后事实号可分配给已发生的丢弃，待发槽占用此号后不能再采用新事实。
    #[test]
    fn final_fact_sequence_is_reserved_before_mutating_held_state() {
        let (mut client, mut server, subscription, key) = established_client();
        client.next_fact = Some(NonZeroU64::MAX);
        assert_eq!(client.discard(GroupId(0), vec![key]), Ok(1));
        assert!(client.next_fact.is_none());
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
            server.try_receive().unwrap(),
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
            assert_eq!(server.try_receive().unwrap(), blocker);
        }
        client.send();
        assert_eq!(
            server.try_receive().unwrap(),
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
        let old = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
        assert_eq!(
            client.discard(GroupId(0), vec![key]),
            Err(ClientError::FactCapacity)
        );
        assert_eq!(client.next_fact, expected);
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
        let limits = ClientLimits {
            groups: min,
            pending_facts: min,
            pending_fact_bytes: NonZeroUsize::new(1_000_000).unwrap(),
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
        assert_eq!(client.request(GroupId(0), bounds, bounds, 1), Ok(last));
        assert!(client.cancel(GroupId(0)));
        assert_eq!(
            client.request(GroupId(0), bounds, bounds, 0),
            Err(ClientError::CounterExhausted)
        );
        assert_eq!(client.group_count(), 0);
        assert_eq!(client.status(), ConnectionStatus::Online);
    }
}
