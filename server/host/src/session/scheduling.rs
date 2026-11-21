use std::{
    collections::BTreeMap,
    ops::Bound::{Excluded, Unbounded},
    time::Instant,
};

use net::{AuditId, InterestResponse, SessionId};
use world::Residency;
use worldgen::Generator;

use crate::{DisconnectReason, SessionLimits, audit::AuditControlId, cache::CacheControlId};

use super::{
    delivery::{Channel, DeliveryHead, SendOutcome},
    owner::Session,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OwnerSlot {
    Cache,
    Audit,
    Interest(u64),
    Subscription(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ItemIdentity {
    Cache(CacheControlId),
    Audit(AuditId, AuditControlId),
    Delivery(DeliveryHead),
    Interest(InterestResponse),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Responsibility {
    session: SessionId,
    owner: OwnerSlot,
    item: ItemIdentity,
    channel: Channel,
}

/// 一个 token 只保留原 owner 的身份，不移动或复制消息。
pub(super) struct SendScheduler {
    after: Option<OwnerSlot>,
    control: Option<Responsibility>,
    chunk: Option<Responsibility>,
}

impl SendScheduler {
    pub(super) const fn new() -> Self {
        Self {
            after: None,
            control: None,
            chunk: None,
        }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new();
    }

    fn responsibility(&self, channel: Channel) -> Option<Responsibility> {
        match channel {
            Channel::Control => self.control,
            Channel::Chunk => self.chunk,
        }
    }

    fn set(&mut self, channel: Channel, value: Option<Responsibility>) {
        match channel {
            Channel::Control => self.control = value,
            Channel::Chunk => self.chunk = value,
        }
    }
}

impl Session {
    pub(crate) fn supply_with_clock<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        mut budget: usize,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        let bytes = self.pending_payload_bytes()?;
        if bytes > limits.pending_payload_bytes.get() {
            return Err(DisconnectReason::DeliveryInvariant("连接冻结预留超出限额"));
        }
        if self.connection.is_none() {
            self.cache
                .retire_step(limits.cache.entries_per_tick_per_connection.get());
            if let Some(audit) = &mut self.audit
                && audit.retire_disconnected(limits.audit.entries_per_tick_per_connection.get())
            {
                self.audit = None;
            }
            return Ok(());
        }
        // 各 owner 在自身生效点采样；准备和生成等待不建立批次期限。
        self.check_batch_deadlines(limits, clock())?;
        self.cache.advance(limits.cache, clock())?;
        self.start_audit(limits, clock())?;
        self.advance_audit(residency, limits, clock())?;
        self.prepare_round(residency, limits, clock, bytes)?;
        self.invalidate_responsibilities();
        while budget > 0 {
            let audit_before = self.audit.as_ref().map(crate::audit::AuditRound::id);
            if !self.send_round(&mut budget, limits, clock)? {
                break;
            }
            if audit_before.is_some() && self.audit.is_none() {
                // Closed 接纳后同 tick 恢复该组供给，保留既有结束屏障的交接行为。
                self.prepare_round(residency, limits, clock, self.pending_payload_bytes()?)?;
            }
            self.invalidate_responsibilities();
        }
        self.refresh_send_deadlines(limits, clock())
    }

    #[cfg(test)]
    pub(crate) fn supply<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.supply_with_clock(residency, limits, budget, &mut || now)
    }

    fn refresh_send_deadlines(
        &mut self,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.check_batch_deadlines(limits, now)?;
        self.cache.check_deadline(now)?;
        if let Some(audit) = &mut self.audit {
            audit.check_deadline(now, limits.audit)?;
        }
        self.invalidate_responsibilities();
        Ok(())
    }

    fn current_responsibility(&self, owner: OwnerSlot) -> Option<Responsibility> {
        let (item, channel) = match owner {
            OwnerSlot::Cache => (
                ItemIdentity::Cache(self.cache.control_id()?),
                Channel::Control,
            ),
            OwnerSlot::Audit => {
                let audit = self.audit.as_ref()?;
                (
                    ItemIdentity::Audit(audit.id(), audit.control_id()?),
                    Channel::Control,
                )
            }
            OwnerSlot::Interest(key) => (
                ItemIdentity::Interest(*self.interests.get(&key)?.pending.as_deref()?),
                Channel::Control,
            ),
            OwnerSlot::Subscription(key) => {
                let subscription = self.subscriptions.get(&key)?;
                if subscription.retiring
                    || self
                        .audit
                        .as_ref()
                        .is_some_and(|audit| audit.id().subscription() == subscription.id)
                {
                    return None;
                }
                let head = subscription.delivery.as_ref()?.head()?;
                (ItemIdentity::Delivery(head), head.channel)
            }
        };
        Some(Responsibility {
            session: self.id,
            owner,
            item,
            channel,
        })
    }

    fn invalidate_responsibilities(&mut self) {
        let control = self
            .scheduler
            .control
            .filter(|token| self.current_responsibility(token.owner) == Some(*token));
        let chunk = self
            .scheduler
            .chunk
            .filter(|token| self.current_responsibility(token.owner) == Some(*token));
        self.scheduler.control = control;
        self.scheduler.chunk = chunk;
    }

    fn send_round(
        &mut self,
        budget: &mut usize,
        limits: SessionLimits,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<bool, DisconnectReason> {
        let probes = self
            .interests
            .len()
            .checked_mul(2)
            .and_then(|slots| slots.checked_add(2))
            .ok_or(DisconnectReason::DeliveryInvariant("发送探查数量溢出"))?;
        let mut previous = self.scheduler.after;
        for _ in 0..probes {
            self.refresh_send_deadlines(limits, clock())?;
            let owner = next_owner(&self.interests, previous);
            previous = Some(owner);
            let Some(candidate) = self.current_responsibility(owner) else {
                continue;
            };
            if self
                .scheduler
                .responsibility(candidate.channel)
                .is_some_and(|token| token != candidate)
            {
                continue;
            }
            let now = clock();
            self.refresh_send_deadlines(limits, now)?;
            if self.current_responsibility(owner) != Some(candidate) {
                continue;
            }
            if self.attempt_owner(owner, budget, limits, now)? {
                self.scheduler.set(candidate.channel, None);
                self.scheduler.after = Some(owner);
                return Ok(true);
            }
            self.scheduler.set(candidate.channel, Some(candidate));
        }
        Ok(false)
    }

    fn attempt_owner(
        &mut self,
        owner: OwnerSlot,
        budget: &mut usize,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<bool, DisconnectReason> {
        let connection = self
            .connection
            .as_mut()
            .ok_or(DisconnectReason::DeliveryInvariant("发送仲裁时连接缺失"))?;
        let before = *budget;
        match owner {
            OwnerSlot::Cache => self
                .cache
                .send(connection.transport.as_mut(), budget, now)?,
            OwnerSlot::Audit => {
                let audit = self
                    .audit
                    .as_mut()
                    .ok_or(DisconnectReason::DeliveryInvariant("发送审计所有者缺失"))?;
                if let Some(retiring) =
                    audit.send(connection.transport.as_mut(), budget, limits.audit, now)?
                {
                    let id = audit.id();
                    self.retired_audit = Some(id);
                    self.audit = None;
                    if let Some(subscription) = self
                        .subscriptions
                        .get_mut(&id.subscription().serial().get())
                    {
                        subscription.retiring = retiring;
                        subscription.audit_at = now.checked_add(limits.audit.interval);
                    }
                }
            }
            OwnerSlot::Interest(key) => {
                let state =
                    self.interests
                        .get_mut(&key)
                        .ok_or(DisconnectReason::DeliveryInvariant(
                            "发送兴趣结果所有者缺失",
                        ))?;
                if state.send(connection.transport.as_mut())? {
                    *budget -= 1;
                }
            }
            OwnerSlot::Subscription(key) => {
                let subscription = self
                    .subscriptions
                    .get_mut(&key)
                    .ok_or(DisconnectReason::DeliveryInvariant("发送订阅所有者缺失"))?;
                let delivery = subscription
                    .delivery
                    .as_mut()
                    .ok_or(DisconnectReason::DeliveryInvariant("发送交付所有者缺失"))?;
                match delivery.send_one(connection.transport.as_mut())? {
                    SendOutcome::Full => return Ok(false),
                    SendOutcome::Accepted { repair, finished } => {
                        *budget -= 1;
                        if let Some(key) = repair {
                            subscription.reconciliation.repair_sent(key)?;
                        }
                        if finished {
                            subscription.delivery = None;
                            subscription.materialize_repair()?;
                        }
                    }
                }
            }
        }
        Ok(*budget < before)
    }
}

fn next_owner(
    interests: &BTreeMap<u64, super::interest::InterestState>,
    previous: Option<OwnerSlot>,
) -> OwnerSlot {
    match previous {
        None => OwnerSlot::Cache,
        Some(OwnerSlot::Cache) => OwnerSlot::Audit,
        Some(OwnerSlot::Audit) => interests
            .first_key_value()
            .map_or(OwnerSlot::Cache, |(&key, _)| OwnerSlot::Interest(key)),
        Some(OwnerSlot::Interest(key)) if interests.contains_key(&key) => {
            OwnerSlot::Subscription(key)
        }
        Some(OwnerSlot::Interest(key) | OwnerSlot::Subscription(key)) => interests
            .range((Excluded(key), Unbounded))
            .next()
            .map_or(OwnerSlot::Cache, |(&key, _)| OwnerSlot::Interest(key)),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet, VecDeque},
        num::{NonZeroU64, NonZeroUsize},
        sync::{Arc, Mutex},
        time::Duration,
    };

    use net::{
        BatchId, ChunkResult, ClientControl, HoldingDigestBuilder, HoldingEntry, PayloadSharing,
        ReceiveError, ReceiveLimits, SendRejected, ServerControl, ServerTransport, SubscriptionId,
    };
    use space::{ChunkKey, RegionId, SpaceId, VoxelBox};
    use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};

    use super::*;
    use crate::{
        ServerConnection,
        tests::publication::{edited_update, publication_fixture},
    };

    #[derive(Clone, Copy, Debug)]
    struct Accepted {
        channel: Channel,
        batch: Option<BatchId>,
        key: Option<ChunkKey>,
    }

    struct QueueState {
        controls: VecDeque<ServerControl>,
        chunks: VecDeque<ChunkResult>,
        requests: VecDeque<ClientControl>,
        log: Vec<Accepted>,
        control_bytes: usize,
        chunk_bytes: usize,
        control_limit: usize,
        chunk_limit: usize,
        block_control: bool,
        block_chunk: bool,
    }

    impl Default for QueueState {
        fn default() -> Self {
            Self {
                controls: VecDeque::new(),
                chunks: VecDeque::new(),
                requests: VecDeque::new(),
                log: Vec::new(),
                control_bytes: 0,
                chunk_bytes: 0,
                control_limit: 1_000_000,
                chunk_limit: 1_000_000,
                block_control: false,
                block_chunk: false,
            }
        }
    }

    fn control_bytes(message: &ServerControl) -> usize {
        size_of::<ServerControl>()
            + match message {
                ServerControl::InterestResult(response) => size_of_val(response.as_ref()),
                ServerControl::Manifest(manifest) => manifest.heap_bytes(),
                ServerControl::CachedTarget { target, .. } => target.memory_usage().total_bytes(),
                _ => 0,
            }
    }

    fn chunk_bytes(message: &ChunkResult) -> usize {
        size_of::<ChunkResult>() + message.update.memory_usage().heap_bytes
    }

    struct QueuedTransport(Arc<Mutex<QueueState>>);

    impl ServerTransport for QueuedTransport {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Shared
        }
        fn try_send_control(
            &mut self,
            message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            let mut state = self.0.lock().unwrap();
            let bytes = control_bytes(&message);
            if bytes > state.control_limit {
                return Err(SendRejected::TooLarge(message));
            }
            if state.block_control || state.control_bytes + bytes > state.control_limit {
                return Err(SendRejected::Full(message));
            }
            let (batch, key) = match &message {
                ServerControl::Manifest(manifest) => (Some(manifest.id()), None),
                ServerControl::CachedTarget { batch, target } => (Some(*batch), Some(target.key())),
                _ => (None, None),
            };
            state.log.push(Accepted {
                channel: Channel::Control,
                batch,
                key,
            });
            state.control_bytes += bytes;
            state.controls.push_back(message);
            Ok(())
        }
        fn try_send_chunk(
            &mut self,
            message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            let mut state = self.0.lock().unwrap();
            let bytes = chunk_bytes(&message);
            if bytes > state.chunk_limit {
                return Err(SendRejected::TooLarge(message));
            }
            if state.block_chunk || state.chunk_bytes + bytes > state.chunk_limit {
                return Err(SendRejected::Full(message));
            }
            state.log.push(Accepted {
                channel: Channel::Chunk,
                batch: Some(message.batch),
                key: Some(message.update.key()),
            });
            state.chunk_bytes += bytes;
            state.chunks.push_back(message);
            Ok(())
        }
        fn try_receive(&mut self, _limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
            self.0
                .lock()
                .unwrap()
                .requests
                .pop_front()
                .ok_or(ReceiveError::Empty)
        }
    }

    type Fixture = (
        world::Residency<worldgen::TerrainGenerator>,
        Session,
        SessionLimits,
        Arc<Mutex<QueueState>>,
        Instant,
    );

    fn two_subscriptions() -> Fixture {
        let (mut world, mut session, _client, mut limits) = publication_fixture();
        limits.subscriptions_per_connection = NonZeroUsize::new(2).unwrap();
        let subscription = SubscriptionId::new(session.id, NonZeroU64::new(2).unwrap());
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
        session.fixture_range(&mut world, subscription, bounds, bounds, 0);
        let now = Instant::now();
        session
            .requests(&mut world, &mut 1, limits, 8, now)
            .unwrap();
        let state = Arc::new(Mutex::new(QueueState::default()));
        session.connection = Some(ServerConnection::new(
            session.id,
            QueuedTransport(Arc::clone(&state)),
        ));
        (world, session, limits, state, now)
    }

    fn drain(state: &mut QueueState) -> (Vec<ServerControl>, Vec<ChunkResult>) {
        state.control_bytes = 0;
        state.chunk_bytes = 0;
        (
            state.controls.drain(..).collect(),
            state.chunks.drain(..).collect(),
        )
    }

    fn acknowledge_all(
        session: &mut Session,
        world: &mut world::Residency<worldgen::TerrainGenerator>,
        limits: SessionLimits,
        state: &Arc<Mutex<QueueState>>,
        now: Instant,
        fact: &mut u64,
    ) {
        let mut state = state.lock().unwrap();
        let (controls, chunks) = drain(&mut state);
        let batches = controls
            .into_iter()
            .map(|control| {
                let ServerControl::Manifest(manifest) = control else {
                    panic!("测试批次清单");
                };
                assert_eq!(
                    chunks
                        .iter()
                        .filter(|chunk| chunk.batch == manifest.id())
                        .count(),
                    manifest.required().len()
                );
                manifest.id()
            })
            .collect::<Vec<_>>();
        for batch in batches {
            *fact += 1;
            state.requests.push_back(ClientControl::Installed {
                fact: NonZeroU64::new(*fact).unwrap(),
                batch,
                discarded: Box::new([]),
            });
        }
        drop(state);
        session.requests(world, &mut 2, limits, 8, now).unwrap();
    }

    // 两个订阅持续有后继更新，sends=1 仍轮转实际接纳项，固定表起点不会占满发送预算。
    #[test]
    fn sustained_active_subscriptions_make_fair_progress_with_one_send_per_tick() {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let mut manifests = HashSet::new();
        let mut chunks = HashSet::new();
        let mut adopted = HashMap::new();
        let mut fact = 0;
        for tick in 0..80 {
            let at = now + Duration::from_millis(tick);
            session.requests(&mut world, &mut 2, limits, 8, at).unwrap();
            let Lookup::Known(snapshot) = world.snapshot(key) else {
                panic!("驻留事实");
            };
            world
                .publish(vec![edited_update(
                    &snapshot,
                    if tick % 2 == 0 { 200 } else { 201 },
                )])
                .unwrap();
            session.supply(&mut world, limits, 1, at).unwrap();
            assert!(session.pending_payload_bytes().unwrap() <= limits.pending_payload_bytes.get());
            let mut state = state.lock().unwrap();
            let (controls, updates) = drain(&mut state);
            for control in controls {
                if let ServerControl::Manifest(manifest) = control {
                    manifests.insert(manifest.id());
                }
            }
            for update in updates {
                chunks.insert(update.batch);
            }
            let ready = manifests.intersection(&chunks).copied().collect::<Vec<_>>();
            for batch in ready {
                manifests.remove(&batch);
                chunks.remove(&batch);
                fact += 1;
                *adopted
                    .entry(batch.subscription().serial().get())
                    .or_insert(0) += 1;
                state.requests.push_back(ClientControl::Installed {
                    fact: NonZeroU64::new(fact).unwrap(),
                    batch,
                    discarded: Box::new([]),
                });
            }
        }
        assert!(adopted[&1] >= 15 && adopted[&2] >= 15);
        assert!(i64::from(adopted[&1]).abs_diff(i64::from(adopted[&2])) <= 1);
        let state = state.lock().unwrap();
        assert_eq!(state.log.len(), 80);
        assert!(
            state
                .log
                .windows(2)
                .all(|pair| pair[0].batch.unwrap().subscription()
                    != pair[1].batch.unwrap().subscription())
        );
    }

    // 控制与区域各保留一项责任；一条通道满时另一通道仍服务其他订阅。
    #[test]
    fn blocked_control_and_chunk_channels_do_not_block_the_other_channel() {
        for blocked in [Channel::Control, Channel::Chunk] {
            let (mut world, mut session, limits, state, now) = two_subscriptions();
            session.supply(&mut world, limits, 1, now).unwrap();
            drain(&mut state.lock().unwrap());
            {
                let mut queue = state.lock().unwrap();
                queue.block_control = blocked == Channel::Control;
                queue.block_chunk = blocked == Channel::Chunk;
            }
            session.scheduler.after = Some(if blocked == Channel::Control {
                OwnerSlot::Subscription(1)
            } else {
                OwnerSlot::Audit
            });
            let before = state.lock().unwrap().log.len();
            session.supply(&mut world, limits, 1, now).unwrap();
            let queue = state.lock().unwrap();
            assert_eq!(queue.log.len(), before + 1);
            assert_ne!(queue.log.last().unwrap().channel, blocked);
            assert!(session.scheduler.responsibility(blocked).is_some());
        }
    }

    // 单项超出队列上限立即报告 MessageTooLarge，不建立永久等待责任。
    #[test]
    fn oversized_head_reports_a_terminal_message_size_fault() {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        state.lock().unwrap().control_limit = 1;
        assert!(matches!(
            session.supply(&mut world, limits, 1, now),
            Err(DisconnectReason::MessageTooLarge)
        ));
        assert!(session.scheduler.control.is_none());
    }

    fn pop_chunk(state: &mut QueueState) -> ChunkResult {
        let result = state.chunks.pop_front().unwrap();
        state.chunk_bytes -= chunk_bytes(&result);
        result
    }

    fn dense_subscriptions() -> Fixture {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        let mut fact = 0;
        session.supply(&mut world, limits, 8, now).unwrap();
        acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let Lookup::Known(original) = world.snapshot(key) else {
            panic!("原始驻留事实");
        };
        let dense = ChunkData::from_fn(|index| VoxelSample {
            natural: NaturalSample::new(
                NaturalId(0),
                128 + u8::try_from(index.linear() % 127).unwrap(),
            )
            .unwrap(),
            ..VoxelSample::AIR
        });
        world
            .publish(vec![world::ChunkUpdate {
                key,
                base: original.changed_at(),
                data: content::ContentChunk::new(Arc::clone(original.data().content()), dense)
                    .unwrap(),
            }])
            .unwrap();
        session.supply(&mut world, limits, 8, now).unwrap();
        acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
        (world, session, limits, state, now)
    }

    // 大 Full 修复取得字节积累责任后，同通道的小 Patch 不消费逐步释放的空间。
    #[test]
    fn large_repair_accumulates_bytes_without_small_updates_stealing_capacity() {
        let (mut world, mut session, limits, state, now) = dense_subscriptions();
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let Lookup::Known(current) = world.snapshot(key) else {
            panic!("详细驻留载荷");
        };
        world.publish(vec![edited_update(&current, 200)]).unwrap();
        session.supply(&mut world, limits, 2, now).unwrap();
        session.supply(&mut world, limits, 1, now).unwrap();
        let filler = pop_chunk(&mut state.lock().unwrap());
        assert_eq!(filler.batch.subscription().serial().get(), 1);
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::MissingBase {
                batch: filler.batch,
                key,
                target: filler.update.revision(),
            });
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
        let repair = session.subscriptions[&1]
            .delivery
            .as_ref()
            .unwrap()
            .repair_result()
            .unwrap();
        let big = chunk_bytes(repair);
        let small = chunk_bytes(&filler);
        assert!(big > 2 * small);
        {
            let mut queue = state.lock().unwrap();
            queue.chunk_limit = big + 2 * small;
            for _ in 0..4 {
                queue.chunks.push_back(filler.clone());
                queue.chunk_bytes += small;
            }
        }
        session.scheduler.after = Some(OwnerSlot::Audit);
        let accepted = state.lock().unwrap().log.len();
        session.supply(&mut world, limits, 8, now).unwrap();
        let responsibility = session.scheduler.chunk;
        assert_eq!(responsibility.unwrap().owner, OwnerSlot::Subscription(1));
        assert_eq!(state.lock().unwrap().log.len(), accepted);
        {
            let mut queue = state.lock().unwrap();
            queue.block_control = true;
            queue.requests.push_back(ClientControl::UpdateInterest {
                subscription: filler.batch.subscription(),
                request: crate::tests::support::request(session.subscriptions[&1].load, 0, 2),
            });
        }
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 8, now).unwrap();
        assert_eq!(session.scheduler.chunk, responsibility);
        assert!(session.interests[&1].pending.is_some());
        pop_chunk(&mut state.lock().unwrap());
        session.supply(&mut world, limits, 8, now).unwrap();
        assert_eq!(session.scheduler.chunk, responsibility);
        assert_eq!(state.lock().unwrap().log.len(), accepted);
        pop_chunk(&mut state.lock().unwrap());
        session.supply(&mut world, limits, 1, now).unwrap();
        let queue = state.lock().unwrap();
        assert_eq!(queue.log.len(), accepted + 1);
        assert_eq!(
            queue
                .log
                .last()
                .unwrap()
                .batch
                .unwrap()
                .subscription()
                .serial()
                .get(),
            1
        );
        assert_eq!(queue.log.last().unwrap().key, Some(key));
        drop(queue);
        drain(&mut state.lock().unwrap());
        session.supply(&mut world, limits, 1, now).unwrap();
        assert_eq!(
            state
                .lock()
                .unwrap()
                .log
                .last()
                .unwrap()
                .batch
                .unwrap()
                .subscription()
                .serial()
                .get(),
            2
        );
    }

    // 过期 Read 先转换为 Finish，旧 token 失效后按 RR 让另一组 manifest 先获得控制通道。
    #[test]
    fn expired_audit_read_token_cannot_send_a_new_control_generation() {
        for at_actual_attempt in [false, true] {
            let (mut world, mut session, mut limits, state, now) = two_subscriptions();
            limits.batch_max_age = Duration::from_secs(20);
            let mut fact = 0;
            session.supply(&mut world, limits, 8, now).unwrap();
            acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
            let subscription = SubscriptionId::new(session.id, NonZeroU64::MIN);
            session.audit_due(subscription, now);
            session.supply(&mut world, limits, 8, now).unwrap();
            let (controls, _) = drain(&mut state.lock().unwrap());
            let [ServerControl::AuditBegin { round, boundary }] = controls.as_slice() else {
                panic!("审计 Begin");
            };
            let (round, boundary) = (*round, *boundary);
            let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
            let mut builder = HoldingDigestBuilder::new(world.content_id(), boundary);
            builder
                .push(HoldingEntry {
                    key,
                    revision: world_state::ChunkRevisionId::from_hash(blake3::hash(
                        b"unknown-held",
                    )),
                    observed: boundary.at(),
                })
                .unwrap();
            state
                .lock()
                .unwrap()
                .requests
                .push_back(ClientControl::AuditFrozen {
                    round,
                    boundary,
                    through: NonZeroU64::new(fact),
                    digest: builder.finish(),
                    page_entries: std::num::NonZeroU32::MIN,
                });
            session
                .requests(&mut world, &mut 2, limits, 8, now)
                .unwrap();
            state.lock().unwrap().block_control = true;
            session.supply(&mut world, limits, 1, now).unwrap();
            let old = session.scheduler.control.unwrap();
            assert!(
                matches!(old.item, ItemIdentity::Audit(actual, AuditControlId::Read { offset: 0, .. }) if actual == round)
            );
            let Lookup::Known(snapshot) = world.snapshot(key) else {
                panic!("当前事实");
            };
            world.publish(vec![edited_update(&snapshot, 200)]).unwrap();
            session.supply(&mut world, limits, 1, now).unwrap();
            assert_eq!(session.scheduler.control, Some(old));
            state.lock().unwrap().block_control = false;
            if at_actual_attempt {
                let mut samples = 0;
                let mut clock = || {
                    samples += 1;
                    // 两个独立兴趣结果 owner 各增加一次空槽探查，失效仍发生在 Audit 的实际尝试点。
                    if samples < 11 {
                        now
                    } else {
                        now + limits.audit.max_duration
                    }
                };
                session
                    .supply_with_clock(&mut world, limits, 1, &mut clock)
                    .unwrap();
                assert!(state.lock().unwrap().controls.is_empty());
            }
            session
                .supply(&mut world, limits, 1, now + limits.audit.max_duration)
                .unwrap();
            let queue = state.lock().unwrap();
            assert!(
                matches!(queue.controls.front(), Some(ServerControl::Manifest(manifest)) if manifest.id().subscription().serial().get() == 2)
            );
            assert_eq!(queue.controls.len(), 1);
            drop(queue);
            session
                .supply(&mut world, limits, 1, now + limits.audit.max_duration)
                .unwrap();
            assert!(
                matches!(state.lock().unwrap().controls.back(), Some(ServerControl::AuditFinish { round: actual, outcome: net::AuditOutcome::Aborted(net::AuditStop::TimedOut) }) if *actual == round)
            );
        }
    }

    // 责任订阅取消后 token 随真实 owner 失效，其他订阅马上使用原受阻通道。
    #[test]
    fn cancellation_releases_channel_responsibility_for_other_subscriptions() {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        session.supply(&mut world, limits, 1, now).unwrap();
        state.lock().unwrap().block_chunk = true;
        session.scheduler.after = Some(OwnerSlot::Audit);
        session.supply(&mut world, limits, 1, now).unwrap();
        assert_eq!(
            session.scheduler.chunk.unwrap().owner,
            OwnerSlot::Subscription(1)
        );
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::Cancel(SubscriptionId::new(
                session.id,
                NonZeroU64::MIN,
            )));
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        state.lock().unwrap().block_chunk = false;
        session.supply(&mut world, limits, 1, now).unwrap();
        assert!(!session.subscriptions.contains_key(&1));
        assert!(session.scheduler.chunk.is_none());
        assert_eq!(
            state
                .lock()
                .unwrap()
                .log
                .last()
                .unwrap()
                .batch
                .unwrap()
                .subscription()
                .serial()
                .get(),
            2
        );
    }

    // 所有订阅共享 L；本轮第二批额度不足保持待准备，前批 Installed 后沿原责任继续。
    #[test]
    fn connection_reservation_is_shared_across_subscriptions_and_reused_after_installation() {
        let (mut measured_world, mut measured_session, limits, _, measured_now) =
            two_subscriptions();
        measured_session
            .supply(&mut measured_world, limits, 0, measured_now)
            .unwrap();
        // 从各初始批次真实 owner 与布局独立重算额度，不用连接或 pending 的 total 缓存作 oracle。
        let simultaneous = measured_session
            .subscriptions
            .values()
            .map(|subscription| {
                subscription
                    .reconciliation
                    .initial_full_owned_bytes(subscription.delivery.as_ref().unwrap())
            })
            .sum::<usize>();
        let (mut world, mut session, mut limits, state, now) = two_subscriptions();
        limits.pending_payload_bytes = NonZeroUsize::new(simultaneous - 1).unwrap();
        session.supply(&mut world, limits, 0, now).unwrap();
        assert_eq!(
            session
                .subscriptions
                .values()
                .filter(|subscription| subscription.reconciliation.has_pending())
                .count(),
            1
        );
        assert!(session.pending_payload_bytes().unwrap() < limits.pending_payload_bytes.get());
        session.supply(&mut world, limits, 8, now).unwrap();
        let mut fact = 0;
        acknowledge_all(&mut session, &mut world, limits, &state, now, &mut fact);
        session.supply(&mut world, limits, 0, now).unwrap();
        assert!(!session.subscriptions[&1].reconciliation.has_pending());
        assert!(session.subscriptions[&2].reconciliation.has_pending());
        assert!(session.pending_payload_bytes().unwrap() <= limits.pending_payload_bytes.get());
    }

    // 同订阅的旧 manifest 已接纳；可靠兴趣结果遇到 Control Full 时，旧批 Chunk 仍使用独立通道。
    #[test]
    fn blocked_interest_result_does_not_hide_the_same_subscriptions_inflight_chunk() {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        session.supply(&mut world, limits, 1, now).unwrap();
        let old = {
            let mut queue = state.lock().unwrap();
            let ServerControl::Manifest(manifest) = queue.controls.front().unwrap() else {
                panic!("已接纳的旧 manifest");
            };
            let old = manifest.id();
            queue.control_limit = queue.control_bytes;
            queue.requests.push_back(ClientControl::UpdateInterest {
                subscription: old.subscription(),
                request: crate::tests::support::request(session.subscriptions[&1].load, 1, 2),
            });
            old
        };
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 1, now).unwrap();
        let queue = state.lock().unwrap();
        assert_eq!(queue.chunks.len(), 1);
        assert_eq!(queue.chunks.front().unwrap().batch, old);
        assert_eq!(queue.log.last().unwrap().channel, Channel::Chunk);
        assert!(session.interests[&1].pending.is_some());
        assert_eq!(
            session.subscriptions[&1]
                .delivery
                .as_ref()
                .map(crate::session::Delivery::head),
            None
        );
    }

    // 两组每 tick 都更新结果，sends=1 仍分别给旧批实际发送机会，完整 Installed 持续解锁下一批。
    #[test]
    fn continuous_interest_results_and_two_active_batches_share_a_single_message_budget_fairly() {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
        let mut manifests = HashSet::new();
        let mut chunks = HashSet::new();
        let mut adopted = HashMap::new();
        let mut responses = HashMap::new();
        let mut fact = 0;
        for tick in 0..64 {
            {
                let mut queue = state.lock().unwrap();
                for subscription in session.subscriptions.values() {
                    queue.requests.push_back(ClientControl::UpdateInterest {
                        subscription: subscription.id,
                        request: crate::tests::support::request(subscription.load, 0, tick + 2),
                    });
                }
            }
            let at = now + Duration::from_millis(tick);
            session.requests(&mut world, &mut 2, limits, 8, at).unwrap();
            let Lookup::Known(snapshot) = world.snapshot(key) else {
                panic!("真实驻留事实");
            };
            world
                .publish(vec![edited_update(
                    &snapshot,
                    if tick % 2 == 0 { 200 } else { 201 },
                )])
                .unwrap();
            session.supply(&mut world, limits, 1, at).unwrap();
            let mut queue = state.lock().unwrap();
            let (controls, updates) = drain(&mut queue);
            for control in controls {
                match control {
                    ServerControl::Manifest(manifest) => {
                        manifests.insert(manifest.id());
                    }
                    ServerControl::InterestResult(response) => {
                        *responses
                            .entry(response.subscription().serial().get())
                            .or_insert(0) += 1;
                    }
                    _ => panic!("结果和批次控制"),
                }
            }
            for update in updates {
                chunks.insert(update.batch);
            }
            for batch in manifests.intersection(&chunks).copied().collect::<Vec<_>>() {
                manifests.remove(&batch);
                chunks.remove(&batch);
                fact += 1;
                *adopted
                    .entry(batch.subscription().serial().get())
                    .or_insert(0) += 1;
                queue.requests.push_back(ClientControl::Installed {
                    fact: NonZeroU64::new(fact).unwrap(),
                    batch,
                    discarded: Box::new([]),
                });
            }
        }
        assert!(adopted[&1] >= 6 && adopted[&2] >= 6);
        assert!(responses[&1] >= 12 && responses[&2] >= 12);
        assert!(i64::from(adopted[&1]).abs_diff(i64::from(adopted[&2])) <= 1);
        assert_eq!(state.lock().unwrap().log.len(), 64);
    }

    // 结果 owner 刚服务即取消时，过期游标直接取现存后继，单消息探查不会反复漏掉旧组数据。
    #[test]
    fn cancelling_the_last_served_interest_owner_does_not_leave_a_ghost_delivery_slot() {
        let (mut world, mut session, limits, state, now) = two_subscriptions();
        session.supply(&mut world, limits, 1, now).unwrap();
        let old = {
            let queue = state.lock().unwrap();
            let ServerControl::Manifest(manifest) = queue.controls.front().unwrap() else {
                panic!("第一组旧批");
            };
            manifest.id()
        };
        let second = session.subscriptions[&2].id;
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::UpdateInterest {
                subscription: second,
                request: crate::tests::support::request(session.subscriptions[&2].load, 1, 2),
            });
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 1, now).unwrap();
        assert_eq!(session.scheduler.after, Some(OwnerSlot::Interest(2)));
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::Cancel(second));
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        assert_eq!(session.interests.len(), 1);
        let before = state.lock().unwrap().log.len();
        session.supply(&mut world, limits, 1, now).unwrap();
        let queue = state.lock().unwrap();
        assert_eq!(queue.log.len(), before + 1);
        assert_eq!(queue.chunks.front().unwrap().batch, old);
        assert_eq!(session.scheduler.after, Some(OwnerSlot::Subscription(1)));
    }

    fn line_key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
    }

    fn quoted_three_members(cached_x: i64) -> Fixture {
        let (mut world, mut previous, _client, mut limits) = publication_fixture();
        let load = VoxelBox::new(
            line_key(0).origin(),
            RegionId::from(line_key(2)).max_inclusive(),
        )
        .unwrap();
        previous.fixture_range(&mut world, previous.subscriptions[&1].id, load, load, 0);
        for job in world.load_requests(2).unwrap() {
            world
                .complete(job.run(&mut worldgen::Scratch::default()))
                .unwrap();
        }
        previous.disconnect(DisconnectReason::PeerClosed, &mut world);
        limits.held_chunks_per_subscription = NonZeroUsize::new(128).unwrap();
        let state = Arc::new(Mutex::new(QueueState::default()));
        let mut session = Session::new(ServerConnection::new(
            net::SessionId::new(uuid::Uuid::from_u128(45)),
            QueuedTransport(Arc::clone(&state)),
        ));
        let id = SubscriptionId::new(session.id, NonZeroU64::MIN);
        let now = Instant::now();
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::CacheOffer {
                world: world.run_id().world,
                content: world.content_id(),
                entries: 1,
                page_entries: std::num::NonZeroU32::MIN,
            });
        session
            .requests(&mut world, &mut 1, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 8, now).unwrap();
        let (controls, chunks) = drain(&mut state.lock().unwrap());
        assert!(chunks.is_empty());
        assert!(matches!(
            controls.as_slice(),
            [ServerControl::CacheRead { offset: 0, .. }]
        ));
        let Lookup::Known(snapshot) = world.snapshot(line_key(cached_x)) else {
            panic!("报价来源");
        };
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::CachePage {
                offset: 0,
                entries: vec![net::CacheEntry {
                    key: snapshot.key(),
                    content: snapshot.content_id(),
                }]
                .into_boxed_slice(),
            });
        session
            .requests(&mut world, &mut 1, limits, 8, now)
            .unwrap();
        session.supply(&mut world, limits, 8, now).unwrap();
        let (controls, chunks) = drain(&mut state.lock().unwrap());
        assert!(chunks.is_empty());
        assert_eq!(controls, [ServerControl::CacheReady { accepted: true }]);
        state.lock().unwrap().log.clear();
        state
            .lock()
            .unwrap()
            .requests
            .push_back(ClientControl::Subscribe {
                subscription: id,
                request: crate::tests::support::request(load, 0, 1),
            });
        session
            .requests(&mut world, &mut 1, limits, 8, now)
            .unwrap();
        (world, session, limits, state, now)
    }

    // 真实 Cache/Full 共同按冻结中心距离接纳，近处队首背压不会被另一通道或更新中心越过。
    #[test]
    fn mixed_cache_and_full_transport_acceptance_keeps_frozen_distance_order_under_backpressure() {
        for cached_x in [0, 1] {
            let (mut world, mut session, limits, state, now) = quoted_three_members(cached_x);
            session.supply(&mut world, limits, 2, now).unwrap();
            let (controls, chunks) = drain(&mut state.lock().unwrap());
            assert!(chunks.is_empty());
            let [
                ServerControl::InterestResult(response),
                ServerControl::Manifest(manifest),
            ] = controls.as_slice()
            else {
                panic!("批准结果与先决清单");
            };
            assert_eq!(response.approved(), Some(manifest.approval()));
            assert_eq!(manifest.required(), [line_key(0), line_key(1), line_key(2)]);
            let original = manifest.clone();
            let reserved = session.pending_payload_bytes().unwrap();
            let before = state.lock().unwrap().log.len();
            {
                let mut queue = state.lock().unwrap();
                queue.block_chunk = cached_x == 0;
                queue.block_control = cached_x == 1;
            }
            session.supply(&mut world, limits, 8, now).unwrap();
            assert_eq!(state.lock().unwrap().log.len(), before);
            let changed = net::InterestRequest::new(
                net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
                line_key(2),
                1,
                0,
                0,
                0,
                original.approval().capacity(),
            );
            state
                .lock()
                .unwrap()
                .requests
                .push_back(ClientControl::UpdateInterest {
                    subscription: original.id().subscription(),
                    request: changed,
                });
            session
                .requests(&mut world, &mut 2, limits, 8, now)
                .unwrap();
            assert_eq!(session.pending_payload_bytes().unwrap(), reserved);
            {
                let mut queue = state.lock().unwrap();
                queue.block_control = false;
                queue.block_chunk = false;
            }
            session.supply(&mut world, limits, 8, now).unwrap();
            let queue = state.lock().unwrap();
            let accepted = queue
                .log
                .iter()
                .filter(|item| item.batch == Some(original.id()))
                .map(|item| (item.channel, item.key))
                .collect::<Vec<_>>();
            let channel = |x| {
                if x == cached_x {
                    Channel::Control
                } else {
                    Channel::Chunk
                }
            };
            assert_eq!(
                accepted,
                [
                    (Channel::Control, None),
                    (channel(1), Some(line_key(1))),
                    (channel(0), Some(line_key(0))),
                    (channel(2), Some(line_key(2)))
                ]
            );
            assert_eq!(original.approval().center(), line_key(1));
            assert_eq!(
                session.interests[&1].result.approved().unwrap().center(),
                line_key(2)
            );
        }
    }

    // 下一批使用新批准中心，旧批按原上下文 Installed 后，规范清单和实际距离顺序分别正确。
    #[test]
    fn the_next_batch_uses_the_new_approved_center_without_changing_manifest_order() {
        let (mut world, mut session, limits, state, now) = quoted_three_members(0);
        session.supply(&mut world, limits, 8, now).unwrap();
        let (controls, _) = drain(&mut state.lock().unwrap());
        let ServerControl::Manifest(initial) = &controls[1] else {
            panic!("旧批清单");
        };
        let demand = net::InterestRequest::new(
            net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
            line_key(2),
            1,
            0,
            0,
            0,
            initial.approval().capacity(),
        );
        {
            let mut queue = state.lock().unwrap();
            queue.log.clear();
            queue.requests.push_back(ClientControl::UpdateInterest {
                subscription: initial.id().subscription(),
                request: demand,
            });
            queue.requests.push_back(ClientControl::Installed {
                fact: NonZeroU64::MIN,
                batch: initial.id(),
                discarded: Box::new([]),
            });
        }
        session
            .requests(&mut world, &mut 2, limits, 8, now)
            .unwrap();
        let updates = [line_key(1), line_key(2)]
            .into_iter()
            .map(|key| {
                let Lookup::Known(snapshot) = world.snapshot(key) else {
                    panic!("下一批来源");
                };
                edited_update(&snapshot, 200)
            })
            .collect();
        world.publish(updates).unwrap();
        session.supply(&mut world, limits, 8, now).unwrap();
        let queue = state.lock().unwrap();
        let manifest = queue
            .controls
            .iter()
            .find_map(|control| match control {
                ServerControl::Manifest(manifest) => Some(manifest),
                _ => None,
            })
            .unwrap();
        assert_eq!(manifest.approval().center(), line_key(2));
        assert_eq!(manifest.required(), [line_key(1), line_key(2)]);
        assert_eq!(manifest.unmaintained(), [line_key(0)]);
        let sent = queue
            .log
            .iter()
            .filter(|item| item.batch == Some(manifest.id()))
            .map(|item| item.key)
            .collect::<Vec<_>>();
        assert_eq!(sent, [None, Some(line_key(2)), Some(line_key(1))]);
        assert_eq!(
            session
                .holding_boundary(initial.id().subscription())
                .unwrap()
                .batch(),
            initial.id()
        );
    }
}
