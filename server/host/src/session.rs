use std::{
    collections::{HashMap, VecDeque},
    time::Instant,
};

use net::{
    ChunkResult, ClientControl, ReceiveError, SendRejected, ServerControl, ServerTransport,
    SessionId, SubscriptionId,
};
use space::{CHUNK_LEVEL, ChunkKey, VoxelBox};
use world::{InterestId, Residency, ResidencyError};
use worldgen::Generator;

use crate::{DisconnectReason, SessionLimits, reconciliation::Reconciliation};

/// 已建立的窄传输连接。宿主只装配能力，不读取传输实现的内部状态。
///
/// 不同实现可以同时接入同一次运行，连接身份由建立会话的调用方分配。
pub struct ServerConnection {
    pub(crate) id: SessionId,
    transport: Box<dyn ServerTransport + Send + Sync>,
}
impl ServerConnection {
    /// 移交一条已建立的连接，不通过控制句柄暴露世界查询。
    #[must_use]
    pub fn new(id: SessionId, transport: impl ServerTransport + Send + Sync + 'static) -> Self {
        Self {
            id,
            transport: Box::new(transport),
        }
    }

    /// 本连接身份。
    #[must_use]
    pub const fn id(&self) -> SessionId {
        self.id
    }
}

struct DeliveryChunk {
    result: ChunkResult,
    // 随不可变结果一同移动，Full 归还原消息时复用，不重新遍历区域载荷。
    payload_bytes: usize,
}

struct Delivery {
    control: Option<ServerControl>,
    chunks: VecDeque<DeliveryChunk>,
    // 当前队列的派生合计，不用于解释结果身份，所有增删封装在本所有者内。
    payload_bytes: usize,
}
impl Delivery {
    fn new(
        control: ServerControl,
        chunks: impl IntoIterator<Item = ChunkResult>,
    ) -> Result<Self, DisconnectReason> {
        let mut delivery = Self {
            control: Some(control),
            chunks: VecDeque::new(),
            payload_bytes: 0,
        };
        for result in chunks {
            let payload_bytes = result.snapshot.payload_bytes();
            let total = delivery
                .payload_bytes
                .checked_add(payload_bytes)
                .ok_or(DisconnectReason::Capacity)?;
            delivery.chunks.push_back(DeliveryChunk {
                result,
                payload_bytes,
            });
            delivery.payload_bytes = total;
        }
        Ok(delivery)
    }

    const fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    fn take_front(&mut self) -> Result<Option<DeliveryChunk>, DisconnectReason> {
        let Some(front) = self.chunks.front() else {
            return Ok(None);
        };
        let remaining = self
            .payload_bytes
            .checked_sub(front.payload_bytes)
            .ok_or(DisconnectReason::Capacity)?;
        let chunk = self.chunks.pop_front().ok_or(DisconnectReason::Capacity)?;
        self.payload_bytes = remaining;
        Ok(Some(chunk))
    }

    fn return_front(&mut self, chunk: DeliveryChunk) -> Result<(), DisconnectReason> {
        let total = self
            .payload_bytes
            .checked_add(chunk.payload_bytes)
            .ok_or(DisconnectReason::Capacity)?;
        self.chunks.push_front(chunk);
        self.payload_bytes = total;
        Ok(())
    }

    fn send(
        &mut self,
        transport: &mut dyn ServerTransport,
        budget: &mut usize,
    ) -> Result<bool, DisconnectReason> {
        if *budget == 0 {
            return Ok(false);
        }
        if let Some(control) = self.control.take() {
            match transport.try_send_control(control) {
                Ok(()) => *budget -= 1,
                Err(SendRejected::Full(control)) => {
                    self.control = Some(control);
                    return Ok(false);
                }
                Err(SendRejected::TooLarge(_)) => return Err(DisconnectReason::MessageTooLarge),
                Err(SendRejected::Disconnected(_)) => return Err(DisconnectReason::PeerClosed),
            }
        }
        while *budget != 0 {
            let Some(DeliveryChunk {
                result,
                payload_bytes,
            }) = self.take_front()?
            else {
                break;
            };
            match transport.try_send_chunk(result) {
                Ok(()) => *budget -= 1,
                Err(SendRejected::Full(result)) => {
                    self.return_front(DeliveryChunk {
                        result,
                        payload_bytes,
                    })?;
                    return Ok(false);
                }
                Err(SendRejected::TooLarge(_)) => return Err(DisconnectReason::MessageTooLarge),
                Err(SendRejected::Disconnected(_)) => return Err(DisconnectReason::PeerClosed),
            }
        }
        Ok(self.control.is_none() && self.chunks.is_empty())
    }
}

#[derive(Clone, Copy)]
struct Demand {
    load: VoxelBox,
    retention: VoxelBox,
    priority: u8,
}

#[derive(Clone, Copy)]
struct Admission {
    sessions: SessionLimits,
    resident_chunks: usize,
}

struct Subscription {
    id: SubscriptionId,
    interest: InterestId,
    load: VoxelBox,
    retention: VoxelBox,
    priority: u8,
    keys: Vec<ChunkKey>,
    reconciliation: Reconciliation,
    delivery: Option<Delivery>,
}

pub(crate) struct Session {
    id: SessionId,
    connection: Option<ServerConnection>,
    latest_serial: u64,
    last_fact: Option<(std::num::NonZeroU64, ClientControl)>,
    subscriptions: HashMap<u64, Subscription>,
    reason: Option<DisconnectReason>,
}
impl Session {
    pub(crate) fn new(connection: ServerConnection) -> Self {
        Self {
            id: connection.id,
            connection: Some(connection),
            latest_serial: 0,
            last_fact: None,
            subscriptions: HashMap::new(),
            reason: None,
        }
    }

    pub(crate) fn disconnect<G: Generator + 'static>(
        &mut self,
        reason: DisconnectReason,
        residency: &mut Residency<G>,
    ) {
        self.connection = None;
        for (_, subscription) in self.subscriptions.drain() {
            residency.remove_interest(subscription.interest);
        }
        self.reason = Some(reason);
    }

    pub(crate) fn requests<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        resident_limit: usize,
        budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        if self.connection.is_none() {
            return Ok(());
        }
        for _ in 0..budget {
            let control = match self
                .connection
                .as_mut()
                .map(|connection| connection.transport.try_receive())
            {
                Some(Ok(control)) => control,
                Some(Err(ReceiveError::Empty)) | None => break,
                Some(Err(ReceiveError::Disconnected)) => return Err(DisconnectReason::PeerClosed),
            };
            if matches!(
                control,
                ClientControl::Installed { .. } | ClientControl::Discarded { .. }
            ) {
                self.fact(control, limits.held_chunks_per_subscription.get(), now)?;
                continue;
            }
            let subscription = match &control {
                ClientControl::UpdateInterest { subscription, .. }
                | ClientControl::Subscribe { subscription, .. }
                | ClientControl::Cancel(subscription)
                | ClientControl::Resync(subscription) => *subscription,
                ClientControl::Installed { .. } | ClientControl::Discarded { .. } => {
                    return Err(DisconnectReason::InvalidRequest);
                }
            };
            if subscription.session() != self.id {
                return Err(DisconnectReason::InvalidRequest);
            }
            let serial = subscription.serial().get();
            match control {
                ClientControl::Subscribe {
                    subscription,
                    load,
                    retention,
                    priority,
                } => {
                    self.subscribe(
                        residency,
                        next_interest,
                        Admission {
                            sessions: limits,
                            resident_chunks: resident_limit,
                        },
                        subscription,
                        Demand {
                            load,
                            retention,
                            priority,
                        },
                        now,
                    )?;
                }
                ClientControl::Cancel(_) | ClientControl::Resync(_) => {
                    if let Some(previous) = self.subscriptions.remove(&serial) {
                        residency.remove_interest(previous.interest);
                    }
                }
                ClientControl::UpdateInterest {
                    subscription,
                    load,
                    retention,
                    priority,
                } => {
                    self.update_interest(
                        residency,
                        subscription,
                        Demand {
                            load,
                            retention,
                            priority,
                        },
                        resident_limit,
                        now,
                    )?;
                }
                ClientControl::Installed { .. } | ClientControl::Discarded { .. } => {
                    return Err(DisconnectReason::InvalidRequest);
                }
            }
            self.latest_serial = self.latest_serial.max(serial);
        }
        Ok(())
    }

    fn subscribe<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        admission: Admission,
        subscription: SubscriptionId,
        demand: Demand,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Admission {
            sessions: limits,
            resident_chunks: resident_limit,
        } = admission;
        let Demand {
            load,
            retention,
            priority,
        } = demand;
        let serial = subscription.serial().get();
        if serial <= self.latest_serial {
            if let Some(previous) = self.subscriptions.get(&serial)
                && (previous.load != load
                    || previous.retention != retention
                    || previous.priority != priority)
            {
                return Err(DisconnectReason::InvalidRequest);
            }
            return Ok(());
        }
        if self.subscriptions.len() == limits.subscriptions_per_connection.get() {
            return Err(DisconnectReason::Capacity);
        }
        *next_interest = next_interest
            .checked_add(1)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let interest = InterestId(*next_interest);
        residency
            .set_interest(interest, load, retention, priority)
            .map_err(DisconnectReason::Request)?;
        if residency.stats().desired > resident_limit {
            residency.remove_interest(interest);
            return Err(DisconnectReason::Capacity);
        }
        let keys = load
            .cover_at_level(CHUNK_LEVEL)
            .and_then(|cover| cover.map(ChunkKey::try_from).collect::<Result<Vec<_>, _>>());
        let keys = match keys {
            Ok(keys) => keys,
            Err(error) => {
                residency.remove_interest(interest);
                return Err(DisconnectReason::Request(ResidencyError::Space(error)));
            }
        };
        self.subscriptions.insert(
            serial,
            Subscription {
                id: subscription,
                interest,
                load,
                retention,
                priority,
                keys,
                reconciliation: Reconciliation::new(now),
                delivery: None,
            },
        );
        Ok(())
    }

    fn update_interest<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        id: SubscriptionId,
        demand: Demand,
        resident_limit: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Demand {
            load,
            retention,
            priority,
        } = demand;
        if id.session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        let subscription = self
            .subscriptions
            .get_mut(&id.serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        residency
            .set_interest(subscription.interest, load, retention, priority)
            .map_err(DisconnectReason::Request)?;
        let keys = load
            .cover_at_level(CHUNK_LEVEL)
            .and_then(|cover| cover.map(ChunkKey::try_from).collect::<Result<Vec<_>, _>>())
            .map_err(|error| DisconnectReason::Request(ResidencyError::Space(error)))?;
        if residency.stats().desired > resident_limit {
            return Err(DisconnectReason::Capacity);
        }
        subscription.reconciliation.update_demand(&keys, now);
        subscription.load = load;
        subscription.retention = retention;
        subscription.priority = priority;
        subscription.keys = keys;
        Ok(())
    }

    fn fact(
        &mut self,
        control: ClientControl,
        held_limit: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let (fact, id, keys) = match &control {
            ClientControl::Installed {
                fact,
                batch,
                discarded,
            } => (*fact, batch.subscription(), discarded.as_ref()),
            ClientControl::Discarded {
                fact,
                subscription,
                keys,
            } => (*fact, *subscription, keys.as_ref()),
            _ => return Err(DisconnectReason::InvalidRequest),
        };
        if id.session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        if self
            .last_fact
            .as_ref()
            .is_some_and(|(last, previous)| *last == fact && *previous == control)
        {
            return Ok(());
        }
        let expected = self
            .last_fact
            .as_ref()
            .map_or(Some(1), |(last, _)| last.get().checked_add(1));
        if expected != Some(fact.get()) {
            return Err(DisconnectReason::InvalidRequest);
        }
        let subscription = self
            .subscriptions
            .get_mut(&id.serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        if keys.len()
            > subscription
                .keys
                .len()
                .max(subscription.reconciliation.held_len())
            || keys.windows(2).any(|pair| {
                (pair[0].space().0, pair[0].coords()) >= (pair[1].space().0, pair[1].coords())
            })
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        match &control {
            ClientControl::Installed {
                batch, discarded, ..
            } => subscription.reconciliation.acknowledge(
                *batch,
                subscription.delivery.is_some(),
                discarded,
                held_limit,
            )?,
            ClientControl::Discarded { keys, .. } => subscription.reconciliation.discard(keys),
            _ => return Err(DisconnectReason::InvalidRequest),
        }
        subscription
            .reconciliation
            .update_demand(&subscription.keys, now);
        self.last_fact = Some((fact, control));
        Ok(())
    }

    pub(crate) fn wants(&self, key: ChunkKey) -> bool {
        self.subscriptions
            .values()
            .any(|subscription| subscription.keys.contains(&key))
    }

    pub(crate) fn supply<G: Generator + 'static>(
        &mut self,
        residency: &Residency<G>,
        limits: SessionLimits,
        mut budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Some(connection) = &mut self.connection else {
            return Ok(());
        };
        if self
            .subscriptions
            .values()
            .any(|subscription| subscription.reconciliation.timed_out(now, limits.max_wait))
        {
            return Err(DisconnectReason::TimedOut);
        }
        let mut bytes = self
            .subscriptions
            .values()
            .filter_map(|subscription| subscription.delivery.as_ref())
            .try_fold(0_usize, |used, delivery| {
                used.checked_add(delivery.payload_bytes())
            })
            .ok_or(DisconnectReason::Capacity)?;
        for subscription in self.subscriptions.values_mut() {
            if subscription.delivery.is_none() {
                let Some((manifest, snapshots)) = subscription.reconciliation.prepare(
                    subscription.id,
                    &subscription.keys,
                    residency,
                    now,
                )?
                else {
                    continue;
                };
                let batch = manifest.id();
                let delivery = Delivery::new(
                    ServerControl::Manifest(manifest),
                    snapshots
                        .into_iter()
                        .map(|snapshot| ChunkResult { batch, snapshot }),
                )?;
                bytes = bytes
                    .checked_add(delivery.payload_bytes())
                    .ok_or(DisconnectReason::Capacity)?;
                if bytes > limits.pending_payload_bytes.get() {
                    return Err(DisconnectReason::Capacity);
                }
                subscription.delivery = Some(delivery);
            }
            if let Some(delivery) = &mut subscription.delivery {
                let before = delivery.payload_bytes();
                let sent = delivery.send(connection.transport.as_mut(), &mut budget)?;
                let released = before
                    .checked_sub(delivery.payload_bytes())
                    .ok_or(DisconnectReason::Capacity)?;
                bytes = bytes
                    .checked_sub(released)
                    .ok_or(DisconnectReason::Capacity)?;
                if sent {
                    subscription.delivery = None;
                } else {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> ConnectionReport {
        ConnectionReport {
            session: self.id,
            disconnected: self.reason,
        }
    }
}

/// 一条初始连接的结束原因，不携带权威数据或客户端副本。
#[derive(Debug)]
pub struct ConnectionReport {
    /// 连接身份。
    pub session: SessionId,
    /// 因连接故障提前退出时的原因，正常随世界停止时为 None。
    pub disconnected: Option<DisconnectReason>,
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU64, sync::Arc};

    use content::{ContentChunk, compile};
    use net::{BatchChange, BatchId, BatchManifest, PayloadSharing};
    use space::SpaceId;
    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
    use world_state::{ChunkSnapshot, CommitPoint, GenerationId, RunEpoch, WorldId, WorldRun};

    use super::*;

    #[derive(Clone, Copy, Default)]
    enum Attempt {
        #[default]
        Accept,
        Full,
        TooLarge,
        Disconnected,
    }
    impl Attempt {
        fn apply<M>(self, message: M, accepted: &mut Vec<M>) -> Result<(), SendRejected<M>> {
            match self {
                Self::Accept => {
                    accepted.push(message);
                    Ok(())
                }
                Self::Full => Err(SendRejected::Full(message)),
                Self::TooLarge => Err(SendRejected::TooLarge(message)),
                Self::Disconnected => Err(SendRejected::Disconnected(message)),
            }
        }
    }

    #[derive(Default)]
    struct Transport {
        control_attempts: VecDeque<Attempt>,
        chunk_attempts: VecDeque<Attempt>,
        controls: Vec<ServerControl>,
        chunks: Vec<ChunkResult>,
    }
    impl ServerTransport for Transport {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Shared
        }

        fn try_send_control(
            &mut self,
            message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            self.control_attempts
                .pop_front()
                .unwrap_or_default()
                .apply(message, &mut self.controls)
        }

        fn try_send_chunk(
            &mut self,
            message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            self.chunk_attempts
                .pop_front()
                .unwrap_or_default()
                .apply(message, &mut self.chunks)
        }

        fn try_receive(&mut self) -> Result<ClientControl, ReceiveError> {
            Err(ReceiveError::Empty)
        }
    }

    fn run() -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        }
    }

    fn batch() -> BatchId {
        BatchId::new(
            SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
            NonZeroU64::MIN,
        )
    }

    fn result(x: i64, mixed: bool) -> ChunkResult {
        let data = ChunkData::from_fn(|index| {
            if mixed && index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        ChunkResult {
            batch: batch(),
            snapshot: ChunkSnapshot::baseline(
                run(),
                ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap(),
                GenerationId::from_hash(blake3::hash(b"delivery-accounting")),
                ContentChunk::new(Arc::new(compile(&[]).unwrap()), data).unwrap(),
            ),
        }
    }

    fn control(chunks: &[ChunkResult]) -> ServerControl {
        ServerControl::Manifest(
            BatchManifest::new(
                batch(),
                BatchChange::Snapshot {
                    at: CommitPoint::baseline(run()),
                },
                chunks.iter().map(|result| result.snapshot.key()).collect(),
            )
            .unwrap(),
        )
    }

    fn delivery() -> Delivery {
        let chunks = [result(0, false), result(1, true), result(2, false)];
        Delivery::new(control(&chunks), chunks).unwrap()
    }

    // 从当前队列中的不可变 snapshot 独立重算，不使用条目费或合计缓存作为 oracle。
    fn assert_accounting(delivery: &Delivery) {
        let mut bytes = 0_usize;
        for chunk in &delivery.chunks {
            let actual = chunk
                .result
                .snapshot
                .data()
                .data()
                .memory_usage()
                .total_bytes()
                + chunk
                    .result
                    .snapshot
                    .brick_changes()
                    .memory_usage()
                    .heap_bytes;
            assert_eq!(chunk.payload_bytes, actual);
            bytes = bytes.checked_add(actual).unwrap();
        }
        assert_eq!(delivery.payload_bytes(), bytes);
    }

    #[test]
    fn 构造计费保留原payload口径且不跨区域扣除共享() {
        let first = result(0, true);
        let second = ChunkResult {
            batch: batch(),
            snapshot: ChunkSnapshot::baseline(
                run(),
                ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap(),
                first.snapshot.generation(),
                first.snapshot.data().clone(),
            ),
        };
        let expected = first
            .snapshot
            .data()
            .data()
            .memory_usage()
            .total_bytes()
            .checked_mul(2)
            .unwrap();
        let chunks = [first, second];
        let delivery = Delivery::new(control(&chunks), chunks).unwrap();
        assert_accounting(&delivery);
        assert_eq!(delivery.payload_bytes(), expected);
    }

    #[test]
    fn 部分成功和反复full只对实际移交结果释放计费并保持队列顺序() {
        let mut delivery = delivery();
        let mut transport = Transport::default();
        let original = delivery.payload_bytes();
        let keys = delivery
            .chunks
            .iter()
            .map(|chunk| chunk.result.snapshot.key())
            .collect::<Vec<_>>();
        let mut budget = 0;
        assert!(!delivery.send(&mut transport, &mut budget).unwrap());
        assert_eq!(delivery.payload_bytes(), original);
        assert_accounting(&delivery);
        transport.control_attempts.push_back(Attempt::Full);
        budget = 8;
        assert!(!delivery.send(&mut transport, &mut budget).unwrap());
        assert_eq!(budget, 8);
        assert!(delivery.control.is_some());
        assert_accounting(&delivery);
        transport
            .chunk_attempts
            .extend([Attempt::Accept, Attempt::Full]);
        assert!(!delivery.send(&mut transport, &mut budget).unwrap());
        assert_eq!(budget, 6);
        assert_eq!(delivery.chunks.len(), 2);
        assert_eq!(transport.chunks[0].snapshot.key(), keys[0]);
        assert_accounting(&delivery);
        let remaining = delivery.payload_bytes();
        for _ in 0..4 {
            transport.chunk_attempts.push_back(Attempt::Full);
            assert!(!delivery.send(&mut transport, &mut budget).unwrap());
            assert_eq!(delivery.payload_bytes(), remaining);
            assert_eq!(
                delivery.chunks.front().unwrap().result.snapshot.key(),
                keys[1]
            );
            assert_accounting(&delivery);
        }
        budget = 1;
        assert!(!delivery.send(&mut transport, &mut budget).unwrap());
        assert_eq!(budget, 0);
        assert_accounting(&delivery);
        budget = 1;
        assert!(delivery.send(&mut transport, &mut budget).unwrap());
        assert_eq!(delivery.payload_bytes(), 0);
        assert_accounting(&delivery);
        assert_eq!(
            transport
                .chunks
                .iter()
                .map(|chunk| chunk.snapshot.key())
                .collect::<Vec<_>>(),
            keys
        );
    }

    #[test]
    fn 致命发送错误后缓存仍精确对应实际剩余队列() {
        for attempt in [Attempt::TooLarge, Attempt::Disconnected] {
            let mut delivery = delivery();
            let mut transport = Transport::default();
            transport.chunk_attempts.extend([Attempt::Accept, attempt]);
            let mut budget = 8;
            let error = delivery.send(&mut transport, &mut budget).unwrap_err();
            assert!(matches!(
                (attempt, error),
                (Attempt::TooLarge, DisconnectReason::MessageTooLarge)
                    | (Attempt::Disconnected, DisconnectReason::PeerClosed)
            ));
            assert_eq!(budget, 6);
            assert_eq!(delivery.chunks.len(), 1);
            assert_accounting(&delivery);
            let mut delivery = self::delivery();
            let before = delivery.payload_bytes();
            let mut transport = Transport::default();
            transport.control_attempts.push_back(attempt);
            assert!(delivery.send(&mut transport, &mut budget).is_err());
            assert_eq!(delivery.payload_bytes(), before);
            assert_eq!(delivery.chunks.len(), 3);
            assert_accounting(&delivery);
        }
    }

    #[test]
    fn 空载荷和整体取消不遗留计费或快照所有权() {
        let mut delivery = Delivery::new(control(&[]), []).unwrap();
        assert_eq!(delivery.payload_bytes(), 0);
        let mut transport = Transport::default();
        let mut budget = 1;
        assert!(delivery.send(&mut transport, &mut budget).unwrap());
        assert_accounting(&delivery);
        let chunk = result(0, true);
        let held = Arc::downgrade(chunk.snapshot.data().content());
        let mut delivery =
            Some(Delivery::new(control(std::slice::from_ref(&chunk)), [chunk]).unwrap());
        assert_eq!(held.strong_count(), 1);
        drop(delivery.take());
        assert!(delivery.is_none());
        assert_eq!(held.strong_count(), 0);
    }

    #[test]
    fn 减费和full恢复的checked失败都先于队列修改() {
        let mut delivery = delivery();
        let original = delivery.payload_bytes();
        let len = delivery.chunks.len();
        // 只注入私有派生计数字段，验证实际分配无法触达的算术失败路径。
        delivery.payload_bytes = 0;
        assert!(matches!(
            delivery.take_front(),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(delivery.chunks.len(), len);
        assert_eq!(delivery.payload_bytes(), 0);
        delivery.payload_bytes = original;
        let chunk = delivery.take_front().unwrap().unwrap();
        assert_accounting(&delivery);
        delivery.payload_bytes = usize::MAX;
        assert!(matches!(
            delivery.return_front(chunk),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(delivery.chunks.len(), len - 1);
        assert_eq!(delivery.payload_bytes(), usize::MAX);
    }
}
